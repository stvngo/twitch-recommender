"""Section 2 (data): build the live-streamer sets and the prediction queries.

Inputs
  data/raw/100k_a.csv                 100k sampled users (our users, items, and labels)
  data/processed/full_streams.parquet broadcasts from the full dataset  (from 00_reduce_full_dataset.py)
  data/processed/full_live.parquet    viewer counts per (step, streamer) from the full dataset

Outputs
  data/processed/interactions.parquet  integer-encoded interactions, sorted by (user, start)
  data/processed/avail.npz             for every step: which streamers are live + their viewer counts
  data/processed/queries.parquet       one validation and/or one test query per user
"""
import json

import numpy as np
import pandas as pd

from common import P1, P2, PROC, RES, T, load_interactions

df, names = load_interactions()
NV = len(names)
df.to_parquet(PROC / "interactions.parquet", index=False)

# ---------------------------------------------------------------- availability from the full dataset
# A streamer is live at step s if one of its broadcasts (stream ids) spans s: first <= s < last.
streams = pd.read_parquet(PROC / "full_streams.parquet")
live = pd.read_parquet(PROC / "full_live.parquet")

dur = (streams["last"] - streams["first"]).values.astype(np.int64)
offs = np.arange(dur.sum()) - np.repeat(np.cumsum(dur) - dur, dur)
steps = np.repeat(streams["first"].values.astype(np.int64), dur) + offs
all_keys = steps * NV + np.repeat(streams["item"].values.astype(np.int64), dur)
all_first = np.repeat(streams["first"].values.astype(np.int32), dur)
# if two broadcasts of one streamer overlap, keep the earliest start (sort by key, then first)
o = np.lexsort((all_first, all_keys))
all_keys, all_first = all_keys[o], all_first[o]
keep = np.r_[True, all_keys[1:] != all_keys[:-1]]
keys, av_first = all_keys[keep], all_first[keep]
av_step, av_item = keys // NV, (keys % NV).astype(np.int32)

# viewer count at that step (0 if the stream was live but nobody was in chat during that snapshot)
lkeys = live.step.values.astype(np.int64) * NV + live.item.values
order = np.argsort(lkeys)
lkeys, lview = lkeys[order], live.viewers.values[order]
pos = np.searchsorted(lkeys, keys)
pos_c = np.minimum(pos, len(lkeys) - 1)
av_view = np.where(lkeys[pos_c] == keys, lview[pos_c], 0).astype(np.int32)

av_ptr = np.searchsorted(av_step, np.arange(T + 1)).astype(np.int64)   # CSR row pointer per step
av_age = (av_step - av_first).astype(np.int16)                      # steps since broadcast began
np.savez_compressed(PROC / "avail.npz", ptr=av_ptr, item=av_item, viewers=av_view, age=av_age)
n_live = np.diff(av_ptr)

# ---------------------------------------------------------------- queries
# Validation query: a user's last interaction before P2, if it starts in [P1, P2).
# Test query:       a user's last interaction overall, if it starts in [P2, T).
# The history of a query is every interaction of that user that *started* before t.
last_pre = df[df.start < P2].groupby("user").tail(1)
val = last_pre[last_pre.start >= P1].assign(split="val")
last = df.groupby("user").tail(1)
test = last[last.start >= P2].assign(split="test")
q = pd.concat([val, test])[["split", "user", "start", "item", "stream"]].rename(
    columns={"start": "t", "item": "target"}).reset_index(drop=True)

# repeat label: has the user watched this streamer before t?  (+ the paper's version: in last 16)
hist = df[["user", "start", "item"]].merge(q[["user", "t"]].reset_index(), on="user")
hist = hist[hist.start < hist.t].sort_values(["index", "start"])
q["n_hist"] = hist.groupby("index").size().reindex(q.index, fill_value=0).values
seen = set(zip(hist["index"], hist["item"]))
q["is_rep"] = [(i, it) in seen for i, it in zip(q.index, q.target)]
last16 = hist.groupby("index").tail(16)
seen16 = set(zip(last16["index"], last16["item"]))
q["is_rep16"] = [(i, it) in seen16 for i, it in zip(q.index, q.target)]

# sanity: the target must be live at t under full-dataset availability
ok = np.isin(q.t.values.astype(np.int64) * NV + q.target.values, keys)
q["n_live"] = n_live[q.t.values]
q = q[ok & (q.n_hist > 0)].reset_index(drop=True)   # need >= 1 past interaction to personalize
q.insert(0, "qid", np.arange(len(q)))
q.to_parquet(PROC / "queries.parquet", index=False)

stats = {
    "n_interactions": int(len(df)), "n_users": int(df.user.nunique()), "n_streamers": int(NV),
    "full_streams_kept": int(len(streams)),
    "sample_streams_found_in_full": float(np.isin(df.stream.unique(), streams.stream.values).mean()),
    "target_live_in_full_dataset": float(ok.mean()),
    "live_per_step_mean_test": float(n_live[P2:].mean()),
    "queries": q.split.value_counts().to_dict(),
    "repeat_rate": q.groupby("split").is_rep.mean().to_dict(),
    "repeat16_rate": q.groupby("split").is_rep16.mean().to_dict(),
}
json.dump(stats, open(RES / "preprocess_stats.json", "w"), indent=2)
print(json.dumps(stats, indent=2))
