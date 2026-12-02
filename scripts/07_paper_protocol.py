"""Section 4 (validity check): re-run simple baselines under the LiveRec paper's own protocol.

Paper protocol: a streamer is 'live' at step s if some *sampled* user is in its chat at s,
and REP counts repeats only within the last 16 interactions. If our REP/POP numbers match the
paper's Table 2 (REP H@1 0.3698, H@10 0.5347; POP H@1 0.0317, H@10 0.1350), our queries,
split and metrics are consistent with theirs. Comparing with our full-dataset protocol then shows
how much the sampling artifact changes the picture.
"""
import json

import numpy as np
import pandas as pd

from common import P1, PROC, RES, SEED, T, rank_of_target, summarize_ranks

df = pd.read_parquet(PROC / "interactions.parquet")
q = pd.read_parquet(PROC / "queries.parquet")
q = q[q.split == "test"]
NV = int(df.item.max()) + 1

# sample-based live sets: streamers with >= 1 sampled viewer at s (includes the user being predicted)
dur = (df.stop - df.start).values.astype(np.int64)
offs = np.arange(dur.sum()) - np.repeat(np.cumsum(dur) - dur, dur)
cells = np.unique((np.repeat(df.start.values.astype(np.int64), dur) + offs) * NV
                  + np.repeat(df.item.values.astype(np.int64), dur))
ptr = np.searchsorted(cells // NV, np.arange(T + 1))
items = (cells % NV).astype(np.int32)

pop = np.bincount(df[df.start < P1].item, minlength=NV).astype(float)
h = df.merge(q[["qid", "user", "t"]], on="user")
h = h[h.start < h.t].sort_values(["qid", "start"]).groupby("qid").tail(16)
last16 = h.groupby("qid").item.apply(np.array)

rng = np.random.default_rng(SEED)
rows = []
for r in q.itertuples():
    cand = items[ptr[r.t]:ptr[r.t + 1]]
    tpos = int(np.searchsorted(cand, r.target))
    rep = np.zeros(len(cand))
    seq = last16.get(r.qid, np.array([], int))
    u, c = np.unique(seq, return_counts=True)
    pos = np.searchsorted(cand, u); ok = (pos < len(cand)) & (cand[np.minimum(pos, len(cand) - 1)] == u)
    rep[pos[ok]] = c[ok]
    rows.append({"n_cands": len(cand), "is_rep16": r.is_rep16,
                 "random": rank_of_target(np.zeros(len(cand)), tpos, rng),
                 "pop": rank_of_target(pop[cand], tpos, rng),
                 "rep16": rank_of_target(rep, tpos, rng)})
d = pd.DataFrame(rows)
paper = {"pop": {"hit1": 0.0317, "hit10": 0.1350}, "rep16": {"hit1": 0.3698, "hit10": 0.5347}}
out = {"mean_live_candidates": float(d.n_cands.mean()), "repeat16_rate": float(d.is_rep16.mean()), "models": {}}
for m in ("random", "pop", "rep16"):
    s = summarize_ranks(d[m], d.n_cands, d.is_rep16)["all"]
    out["models"][m] = {"ours": {k: round(s[k], 4) for k in ("hit1", "hit10", "ndcg10")}, "paper": paper.get(m)}
json.dump(out, open(RES / "paper_protocol.json", "w"), indent=2)
print(json.dumps(out, indent=2))
