"""Section 3: candidate pool + feature matrix for the learned rankers.

Stage 1 (candidate pool, cheap): ranking ~10k live streamers with a learned model for 60k
queries is wasteful, so we first keep a pool of plausible streamers per query:
    every live streamer the user watched before
  + top-50 by BPR (live negatives) + top-50 by live viewers + top-50 by Jaccard + top-50 by Markov
Stage 2 (05/06): a learned model reorders the pool. Streamers outside the pool are ranked
after it, by live viewers, so every metric is still computed over the full live set.
This mirrors LiveRec's top-k pre-ranking before its attention layer.

One row per (query, pooled streamer). Features (all observable at decision time):
  history : log_cnt, watch_share, log_hours_since, is_new          (user's own past)
  CF      : bpr, jaccard, markov                                   (models fit on train window)
  context : log_viewers (t-1, full dataset), log_pop (train), log_age (broadcast age)
"""
import time

import numpy as np
import pandas as pd

from common import PROC, SEED, STEPS_PER_HOUR
from context import Context, history_features

TOPN = 50
NEVER_HOURS = 43 * 24.0                      # "never watched" is treated as watched before the data starts
ctx = Context()
bpr = dict(np.load(PROC / "bpr_live.npz"))      # dict(): read arrays once (NpzFile re-reads per access)
rng = np.random.default_rng(SEED)
parts, pool_stats = [], []
t0 = time.time()


def top(x, n):
    n = min(n, len(x))
    return np.argpartition(-x, n - 1)[:n]


for k, r in enumerate(ctx.q.itertuples()):
    cand, viewers_prev, age = ctx.live(r.t)
    hf = history_features(ctx, r.qid, r.t, cand)
    recent = ctx.last_items.get(r.qid, np.array([], np.int64))
    f_bpr = bpr["bi"][cand] + bpr["gi"][cand] @ bpr["gu"][r.user]
    f_jac = ctx.jaccard_max(recent, cand, exclude_self=True)    # similarity to *other* recent streamers
    f_mkv = ctx.markov_prob(ctx.last_item[r.qid], cand)

    pool = np.unique(np.concatenate([np.flatnonzero(hf["cnt"] > 0), top(f_bpr, TOPN), top(viewers_prev, TOPN),
                                     top(f_jac, TOPN), top(f_mkv, TOPN)]))
    tpos = int(np.searchsorted(cand, r.target))
    in_pool = bool(np.isin(tpos, pool))
    pool_size = len(pool)
    # out-of-pool fallback: rank of the target among non-pool streamers by live viewers
    fallback = -1
    if not in_pool:
        rest = np.setdiff1d(np.arange(len(cand)), pool)  # contains the target
        rv, tv = viewers_prev[rest], viewers_prev[tpos]
        ties = int(np.sum(rv == tv)) - 1
        fallback = int(np.sum(rv > tv)) + int(rng.integers(0, ties + 1))
    if r.split == "val" and not in_pool:          # training queries always contain their positive
        pool = np.append(pool, tpos)
    hours = np.where(np.isnan(hf["hours_since"]), NEVER_HOURS, hf["hours_since"])[pool]
    parts.append(pd.DataFrame({
        "qid": r.qid, "item": cand[pool], "label": (pool == tpos),
        "log_cnt": np.log1p(hf["cnt"][pool]), "watch_share": hf["watch_share"][pool],
        "log_hours_since": np.log1p(hours), "is_new": (hf["cnt"][pool] == 0).astype(np.float32),
        "bpr": f_bpr[pool], "jaccard": f_jac[pool], "markov": f_mkv[pool],
        "log_viewers": np.log1p(viewers_prev[pool]), "log_pop": np.log1p(ctx.pop_train[cand[pool]]),
        "log_age": np.log1p(age[pool] / STEPS_PER_HOUR),
    }))
    pool_stats.append({"qid": r.qid, "split": r.split, "pool_size": pool_size,
                       "n_cands": len(cand), "target_in_pool": in_pool, "fallback_rank": fallback})
    if k % 10000 == 0:
        print(f"{k}/{len(ctx.q)}  {time.time()-t0:.0f}s", flush=True)

X = pd.concat(parts, ignore_index=True)
for c in X.columns.drop(["qid", "item", "label"]):
    X[c] = X[c].astype(np.float32)
X.to_parquet(PROC / "features.parquet", index=False)
ps = pd.DataFrame(pool_stats)
ps.to_parquet(PROC / "pool_stats.parquet", index=False)
print(ps.groupby("split")[["pool_size", "n_cands", "target_in_pool"]].mean())
print(f"{len(X):,} rows, {time.time()-t0:.0f}s")
