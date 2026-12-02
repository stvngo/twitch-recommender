"""Sections 3-4: score every live streamer with each baseline and record the target's rank.

Baselines (all from the course, all ranking the *full* live set at time t):
  random      no information                                   -> floor
  pop         interactions in the training window (100k sample) -> classic popularity
  live_pop    viewers at the previous snapshot (full dataset)     -> "what's big right now"
  rep         times the user watched this streamer before       -> LiveRec's REP (full history)
  rep16       same, but only within the last 16 interactions    -> REP exactly as in the paper
  recency     how recently the user last watched it             -> Anderson et al. 2014
  jaccard     max Jaccard sim. to the user's recent streamers   -> item-to-item CF (course)
  markov      P(candidate | last streamer watched)              -> first-order Markov chain (course)
  bpr_uniform / bpr_live   BPR-MF with uniform / live negatives (03_bpr.py)
Ties are broken at random, so e.g. REP is random among streamers the user never watched.
"""
import time

import numpy as np
import pandas as pd

from common import RES, SEED, PROC, rank_of_target, summarize_ranks
from context import Context, history_features

ctx = Context()
bpr = {m: dict(np.load(PROC / f"bpr_{m}.npz")) for m in ("uniform", "live")}   # read arrays once
rng = np.random.default_rng(SEED)
rows = []
t0 = time.time()
for n, r in enumerate(ctx.q.itertuples()):
    cand, viewers_prev, _ = ctx.live(r.t)
    tpos = int(np.searchsorted(cand, r.target))
    hf = history_features(ctx, r.qid, r.t, cand)
    recent = ctx.last_items.get(r.qid, np.array([], np.int64))
    scores = {
        "random": np.zeros(len(cand)),
        "pop": ctx.pop_train[cand],
        "live_pop": viewers_prev,
        "rep": hf["cnt"],
        "rep16": hf["cnt16"],
        "recency": np.where(np.isnan(hf["hours_since"]), -np.inf, -hf["hours_since"]),
        "jaccard": ctx.jaccard_max(recent, cand),
        "markov": ctx.markov_prob(ctx.last_item[r.qid], cand),
    }
    for m, e in bpr.items():
        scores[f"bpr_{m}"] = e["bi"][cand] + e["gi"][cand] @ e["gu"][r.user]
    row = {"qid": r.qid, "split": r.split, "is_rep": r.is_rep, "is_rep16": r.is_rep16, "n_cands": len(cand)}
    row.update({m: rank_of_target(s, tpos, rng) for m, s in scores.items()})
    rows.append(row)
    if n % 10000 == 0:
        print(f"{n}/{len(ctx.q)} queries, {time.time()-t0:.0f}s", flush=True)

ranks = pd.DataFrame(rows)
ranks.to_parquet(RES / "ranks_baselines.parquet", index=False)
models = [c for c in ranks.columns if c not in ("qid", "split", "is_rep", "is_rep16", "n_cands")]
for split in ("val", "test"):
    d = ranks[ranks.split == split]
    print(f"\n== {split} ({len(d)} queries, {d.n_cands.mean():.0f} live candidates on average)")
    for m in models:
        s = summarize_ranks(d[m], d.n_cands, d.is_rep)
        print(f"{m:12s} H@1 {s['all']['hit1']:.4f}  H@10 {s['all']['hit10']:.4f}  NDCG@10 {s['all']['ndcg10']:.4f}"
              f"  AUC {s['all']['auc']:.4f} | H@10 rep {s['rep']['hit10']:.4f} new {s['new']['hit10']:.4f}")
