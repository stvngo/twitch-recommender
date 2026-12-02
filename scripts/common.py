"""Shared constants, data loading, and evaluation helpers for the Twitch project.

Time is measured in *steps*: the data was collected as one snapshot of Twitch every 10 minutes,
so 6 steps = 1 hour and 144 steps = 1 day. The dataset spans 6,148 steps (~43 days).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
VIS = ROOT / "visuals"
RES = ROOT / "results"
for _d in (PROC, VIS, RES):
    _d.mkdir(parents=True, exist_ok=True)

T = 6148                 # total number of 10-minute steps
STEPS_PER_HOUR = 6
STEPS_PER_DAY = 144
P1 = T - 500             # train  = steps [0, P1)
P2 = T - 250             # valid  = steps [P1, P2), test = steps [P2, T)  (same split as LiveRec)
SEED = 0
COLS = ["user", "stream", "streamer", "start", "stop"]


def load_interactions():
    """Load the 100k-user benchmark file and integer-encode users and streamers.

    Streamers are indexed by their position in the alphabetically sorted list of names,
    so the same index is reproducible on any machine (we reuse it on the full dataset).
    """
    # keep_default_na=False: some streamers are literally named "null" or "nan"
    df = pd.read_csv(RAW / "100k_a.csv", header=None, names=COLS, keep_default_na=False)
    names = np.sort(df.streamer.unique())
    df["item"] = np.searchsorted(names, df.streamer.values).astype(np.int32)
    df["user"] = pd.factorize(df.user)[0].astype(np.int32)
    df = df.drop(columns="streamer").sort_values(["user", "start", "stop"]).reset_index(drop=True)
    return df, names


# ----------------------------------------------------------------------------- metrics
def rank_of_target(scores, target_idx, rng=None):
    """0-based rank of the target among candidates (higher score = better).

    Ties are broken uniformly at random, so a model that cannot separate the target from
    other candidates gets the *expected* rank rather than a lucky or unlucky one.
    """
    s = scores[target_idx]
    higher = int(np.sum(scores > s))
    ties = int(np.sum(scores == s)) - 1
    if ties == 0:
        return higher
    rng = rng or np.random.default_rng(SEED)
    return higher + int(rng.integers(0, ties + 1))


def summarize_ranks(ranks, n_cands, is_rep=None):
    """Hit@1, Hit@10, NDCG@10 and per-query AUC from 0-based target ranks.

    AUC for one query = fraction of the other live candidates ranked below the target,
    i.e. 1 - rank / (n_cands - 1). It is the quantity BPR optimizes, averaged over queries.
    """
    ranks = np.asarray(ranks, dtype=float)
    n_cands = np.asarray(n_cands, dtype=float)
    out = {}
    groups = {"all": np.ones(len(ranks), bool)}
    if is_rep is not None:
        is_rep = np.asarray(is_rep, bool)
        groups.update({"rep": is_rep, "new": ~is_rep})
    for g, m in groups.items():
        r, n = ranks[m], n_cands[m]
        out[g] = {
            "n": int(m.sum()),
            "hit1": float(np.mean(r < 1)),
            "hit10": float(np.mean(r < 10)),
            "ndcg10": float(np.mean(np.where(r < 10, 1.0 / np.log2(r + 2), 0.0))),
            "auc": float(np.mean(1.0 - r / np.maximum(n - 1, 1))),
        }
    return out


def bootstrap_ci(ranks, n_cands, metric="hit10", B=1000, seed=SEED):
    """95% bootstrap confidence interval for a metric, resampling test queries."""
    ranks = np.asarray(ranks, dtype=float)
    n_cands = np.asarray(n_cands, dtype=float)
    rng = np.random.default_rng(seed)
    f = {
        "hit1": lambda r, n: np.mean(r < 1),
        "hit10": lambda r, n: np.mean(r < 10),
        "ndcg10": lambda r, n: np.mean(np.where(r < 10, 1.0 / np.log2(r + 2), 0.0)),
        "auc": lambda r, n: np.mean(1.0 - r / np.maximum(n - 1, 1)),
    }[metric]
    stats = []
    for _ in range(B):
        idx = rng.integers(0, len(ranks), len(ranks))
        stats.append(f(ranks[idx], n_cands[idx]))
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))
