"""Section 3 (modeling): BPR matrix factorization (Rendle et al. 2009; course: one-class recommendation).

x_ui = beta_i + gamma_u . gamma_i, trained so a watched streamer i outscores an unwatched j:
    maximize  sum log sigmoid(x_ui - x_uj)  -  lambda * ||params||^2

Two ways to pick the negative j (the only difference between the two variants):
  uniform : any streamer in the catalogue          (standard BPR)
  live    : a streamer that was live at the same step (LiveRec's availability-aware sampling)
With uniform negatives the model partly learns "is this streamer ever online?" instead of
"would this user pick it over the alternatives that were actually available?".

Hyperparameters (dimension K, regularization lambda) and the number of epochs are chosen by
Hit@10 on the validation queries; the test queries are never touched here.
Usage: python 03_bpr.py [uniform|live|both]
"""
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

from common import P1, PROC, RES, SEED, rank_of_target

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(4)                         # shared workstation: don't grab every core
df = pd.read_parquet(PROC / "interactions.parquet")
q = pd.read_parquet(PROC / "queries.parquet")
av = np.load(PROC / "avail.npz")
av_ptr, av_item = av["ptr"], av["item"]
NU, NV = int(df.user.max()) + 1, int(df.item.max()) + 1

tr = df[df.start < P1]
U = torch.tensor(tr.user.values, dtype=torch.long)
I = torch.tensor(tr.item.values, dtype=torch.long)
S = tr.start.values
# tuning uses a fixed random 10k subset of validation queries (speed); reported metrics use all queries
val = q[q.split == "val"].sample(10_000, random_state=SEED).reset_index(drop=True)


class BPR(torch.nn.Module):
    def __init__(self, K):
        super().__init__()
        self.gu = torch.nn.Embedding(NU, K)
        self.gi = torch.nn.Embedding(NV, K)
        self.bi = torch.nn.Embedding(NV, 1)
        for e in (self.gu, self.gi):
            torch.nn.init.normal_(e.weight, std=0.01)
        torch.nn.init.zeros_(self.bi.weight)

    def score(self, u, i):
        return self.bi(i).squeeze(-1) + (self.gu(u) * self.gi(i)).sum(-1)


def sample_neg(idx, mode, rng):
    if mode == "uniform":
        return rng.integers(0, NV, len(idx))
    s = S[idx]
    lo, hi = av_ptr[s], av_ptr[s + 1]
    return av_item[lo + (rng.random(len(idx)) * (hi - lo)).astype(np.int64)]


@torch.no_grad()
def evaluate(model, queries):
    """Rank every live streamer at t for each query; return 0-based target ranks.
    Queries at the same step share a candidate set, so they are scored as one matrix product."""
    rng = np.random.default_rng(SEED)
    ranks = np.zeros(len(queries), np.int64)
    ts, us, tg = queries.t.values, queries.user.values, queries.target.values
    for t in np.unique(ts):
        rows = np.flatnonzero(ts == t)
        cand = av_item[av_ptr[t]:av_ptr[t + 1]]
        c = torch.tensor(cand, dtype=torch.long, device=device)
        u = torch.tensor(us[rows], dtype=torch.long, device=device)
        sc = (model.bi(c).squeeze(-1)[None] + model.gu(u) @ model.gi(c).T).cpu().numpy()
        for k, r in enumerate(rows):
            ranks[r] = rank_of_target(sc[k], int(np.searchsorted(cand, tg[r])), rng)
    return ranks


def train(K, lam, mode, epochs=15, bs=8192, lr=5e-3, patience=3):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = BPR(K).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state, bad, log = -1, None, 0, []
    for ep in range(epochs):
        perm = rng.permutation(len(U))
        tot = 0.0
        for b in range(0, len(perm), bs):
            idx = perm[b:b + bs]
            u, i = U[idx].to(device), I[idx].to(device)
            j = torch.tensor(sample_neg(idx, mode, rng), dtype=torch.long, device=device)
            x = model.score(u, i) - model.score(u, j)
            reg = (model.gu(u) ** 2).sum() + (model.gi(i) ** 2).sum() + (model.gi(j) ** 2).sum() \
                + (model.bi(i) ** 2).sum() + (model.bi(j) ** 2).sum()
            loss = -torch.nn.functional.logsigmoid(x).sum() + lam * reg
            opt.zero_grad(); (loss / len(idx)).backward(); opt.step()
            tot += loss.item()
        h10 = float(np.mean(evaluate(model, val) < 10))
        log.append({"epoch": ep + 1, "loss": tot / len(U), "val_hit10": h10})
        print(f"  [{mode} K={K} lam={lam}] epoch {ep+1}: loss {tot/len(U):.4f}  val Hit@10 {h10:.4f}", flush=True)
        if h10 > best:
            best, bad = h10, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, best, log


modes = ["uniform", "live"] if len(sys.argv) < 2 or sys.argv[1] == "both" else [sys.argv[1]]
grid = [(K, lam) for K in (32, 64) for lam in (1e-4, 1e-3)]
summary = {}
for mode in modes:
    results = []
    for K, lam in grid:
        t0 = time.time()
        model, h10, log = train(K, lam, mode)
        results.append({"K": K, "lam": lam, "val_hit10": h10, "log": log, "secs": time.time() - t0})
        if h10 >= max(r["val_hit10"] for r in results):
            best_model = model
    best = max(results, key=lambda r: r["val_hit10"])
    print(f"{mode}: best K={best['K']} lam={best['lam']} val Hit@10={best['val_hit10']:.4f}")
    np.savez(PROC / f"bpr_{mode}.npz", gu=best_model.gu.weight.detach().cpu().numpy(),
             gi=best_model.gi.weight.detach().cpu().numpy(),
             bi=best_model.bi.weight.detach().cpu().numpy().ravel())
    summary[mode] = {"grid": results, "best": {k: best[k] for k in ("K", "lam", "val_hit10")}}
json.dump(summary, open(RES / f"bpr_tuning_{'_'.join(modes)}.json", "w"), indent=2)
