"""Section 3: SASRec (Kang & McAuley, ICDM 2018), the deep sequential comparison point. Run on GPU.

The model reads the user's last L streamers (oldest -> newest) and, through causal
self-attention, produces a vector h; the score of a candidate streamer i is h . e_i.
Training: next-streamer prediction at every position of every training sequence, binary
cross-entropy with one positive and N_NEG negatives per position. As with BPR we compare
  uniform : negatives drawn from the whole catalogue
  live    : negatives drawn from streamers live when the positive was watched
Evaluation is identical to every other model: rank all streamers live at t.
Usage: python 08_sasrec.py [uniform|live]
"""
import json
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from common import P1, PROC, RES, SEED, rank_of_target, summarize_ranks

MODE = sys.argv[1] if len(sys.argv) > 1 else "live"
L, D, BLOCKS, HEADS, DROP = 50, 64, 2, 1, 0.2
N_NEG, BS, LR, EPOCHS, PATIENCE = 8, 256, 1e-3, 150, 5
torch.manual_seed(SEED); np.random.seed(SEED)
dev = "cuda"

df = pd.read_parquet(PROC / "interactions.parquet")
q = pd.read_parquet(PROC / "queries.parquet")
av = np.load(PROC / "avail.npz")
av_ptr = torch.tensor(av["ptr"], device=dev); av_item = torch.tensor(av["item"].astype(np.int64), device=dev)
NV = int(df.item.max()) + 1                     # item ids shift by +1 inside the model; 0 = padding

# ------------------------------------------------------------------ training sequences (train window)
tr = df[df.start < P1].sort_values(["user", "start", "stop"])
seq_items, seq_steps = [], []
for _, g in tr.groupby("user"):
    it, st = g.item.values + 1, g.start.values
    for end in range(len(it), 1, -L):           # non-overlapping windows of L+1, from the end
        a = max(0, end - L - 1)
        seq_items.append(it[a:end]); seq_steps.append(st[a:end])
Xi = np.zeros((len(seq_items), L + 1), np.int64); Xs = np.zeros((len(seq_items), L + 1), np.int64)
for k, (it, st) in enumerate(zip(seq_items, seq_steps)):
    Xi[k, -len(it):] = it; Xs[k, -len(st):] = st
Xi, Xs = torch.tensor(Xi), torch.tensor(Xs)
print(f"{len(Xi):,} training sequences", flush=True)


class SASRec(nn.Module):
    def __init__(self):
        super().__init__()
        self.item = nn.Embedding(NV + 1, D, padding_idx=0)
        self.pos = nn.Embedding(L, D)
        layer = nn.TransformerEncoderLayer(D, HEADS, dim_feedforward=D, dropout=DROP, batch_first=True,
                                           norm_first=True, activation="relu")
        self.enc = nn.TransformerEncoder(layer, BLOCKS)
        self.norm = nn.LayerNorm(D)
        self.drop = nn.Dropout(DROP)
        self.register_buffer("causal", torch.triu(torch.ones(L, L, dtype=torch.bool), 1))

    def forward(self, seq):                      # seq: (B, L) item ids (+1), 0 = pad
        x = self.item(seq) * D ** 0.5 + self.pos.weight[None]
        x = self.drop(x) * (seq > 0).unsqueeze(-1)
        h = self.enc(x, mask=self.causal, src_key_padding_mask=(seq == 0))
        return self.norm(h)                      # (B, L, D): h[:, p] predicts the item at p+1


def sample_neg(pos_items, pos_steps):
    if MODE == "uniform":
        return torch.randint(1, NV + 1, pos_items.shape + (N_NEG,), device=dev)
    lo, hi = av_ptr[pos_steps], av_ptr[pos_steps + 1]
    r = torch.rand(pos_items.shape + (N_NEG,), device=dev)
    idx = lo.unsqueeze(-1) + (r * (hi - lo).unsqueeze(-1)).long()
    return av_item[idx] + 1


# ------------------------------------------------------------------ evaluation (rank all live streamers)
hist = df.sort_values(["user", "start", "stop"])
u_ptr = np.searchsorted(hist.user.values, np.arange(df.user.max() + 2))
h_items, h_start = hist.item.values + 1, hist.start.values


def query_seqs(qs):
    S = np.zeros((len(qs), L), np.int64)
    for k, (u, t) in enumerate(zip(qs.user.values, qs.t.values)):
        a, b = u_ptr[u], u_ptr[u + 1]
        it = h_items[a:b][h_start[a:b] < t][-L:]
        S[k, -len(it):] = it
    return torch.tensor(S, device=dev)


@torch.no_grad()
def evaluate(model, qs, seed=SEED):
    model.eval()
    rng = np.random.default_rng(seed)
    S = query_seqs(qs)
    H = torch.cat([model(S[i:i + 1024])[:, -1] for i in range(0, len(S), 1024)])
    E = model.item.weight
    ranks, n_c = np.zeros(len(qs), np.int64), np.zeros(len(qs), np.int64)
    ts = qs.t.values
    for t in np.unique(ts):
        rows = np.flatnonzero(ts == t)
        cand = av_item[av_ptr[t]:av_ptr[t + 1]]
        sc = (H[rows] @ E[cand + 1].T).cpu().numpy()
        cand_np = cand.cpu().numpy()
        for k, r in enumerate(rows):
            ranks[r] = rank_of_target(sc[k], int(np.searchsorted(cand_np, qs.target.values[r])), rng)
            n_c[r] = len(cand_np)
    model.train()
    return ranks, n_c


val_tune = q[q.split == "val"].sample(10_000, random_state=SEED)
model = SASRec().to(dev)
opt = torch.optim.Adam(model.parameters(), lr=LR, betas=(0.9, 0.98))
best, bad, log = -1, 0, []
for ep in range(EPOCHS):
    t0, tot = time.time(), 0.0
    perm = torch.randperm(len(Xi))
    for b in range(0, len(perm), BS):
        idx = perm[b:b + BS]
        xi, xs = Xi[idx].to(dev), Xs[idx].to(dev)
        inp, pos, pos_s = xi[:, :-1], xi[:, 1:], xs[:, 1:]
        h = model(inp)
        neg = sample_neg(pos, pos_s)
        e_pos, e_neg = model.item(pos), model.item(neg)
        lp = (h * e_pos).sum(-1)
        ln = (h.unsqueeze(2) * e_neg).sum(-1)
        m = (pos > 0).float()
        loss = -(torch.nn.functional.logsigmoid(lp) * m).sum() \
               - (torch.nn.functional.logsigmoid(-ln).sum(-1) * m).sum()
        loss = loss / m.sum()
        opt.zero_grad(); loss.backward(); opt.step()
        tot += loss.item()
    r, n = evaluate(model, val_tune)
    h10 = float(np.mean(r < 10))
    log.append({"epoch": ep + 1, "loss": tot / (len(perm) / BS), "val_hit10": h10})
    print(f"[{MODE}] epoch {ep+1}: loss {log[-1]['loss']:.4f} val Hit@10 {h10:.4f} ({time.time()-t0:.0f}s)", flush=True)
    if h10 > best:
        best, bad = h10, 0
        torch.save(model.state_dict(), PROC / f"sasrec_{MODE}.pt")
    else:
        bad += 1
        if bad >= PATIENCE:
            break

model.load_state_dict(torch.load(PROC / f"sasrec_{MODE}.pt"))
out = []
for split in ("val", "test"):
    qs = q[q.split == split]
    r, n = evaluate(model, qs)
    out.append(pd.DataFrame({"qid": qs.qid.values, "split": split, "rank": r, "n_cands": n,
                             "is_rep": qs.is_rep.values}))
    print(split, json.dumps(summarize_ranks(r, n, qs.is_rep.values)["all"]))
pd.concat(out).assign(model=f"sasrec_{MODE}").to_parquet(RES / f"ranks_sasrec_{MODE}.parquet", index=False)
json.dump({"mode": MODE, "config": {"L": L, "D": D, "blocks": BLOCKS, "neg": N_NEG}, "log": log},
          open(RES / f"sasrec_{MODE}.json", "w"), indent=2)
