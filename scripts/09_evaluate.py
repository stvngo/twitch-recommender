"""Section 4: final test-set comparison, confidence intervals, significance, and result figures.

Every model ranks the same 44,287 test queries over the same live sets, so differences are
paired: we bootstrap the *difference* between two models on the same resampled queries.
"""
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from common import RES, SEED, bootstrap_ci, summarize_ranks
from plotstyle import BLUE, GRAY, INK2, ORANGE, save

# ------------------------------------------------------------------ collect test ranks
b = pd.read_parquet(RES / "ranks_baselines.parquet")
b = b[b.split == "test"]
ranks = {m: b.set_index("qid")[m] for m in ["random", "pop", "live_pop", "rep", "rep16", "recency",
                                             "jaccard", "markov", "bpr_uniform", "bpr_live"]}
n_cands = b.set_index("qid").n_cands
is_rep = b.set_index("qid").is_rep
for m in ("uniform", "live"):
    s = pd.read_parquet(RES / f"ranks_sasrec_{m}.parquet")
    ranks[f"sasrec_{m}"] = s[s.split == "test"].set_index("qid")["rank"]
r = pd.read_parquet(RES / "ranks_rankers.parquet")
for m, g in r.groupby("model"):
    ranks[m] = g.set_index("qid")["rank"]
R = pd.DataFrame(ranks).loc[n_cands.index]
assert R.notna().all().all(), "every model must rank every test query"

NAMES = {"random": "Random", "pop": "Popularity", "live_pop": "Live viewers", "rep": "Rewatch count",
         "rep16": "Rewatch (last 16)", "recency": "Recency", "jaccard": "Jaccard (item-item)",
         "markov": "Markov chain", "bpr_uniform": "BPR (uniform neg.)", "bpr_live": "BPR (live neg.)",
         "sasrec_uniform": "SASRec (uniform neg.)", "sasrec_live": "SASRec (live neg.)",
         "lr": "Logistic regression", "gbdt": "Boosted trees", "gbdt_no_history": "GBDT − history",
         "gbdt_no_cf": "GBDT − collab. filtering", "gbdt_no_context": "GBDT − live context"}
MAIN = [m for m in NAMES if not m.startswith("gbdt_no")]

rows = []
for m in R.columns:
    s = summarize_ranks(R[m].values, n_cands.values, is_rep.values)
    row = {"model": m, "name": NAMES[m]}
    for k in ("hit1", "hit10", "ndcg10", "auc"):
        row[k] = s["all"][k]
    row["hit10_rep"], row["hit10_new"] = s["rep"]["hit10"], s["new"]["hit10"]
    if m in MAIN:
        for k in ("hit1", "hit10"):
            lo, hi = bootstrap_ci(R[m].values, n_cands.values, k, B=500)
            row[f"{k}_lo"], row[f"{k}_hi"] = lo, hi
    rows.append(row)
T = pd.DataFrame(rows).set_index("model")
T.to_csv(RES / "test_results.csv")
print(T[["name", "hit1", "hit10", "ndcg10", "auc", "hit10_rep", "hit10_new"]].round(4).to_string())


# ------------------------------------------------------------------ paired bootstrap of differences
def paired(a, b_, metric, B=1000):
    ra, rb = R[a].values, R[b_].values
    f = {"hit1": lambda x: x < 1, "hit10": lambda x: x < 10,
         "ndcg10": lambda x: np.where(x < 10, 1 / np.log2(x + 2), 0)}[metric]
    d = f(ra).astype(float) - f(rb).astype(float)
    rng = np.random.default_rng(SEED)
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)]
    return {"diff": float(d.mean()), "lo": float(np.percentile(boots, 2.5)), "hi": float(np.percentile(boots, 97.5))}


best_base = T.loc[["pop", "live_pop", "rep", "rep16", "recency", "jaccard", "markov", "bpr_uniform", "bpr_live"],
                  "hit10"].idxmax()
tests = {f"gbdt_vs_{x}": {k: paired("gbdt", x, k) for k in ("hit1", "hit10", "ndcg10")}
         for x in [best_base, "rep", "sasrec_uniform", "lr"]}
tests["lr_vs_" + best_base] = {k: paired("lr", best_base, k) for k in ("hit1", "hit10", "ndcg10")}
json.dump({"best_baseline_hit10": best_base, "paired": tests}, open(RES / "significance.json", "w"), indent=2)
print(json.dumps(tests, indent=1))

# ------------------------------------------------------------------ figure: main comparison (Hit@10 with CI)
order = T.loc[MAIN].sort_values("hit10")
ours = {"lr", "gbdt"}
fig, ax = plt.subplots(figsize=(9, 6.2))
y = np.arange(len(order))
colors = [BLUE if m in ours else GRAY for m in order.index]
ax.barh(y, order.hit10 * 100, color=colors, height=0.66)
ax.errorbar(order.hit10 * 100, y, xerr=[(order.hit10 - order.hit10_lo) * 100, (order.hit10_hi - order.hit10) * 100],
            fmt="none", ecolor=INK2, elinewidth=1, capsize=2)
ax.set_yticks(y)
ax.set_yticklabels(order.name)
for yy, v, m in zip(y, order.hit10, order.index):
    ax.text(v * 100 + 1.2, yy, f"{v:.1%}", va="center", fontsize=10.5,
            color="#0b0b0b" if m in ours else INK2, fontweight="bold" if m in ours else "normal")
ax.xaxis.set_major_formatter(PercentFormatter())
ax.set_xlim(0, 100)
ax.set_xlabel("Hit@10 on test (true streamer in top 10 of ~10k live)")
ax.grid(axis="y", visible=False)
ax.set_title("Learned rankers beat every single signal")
save(fig, "results_hit10")

# ------------------------------------------------------------------ figure: rewatch vs new
sel = ["rep", "jaccard", "bpr_live", "sasrec_uniform", "lr", "gbdt"]
fig, ax = plt.subplots(figsize=(10, 4.6))
x = np.arange(len(sel)); w = 0.38
ax.bar(x - w / 2, T.loc[sel, "hit10_rep"] * 100, w, color=BLUE, label="Rewatch (seen before)")
ax.bar(x + w / 2, T.loc[sel, "hit10_new"] * 100, w, color=ORANGE, label="New streamer")
short = {"rep": "Rewatch\ncount", "jaccard": "Jaccard", "bpr_live": "BPR\n(live neg.)",
         "sasrec_uniform": "SASRec\n(uniform neg.)", "lr": "Logistic\nregression", "gbdt": "Boosted\ntrees"}
ax.set_xticks(x)
ax.set_xticklabels([short[m] for m in sel], fontsize=11)
for xx, v in zip(x, T.loc[sel, "hit10_new"]):
    ax.text(xx + w / 2, v * 100 + 1.5, f"{v:.0%}", ha="center", fontsize=10, color=INK2)
ax.yaxis.set_major_formatter(PercentFormatter())
ax.set_ylabel("Hit@10")
ax.set_ylim(0, 100)
ax.grid(axis="x", visible=False)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2, fontsize=11)
ax.set_title("Rewatches are easy; new streamers are hard", pad=34)
save(fig, "results_rep_new")

# ------------------------------------------------------------------ figure: uniform vs live negatives
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, k, lab in [(axes[0], "hit10", "Hit@10"), (axes[1], "auc", "AUC (whole list)")]:
    for i, fam in enumerate(("bpr", "sasrec")):
        u, l = T.loc[f"{fam}_uniform", k], T.loc[f"{fam}_live", k]
        ax.bar(i - 0.19, u * 100, 0.36, color=GRAY, label="Uniform negatives" if i == 0 else None)
        ax.bar(i + 0.19, l * 100, 0.36, color=BLUE, label="Live negatives" if i == 0 else None)
        for xx, v in ((i - 0.19, u), (i + 0.19, l)):
            ax.text(xx, v * 100 + 0.8, f"{v:.1%}", ha="center", fontsize=10, color=INK2)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["BPR-MF", "SASRec"])
    ax.yaxis.set_major_formatter(PercentFormatter())
    ax.set_ylim(50 if k == "hit10" else 90, 70 if k == "hit10" else 100)
    ax.set_title(lab, fontsize=13)
    ax.grid(axis="x", visible=False)
axes[0].legend(loc="upper left", fontsize=10)
fig.suptitle("Sampling negatives from live streamers", x=0.01, ha="left", fontsize=16, fontweight="bold")
fig.tight_layout()
save(fig, "results_negatives")

# ------------------------------------------------------------------ figure: ablation
abl = ["gbdt", "gbdt_no_context", "gbdt_no_cf", "gbdt_no_history"]
fig, ax = plt.subplots(figsize=(8.5, 3.6))
yv = np.arange(len(abl))[::-1]
ax.barh(yv, T.loc[abl, "hit1"] * 100, color=[BLUE] + [GRAY] * 3, height=0.6)
for yy, m in zip(yv, abl):
    ax.text(T.loc[m, "hit1"] * 100 + 0.6, yy, f"{T.loc[m, 'hit1']:.1%}", va="center", fontsize=10.5, color=INK2)
ax.set_yticks(yv); ax.set_yticklabels(["All features", "− live context", "− collab. filtering", "− user history"])
ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
ax.set_xlabel("Hit@1 on test")
ax.grid(axis="y", visible=False)
ax.set_title("User history matters most")
save(fig, "results_ablation")
