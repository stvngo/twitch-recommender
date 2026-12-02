"""Section 4/5: what did the models learn?

Logistic regression: standardized coefficients (change in log-odds per 1 std. dev. of a
feature). For a linear model this is exactly what SHAP would report up to centering, so we
read the coefficients directly.
Boosted trees: SHAP values (TreeSHAP) on 20k test rows. Mean |SHAP| ranks features; the
dependence plots show *how* a feature moves the prediction, e.g. whether the trees learned
the rise-then-fall shape of recency that the EDA found.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import RES
from plotstyle import BLUE, GRAY, INK2, ORANGE, save

LABEL = {"log_cnt": "Past visits (log)", "watch_share": "Share of user's watch time",
         "log_hours_since": "Hours since last watched (log)", "is_new": "Never watched",
         "bpr": "BPR score", "jaccard": "Jaccard similarity", "markov": "Markov transition prob.",
         "log_viewers": "Live viewers now (log)", "log_pop": "Training popularity (log)",
         "log_age": "Broadcast age (log)",
         "rec_<1h": "Last watched <1h ago", "rec_1h-1d": "Last watched 1h–1d ago",
         "rec_1-2d": "Last watched 1–2d ago", "rec_2-3d": "Last watched 2–3d ago",
         "rec_3-7d": "Last watched 3–7d ago", "rec_1-2w": "Last watched 1–2w ago",
         "rec_>2w": "Last watched >2w ago"}

# ------------------------------------------------------------------ LR coefficients
coef = pd.read_csv(RES / "lr_coefficients.csv", index_col=0).iloc[:, 0]
rec = [c for c in coef.index if c.startswith("rec_")]
cont = coef.drop(rec).sort_values()
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.15, 1]})
ax = axes[0]
y = np.arange(len(cont))
ax.barh(y, cont.values, color=[BLUE if v > 0 else ORANGE for v in cont.values], height=0.65)
ax.axvline(0, color=INK2, lw=0.8)
ax.set_yticks(y); ax.set_yticklabels([LABEL[c] for c in cont.index], fontsize=11)
ax.set_xlabel("Log-odds change per 1 std. dev.")
ax.grid(axis="y", visible=False)
ax.set_title("Continuous features", fontsize=13)
ax = axes[1]
x = np.arange(len(rec))
ax.bar(x, coef[rec].values, color=[BLUE if v > 0 else ORANGE for v in coef[rec].values], width=0.65)
ax.axhline(0, color=INK2, lw=0.8)
ax.set_xticks(x); ax.set_xticklabels([c.replace("rec_", "") for c in rec], fontsize=10.5)
ax.set_xlabel("Last watched")
ax.set_ylabel("Log-odds vs. never watched")
ax.grid(axis="x", visible=False)
ax.set_title("Recency (0/1 indicators)", fontsize=13)
fig.suptitle("Logistic regression: what raises the odds", x=0.01, ha="left", fontsize=16, fontweight="bold")
fig.tight_layout()
save(fig, "interp_lr_coef")

# ------------------------------------------------------------------ SHAP importance
# stratified sample (06b_shap.py): candidates the user watched before vs. never watched
S = pd.read_parquet(RES / "gbdt_shap.parquet")
feats = [c for c in S.columns if not c.startswith("x_") and c not in ("label", "group")]
imp = S.groupby("group")[feats].apply(lambda d: d.abs().mean()).T
imp = imp.drop(index="is_new").sort_values("seen")          # 'never watched' is constant within a group
fig, ax = plt.subplots(figsize=(9, 5.2))
y = np.arange(len(imp)); h = 0.38
ax.barh(y + h / 2, imp["seen"], h, color=BLUE, label="Watched before")
ax.barh(y - h / 2, imp["unseen"], h, color=ORANGE, label="Never watched")
ax.set_yticks(y)
ax.set_yticklabels([LABEL[c] for c in imp.index], fontsize=11)
ax.set_xlabel("Mean |SHAP value| (log-odds)")
ax.grid(axis="y", visible=False)
ax.legend(loc="lower right", title="Candidate streamer", fontsize=10.5, title_fontsize=10.5)
ax.set_title("Boosted trees: which features move the score")
save(fig, "interp_shap_importance")

# ------------------------------------------------------------------ SHAP dependence: recency and visit count
seen = S[S.group == "seen"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, f, edges, xlab, ticks in [
        (axes[0], "log_hours_since", [0.1, 1, 3, 6, 12, 24, 48, 96, 168, 336, 672, 1100],
         "Hours since last watched", [1, 6, 24, 72, 168, 336]),
        (axes[1], "log_cnt", [1, 2, 3, 5, 8, 13, 21, 34, 100], "Past visits", [1, 2, 5, 10, 20, 50])]:
    xv = np.expm1(seen[f"x_{f}"].values)
    ax.scatter(np.maximum(xv, edges[0]), seen[f].values, s=4, color=GRAY, alpha=0.2, linewidths=0)
    mids, means = [], []
    for a, b in zip(edges[:-1], edges[1:]):                 # fixed log-spaced bins, >= 50 points each
        m = (xv >= a) & (xv < b) if a > edges[0] else (xv < b)
        if m.sum() >= 50:
            mids.append(np.sqrt(a * b)); means.append(seen[f].values[m].mean())
    ax.plot(mids, means, color=BLUE, lw=2.2, marker="o", ms=5)
    ax.set_xscale("log")
    ax.set_xticks(ticks); ax.set_xticklabels([str(t) for t in ticks])
    ax.set_xlabel(xlab)
    ax.axhline(0, color=INK2, lw=0.8)
axes[0].set_ylabel("SHAP value (log-odds)")
fig.suptitle("Boosted trees: effect of recency and visits", x=0.01, ha="left", fontsize=16, fontweight="bold")
fig.tight_layout()
save(fig, "interp_shap_dependence")
print("mean |SHAP|:\n", imp[::-1].round(3).to_string())
print("\nLR coefficients:\n", coef[::-1].round(3).to_string())
