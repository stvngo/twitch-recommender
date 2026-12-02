"""EDA extra: map of the most popular streamers, placed by shared audience.

Each dot is one of the top 10% of streamers by watch time; dot area ~ watch time.
Position: streamers with overlapping viewers sit close together. We represent each streamer
by which (sampled) users watched it, reduce that with truncated SVD (latent factors, as in
class), then lay the factors out in 2D with t-SNE. Axes have no units: only distances matter.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
import matplotlib.pyplot as plt
from sklearn.decomposition import TruncatedSVD
from sklearn.manifold import TSNE
from sklearn.preprocessing import normalize

from common import PROC, SEED
from plotstyle import BLUE, INK, save

TOP_SHARE, N_LABELS = 0.10, 12
df = pd.read_parquet(PROC / "interactions.parquet")
names = pd.read_csv(PROC / "vocab.txt", header=None, keep_default_na=False)[0].values
df["hours"] = (df.stop - df.start) / 6
watch = df.groupby("item").hours.sum().sort_values(ascending=False)
top = watch.index[: int(TOP_SHARE * len(watch))].values
print(f"top {TOP_SHARE:.0%}: {len(top):,} streamers, {watch.loc[top].sum() / watch.sum():.0%} of watch time")

ui = df[df.item.isin(top)][["user", "item"]].drop_duplicates()
row = pd.Series(np.arange(len(top)), index=top)[ui.item].values
X = sp.csr_matrix((np.ones(len(ui)), (row, ui.user.values)), shape=(len(top), df.user.max() + 1))
Z = TruncatedSVD(n_components=32, random_state=SEED).fit_transform(normalize(X))
xy = TSNE(n_components=2, perplexity=40, init="pca", random_state=SEED).fit_transform(normalize(Z))

w = watch.loc[top].values
size = 4 + 900 * w / w.max()                                # area proportional to watch time
order = np.argsort(w)                                       # draw big dots last (on top)
fig, ax = plt.subplots(figsize=(10, 8))
ax.scatter(xy[order, 0], xy[order, 1], s=size[order], color=BLUE, alpha=0.45, linewidths=0)
# label the biggest streamers; nudge labels apart so they never overlap, with thin leader lines
span = xy.max(0) - xy.min(0)
lab = xy[:N_LABELS] + np.array([0, 0.035]) * span                 # start just above each dot
w_lab = np.array([len(names[top[i]]) for i in range(N_LABELS)]) * 0.0135 * span[0]
h_lab = 0.03 * span[1]
for _ in range(300):
    moved = False
    for i in range(N_LABELS):
        for j in range(i + 1, N_LABELS):
            dx, dy = lab[j] - lab[i]
            if abs(dx) < (w_lab[i] + w_lab[j]) / 2 and abs(dy) < h_lab:
                push = (h_lab - abs(dy)) / 2 + 1e-3 * span[1]
                sgn = 1 if dy >= 0 else -1
                lab[i, 1] -= sgn * push; lab[j, 1] += sgn * push
                moved = True
    if not moved:
        break
for i in range(N_LABELS):                                   # top is sorted by watch time
    ax.annotate(names[top[i]], xy[i], xytext=lab[i], textcoords="data", ha="center", va="center",
                fontsize=10.5, color=INK, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", fc="#fcfcfb", ec="none", alpha=0.85),
                arrowprops=dict(arrowstyle="-", color="#9a9893", lw=0.8, shrinkA=0, shrinkB=2))
ax.set_xticks([]); ax.set_yticks([])
ax.grid(False)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_title("Top 10% of streamers, placed by shared audience")
ax.text(0, -0.03, "Dot size = watch time · nearby dots share viewers", transform=ax.transAxes,
        fontsize=11, color="#52514e")
save(fig, "eda_popular_map")
