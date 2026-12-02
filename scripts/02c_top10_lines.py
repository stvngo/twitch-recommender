"""EDA extra: daily watch time of the 10 biggest streamers over the 43-day dataset.

Uses the full dataset's viewer counts (all 15.5M users), not the 100k sample.
Viewer-hours per day = sum over that day's 144 snapshots of (viewers x 10 minutes).
Small multiples (one panel per streamer, shared y-axis) instead of 10 overlapping colored
lines: 10 hues cannot all be told apart, and overlapping daily lines would be unreadable.
Each panel's streamer is drawn in color; the other nine stay in light gray for context.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import PROC, STEPS_PER_DAY, T
from plotstyle import AQUA, BLUE, GREEN, GRID, INK, MAGENTA, ORANGE, RED, VIOLET, YELLOW, save

names = pd.read_csv(PROC / "vocab.txt", header=None, keep_default_na=False)[0].values
live = pd.read_parquet(PROC / "full_live.parquet")
live["day"] = live.step // STEPS_PER_DAY
n_days = int(np.ceil(T / STEPS_PER_DAY))
top10 = live.groupby("item").viewers.sum().nlargest(10).index.values
daily = (live[live.item.isin(top10)].groupby(["item", "day"]).viewers.sum() * 10 / 60 / 1000) \
    .unstack(fill_value=0).reindex(columns=range(n_days), fill_value=0)   # thousand viewer-hours / day
daily = daily.iloc[:, :-1]                    # last day is partial (data ends mid-day)

colors = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED, BLUE, ORANGE]
fig, axes = plt.subplots(2, 5, figsize=(15, 6), sharex=True, sharey=True)
x = daily.columns.values
for k, (ax, item) in enumerate(zip(axes.ravel(), top10)):
    for other in top10:
        if other != item:
            ax.plot(x, daily.loc[other].values, color=GRID, lw=1.0, zorder=1)
    ax.plot(x, daily.loc[item].values, color=colors[k], lw=2.0, zorder=2)
    ax.set_title(f"{k+1}. {names[item]}", fontsize=13, color=INK, pad=6)
    ax.set_xticks([0, 14, 28, 42])
for ax in axes[1]:
    ax.set_xlabel("Day")
for ax in axes[:, 0]:
    ax.set_ylabel("Watch hours / day (k)")
fig.suptitle("Daily watch time of the 10 biggest streamers", x=0.01, ha="left", fontsize=16, fontweight="bold")
fig.tight_layout()
save(fig, "eda_top10_daily")
print(daily.sum(1).rename(lambda i: names[i]).round(0))
