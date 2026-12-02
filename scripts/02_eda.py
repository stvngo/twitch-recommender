"""Section 2 (EDA): statistics and figures that motivate the task and the features.

Every figure answers one question that later justifies a modeling decision:
  long_tail      Is popularity skewed?                    -> popularity baselines/features
  daily_cycle    Does viewing have a rhythm?              -> availability changes every step
  return_gap     When do viewers come back to a streamer? -> recency feature, day-sized buckets
  live_sets      Does the 100k sample see who is live?    -> use the full crawl for availability
  favorites      Which past streamers get rewatched?      -> count + recency features
"""
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter

from common import P1, P2, PROC, RES, STEPS_PER_DAY, STEPS_PER_HOUR, T
from plotstyle import BLUE, GRAY, INK2, ORANGE, save

df = pd.read_parquet(PROC / "interactions.parquet")
q = pd.read_parquet(PROC / "queries.parquet")
av = np.load(PROC / "avail.npz")
av_ptr, av_item, av_view = av["ptr"], av["item"], av["viewers"]
NV = int(df.item.max()) + 1
df["dur"] = df.stop - df.start
stats = {}

# ------------------------------------------------------------------ basic statistics
u_cnt = df.groupby("user").size()
pairs = df.groupby(["user", "item"]).size()
stats["basic"] = {
    "users": int(df.user.nunique()), "streamers": int(df.item.nunique()),
    "interactions": int(len(df)), "days": round(T / STEPS_PER_DAY, 1),
    "watch_hours": int(df.dur.sum() * 10 / 60),
    "median_interactions_per_user": float(u_cnt.median()),
    "median_session_minutes": float(df.dur.median() * 10),
    "share_rewatch_interactions": float(1 - len(pairs) / len(df)),
    "density": float(len(pairs) / (df.user.nunique() * df.item.nunique())),
}

# ------------------------------------------------------------------ 1. long tail of popularity
watch = df.groupby("item").dur.sum().sort_values(ascending=False).values
cum = np.cumsum(watch) / watch.sum()
rank = np.arange(1, len(cum) + 1)
top1 = float(cum[int(0.01 * len(cum)) - 1])
stats["long_tail"] = {"top1pct_share": top1, "top100_share": float(cum[99]),
                      "share_streamers_lt5_interactions": float((df.groupby("item").size() < 5).mean())}
fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.plot(rank / len(rank) * 100, cum * 100, color=BLUE)
ax.set_xscale("log")
ax.set_xlabel("Top % of streamers (log scale)")
ax.set_ylabel("Share of watch time")
ax.yaxis.set_major_formatter(PercentFormatter())
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
ax.set_ylim(0, 100)
ax.scatter([1], [top1 * 100], color=BLUE, s=50, zorder=3)
ax.annotate(f"Top 1% → {top1:.0%} of watch time", (1, top1 * 100), xytext=(1.6, top1 * 100 - 22),
            color=INK2, fontsize=12, arrowprops=dict(arrowstyle="-", color=GRAY, lw=1))
ax.set_title("Watch time is concentrated in few streamers")
save(fig, "eda_long_tail")

# ------------------------------------------------------------------ 2. daily rhythm (sample viewers + full-crawl live streamers)
dur = df.dur.values.astype(np.int64)
offs = np.arange(dur.sum()) - np.repeat(np.cumsum(dur) - dur, dur)
cover_step = np.repeat(df.start.values.astype(np.int64), dur) + offs
viewers_per_step = np.bincount(cover_step, minlength=T)[:T]
live_full = np.diff(av_ptr)
days = np.arange(T) / STEPS_PER_DAY
fig, ax = plt.subplots(figsize=(9, 3.8))
win = slice(0, 14 * STEPS_PER_DAY)
ax.plot(days[win], live_full[win] / 1000, color=BLUE, lw=1.6)
ax.set_xlabel("Day of crawl")
ax.set_ylabel("Live streamers (k)")
ax.set_xlim(0, 14)
ax.set_ylim(0)
ax.set_title("The set of live streamers changes every hour")
save(fig, "eda_daily_cycle")
hour_of_day = (np.arange(T) // STEPS_PER_HOUR) % 24
stats["availability"] = {
    "live_full_mean": float(live_full.mean()), "live_full_min": int(live_full.min()),
    "live_full_max": int(live_full.max()),
    "peak_to_trough": float(pd.Series(live_full).groupby(hour_of_day).mean().max()
                            / pd.Series(live_full).groupby(hour_of_day).mean().min()),
}

# ------------------------------------------------------------------ 3. gap between visits to the same streamer
d = df.sort_values(["user", "item", "start"])
same = (d.user.values[1:] == d.user.values[:-1]) & (d.item.values[1:] == d.item.values[:-1])
gap_h = (d.start.values[1:] - d.stop.values[:-1])[same] / STEPS_PER_HOUR
gap_h = gap_h[gap_h > 0]
stats["return_gap"] = {"median_hours": float(np.median(gap_h)),
                       "share_within_1h": float((gap_h <= 1).mean()),
                       "share_within_1d": float((gap_h <= 24).mean()),
                       "share_within_1w": float((gap_h <= 168).mean())}
fig, ax = plt.subplots(figsize=(9, 3.8))
bins = np.arange(0, 24 * 8 + 1, 2)
ax.hist(gap_h[gap_h <= 24 * 8], bins=bins, color=BLUE, edgecolor="white", linewidth=0.6)
ax.set_yscale("log")
ax.set_xticks(np.arange(0, 24 * 8 + 1, 24))
ax.set_xticklabels([f"{i}d" for i in range(9)])
ax.set_xlabel("Time until the viewer returns to the same streamer")
ax.set_ylabel("Returns (log)")
ax.set_title("Viewers return to streamers on a daily cycle")
save(fig, "eda_return_gap")

# ------------------------------------------------------------------ 4. who is live: 100k sample vs full crawl
live_sample = np.zeros(T, np.int64)
cell = np.unique(cover_step * NV + np.repeat(df.item.values.astype(np.int64), dur))
np.add.at(live_sample, cell // NV, 1)
fig, ax = plt.subplots(figsize=(9, 3.8))
win = slice(P2, T)
x = (np.arange(T)[win] - P2) / STEPS_PER_DAY
ax.plot(x, live_full[win] / 1000, color=BLUE, label="Full crawl (15.5M users)")
ax.plot(x, live_sample[win] / 1000, color=ORANGE, label="100k-user sample")
ax.set_ylim(0)
ax.set_xlabel("Day of test window")
ax.set_ylabel("Live streamers (k)")
ax.legend(loc="upper right")
ax.set_title("The sample alone misses most live streamers")
save(fig, "eda_live_sets")

# leak check: in how many test queries is the target 'live' in the sample only because of this user?
test = q[q.split == "test"]
sk = cover_step * NV + np.repeat(df.item.values.astype(np.int64), dur)
sk_u, sk_c = np.unique(sk, return_counts=True)
tk = test.t.values.astype(np.int64) * NV + test.target.values
others = sk_c[np.searchsorted(sk_u, tk)] - 1
stats["sampling_leak"] = {
    "test_targets_only_user_in_sample": float((others == 0).mean()),
    "live_sample_mean_test": float(live_sample[P2:].mean()),
    "live_full_mean_test": float(live_full[P2:].mean()),
}

# ------------------------------------------------------------------ 5. which past streamers get rewatched? (validation queries only)
val = q[q.split == "val"]
h = df[["user", "start", "stop", "item"]].merge(val[["qid", "user", "t", "target"]], on="user")
h = h[h.start < h.t]
g = h.groupby(["qid", "item"]).agg(cnt=("start", "size"), last_stop=("stop", "max"),
                                   t=("t", "first"), target=("target", "first")).reset_index()
lk = g.t.values.astype(np.int64) * NV + g.item.values
avk = np.repeat(np.arange(T, dtype=np.int64), np.diff(av_ptr)) * NV + av_item
g = g[np.isin(lk, avk)]                                     # only past streamers that are live now
g["chosen"] = g.item == g.target
g["days_since"] = np.maximum(g.t - g.last_stop, 0) / STEPS_PER_DAY
rec_bins = [0, 1 / 24, 1, 2, 3, 7, 14, 43]
rec_lab = ["<1h", "1h–1d", "1–2d", "2–3d", "3–7d", "1–2w", ">2w"]
cnt_bins = [0, 1, 2, 5, 10, 20, 10_000]          # >20 visits is rare (~300 cases), so one bin
cnt_lab = ["1", "2", "3–5", "6–10", "11–20", ">20"]
by_rec = g.groupby(pd.cut(g.days_since, rec_bins, labels=rec_lab, include_lowest=True), observed=True).chosen.mean()
by_cnt = g.groupby(pd.cut(g.cnt, cnt_bins, labels=cnt_lab), observed=True).chosen.mean()
stats["favorites"] = {"by_recency": by_rec.round(4).to_dict(), "by_count": by_cnt.round(4).to_dict(),
                      "live_past_streamers_per_query": float(g.groupby("qid").size().mean())}
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, s, xl in [(axes[0], by_rec, "Last watched"), (axes[1], by_cnt, "Past visits")]:
    ax.bar(range(len(s)), s.values * 100, color=BLUE, width=0.7)
    ax.set_xticks(range(len(s)))
    ax.set_xticklabels(s.index, fontsize=10)
    ax.set_xlabel(xl)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Chance it is watched next")
axes[0].yaxis.set_major_formatter(PercentFormatter())
axes[0].set_title("Recent, frequent favorites get rewatched")
save(fig, "eda_favorites")

json.dump(stats, open(RES / "eda_stats.json", "w"), indent=2)
print(json.dumps(stats, indent=2))
