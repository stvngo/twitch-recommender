"""Assemble workbook.ipynb from the pipeline scripts + narrative markdown.

Every code cell is the verbatim source of a script in scripts/, so the notebook can never drift
from the code that produced the results. Heavy steps (6.9 GB full dataset, GPU training) are wrapped in
the %%pipeline cell magic: they run only when RUN_PIPELINE = True and are otherwise skipped, with
their saved outputs loaded in the following cells. Light analysis runs live.
Usage: python build_notebook.py   (then execute + export with nbconvert)
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / "scripts"
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(src, hidden=False):
    c = nbf.v4.new_code_cell(src.strip())
    if hidden:                                   # collapsed in JupyterLab (expand while presenting)
        c.metadata["jupyter"] = {"source_hidden": True}
    cells.append(c)


def script(name, heavy, where=""):
    src = (S / name).read_text().strip()
    if heavy:
        src = f"%%pipeline {name}{(' (' + where + ')') if where else ''}\n" + src
    code(src, hidden=len(src.splitlines()) > 40)


def module(name):
    # shown for reading; the scripts import the real file (executing it here would break __file__)
    code(f"%%module scripts/{name}\n" + (S / name).read_text().strip(), hidden=True)


# =============================================================================== title
md(r"""
# Who Will They Watch Next? Ranking Live Twitch Streamers under Dynamic Availability

**CSE 158, Assignment 2.** Companion notebook to the presentation (`slides.md`). Sections follow the
five graded parts in the same order as the talk:

| § | Section | What you'll find |
|---|---|---|
| 1 | Predictive task | task definition, evaluation protocol, metrics, baselines, validity checks |
| 2 | Data & EDA | where the data comes from, preprocessing, the sampling artifact, exploratory figures |
| 3 | Modeling | formulation, two-stage design, features, models, negative sampling, implementation notes |
| 4 | Evaluation | test results with confidence intervals (CIs), significance, rewatch vs. new, ablations, interpretation, paper-protocol check |
| 5 | Related work | the LiveRec paper and how our results compare, repeat consumption, sequential recommenders |

**How to read the code.** Every code cell is the exact source of a file in `scripts/` (repository:
`github.com/stvngo/twitch-recommender`). Steps that need the 6.9 GB full dataset or a GPU start with
`%%pipeline`. They were run on a remote GPU workstation and are *skipped* here (`RUN_PIPELINE = False`);
the cells after them load the saved outputs from `results/`. Light analysis (evaluation, figures,
significance tests, the validity check) runs live in this notebook.
""")

code(r"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.core.magic import register_cell_magic
from IPython.display import Image, Markdown, display

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "scripts"))
pd.set_option("display.precision", 4)

RUN_PIPELINE = False   # True = rerun every heavy step (needs data/raw/full_a.csv.gz and a CUDA GPU)


@register_cell_magic
def pipeline(line, cell):
    # Run a heavy pipeline cell only when RUN_PIPELINE is True; otherwise say where its outputs are.
    if RUN_PIPELINE:
        get_ipython().run_cell(cell)
    else:
        print(f"[skipped: {line}] heavy step; its saved outputs are loaded in the next cells.")


@register_cell_magic
def module(line, cell):
    # Shared module shown for reading; pipeline scripts import the real file from scripts/.
    print(f"[{line}] shown for reference; imported by the scripts that use it.")


def show(name, width=900):
    display(Image(filename=str(ROOT / "visuals" / f"{name}.png"), width=width))


def load(name):
    return json.load(open(ROOT / "results" / name))
""")

md("""
Shared helpers used by every script: paths, the train/validation/test split points, data loading,
and the evaluation metrics (`rank_of_target`, `summarize_ranks`, `bootstrap_ci`). They're shown in full
here because §1.2 refers to them.
""")
module("common.py")
module("plotstyle.py")

# =============================================================================== 1. task
md(r"""
---
# 1 · Predictive Task

## 1.1 The task
A viewer opens Twitch at time $t$. At that moment roughly **10,000 streamers are live**. We predict
**which live streamer they will watch next**, as a ranking of every live streamer.

* **Input:** user $u$, time $t$, everything $u$ watched before $t$, and the live set $L(t)$
* **Output:** a score $s(u, i, t)$ for every $i \in L(t)$; sorting gives the recommended list (an interface would show the top 10)
* **Label:** the streamer $u$ actually joined at $t$ (implicit feedback: there are no ratings)

Two properties make this different from standard top-$k$ recommendation, and both shape every design choice below:

1. **Dynamic availability.** A streamer can only be watched while live. "User didn't watch X" may just
   mean X was offline. That's not a negative preference, so negatives must be drawn from what was actually available.
2. **Repeat consumption.** 65–68% of next streams are a streamer the user already watched (§2). Unlike
   movies, each broadcast is new content, so rewatching is the norm and the model must balance favorites
   against discovery.

### Key terms
| Term | Meaning in this project |
|---|---|
| **Implicit feedback** | We only observe what people *watched*. There are no ratings and no "dislikes". |
| **Positive** | The streamer the user actually joined at time $t$ (the label). |
| **Negative** | A streamer the user did *not* join. Models learn to score positives above negatives. |
| **Uniform negative** | A negative drawn at random from **all** 162,625 streamers. Most are offline at $t$, so "not watched" mostly means "not available", not "not wanted". |
| **Live negative** | A negative drawn at random from the streamers **live at the same moment** as the positive: a real alternative the user could have picked and passed on. Example: at 8 pm Alice joins streamer A while ~10,000 others are live; a live negative is one of those ~10,000, never someone who only streams on weekends. |
| **Collaborative filtering (CF)** | Predicting from what *other* users did: "people who watch what you watch also watch …". |
| **Rewatch / new** | A query is a *rewatch* if the target was watched before $t$, otherwise *new* (discovery). |
| **Candidate pool** | A short list (~141) of plausible streamers pre-selected per query before the learned model reranks them (§3.2). |
| **Ablation** | Refitting a model with one feature group removed, to measure how much that group contributes. |

## 1.2 Evaluation protocol and metrics
**Temporal split** (identical to the LiveRec paper, so results are comparable): with $T = 6148$ ten-minute steps,
train = steps $[0, T-500)$, validation = $[T-500, T-250)$ (≈1.7 days), test = $[T-250, T)$ (≈1.7 days).

* **Query:** for each user, their *last* interaction whose start falls in the window (one validation and/or one test query per user).
* **History:** every interaction of that user that started *before* $t$. Users with no history are dropped (nothing to personalize).
* **Ranking:** every model scores **all** streamers live at $t$; we record the 0-based rank of the true streamer.
  Ties are broken uniformly at random (`rank_of_target`), so a model can't get a lucky rank from tie order.

Let $r_q \in \{0, 1, \dots, n_q - 1\}$ be the 0-based rank of the true streamer for query $q$ (0 = top of the list),
$n_q = \lvert L(t_q) \rvert$ the number of live streamers, and $Q$ the set of test queries. Every metric is an average over queries:

| Metric | Full name | Formula (averaged over $q \in Q$) | Plain-language question |
|---|---|---|---|
| Hit@1 | Hit rate at 1 | $\mathbf{1}[r_q < 1]$ | Is our single top pick right? |
| Hit@10 | Hit rate at 10 | $\mathbf{1}[r_q < 10]$ | Is the right streamer in the 10 we'd show? |
| NDCG@10 | Normalized Discounted Cumulative Gain at 10 | $\mathbf{1}[r_q < 10] \,/\, \log_2(r_q + 2)$ | Is it *near the top* of those 10? (1 at rank 1, 0.63 at rank 2, 0.29 at rank 10) |
| AUC | Area Under the ROC Curve | $1 - r_q \,/\, (n_q - 1)$ | What fraction of the other live streamers did we rank below it? |

(With a single relevant item, the "ideal" discounted gain is 1, so NDCG@10 reduces to the expression shown. Per-query
AUC equals the probability that the true streamer outscores a randomly chosen live streamer, which is exactly the
quantity BPR, Bayesian Personalized Ranking, is trained to maximize.)

Every metric is also reported separately for **rewatch** queries (target watched before $t$) and **new** ones.
They're different problems: rewatches are about *ordering favorites*, new ones about *discovery*.

**Why these metrics, in plain terms.**
* **There are ~10,000 live streamers and only one right answer.** Plain accuracy ("did we predict exactly the right
  streamer?") would be near zero for every model and wouldn't separate good models from bad ones. So we ask *how high*
  the right streamer lands in our ranked list.
* **People only look at a short list.** A recommendation row shows maybe 10 streamers, so Hit@10 asks whether the
  right one made the list, and Hit@1 whether it was the very first suggestion.
* **Position inside the list matters.** First place is worth more than ninth; NDCG@10 gives partial credit that
  shrinks as the right streamer moves down.
* **The label is noisy.** We only see the one streamer the user chose; they may have been equally happy with several
  others. Top-$k$ metrics forgive "close" answers, and averaging over 44,287 test queries (with confidence intervals)
  smooths out the noise of any single query.
* **AUC checks the whole list**, not just the top, and connects to how BPR is trained.

**Metrics we deliberately don't use.** With exactly one relevant item per query, Recall@k is identical to
Hit@k and Precision@k = Hit@k / k, which orders models identically and adds no information. Balanced error rate is a
thresholded classification metric; our output is a ranked list with no natural threshold. AUC already covers
the whole list, and Hit/NDCG cover the top.

## 1.3 Baselines (all from the course)
| Baseline | Score of a live streamer $i$ | Course topic |
|---|---|---|
| Random | constant (all ties) | floor |
| Popularity (POP) | # training interactions of $i$ | popularity |
| Live viewers | viewers of $i$ at $t-1$ (full dataset) | popularity, conditioned on availability |
| Rewatch count (REP, LiveRec's "repeat" baseline) | # times $u$ watched $i$ before $t$ | repeat consumption |
| Rewatch (last 16) | same, within the last 16 interactions (REP exactly as in the paper) | repeat consumption |
| Recency | $-$hours since $u$ last watched $i$ | repeat consumption (Anderson et al. 2014) |
| Jaccard similarity (item-to-item CF) | $\max_{h \in \text{recent}(u)} J(i, h)$, where $J(i,h) = \frac{\lvert U_i \cap U_h \rvert}{\lvert U_i \cup U_h \rvert}$ over viewer sets $U$ | similarity-based recommendation |
| Markov chain | $P(i \mid \text{last streamer of } u)$ from training transitions | sequential / temporal models |
| BPR-MF (Bayesian Personalized Ranking matrix factorization) | $\beta_i + \gamma_u \cdot \gamma_i$ (uniform vs. live negatives) | one-class / implicit feedback |
| SASRec (Self-Attentive Sequential Recommendation) | self-attention over $u$'s last 50 streamers (GPU) | sequential recommendation (deep comparison point) |

## 1.4 How we assess validity
* **No leakage from the future.** Every feature uses data from before $t$; base models (popularity, Jaccard, Markov, BPR, SASRec) are fit on the training window only.
* **Honest availability.** Who is live comes from the *full* dataset, not the 100k sample (§2.3 shows why this matters).
* **Selection on validation only.** All hyperparameters are tuned on validation; the test set is used once.
* **Uncertainty.** 95% bootstrap intervals over test queries, plus a *paired* bootstrap for differences (every model ranks the same queries).
* **Reproduction check.** Under the paper's own protocol we reproduce their published POP and REP numbers (§4.6).
""")

# =============================================================================== 2. data
md(r"""
---
# 2 · Data and Exploratory Analysis

## 2.1 Where the data comes from
The **Twitch dataset** of Rappaz, McAuley & Aberer (RecSys 2021), from McAuley's dataset page. The authors
queried the public Twitch API every **10 minutes for 43 days** (July 2019), listing every live stream and every
logged-in user in its chat. Each row is `(user, stream id, streamer, start step, stop step)`: the first and last
collection round at which the user was seen in that stream's chat. Usernames are anonymized; streamer names are public channel names.

| | Benchmark (`100k_a.csv`, what we model) | Full dataset (`full_a.csv.gz`) |
|---|---|---|
| Users | 100,000 (uniform sample) | 15.5M |
| Streamers | 162,625 | 465k |
| Interactions | 3,051,733 | 474.7M |
| Size | 109 MB | 6.9 GB |

We model the 100k-user benchmark (users, histories, labels), and use the full dataset *only* to know which
streamers are live and how many people are watching them.
""")
code(r"""
from common import load_interactions
df, names = load_interactions()
print(f"{len(df):,} interactions, {df.user.nunique():,} users, {len(names):,} streamers, steps 0-{df.stop.max()}")
df.head()
""")

md(r"""
## 2.2 Preprocessing
1. **Encoding.** Users get integer ids; streamers are indexed by their position in the sorted list of names, so the
   same index is used on the full dataset. Some streamers are literally named `null` or `nan`, so pandas' NA parsing is disabled.
2. **Reducing the full dataset** (`00_reduce_full_dataset.py`, on the GPU workstation: 474.7M rows in ≈7.5 minutes). For our 162,625
   streamers we keep (a) every broadcast (stream id → first and last step) and (b) the viewer count at every step.
3. **Live sets** (`01_preprocess.py`). A streamer is live at step $s$ if one of its broadcasts spans $s$. For every step we store
   the sorted live streamers, their viewer counts, and how long each broadcast has been running, as compressed sparse row (CSR) arrays.
4. **Queries.** Validation: a user's last interaction before $T-250$ if it starts in $[T-500, T-250)$. Test: a user's last
   interaction overall if it starts in $[T-250, T)$.
5. **Checks.** 100% of the sample's broadcasts exist in the full dataset, and 100% of targets are live at their query time.
""")
script("00_reduce_full_dataset.py", heavy=True, where="GPU workstation, needs the 6.9 GB full dataset")
script("01_preprocess.py", heavy=True, where="needs the reduced full-dataset tables")
code(r"""
stats = load("preprocess_stats.json")
pd.Series({k: v for k, v in stats.items() if not isinstance(v, dict)}).to_frame("value")
""")
code(r"""
pd.DataFrame({"queries": stats["queries"], "repeat rate (full history)": stats["repeat_rate"],
              "repeat rate (last 16, paper's definition)": stats["repeat16_rate"]})
""")

md(r"""
## 2.3 The sampling artifact: why availability comes from the full dataset
The paper's code infers "live" from the 100k sample itself: a streamer is live at $s$ if *some sampled user* is in its chat.
That has two problems:

* It sees only **~730** of the **~9,600** streamers really live in the test window (figure below).
* It **leaks the answer.** In **31%** of test queries the target looks live *only because the user being predicted is in its
  chat*. Every other candidate has at least one other sampled viewer, so a feature such as "other viewers right now" would
  single out the target.

These aren't new channels. Affected targets have a median of 19 sampled viewers over 43 days (≈3,000 real viewers at a
0.65% sampling rate), 90% were already active during training, and 59% are rewatches. They're loyal small communities, so
dropping them would bias the evaluation toward big streamers. Taking availability from the full dataset keeps every query
and gives honest audience-size features.
""")
script("02_eda.py", heavy=False)
md("The script above regenerates all five core EDA figures and `results/eda_stats.json` (it takes about a minute).")
code(r"""
eda = load("eda_stats.json")
pd.DataFrame({"value": eda["sampling_leak"]})
""")
code('show("eda_live_sets")')

md(r"""
## 2.4 Exploratory analysis: what the data says, and what each finding changed
""")
code('pd.Series(eda["basic"]).to_frame("value")')
md(r"""
**Popularity is extremely skewed.** The top 1% of streamers get 61% of watch time and 73% of streamers have fewer than five
interactions. *Consequence:* popularity is a real signal, and collaborative filtering will be weak on the long tail.
""")
code('show("eda_long_tail", 700)')
md(r"""
**Audiences form communities.** The top 10% of streamers (16,262 streamers, 88% of watch time) placed by shared audience:
truncated SVD (singular value decomposition) of the streamer × viewer matrix (latent factors, as in class), then t-SNE (t-distributed stochastic neighbor embedding) to 2D. Dot area ∝ watch time. *Consequence:*
item-to-item similarity should help, since a user's next streamer is likely in the same community. The clusters are probably
language or game communities, but the dataset has no metadata to confirm that.
""")
script("02b_popular_map.py", heavy=True, where="t-SNE on 16k streamers, ≈1 min")
code('show("eda_popular_map", 800)')
md(r"""
**Even the biggest streamers go offline.** Daily watch hours of the 10 largest streamers (full dataset). Off days and event
spikes (e.g. riotgames) mean a streamer's overall popularity doesn't say whether they're watchable *now*. *Consequence:*
always rank only the live set; use live viewers rather than static popularity alone. (Small multiples rather than 10
overlapping lines: 10 colors can't all be told apart.)
""")
script("02c_top10_lines.py", heavy=False)
code('show("eda_top10_daily", 1000)')
md(r"""
**The live set changes every hour** (5.6k–15.3k live, peak ≈1.9× trough), and **viewers return on a daily cycle** (peaks
at 1, 2, 3… days).
""")
code('show("eda_daily_cycle"); show("eda_return_gap")')
md(r"""
**A hypothesis we tested and dropped: a time-of-day habit.** The daily return peaks suggested users watch a given streamer
at a habitual hour. We measured, for every live past streamer, the share of the user's past sessions with it that started
within ±1 hour of the current hour of day. Controlling for visit count, this share has **no positive relationship** with being
chosen. The daily peaks reflect *streamers'* fixed schedules, which the live set already captures, so no time-of-day feature was added.
""")
code(r"""
# Time-of-day habit check on validation queries (runs live, ~30 s)
from common import PROC, T
inter = pd.read_parquet(PROC / "interactions.parquet"); q = pd.read_parquet(PROC / "queries.parquet")
av = np.load(PROC / "avail.npz"); NV = int(inter.item.max()) + 1
val = q[q.split == "val"]
h = inter[["user", "start", "item"]].merge(val[["qid", "user", "t", "target"]], on="user")
h = h[h.start < h.t].copy()
hd = np.abs(((h.start // 6) % 24) - ((h.t // 6) % 24))
h["near"] = np.minimum(hd, 24 - hd) <= 1                       # within ±1 hour of the current hour of day
g = h.groupby(["qid", "item"]).agg(cnt=("start", "size"), near=("near", "mean"), t=("t", "first"),
                                   target=("target", "first")).reset_index()
live_keys = np.repeat(np.arange(T, dtype=np.int64), np.diff(av["ptr"])) * NV + av["item"]
g = g[np.isin(g.t.values.astype(np.int64) * NV + g.item.values, live_keys)]
g["chosen"] = g.item == g.target
mid = g[g.cnt.between(3, 10)]                                   # control for visit count
mid.groupby(pd.cut(mid.near, [-0.01, 0, 0.25, 0.5, 1.0]), observed=True).chosen.agg(["mean", "size"]) \
   .rename(columns={"mean": "P(chosen)", "size": "n"})
""")
md(r"""
**Recent, frequent favorites get rewatched.** Among live streamers the user watched before (validation queries), the chance
of being chosen **rises monotonically with visits** (6% → 59%) but is **non-monotonic in recency**: only 6% if the user left
less than an hour ago ("done for now"), peaking at ≈23% after 1–3 days, then fading. On average only **~5 past streamers are
live** per query, yet they account for two thirds of targets.

*Consequences:* log visit count as a feature; recency as **day-sized indicators** for logistic regression (a single linear
term can't rise then fall) and raw hours for the boosted trees; report rewatch and new queries separately.
""")
code(r"""
show("eda_favorites", 900)
display(pd.Series(eda["favorites"]["by_recency"], name="P(chosen) by last watched").to_frame().T,
        pd.Series(eda["favorites"]["by_count"], name="P(chosen) by past visits").to_frame().T)
""")

# =============================================================================== 3. modeling
md(r"""
---
# 3 · Modeling

## 3.1 Formulation
For a query $(u, t)$ every model outputs a score for each $i \in L(t)$, and we sort by it. Training uses implicit feedback
(the joined streamer is the positive). What is optimized differs by model:

| Model | Objective |
|---|---|
| BPR-MF | $\max \sum \ln\sigma(x_{ui} - x_{uj}) - \lambda\lVert\Theta\rVert^2$: positive $i$ above sampled negative $j$ |
| SASRec | next-streamer binary cross-entropy: 1 positive vs. 8 sampled negatives at every sequence position |
| Logistic regression / boosted trees | pointwise log-loss on (query, candidate) rows; label 1 for the joined streamer |

Pointwise training is fine for ranking: only the order *within* a query matters, so class imbalance only shifts the intercept.

## 3.2 Two-stage design: candidate pool, then reranker
Scoring ~10k live streamers per query with a learned model for 91k queries is wasteful. Following the spirit of LiveRec's top-$k$
pre-ranking, **stage 1** builds a cheap pool per query, **stage 2** reranks it:

* **Pool** = every live streamer the user watched before ∪ top-50 by BPR ∪ top-50 by live viewers ∪ top-50 by Jaccard ∪ top-50 by Markov.
  That's **~141 candidates** that contain the true streamer **90.3%** of the time (the recall ceiling for stage 2).
* **Rerank** the pool with logistic regression or boosted trees. Streamers outside the pool follow, ordered by live viewers,
  so every metric is still computed over the *full* live set.
* **Training queries always contain their positive** (it's appended if the pool missed it); test queries are left as they are.

The context module computes everything a model may see for a query: histories strictly before $t$, models fit on the
training window, and, at $t$ itself, only what a live platform shows (who is live, viewers at $t-1$, broadcast age).
""")
module("context.py")

md(r"""
## 3.3 Features (each motivated by §2)
| Group | Feature | EDA motivation |
|---|---|---|
| History | `log_cnt` (log visits), `watch_share` (share of the user's watch time), `log_hours_since`, `is_new` | favorites curve; recency rises then falls |
| Collaborative filtering | `bpr` (BPR score, live negatives), `jaccard` (max similarity to the user's **other** recent streamers), `markov` | community structure |
| Live context | `log_viewers` (viewers at $t-1$, full dataset), `log_pop` (training popularity), `log_age` (broadcast age) | skew; availability |

Two decisions worth spelling out:
* **Jaccard excludes self-similarity in the ranker.** A streamer is perfectly similar to itself, so with self-similarity every
  recently watched candidate gets 1 and the feature duplicates "watched before". That muddled attribution in our first run (SHAP, SHapley Additive exPlanations, and
  the ablation disagreed). The *baseline* Jaccard keeps self-similarity, as in classic item-to-item CF.
* **Logistic regression (LR) gets recency as 0/1 day buckets** (`<1h`, `1h–1d`, `1–2d`, `2–3d`, `3–7d`, `1–2w`, `>2w`; all zero = never watched).
  Only continuous features are standardized, so each bucket coefficient reads as log-odds relative to a never-watched streamer.
""")
script("05_features.py", heavy=True, where="≈5 min on the workstation, 12.9M rows")
code(r"""
pool = pd.read_parquet(ROOT / "data/processed/pool_stats.parquet")
pool.groupby("split")[["pool_size", "n_cands", "target_in_pool"]].mean().rename(
    columns={"pool_size": "mean pool size", "n_cands": "mean live streamers", "target_in_pool": "target in pool"})
""")

md(r"""
## 3.4 Models, their trade-offs, and negative sampling
| Model | Strengths | Weaknesses |
|---|---|---|
| Logistic regression | fast; every weight is readable; strong with good features | linear: no interactions or non-monotonic shapes without manual buckets |
| Boosted trees (`HistGradientBoostingClassifier`) | learns interactions and rise-and-fall shapes from raw features | less transparent → SHAP |
| BPR-MF | learns tastes from all users' co-viewing | no notion of time, order, or availability at $t$ |
| SASRec | reads the whole ordered history with attention | needs a GPU; opaque; ignores who is live at $t$ |

We skipped random forests (same family as boosted trees, typically weaker, slower) and deep feature-interaction models such
as DeepFM (a deep factorization-machine model; they shine on huge sparse ID inputs, not ~10 dense features).

**Negative sampling.** Implicit feedback needs negatives. *Uniform* negatives are drawn from the whole catalogue, and most are
offline, so the model partly learns "is this streamer ever on?". *Live* negatives are drawn from streamers live at the same step:
alternatives the user really could have chosen. Both BPR and SASRec are trained both ways.

**BPR** (`03_bpr.py`): grid $K \in \{32, 64\}$, $\lambda \in \{10^{-4}, 10^{-3}\}$, up to 15 epochs with early stopping
on validation Hit@10 (tuning uses a fixed random 10k subset of validation queries for speed).
""")
script("03_bpr.py", heavy=True, where="GPU, ≈6 min for both variants")
code(r"""
bt = load("bpr_tuning_uniform_live.json")
pd.DataFrame([{"negatives": m, "K": r["K"], "lambda": r["lam"], "best val Hit@10": r["val_hit10"], "epochs run": len(r["log"])}
              for m in bt for r in bt[m]["grid"]])
""")
md("**Baselines** (`04_baselines.py`) score every live streamer for all 91k validation and test queries.")
script("04_baselines.py", heavy=True, where="≈6 min on the workstation")
md(r"""
**Rerankers** (`06_rankers.py`): trained on validation queries only, hyperparameters chosen by 3-fold cross-validation over
those queries (grouped by query) on in-pool Hit@10, then evaluated once on test. Ablations refit the boosted trees without one
feature group at a time. `06b_shap.py` refits the selected model (same seed, same model) and computes SHAP on a stratified sample.
""")
script("06_rankers.py", heavy=True, where="≈15 min on the workstation")
code(r"""
rk = load("rankers.json")
pd.DataFrame([{"model": k, **r} for k in ("lr", "gbdt") for r in rk["tuning"][k]]).drop(columns="secs")
""")
script("06b_shap.py", heavy=True, where="≈3 min on the workstation")
md(r"""
**SASRec** (`08_sasrec.py`): 2 self-attention blocks, $d = 64$, max length 50, 8 negatives per position, Adam (lr $10^{-3}$),
early stopping on validation Hit@10 (patience 5, cap 150 epochs). Long histories are cut into windows of 51 so all training data is used.
""")
script("08_sasrec.py", heavy=True, where="CUDA GPU, ≈10 min per variant")
code(r"""
pd.DataFrame([{"negatives": m, "epochs": len(load(f"sasrec_{m}.json")["log"]),
               "best val Hit@10 (10k subset)": max(e["val_hit10"] for e in load(f"sasrec_{m}.json")["log"])}
              for m in ("uniform", "live")])
""")
md(r"""
## 3.5 Implementation notes: scaling, tuning, and pitfalls
* **Scale.** The 474.7M-row full dataset can't be processed on a 16 GB laptop; it was reduced on a remote workstation (62 GB RAM,
  RTX PRO 6000 GPU), where BPR and SASRec also trained. Live sets are stored as CSR arrays (one pointer per step), so
  "who is live at $t$" is a slice.
* **Pitfalls we hit and fixed.**
  (1) Sampled live sets leaked the answer (§2.3), so we switched to the full dataset.
  (2) Jaccard self-similarity duplicated "watched before" in the ranker, so we excluded it there.
  (3) `np.load` of an `.npz` re-reads an array from disk on every access, which made per-query scoring ~10× slower, so arrays are now loaded once.
  (4) BPR's evaluation ran one tiny CPU matrix product per query and oversubscribed the shared machine's cores, so queries are now batched by time step on the GPU.
* **Overfitting control.** Early stopping on validation for BPR and SASRec; L2 regularization and early stopping for the boosted
  trees; regularization strength chosen by cross-validation for logistic regression (it barely mattered: 15 features, 6.6M rows).
* **Ties** are broken at random in every model, so a constant-score model gets the expected rank, not a lucky one.
""")

# =============================================================================== 4. evaluation
md(r"""
---
# 4 · Evaluation

The evaluation script runs live: it gathers every model's test ranks, computes metrics with 95% bootstrap intervals,
runs paired bootstrap tests, and draws the result figures.
""")
script("09_evaluate.py", heavy=False)

md(r"""
## 4.1 Who finds the right streamer?
""")
code('show("results_hit10", 800)')
md(r"""
Random is essentially zero (≈10k candidates); popularity reaches 13%. Personal signals jump to ≈67% (rewatch count, recency),
and Jaccard item-to-item similarity is the best single baseline at 71.5%. **Both learned rankers beat every baseline**
(boosted trees 77.0%, logistic regression 76.5%). SASRec (66.2%) is below even the simple rewatch count.

## 4.2 Full results and significance
""")
code(r"""
T_ = pd.read_csv(ROOT / "results/test_results.csv", index_col=0)
main = ["gbdt", "lr", "jaccard", "rep", "recency", "sasrec_uniform", "bpr_live", "sasrec_live", "bpr_uniform",
        "rep16", "markov", "live_pop", "pop", "random"]
T_.loc[main, ["name", "hit1", "hit1_lo", "hit1_hi", "hit10", "hit10_lo", "hit10_hi", "ndcg10", "auc"]].set_index("name")
""")
code(r"""
sig = load("significance.json")["paired"]
pd.DataFrame([{"comparison": k.replace("_vs_", " − "), "metric": m, "difference": v["diff"], "95% CI low": v["lo"],
               "95% CI high": v["hi"], "significant": v["lo"] > 0 or v["hi"] < 0}
              for k, d in sig.items() for m, v in d.items()])
""")
md(r"""
* Boosted trees beat the rewatch count by **+4.3 pts Hit@1**, Jaccard by **+5.5 pts Hit@10**, and SASRec by **+12.9 pts Hit@1**;
  all intervals are far from zero.
* **Trees vs. logistic regression: Hit@1 +0.2 [−0.1, +0.5], not significant**; Hit@10 +0.5 [+0.2, +0.7], significant but small.
  With features designed from the EDA, the linear model gets almost all the way.
* **AUC:** BPR with live negatives has the best whole-list AUC (0.968 vs. 0.960). The rerankers only reorder the pool; the
  ~10% of targets outside it are ordered by live viewers only, which costs whole-list AUC but not the top-10 (§4.7).

## 4.3 Rewatches are easy, discovery is hard
""")
code('show("results_rep_new", 850)')
code(r"""
from common import summarize_ranks
b = pd.read_parquet(ROOT / "results/ranks_baselines.parquet").query("split == 'test'").set_index("qid")
rr = pd.read_parquet(ROOT / "results/ranks_rankers.parquet")
sas = pd.read_parquet(ROOT / "results/ranks_sasrec_uniform.parquet").query("split == 'test'").set_index("qid")["rank"]
ranks = {"Rewatch count": b["rep"], "Jaccard": b["jaccard"], "BPR (live)": b["bpr_live"], "SASRec (uniform)": sas,
         "Logistic regression": rr.query("model == 'lr'").set_index("qid")["rank"],
         "Boosted trees": rr.query("model == 'gbdt'").set_index("qid")["rank"]}
rows = []
for name, r in ranks.items():
    s = summarize_ranks(r.loc[b.index].values, b.n_cands.values, b.is_rep.values)
    rows.append({"model": name, "Hit@1 rewatch": s["rep"]["hit1"], "Hit@1 new": s["new"]["hit1"],
                 "Hit@10 rewatch": s["rep"]["hit10"], "Hit@10 new": s["new"]["hit10"]})
pd.DataFrame(rows).set_index("model")
""")
md(r"""
68% of test targets are rewatches. Models that use the user's history (rewatch count, LR, trees) put ≈98% of them in the top 10;
BPR (78%) and SASRec (82%) don't use the history directly and miss more. **Among history-based models, the gain is in
ordering favorites:** among rewatches the trees' first pick is right 57.6% of the time vs. 52.8% for the rewatch count.
For new streamers, every CF model gets about a third into the top 10, and the rerankers don't improve on that. They bet the top
slot on a favorite (new-streamer Hit@1 3.3% vs. BPR's 7.5%), which is the right bet two thirds of the time.

## 4.4 Negative sampling and feature-group ablations
""")
code('show("results_negatives", 850)')
md(r"""
* **BPR:** live negatives win on every metric (Hit@10 57.1% → 63.4%, AUC 0.957 → 0.968), in line with LiveRec.
* **SASRec:** live negatives give the better AUC (0.968 vs. 0.956) but a **worse top-10** (60.2% vs. 66.2%). Our reading: live
  negatives teach "beat what was actually on", improving the overall order, while easy uniform negatives let the model concentrate
  on putting familiar favorites first. This differs from the paper (§5.4).
""")
code(r"""
show("results_ablation", 700)
T_.loc[["gbdt", "gbdt_no_history", "gbdt_no_cf", "gbdt_no_context"], ["name", "hit1", "hit10", "ndcg10", "hit10_rep", "hit10_new"]].set_index("name")
""")
md(r"""
* **User history decides the #1 pick:** removing it drops Hit@1 from 40.0% to 25.9%.
* **Collaborative filtering fills the rest of the top-10:** removing it barely changes Hit@1 (−0.9) but costs 7.1 pts Hit@10, and
  new streamers reaching the top-10 collapse from 32.5% to 9.1%.
* **Live context** adds ≈2 pts Hit@1 and nothing at Hit@10.

## 4.5 What did the models learn?
""")
script("10_interpret.py", heavy=False)
code('show("interp_lr_coef", 1000)')
md(r"""
**Logistic regression** (continuous features per standard deviation; recency buckets relative to *never watched*):
* **Recency rises then falls:** left <1h ago → **−1.39** log-odds; 1h–1d +1.15; 1–3 days ≈ +1.6–1.7; 1–2 weeks +1.63; >2 weeks +1.23.
  Same shape as the EDA: a viewer who just left is done for now.
* **BPR (+0.52) and live viewers (+0.40)** raise the odds most among continuous features; Jaccard +0.24; history counts +0.14 each
  (the recency buckets already encode "watched before").
* **Broadcast age (−0.33):** viewers tend to join near the *start* of a broadcast, consistent with go-live notifications
  (the data can't confirm the mechanism).
* **Training popularity (−0.64) given live viewers:** inside the pool, the hard negatives are generically huge streamers pulled in
  by the live-viewers top-50, big but not *for you*. This is a conditional effect, not "popularity is bad".
""")
code('show("interp_shap_importance", 850); show("interp_shap_dependence", 1000)')
md(r"""
**Boosted trees (SHAP).** Only ~3% of pool rows are streamers the user watched before, so SHAP averaged over random rows makes
history features look negligible even though the ablation shows they decide the #1 pick (mean |SHAP| measures how much a feature
moves *typical* scores, not how much accuracy depends on it). We therefore explain two strata separately:
* **Watched before:** visits (1.57) and watch share (1.21) dominate, then Jaccard and BPR.
* **Never watched:** training popularity (0.66), Jaccard (0.50), BPR (0.35) and live viewers (0.33) decide.

The model effectively runs **two decision processes**, one for ordering favorites and one for discovery. The dependence plots
agree with the EDA and the LR buckets: recency pushes the score *down* within ≈12 hours, peaks at 1–3 days, and fades by a few
weeks. Visits act mostly as "seen before" (≈+1.5), with frequency beyond that carried by watch share.

## 4.6 Validity check: the paper's own protocol
Under the paper's setup (live sets inferred from the 100k sample, ≈800 candidates; REP over the last 16 interactions) we
reproduce their published numbers, which confirms our split, queries and metrics:
""")
script("07_paper_protocol.py", heavy=False)
md(r"""
Popularity matches LiveRec's Table 2 to the third decimal (0.0320 vs. 0.0317 Hit@1); the rewatch baseline is within two points
(0.374 vs. 0.370 Hit@1). The small gap is explained by random tie-breaking and our dropping of users with no history (repeat share
55% vs. their 51%). Our main setting, ranking ~10k truly live streamers, is ≈13× larger and harder.

## 4.7 Trade-offs and limitations
* **Pool vs. whole list.** The pool holds the target 90.3% of the time: the best top-10 while scoring ~70× fewer candidates,
  at the cost of whole-list AUC (0.960 vs. BPR's 0.968). A larger pool would raise the ceiling at proportional cost.
* **Discovery stays hard.** ~2/3 of new-streamer targets miss the top-10 for every model; content features (game, language) would
  likely help, but the dataset has none.
* **Simple vs. complex.** Logistic regression is within 0.2 pts Hit@1 of the trees (not significant) and fully interpretable.
* **Scope.** 43 days of 2019 data; a 100k-user sample (availability from the full dataset); pointwise loss (a listwise objective such
  as LambdaMART, gradient-boosted trees trained directly for ranking quality, might help); BPR's best configuration sat at the edge of its grid ($K = 64$, $\lambda = 10^{-4}$); SASRec used
  $d = 64$ (the paper used 128).
""")

# =============================================================================== 5. related work
md(r"""
---
# 5 · Related Work

## 5.1 The dataset and the LiveRec paper
Rappaz, McAuley & Aberer, *Recommendation on Live-Streaming Platforms: Dynamic Availability and Repeat Consumption* (RecSys 2021),
collected and released this dataset. Their model, **LiveRec**, is a SASRec sequence encoder plus (a) self-attention over a top-$k$
selection of currently available items and (b) embeddings of the time since the user last watched each candidate (24-hour buckets).
Takeaways we built on:
* **Availability-aware sampling:** drawing negatives from available items gave a 21% relative Hit@1 gain in their matrix-factorization experiment.
* **Repeat consumption:** the REP baseline (repeat count in the input sequence) is very strong; report rewatch and new separately.
* **Temporal structure:** daily and weekly return cycles; short-term returns behave differently (their first time bucket stands apart).
* Their best results: LiveRec Hit@1 0.412, Hit@10 0.766 (SASRec 0.300 / 0.722; BERT4Rec, a BERT-style bidirectional Transformer recommender, 0.352 / 0.709; REP 0.370 / 0.535).

## 5.2 Repeat consumption
* **Anderson et al., "The dynamics of repeat consumption" (WWW 2014):** across domains, repeat choices are driven by recency and item quality.
  Our recency features and popularity terms play those two roles.
* **Benson, Kumar & Tomkins, "Modeling user consumption sequences" (WWW 2016):** repeat consumption with *boredom/satiation*, matching our
  finding that a streamer left less than an hour ago is *less* likely to be chosen.
* **Ren et al., RepeatNet (AAAI 2019):** explicit *repeat* vs. *explore* modes; our rewatch/new split and the two SHAP strata reflect the same dichotomy.

## 5.3 Implicit feedback and sequential recommendation
* **Rendle et al., BPR (UAI 2009):** pairwise ranking from implicit feedback, which optimizes AUC (our BPR baseline and the AUC metric).
* **Rendle et al., FPMC, Factorizing Personalized Markov Chains (WWW 2010):** matrix factorization combined with first-order Markov transitions (our Markov baseline is the non-personalized part).
* **Kang & McAuley, SASRec (ICDM 2018)** and **Sun et al., BERT4Rec (CIKM 2019):** self-attention over interaction sequences (our deep comparison point).

## 5.4 Live streaming more broadly
* **Hamilton, Garretson & Kerne (CHI 2014)** and **Hilvert-Bruce et al. (Computers in Human Behavior, 2018):** Twitch viewing is social;
  viewers of small channels are driven by community. That's consistent with our audience map and the loyal small-streamer cases in §2.3.
* **KuaiLive (2025)** and **YTLive (2025):** newer live-streaming datasets that cite LiveRec and again stress dynamic availability.

## 5.5 How our results compare
| Finding | LiveRec paper | Ours |
|---|---|---|
| Rewatch baseline is strong | REP Hit@1 0.370 | 0.357 (full history), 0.374 under their protocol: **agree** |
| Live negatives help MF/BPR | +21% relative Hit@1 | +5.1 pts Hit@1, +6.3 pts Hit@10: **agree** |
| Live negatives help SASRec | Hit@1 0.199 → 0.300 | 0.271 → 0.242 Hit@1 (AUC improves): **differs** |
| Best Hit@1 / Hit@10 | 0.412 / 0.766 (≈800 candidates) | 0.400 / 0.770 (≈10k candidates) |

The SASRec difference could come from our much larger candidate set, our 8 negatives per position, or our smaller model; we flag it rather
than claim a cause. The last row isn't a like-for-like comparison: our setting ranks the *true* live set, ≈13× larger. Even so, a
feature-based ranker built from course models (popularity, rewatch/recency, Jaccard, Markov, BPR) gets close to a purpose-built deep model.

---
# Conclusion
1. **Availability must be honest.** Inferring "live" from a user sample leaks the answer in 31% of queries; the full dataset fixes it.
2. **History picks #1, similarity fills the top-10.** Ablations and SHAP agree.
3. **Simple features + course models beat SASRec** by 12.9 pts Hit@1; logistic regression is statistically tied with boosted trees on Hit@1.
4. **Recency rises then falls.** A viewer who just left rarely comes straight back; EDA, LR buckets and SHAP all show it.
5. **Live negatives** clearly help BPR; for SASRec they improve whole-list order but hurt the top-10.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"}})
nbf.write(nb, ROOT / "workbook.ipynb")
print(f"wrote workbook.ipynb with {len(cells)} cells")
