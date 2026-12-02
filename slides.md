---
marp: true
theme: default
size: 16:9
math: mathjax
paginate: true
footer: "Who Will They Watch Next? · CSE 158 Assignment 2"
style: |
  section {
    color-scheme: light;            /* figures have light backgrounds: never switch to dark */
    font-size: 26px;
    padding: 44px 64px 56px 64px;
    align-content: start;           /* default theme centers vertically; keep titles at the top */
    color: #1d1d1f;
  }
  section h1 {
    font-size: 40px;
    color: #1f2a44;
    margin: 0 0 18px 0;
  }
  section strong { color: #1f5fbf; }
  section table { font-size: 20px; margin: 10px auto; }
  section th { background: #eef3fb; }
  section pre { font-size: 19px; }
  section li { margin: 4px 0; }
  section p > img:only-child { display: block; margin: 4px auto 10px auto; }
  section p:has(> img + img) { text-align: center; margin: 4px 0 10px 0; }
  section footer { font-size: 14px; color: #8a8a8a; }
  section::after { font-size: 16px; color: #8a8a8a; }
  section.lead { align-content: center; text-align: center; }
  section.lead h1 { font-size: 60px; }
  section.divider { align-content: center; text-align: center; background: #1f2a44; color: #ffffff; }
  section.divider h1 { color: #ffffff; font-size: 58px; }
  section.divider footer, section.divider::after { color: #9fb0d0; }
  section.small { font-size: 23px; }
  section.small table { font-size: 18px; }
---

<!--
_class: lead
_paginate: false
_footer: ""
-->

# Who Will They Watch Next?

Ranking live Twitch streamers under dynamic availability

CSE 158 · Assignment 2

---

# Roadmap

1. **Predictive task**: what we predict, how we evaluate, baselines
2. **Data & exploratory data analysis (EDA)**: Twitch dataset, preprocessing, what the data says
3. **Modeling**: two-stage ranker, features, models compared
4. **Evaluation**: results, significance, ablations, interpretation
5. **Related work**: LiveRec and how our findings compare

Notebook: `workbook.html` follows the same five sections.

---

<!-- _class: divider -->

# 1 · Predictive Task

---

# The task

- A Twitch viewer opens the site at time *t*; ~10,000 streamers are live
- **Predict which live streamer they will watch next**
- Input: the user's past viewing + what is live at *t*
- Output: a **ranking** of every live streamer (top-10 shown)

```
user u, time t  ──►  score every streamer live at t  ──►  top-10 list
```

---

# Why live streaming is different

| **Dynamic availability** | **Repeat consumption** |
|---|---|
| Only streamers *live at t* can be watched | 65–68% of next streams are a **rewatch** |
| "Didn't watch X" may just mean X was offline | Content is new every broadcast |
| Candidate set changes every 10 minutes | Must balance favorites vs. discovery |

---

<!-- _class: small -->

# Key terms

| Term | Meaning |
|---|---|
| **Implicit feedback** | We only see what people *watched*: no ratings, no "dislikes" |
| **Positive** | The streamer the user actually joined at time *t* |
| **Negative** | A streamer the user did *not* join; models learn to score positives above negatives |
| **Uniform negative** | Picked at random from **all** 162k streamers → usually *offline*, so "not watched" ≠ "not wanted" |
| **Live negative** | Picked at random from streamers **live at that same moment** → a real option the user passed on |
| **Collaborative filtering (CF)** | Predict from what *other* users did: "people who watch what you watch also watch …" |
| **Rewatch / new** | The target was watched before *t* / never watched before (discovery) |

Example: at 8 pm Alice joins streamer A while ~10,000 others are live. A **live negative** is one of those ~10,000; a uniform negative could be someone who only streams on weekends.

---

# How we evaluate

- **Temporal split** (same as the paper that released the data): train → validation (≈1.7 days) → test (last ≈1.7 days)
- **Query** = a user's last watch in the window; history = everything before *t*
- Each model ranks **all** live streamers (~10k); we record the **rank** $r$ of the true one ($r = 0$ is the top)
- Every metric is averaged over queries and split into **rewatch** vs. **new**

---

<!-- _class: small -->

# Ranking metrics

**Hit@k** (hit rate at *k*): is the right streamer in our top *k*?
$$\text{Hit@}k = \frac{1}{|Q|}\sum_{q \in Q} \mathbf{1}\left[\,r_q < k\,\right]$$

**NDCG@10** (Normalized Discounted Cumulative Gain): credit shrinks as the right streamer slides down the top 10
$$\text{NDCG@}10 = \frac{1}{|Q|}\sum_{q \in Q} \frac{\mathbf{1}\left[\,r_q < 10\,\right]}{\log_2(r_q + 2)} \qquad \text{(rank 1 → 1, rank 2 → 0.63, rank 10 → 0.29)}$$

**AUC** (Area Under the ROC Curve): share of the other live streamers ranked *below* the right one
$$\text{AUC} = \frac{1}{|Q|}\sum_{q \in Q} \left(1 - \frac{r_q}{n_q - 1}\right) \qquad n_q = \text{number of live streamers}$$

---

# Why these metrics?

- **~10,000 options, one right answer** → exact accuracy is ≈ 0 for every model; ask *how high* the right one ranks
- **People only scan a short list** → Hit@10 (did it make the list?), Hit@1 (was it first?)
- **First place beats ninth** → NDCG@10 gives partial credit by position
- **Labels are noisy**: the viewer might have enjoyed several streamers; we see one → forgiving top-*k* metrics, averaged over 44k queries
- **AUC** checks the whole list and is what BPR trains for
- Not used: **Recall@k** = Hit@k and **Precision@k** = Hit@k / *k* (one right answer); **balanced error rate** needs a yes/no threshold, but we output a ranking

---

<!-- _class: small -->

# Baselines (all from class)

| Baseline | Signal | Course topic |
|---|---|---|
| Random | none | floor |
| Popularity (POP) / Live viewers | how big the streamer is (overall / right now) | popularity |
| Rewatch count (REP) / Recency | user's own history | repeat consumption |
| Jaccard similarity (item-to-item CF) | overlap of viewer sets with what you watch | similarity-based recs |
| Markov chain | what usually follows your last streamer | temporal / sequential |
| BPR-MF: Bayesian Personalized Ranking matrix factorization | latent tastes learned from implicit feedback | one-class recs |
| SASRec: Self-Attentive Sequential Recommendation | self-attention over the watch sequence | sequential (deep) |

---

# Is a result valid?

- **No future leakage**: features use only data before *t*; base models fit on train only
- **Honest availability**: who is live comes from the **full dataset**, not our sample
- **Tuning on validation only**; test used once
- **95% bootstrap confidence intervals (CIs)**: resample the test queries 1,000× → middle 95% of results
- **Paired bootstrap** for differences: same resampled queries for both models
- **Sanity check**: reproduce the paper's popularity (POP) and rewatch (REP) numbers under their protocol

---

<!-- _class: divider -->

# 2 · Data & Exploratory Analysis

---

# The dataset

- **Twitch dataset** (Rappaz, McAuley & Aberer, RecSys 2021)
- Every **10 minutes for 43 days**: all live streams + every logged-in user in chat

| | Benchmark (ours) | Full dataset |
|---|---|---|
| Users | 100k (sampled) | 15.5M |
| Streamers | 162.6k | 465k |
| Interactions | 3.05M | 475M |

- Row = (user, stream id, streamer, start step, stop step)

---

# Preprocessing

- Encode users/streamers; time in **10-min steps** (6,148 total)
- **Who is live at *t***: broadcast spans from the **full dataset** (6.9 GB → 2 small tables on a GPU box)
- **Viewers at *t*−1**: real audience size, before our user joined
- **Queries**: 47k validation + 44k test (users with ≥ 1 past watch)
- Checks: 100% of sample broadcasts found in full dataset; 100% of targets live

---

# The sample hides most live streamers

![h:400](visuals/eda_live_sets.png)

- 31% of test targets look "live" **only because our user is watching** → leaks the answer; fixed with the full dataset

---

# Watch time is extremely skewed

![h:400](visuals/eda_long_tail.png)

- Top 1% of streamers → **61%** of watch time; 73% have < 5 interactions → popularity matters, CF is weak on the tail

---

# Audiences form communities

![h:560](visuals/eda_popular_map.png)

---

# Even the biggest streamers go offline

![h:420](visuals/eda_top10_daily.png)

- Off days and event spikes → popularity must be **conditioned on being live**

---

# The live set changes every hour

![h:430](visuals/eda_daily_cycle.png)

- 5.6k – 15.3k live streamers (avg ≈ 10k); peak ≈ 1.9× trough

---

# Viewers return on a daily cycle

![h:390](visuals/eda_return_gap.png)

- Peaks at 1, 2, 3 … days → streamers keep **schedules**
- Tested a "same time of day" feature: **no gain** once visit count is known

---

# Recent, frequent favorites get rewatched

![h:380](visuals/eda_favorites.png)

- Visits: **monotonic** → log(count)
- Recency: **rises then falls** (<1h ago = "just left") → day buckets / trees

---

<!-- _class: divider -->

# 3 · Modeling

---

# Formulation

- **Input**: user *u*, time *t*, *u*'s history before *t*, the live set *L(t)*
- **Output**: a score for every streamer in *L(t)*; sort descending
- **Training signal** (implicit feedback): the streamer *u* actually joined = positive

| Model | Objective |
|---|---|
| BPR-MF | pairwise: positive above a sampled negative |
| SASRec | next-item binary cross-entropy |
| Logistic regression (LR) / boosted trees | pointwise log-loss on (query, candidate) rows |

---

# Two-stage design

```
 ~10,000 live streamers
        │  Stage 1: candidate pool (cheap)
        │    past streamers that are live
        │    + top-50 by BPR, live viewers, Jaccard, Markov
        ▼
   ~141 candidates  (contains the true one 90% of the time)
        │  Stage 2: learned reranker (LR or boosted trees)
        ▼
 ranked list  →  streamers outside the pool follow, by live viewers
```

- Same idea as LiveRec's top-k pre-ranking; makes 91k queries × 10k streamers tractable

---

<!-- _class: small -->

# Features (each motivated by EDA)

| Group | Features | Why |
|---|---|---|
| **History** | log visits, share of watch time, hours since last watch, never-watched | favorites, recency curve |
| **Collab. filtering** | BPR score, Jaccard to *other* recent streamers, Markov prob. | communities map |
| **Live context** | log viewers (*t*−1), log train popularity, broadcast age | skew, availability |

- No time-of-day feature: EDA showed no gain
- LR gets recency as **day buckets** (non-monotonic); trees get raw hours

---

# Models compared

| | Strength | Weakness |
|---|---|---|
| **Logistic regression** | fast, every weight readable | linear: no interactions |
| **Boosted trees** | interactions, non-monotonic shapes | less transparent → explained with SHAP |
| **BPR-MF** | learns tastes from all users | no time, no sequence |
| **SASRec** | reads the whole sequence | needs a GPU; opaque; ignores availability at *t* |

- Skipped random forests (same family, weaker) and deep interaction models (few dense features)

---

# Negatives: uniform vs. live

- We only see what people watched, so models learn by **comparing**: the streamer joined (**positive**) should score above one *not* joined (**negative**)
- **Uniform negative**: random pick from **all** 162k streamers
  - only ~6% are live at any moment → ~94% of these were **offline**
  - the model mostly learns "is this streamer ever on?", not taste
- **Live negative**: random pick from the ~10k streamers **live at that same moment**
  - Alice joined A at 8 pm while B was also live → "why A over B?" is a real preference
- Trained BPR and SASRec both ways (the dataset paper's key sampling idea)

---

# Implementation notes

- **Tuning**: BPR (latent size *K*, regularization λ, epochs) and SASRec (epochs) on validation; LR/trees by 3-fold cross-validation over validation queries
- **Scale**: 475M-row full dataset reduced on a remote GPU workstation; BPR/SASRec on GPU
- **Pitfalls hit & fixed**
  - sampled "live" sets leaked the answer → full dataset
  - Jaccard self-similarity duplicated "watched before" → excluded in the ranker
  - lazy `.npz` reads made scoring 10× slower → load once
- Ties broken at random → no model gets a lucky rank

---

<!-- _class: divider -->

# 4 · Evaluation

---

# Results: who finds the right streamer?

![h:560](visuals/results_hit10.png)

---

<!-- _class: small -->

# Results table (test, 44,287 queries)

| Model | Hit@1 | Hit@10 | NDCG@10 | AUC |
|---|---|---|---|---|
| **Boosted trees** | **0.400** | **0.770** | **0.584** | 0.960 |
| **Logistic regression** | 0.398 | 0.765 | 0.580 | 0.960 |
| Jaccard (item-item) | 0.245 | 0.715 | 0.475 | 0.944 |
| Rewatch count | 0.357 | 0.668 | 0.517 | 0.837 |
| SASRec (uniform neg.) | 0.271 | 0.662 | 0.456 | 0.956 |
| BPR (live neg.) | 0.227 | 0.634 | 0.415 | **0.968** |
| Popularity | 0.031 | 0.132 | 0.073 | 0.885 |

- Paired bootstrap, 95% CI, in percentage points (pts): trees − rewatch Hit@1 **+4.3** [4.0, 4.7]; trees − Jaccard Hit@10 **+5.5** [5.2, 5.8]; trees − SASRec Hit@1 **+12.9** [12.5, 13.4]
- Trees vs. LR: Hit@1 +0.2 [−0.1, 0.5] → **not significant**; Hit@10 +0.5 [0.2, 0.7]

---

# Rewatches are easy, discovery is hard

![h:330](visuals/results_rep_new.png)

- 68% of test targets are rewatches: history-based models put ~98% in the top-10 (BPR 78%, SASRec 82%)
- The win is **ordering favorites**: Hit@1 on rewatches **57.6%** (trees) vs. 52.8% (rewatch count)
- New streamers: ~1/3 reach the top-10 for every CF model; trees bet #1 on a favorite

---

# Uniform vs. live negatives

![h:350](visuals/results_negatives.png)

- **BPR**: live negatives better on every metric (Hit@10 +6.3 pts)
- **SASRec**: live negatives better **whole-list** order (AUC) but a **worse top-10**
- Live negatives teach "beat what was actually on"; uniform ones reward the familiar top

---

<!-- _class: small -->

# Which feature groups matter?

![bg right:45% contain](visuals/results_ablation.png)

**Ablation**: refit the boosted trees with one feature group removed

| Removed group | Hit@1 | Hit@10 | Hit@10 new |
|---|---|---|---|
| none | 40.0% | 77.0% | 32.5% |
| − user history | 25.9% (−14.1) | 67.6% | 37.7% |
| − collab. filtering | 39.1% (−0.9) | 69.9% (−7.1) | **9.1%** |
| − live context | 37.9% (−2.2) | 77.1% | 32.1% |

- History decides the **#1 pick**
- CF fills the **rest of the top-10** with new streamers

---

# What logistic regression learned

![h:300](visuals/interp_lr_coef.png)

- **Log-odds** = the model's score before it becomes a probability; +0.7 ≈ doubles the odds
- **Left <1h ago → −1.4** log-odds: "just left" means done for now; 1 day – 2 weeks ≈ +1.6
- **Broadcast age −0.33**: viewers join near the *start* of a stream (go-live alerts?)
- **Training popularity −0.64** *given* live viewers: big-but-not-for-you streamers are the hard negatives

---

# What the boosted trees learned

![h:250](visuals/interp_shap_importance.png) ![h:250](visuals/interp_shap_dependence.png)

- **Watched before**: visits & watch share dominate; recency rises then falls (peak 1–3 days)
- **Never watched**: popularity + Jaccard + BPR decide → two decision processes in one model
- **SHAP** (SHapley Additive exPlanations): how much each feature pushed one score up or down; measured per group because history is rare (3% of rows) but decisive

---

# Validity check: the paper's protocol

| Model (paper's setup, ~800 candidates) | Ours Hit@1 / Hit@10 | LiveRec paper |
|---|---|---|
| Popularity | 0.032 / 0.135 | 0.032 / 0.135 |
| Rewatch (last 16) | 0.374 / 0.556 | 0.370 / 0.535 |

- Same split, queries, and metrics → our pipeline matches theirs
- Our main setting is **harder**: ~10k candidates instead of ~800

---

# Trade-offs & limitations

- **Pool vs. whole list**: pool holds the target 90% of the time → best top-10, but AUC 0.960 < BPR's 0.968
- **Discovery is still hard**: ~2/3 of new-streamer targets miss the top-10
- **Simple vs. complex**: LR is within 0.2 pts Hit@1 of the trees, fully interpretable
- **Limits**: 43 days of 2019 data; 100k sampled users; pointwise loss (a ranking loss such as LambdaMART might help); BPR best at grid edge (*K* = 64)

---

<!-- _class: divider -->

# 5 · Related Work

---

# Where the data comes from: LiveRec

- Rappaz, McAuley & Aberer, **RecSys 2021** (ACM Conference on Recommender Systems): released this dataset
- Model: SASRec + attention over available items + repeat-time embeddings
- Their takeaways, which we built on:
  - **Availability**: sample negatives from live items (+21% relative Hit@1 in their matrix-factorization test)
  - **Repeats**: the rewatch count (REP) alone is a strong baseline; split rewatch / new
  - Daily & weekly return cycles
- Their best: Hit@1 0.41, Hit@10 0.77 (on ~800 sample-live candidates)

---

# Repeat consumption & sequences

- **Anderson et al. (WWW '14)**: repeat choices driven by **recency** + quality
- **Benson et al. (WWW '16)**: repeats with **boredom** → our "<1h ago" dip
- **RepeatNet (Ren et al., AAAI '19)**: explicit *repeat vs. explore* modes
- **BPR** (Rendle '09), **FPMC**, Factorizing Personalized Markov Chains (Rendle '10): implicit feedback, Markov transitions
- **SASRec** (Kang & McAuley '18), **BERT4Rec**, a BERT-style bidirectional Transformer (Sun '19): attention over sequences

---

# Live streaming beyond this dataset

- **Hamilton et al. (CHI '14)**, **Hilvert-Bruce et al. ('18)**: Twitch is social; small channels → community
- **KuaiLive ('25)**, **YTLive ('25)**: newer live datasets; cite LiveRec, stress dynamic availability
- Gap we address: **feature-based rankers** with honest availability vs. deep sequence models

---

# How our results compare

| Finding | LiveRec paper | Ours |
|---|---|---|
| Rewatch baseline is strong | Hit@1 0.370 | 0.357 ✓ agree |
| Live negatives help matrix factorization (BPR) | +21% rel. Hit@1 | +5.1 pts Hit@1 ✓ agree |
| Live negatives help SASRec | Hit@1 0.20 → 0.30 | 0.27 → 0.24 ✗ differs |
| Best Hit@1 | 0.41 (LiveRec, ~800 cand.) | 0.40 (trees, ~10k cand.) |

- Our setting is **13× harder** (true live set), yet a feature-based ranker nearly matches their deep model

---

# Takeaways

1. **Availability must be honest**: sampled "live" sets leak the answer in 31% of queries
2. **History picks #1, similarity fills the top-10**
3. **Simple features + course models beat SASRec** by 13 pts Hit@1
4. **Recency rises then falls**: a viewer who just left is unlikely to return
5. **Live negatives** help BPR clearly; for SASRec it is a trade-off

---

<!-- _class: lead -->

# Thank you

Code: `github.com/stvngo/twitch-recommender` · Notebook: `workbook.html`
