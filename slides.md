---
title: "Who Will They Watch Next?"
sub_title: "Ranking live Twitch streamers under dynamic availability"
author: "CSE 158 · Assignment 2"
theme:
  path: presenterm-main/themes/dracula.yaml
  override:
    code:
      theme_name: Dracula        # presenterm's built-in Dracula highlighting
    palette:
      classes:                   # used by <span class="..."> in the slides (Dracula colors)
        term:
          foreground: "8be9fd"
        good:
          foreground: "50fa7b"
        bad:
          foreground: "ff5555"
options:
  implicit_slide_ends: true      # a "Title\n=====" heading starts a new slide
  end_slide_shorthand: true      # a bare "---" line ends a slide
  list_item_newlines: 2
---

Roadmap
=======

1. <span class="term">**Predictive task**</span>: what we predict, how we evaluate, baselines
2. <span class="term">**Data & EDA**</span>: Twitch crawl, preprocessing, what the data says
3. <span class="term">**Modeling**</span>: two-stage ranker, features, models compared
4. <span class="term">**Evaluation**</span>: results, significance, ablations, interpretation
5. <span class="term">**Related work**</span>: LiveRec and how our findings compare

Notebook: `workbook.html` follows the same five sections.

---

<!-- new_lines: 6 -->
<!-- alignment: center -->

**<span class="term">1 · Predictive Task</span>**

The task
========

- A Twitch viewer opens the site at time **t**. ~10,000 streamers are live.
- **Predict which live streamer they will watch next.**
- Input: the user's past viewing + what is live at **t**
- Output: a <span class="term">ranking</span> of every live streamer (top-10 shown)

```
user u, time t  ──►  score every streamer live at t  ──►  top-10 list
```

Why live streaming is different
===============================

<!-- column_layout: [1, 1] -->
<!-- column: 0 -->

**<span class="term">Dynamic availability</span>**

- Only streamers *live at t* can be watched
- "Didn't watch X" may just mean X was offline
- Candidate set changes every 10 minutes

<!-- column: 1 -->

**<span class="term">Repeat consumption</span>**

- 65–68% of next streams are a **rewatch**
- Content is new every broadcast
- Must balance favorites vs. discovery

<!-- reset_layout -->

How we evaluate
===============

- **Temporal split** (same as LiveRec): train → validation (≈1.7 days) → test (last ≈1.7 days)
- **Query** = a user's last watch in the window; history = everything before **t**
- Rank **all** live streamers (~10k) → position of the true one

| Metric | Question it answers |
|---|---|
| **Hit@1** | Is our #1 pick right? |
| **Hit@10** | Is it in the top-10 we'd show? |
| **NDCG@10** | Is it *near the top* of the 10? |
| **AUC** | Is it above most live streamers? (BPR's objective) |

- Every metric split into **rewatch** vs **new** streamer

Why not Precision@k, Recall@k, BER?
===================================

- One correct streamer per query:
    - **Recall@k = Hit@k**
    - **Precision@k = Hit@k / k** → same ranking of models, no new info
- **Balanced error rate** needs a yes/no threshold
    - Our output is a ranked list; the user sees the top-k, not a threshold
- AUC covers the whole list; Hit/NDCG cover the top

Baselines (all from class)
==========================

| Baseline | Signal | Course topic |
|---|---|---|
| Random | none | floor |
| Popularity / Live viewers | how big the streamer is | popularity |
| Rewatch count / Recency | user's own history | repeat consumption |
| Jaccard (item-item) | similar to what you watch | similarity-based recs |
| Markov chain | what usually follows your last stream | temporal / sequential |
| BPR-MF | latent factors from implicit feedback | one-class recs |
| SASRec | self-attention over the sequence | sequential (deep) |

Is a result valid?
==================

- **No future leakage**: features use only data before **t**; base models fit on train only
- **Honest availability**: who is live comes from the **full crawl**, not our sample
- **Tuning on validation only**; test used once
- **95% bootstrap CIs** + **paired bootstrap** for model differences
- **Sanity check**: reproduce LiveRec's POP/REP numbers under their protocol

---

<!-- new_lines: 6 -->
<!-- alignment: center -->

**<span class="term">2 · Data & Exploratory Analysis</span>**

The dataset
===========

- **Twitch crawl** (Rappaz, McAuley & Aberer, RecSys 2021)
- Every **10 minutes for 43 days**: all live streams + every logged-in user in chat
- Two versions:

| | Benchmark (ours) | Full crawl |
|---|---|---|
| Users | 100k (sampled) | 15.5M |
| Streamers | 162.6k | 465k |
| Interactions | 3.05M | 475M |

- Row = (user, stream id, streamer, start step, stop step)

Preprocessing
=============

- Encode users/streamers; time in **10-min steps** (6,148 total)
- **Who is live at t**: broadcast spans from the **full crawl** (6.9 GB → 2 small tables on a GPU box)
- **Viewers at t−1**: real audience size, before our user joined
- **Queries**: 47k validation + 44k test (users with ≥ 1 past watch)
- Checks: 100% of sample broadcasts found in full crawl; 100% of targets live

The sample hides most live streamers
====================================

![image:w:80%](visuals/eda_live_sets.png)

- 31% of test targets look "live" **only because our user is watching**
- → leaks the answer; fixed by using the full crawl

Watch time is extremely skewed
==============================

![image:w:70%](visuals/eda_long_tail.png)

- Top 1% of streamers → **61%** of watch time; 73% have < 5 interactions
- → popularity is a real signal; CF is weak for niche streamers

Audiences form communities
==========================

![image:w:62%](visuals/eda_popular_map.png)

Even the biggest streamers go offline
=====================================

![image:w:100%](visuals/eda_top10_daily.png)

- Off days and event spikes → popularity must be **conditioned on being live**

The live set changes every hour
===============================

![image:w:90%](visuals/eda_daily_cycle.png)

- 5.6k – 15.3k live streamers (avg ≈ 10k); peak ≈ 1.9× trough

Viewers return on a daily cycle
===============================

![image:w:90%](visuals/eda_return_gap.png)

- Peaks at 1, 2, 3 … days → streamers keep **schedules**
- Tested a "same time of day" feature: <span class="bad">no gain</span> once visit count is known

Recent, frequent favorites get rewatched
========================================

![image:w:90%](visuals/eda_favorites.png)

- Visits: **monotonic** → log(count)
- Recency: **rises then falls** (<1h ago = "just left") → day buckets / trees

---

<!-- new_lines: 6 -->
<!-- alignment: center -->

**<span class="term">3 · Modeling</span>**

Formulation
===========

- **Input**: user u, time t, u's history before t, the live set L(t)
- **Output**: a score for every streamer in L(t); sort descending
- **Training signal** (implicit feedback): the streamer u actually joined = positive
- What is optimized:

| Model | Objective |
|---|---|
| BPR-MF | pairwise: positive above a sampled negative |
| SASRec | next-item binary cross-entropy |
| LR / Boosted trees | pointwise log-loss on (query, candidate) rows |

Two-stage design
================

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

Features (each motivated by EDA)
================================

| Group | Features | Why |
|---|---|---|
| **History** | log visits, share of watch time, hours since last watch, never-watched | favorites, recency curve |
| **Collab. filtering** | BPR score, Jaccard to *other* recent streamers, Markov prob. | communities map |
| **Live context** | log viewers (t−1), log train popularity, broadcast age | skew, availability |

- No time-of-day feature: EDA showed no gain
- LR gets recency as **day buckets** (non-monotonic); trees get raw hours

Models compared
===============

| | Strength | Weakness |
|---|---|---|
| **Logistic regression** | fast, every weight readable | linear: no interactions |
| **Boosted trees** | interactions, non-monotonic shapes | less transparent (→ SHAP) |
| **BPR-MF** | learns tastes from all users | no time, no sequence |
| **SASRec** | reads the whole sequence | needs a GPU; opaque; ignores availability at t |

- Skipped random forests (same family, weaker) and deep interaction models (few dense features)

Negatives: uniform vs. live
===========================

- Implicit feedback needs **negatives**: streamers the user did *not* pick
- **Uniform**: any streamer in the catalogue
    - often offline → the model learns "is this streamer ever on?"
- **Live**: a streamer that was live at the same moment
    - the user *could* have picked it → a real preference signal
- Trained BPR and SASRec both ways (LiveRec's key sampling idea)

Implementation notes
====================

- **Tuning**: BPR (K, λ, epochs) and SASRec (epochs) on validation; LR/trees by 3-fold CV over validation queries
- **Scale**: 475M-row crawl reduced on a remote GPU workstation; BPR/SASRec on GPU
- **Pitfalls hit & fixed**
    - sampled "live" sets leaked the answer → full crawl
    - Jaccard self-similarity duplicated "watched before" → excluded in the ranker
    - lazy `.npz` reads made scoring 10× slower → load once
- Ties broken at random → no model gets a lucky rank

---

<!-- new_lines: 6 -->
<!-- alignment: center -->

**<span class="term">4 · Evaluation</span>**

Results: who finds the right streamer?
======================================

![image:w:80%](visuals/results_hit10.png)

Results table (test, 44,287 queries)
====================================

| Model | Hit@1 | Hit@10 | NDCG@10 | AUC |
|---|---|---|---|---|
| **Boosted trees** | **0.400** | **0.770** | **0.584** | 0.960 |
| **Logistic regression** | 0.398 | 0.765 | 0.580 | 0.960 |
| Jaccard (item-item) | 0.245 | 0.715 | 0.475 | 0.944 |
| Rewatch count | 0.357 | 0.668 | 0.517 | 0.837 |
| SASRec (uniform neg.) | 0.271 | 0.662 | 0.456 | 0.956 |
| BPR (live neg.) | 0.227 | 0.634 | 0.415 | **0.968** |
| Popularity | 0.031 | 0.132 | 0.073 | 0.885 |

- Paired bootstrap, 95% CI: trees − rewatch Hit@1 **+4.3 pts** [4.0, 4.7]; trees − Jaccard Hit@10 **+5.5** [5.2, 5.8]; trees − SASRec Hit@1 **+12.9** [12.5, 13.4]
- Trees vs. LR: Hit@1 +0.2 [−0.1, 0.5] → <span class="bad">not significant</span>; Hit@10 +0.5 [0.2, 0.7]

Rewatches are easy, discovery is hard
=====================================

![image:w:75%](visuals/results_rep_new.png)

- 68% of test targets are rewatches: history-based models put ~98% in the top-10 (BPR 78%, SASRec 82%)
- The win is **ordering favorites**: Hit@1 on rewatches **57.6%** (trees) vs. 52.8% (rewatch count)
- New streamers: ~1/3 reach the top-10 for every CF model; trees bet #1 on a favorite

Uniform vs. live negatives
==========================

![image:w:85%](visuals/results_negatives.png)

- **BPR**: live negatives better on every metric (Hit@10 +6.3 pts)
- **SASRec**: live negatives better **whole-list** order (AUC) but <span class="bad">worse top-10</span>
- Live negatives teach "beat what was actually on"; uniform ones reward the familiar top

Which feature groups matter?
============================

![image:w:80%](visuals/results_ablation.png)

| Removed group | Hit@1 | Hit@10 | Hit@10 new |
|---|---|---|---|
| none | 40.0% | 77.0% | 32.5% |
| − user history | 25.9% (−14.1) | 67.6% | 37.7% |
| − collab. filtering | 39.1% (−0.9) | 69.9% (−7.1) | **9.1%** |
| − live context | 37.9% (−2.2) | 77.1% | 32.1% |

- History decides the **#1 pick**; CF fills the **rest of the top-10** with new streamers

What logistic regression learned
================================

![image:w:100%](visuals/interp_lr_coef.png)

- **Left <1h ago → −1.4** log-odds: "just left" means done for now; 1 day – 2 weeks ≈ +1.6
- **Broadcast age −0.33**: viewers join near the *start* of a stream (go-live alerts?)
- **Training popularity −0.64** *given* live viewers: big-but-not-for-you streamers are the hard negatives

What the boosted trees learned
==============================

<!-- column_layout: [1, 1] -->
<!-- column: 0 -->

![image](visuals/interp_shap_importance.png)

<!-- column: 1 -->

![image](visuals/interp_shap_dependence.png)

<!-- reset_layout -->

- **Watched before**: visits & watch share dominate; recency rises then falls (peak 1–3 days)
- **Never watched**: popularity + Jaccard + BPR decide: two decision processes in one model
- SHAP measured separately per group: history is rare (3% of rows) but decisive

Validity check: the paper's protocol
====================================

| Model (paper's setup, ~800 candidates) | Ours H@1 / H@10 | LiveRec paper |
|---|---|---|
| Popularity | 0.032 / 0.135 | 0.032 / 0.135 |
| Rewatch (last 16) | 0.374 / 0.556 | 0.370 / 0.535 |

- Same split, queries, and metrics → our pipeline matches theirs
- Our main setting is **harder**: ~10k candidates instead of ~800

Trade-offs & limitations
========================

- **Pool vs. whole list**: pool holds the target 90% of the time → best top-10, but AUC 0.960 < BPR's 0.968
- **Discovery is still hard**: ~2/3 of new-streamer targets miss the top-10
- **Simple vs. complex**: LR is within 0.2 pts Hit@1 of the trees, fully interpretable
- **Limits**: 43 days of 2019 data; 100k sampled users; pointwise loss (no listwise LambdaMART); BPR best at grid edge (K = 64)

---

<!-- new_lines: 6 -->
<!-- alignment: center -->

**<span class="term">5 · Related Work</span>**

Where the data comes from: LiveRec
==================================

- Rappaz, McAuley & Aberer, **RecSys 2021**: released this dataset
- Model: SASRec + attention over available items + repeat-time embeddings
- Their takeaways, which we built on:
    - **Availability**: sample negatives from live items (+21% relative Hit@1 in their MF test)
    - **Repeats**: REP alone is a strong baseline; split rep / new
    - Daily & weekly return cycles
- Their best: Hit@1 0.41, Hit@10 0.77 (on ~800 sample-live candidates)

Repeat consumption & sequences
==============================

- **Anderson et al. (WWW '14)**: repeat choices driven by **recency** + quality
- **Benson et al. (WWW '16)**: repeats with **boredom** → our "<1h ago" dip
- **RepeatNet (Ren et al., AAAI '19)**: explicit *repeat vs. explore* modes
- **BPR** (Rendle '09), **FPMC** (Rendle '10): implicit feedback, Markov transitions
- **SASRec** (Kang & McAuley '18), **BERT4Rec** (Sun '19): attention over sequences

Live streaming beyond this dataset
==================================

- **Hamilton et al. (CHI '14)**, **Hilvert-Bruce et al. ('18)**: Twitch is social; small channels → community
- **KuaiLive ('25)**, **YTLive ('25)**: newer live datasets; cite LiveRec, stress dynamic availability
- Gap we address: **feature-based rankers** with honest availability vs. deep sequence models

How our results compare
=======================

| Finding | LiveRec paper | Ours |
|---|---|---|
| Rewatch baseline is strong | H@1 0.370 | <span class="good">0.357 (agree)</span> |
| Live negatives help MF/BPR | +21% rel. Hit@1 | <span class="good">+5.1 pts Hit@1 (agree)</span> |
| Live negatives help SASRec | 0.20 → 0.30 H@1 | <span class="bad">0.27 → 0.24 (differs)</span> |
| Best Hit@1 | 0.41 (LiveRec, ~800 cand.) | 0.40 (trees, ~10k cand.) |

- Our setting is **13× harder** (true live set), yet a feature-based ranker nearly matches their deep model

Takeaways
=========

1. **Availability must be honest**: sampled "live" sets leak the answer in 31% of queries
2. **History picks #1, similarity fills the top-10**
3. **Simple features + course models beat SASRec** by 13 pts Hit@1
4. **Recency rises then falls**: a viewer who just left is unlikely to return
5. **Live negatives** help BPR clearly; for SASRec it is a trade-off

---

<!-- new_lines: 8 -->
<!-- alignment: center -->

**Thank you**

Code: `github.com/stvngo/twitch-recommender` · Notebook: `workbook.html`
