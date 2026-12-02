---
title: "**Who Will They Watch Next?**"
sub_title: "Ranking live Twitch streamers under dynamic availability"
author: "CSE 158 · Assignment 2"
theme:
  path: themes/theme.yaml
  override:
    footer:
      style: template
      right: "{current_slide} / {total_slides}"
options:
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

RESULTS_TABLE

Rewatches are easy, discovery is hard
=====================================

![image:w:90%](visuals/results_rep_new.png)

REP_NEW_NOTE

Live negatives help
===================

![image:w:85%](visuals/results_negatives.png)

NEG_NOTE

Which feature groups matter?
============================

![image:w:80%](visuals/results_ablation.png)

ABLATION_NOTE

What logistic regression learned
================================

![image:w:100%](visuals/interp_lr_coef.png)

LR_NOTE

What the boosted trees learned
==============================

<!-- column_layout: [1, 1] -->
<!-- column: 0 -->

![image](visuals/interp_shap_importance.png)

<!-- column: 1 -->

![image](visuals/interp_shap_dependence.png)

<!-- reset_layout -->

SHAP_NOTE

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

TRADEOFFS

---

<!-- new_lines: 6 -->
<!-- alignment: center -->

**<span class="term">5 · Related Work</span>**

Where the data comes from: LiveRec
==================================

- Rappaz, McAuley & Aberer, **RecSys 2021**: released this dataset
- Model: SASRec + attention over available items + repeat-time embeddings
- Their takeaways, which we built on:
    - **Availability**: sample negatives from live items (+21% Hit@1)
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

COMPARE

Takeaways
=========

TAKEAWAYS

---

<!-- new_lines: 8 -->
<!-- alignment: center -->

**Thank you**

Code: `github.com/stvngo/twitch-recommender` · Notebook: `workbook.html`
