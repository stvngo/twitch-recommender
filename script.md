# Presentation script: Who Will They Watch Next?

Read-along narration for `slides.md`. One heading per slide, in order. Target pace ≈ 150 words/minute,
≈ 20 minutes total. **[Notebook §x]** marks where to point the viewer at `workbook.html`.

---

## 0 · Title

Hi everyone. This project asks a simple question about Twitch: when a viewer opens the site,
which of the streamers that are live *right now* will they watch next? I'll show that the answer
depends on two things that make live streaming different from normal recommendation: what is
available at that moment, and the fact that people mostly come back to streamers they already watch.

## 1 · Roadmap

The talk follows the five graded sections in order: the predictive task, the data and exploratory
analysis, the models, the evaluation, and related work. The notebook, `workbook.html`, uses the
same five section numbers, so you can follow along there; I'll call out the matching section as I go.

## 2 · Section 1 divider: Predictive Task

## 3 · The task

Here is the setup. A viewer arrives at time *t*. At that moment roughly ten thousand streamers are
live. Our job is to rank all of them so the one the viewer actually joins is as close to the top as
possible. The input is the viewer's past viewing and the set of streamers that are live at *t*; the
output is a full ranking, of which a real interface would show the top ten. **[Notebook §1]**

## 4 · Why live streaming is different

Two things make this harder than recommending movies. First, *dynamic availability*: you can only
watch a streamer while they are live. So in the data, "didn't watch streamer X" might just mean X
was offline, which is not a preference at all, and the set of candidates changes every ten minutes.
Second, *repeat consumption*: about two thirds of the time, the next stream is a streamer the viewer
has already watched. Unlike a movie, the content is new each broadcast, so rewatching is normal.
A good model has to balance favorites against discovering someone new.

## 5 · How we evaluate

We use the same time-based split as the paper that released the data. Everything before the last
500 ten-minute steps is training; the next 250 steps, about 1.7 days, are validation; the final
250 steps are the test set. For each user, the query is their last watch inside the window, and
everything they did before that moment is their history. Splitting by time means we never train
on the future.

Each model ranks all live streamers, and we record where the true streamer landed. Hit@1 asks
whether our top pick was right. Hit@10 asks whether it was in the ten we would show. NDCG@10 also
rewards putting it near the top of those ten. And AUC asks what fraction of the other live
streamers we ranked below it; it judges the whole list, and it is exactly the quantity BPR
optimizes, which ties it to the course. We also report every metric separately for rewatches
and for new streamers, because those are very different problems. **[Notebook §1.2]**

## 6 · Why not Precision@k, Recall@k, or balanced error rate?

We considered other metrics and decided against them. Since each query has exactly one correct
streamer, Recall at k is identical to Hit at k, and Precision at k is just Hit at k divided by k,
so it ranks models in exactly the same order and adds no information. Balanced error rate is a
classification metric that needs a yes/no threshold; our product is a ranked list, so there is no
natural threshold to pick. AUC already covers the whole list, and Hit and NDCG cover the top.

## 7 · Baselines

All of our baselines come from the course. Random is the floor. Popularity and live viewer count
ask "how big is this streamer?" Rewatch count and recency use only the user's own history. Jaccard
similarity is item-to-item collaborative filtering: streamers that share viewers with what you watch.
The Markov chain asks what usually follows the streamer you watched last. BPR matrix factorization
learns latent tastes from implicit feedback. And SASRec, a self-attention sequence model from
McAuley's group, is our deep comparison point, trained on a GPU. **[Notebook §1.3]**

## 8 · Is a result valid?

How do we know a result is real? Features only use information from before the prediction time,
and every base model is fit on the training window only. Which streamers count as live comes from
the full crawl, not our sample. I'll show in a minute why that matters. All tuning happens on
validation, and the test set is used once. We report 95% bootstrap confidence intervals, and a
paired bootstrap when we compare two models on the same queries. Finally, as a sanity check, we
re-ran two simple baselines under the original paper's protocol to confirm we reproduce their numbers.

## 9 · Section 2 divider: Data & Exploratory Analysis

## 10 · The dataset

The data comes from Rappaz, McAuley and Aberer at RecSys 2021. They crawled Twitch every ten minutes
for forty-three days, recording every live stream and every logged-in user sitting in its chat.
They released a full version with 15.5 million users and a benchmark version with 100,000 sampled
users. We model the 100k benchmark, which has 162,000 streamers and three million interactions.
Each row is a user, a stream id, a streamer, and the first and last ten-minute step they were seen.
**[Notebook §2.1]**

## 11 · Preprocessing

We encode users and streamers as integers and measure time in ten-minute steps, 6,148 in total.
The key step is deciding who is live at each moment. We downloaded the 6.9-gigabyte full crawl to a
remote workstation and reduced it to two small tables: when each broadcast started and ended, and
how many viewers each streamer had at each step. From those we get, for every step, the set of
live streamers and their viewer counts one step earlier, before our user joined. That gives 47,000
validation and 44,000 test queries. Two checks passed: every broadcast in the sample exists in the
full crawl, and every target streamer is live at its query time. **[Notebook §2.2]**

## 12 · The sample hides most live streamers

This is the most important data decision. The orange line is how many streamers look live if you
only use the 100k sample: about 730. The blue line is the truth from the full crawl: about 9,600.
Worse, in 31% of test queries the target streamer appears live *only because our own user is in
the chat*. So any feature like "how many other people are watching" would point straight at the
answer. The affected streamers aren't new; they're established small channels with loyal viewers,
and 59% of those cases are rewatches. Dropping them would bias us toward big streamers, so instead
we take availability from the full crawl. **[Notebook §2.3]**

## 13 · Watch time is extremely skewed

Watch time is extremely concentrated. The top one percent of streamers get 61% of all watch time,
and almost three quarters of streamers have fewer than five interactions. So popularity is a real
signal, and collaborative filtering will struggle on the long tail where there is little data.

## 14 · Audiences form communities

This map places the top ten percent of streamers so that streamers sharing viewers sit close
together; dot size is watch time. We get from the SVD latent factors, the same idea as in class,
to two dimensions with t-SNE. The audience splits into separate islands: a big English variety and
Fortnite cluster, esports channels, and outer islands that are likely language or game communities.
That structure is why item-to-item similarity helps: your next streamer is probably on your island.

## 15 · Even the biggest streamers go offline

Here are the ten biggest streamers' daily watch hours from the full crawl. Even they have days at
zero, and some, like riotgames, spike with events. So a streamer's overall popularity doesn't tell
you whether you can watch them right now; popularity has to be conditioned on being live.

## 16 · The live set changes every hour

The number of live streamers swings between about 5,600 and 15,000 every day. The candidate set
is never the same twice, which is why we always rank only the streamers live at the query time.

## 17 · Viewers return on a daily cycle

This is the time until a viewer returns to the same streamer. There are clear peaks at one, two,
three days, and so on. We guessed this meant viewers have a time-of-day habit, and tested a
"same hour as usual" feature. Once you know how often someone watched a streamer, it added nothing.
The peaks come from streamers keeping fixed schedules, which the live set already captures.
That's a hypothesis we tested and dropped. **[Notebook §2.4]**

## 18 · Recent, frequent favorites get rewatched

This plot directly shaped our features. On the right, the chance of rewatching a live favorite rises
steadily with how many times you've watched it, from 6% after one visit to 59% after twenty. So we
use the log of the visit count. On the left, recency is not monotonic: if you left less than an hour
ago, you're unlikely to come back right away. You're probably done for now. The chance peaks at
one to three days and then fades. A single linear term can't capture a rise and fall, so logistic
regression gets recency as day-sized buckets, and the boosted trees get raw hours.

## 19 · Section 3 divider: Modeling

## 20 · Formulation

Formally: the input is the user, the time, the user's history before that time, and the live set.
The output is a score for every live streamer, which we sort. The training signal is implicit
feedback: the streamer the user actually joined is the positive. What gets optimized depends on
the model: BPR pushes a positive above a sampled negative, SASRec predicts the next item with
cross-entropy, and our rerankers minimize log-loss on query-candidate pairs. **[Notebook §3.1]**

## 21 · Two-stage design

Scoring ten thousand streamers with a learned model for ninety-one thousand queries is wasteful, so
we use two stages, like the top-k pre-ranking in the LiveRec paper. Stage one builds a cheap pool
per query: every past streamer that is live now, plus the top fifty by BPR, live viewers, Jaccard,
and the Markov chain. That's about 141 candidates, and it contains the true streamer 90% of the
time. Stage two reranks the pool with logistic regression or boosted trees. Streamers outside the
pool follow, ordered by live viewers, so the metrics still cover the full live set. **[Notebook §3.2]**

## 22 · Features

Every feature traces back to an exploratory finding. History features cover favorites and the
recency curve. Collaborative filtering features cover the community structure: the BPR score, the
Markov probability, and Jaccard similarity to the user's *other* recent streamers. We exclude a
streamer's similarity to itself here, so this feature means "similar to what you watch" and doesn't
duplicate "you watched this." Live context covers skew and availability: viewers one step ago,
training popularity, and how long the broadcast has been running. **[Notebook §3.3]**

## 23 · Models compared

Each model has a trade-off. Logistic regression is fast and every weight is readable, but it can't
capture interactions. Boosted trees capture interactions and rise-and-fall shapes but are less
transparent, so we use SHAP to explain them. BPR learns tastes from all users but ignores time
and order. SASRec reads the whole sequence but needs a GPU, is hard to interpret, and doesn't know
what's live. We skipped random forests, which are the same family as boosted trees but usually weaker,
and deep feature-interaction models, which shine with huge sparse inputs, not our dozen dense features.

## 24 · Negatives: uniform vs. live

Implicit feedback needs negatives, streamers the user didn't pick. The standard choice samples them
uniformly from the whole catalogue. But a random streamer is usually offline, so the model partly
learns "is this streamer ever on?" instead of a preference. Sampling negatives from streamers that
were live at the same moment means the user really could have picked them. We trained both BPR and
SASRec both ways; this is the key sampling idea from the LiveRec paper. **[Notebook §3.4]**

## 25 · Implementation notes

BPR's dimension, regularization and epochs, and SASRec's epochs, were tuned on validation; the
rerankers used three-fold cross-validation over validation queries. The 475-million-row crawl was
reduced on a remote GPU workstation, where BPR and SASRec also trained. We hit three pitfalls worth
mentioning: the sampled live sets leaked the answer, which we fixed with the full crawl; Jaccard's
self-similarity duplicated "watched before," which we fixed by excluding it in the ranker; and a
lazy file read made scoring ten times slower. Ties are always broken at random, so no model
gets a lucky rank by accident. **[Notebook §3.5]**

## 26 · Section 4 divider: Evaluation

## 27 · Results: who finds the right streamer?

RESULTS_SCRIPT

## 28 · Results table

TABLE_SCRIPT

## 29 · Rewatches are easy, discovery is hard

REPNEW_SCRIPT

## 30 · Live negatives help

NEG_SCRIPT

## 31 · Which feature groups matter?

ABLATION_SCRIPT

## 32 · What logistic regression learned

LR_SCRIPT

## 33 · What the boosted trees learned

SHAP_SCRIPT

## 34 · Validity check: the paper's protocol

As a sanity check, we re-ran popularity and the last-sixteen rewatch count exactly as the paper
does, with live sets taken from the sample, about 800 candidates. Popularity matches their table to
the third decimal, and rewatch count is within about two points; the small gap comes from random
tie-breaking and from our dropping users with no history. So our split, queries and metrics agree
with theirs, and our main setting, with ten thousand true candidates, is simply harder.
**[Notebook §4.5]**

## 35 · Trade-offs & limitations

TRADEOFF_SCRIPT

## 36 · Section 5 divider: Related Work

## 37 · Where the data comes from: LiveRec

The dataset comes from the LiveRec paper at RecSys 2021. Their model is SASRec plus attention over
the currently available items plus embeddings for how long ago you last watched a streamer. We
built on their takeaways: sample negatives from live items, which gave them a 21% relative gain in
a preliminary matrix-factorization experiment; treat the rewatch baseline seriously and report
rewatch and new separately; and expect daily and weekly return cycles. Their best model reaches
Hit@1 0.41 and Hit@10 0.77, but on about 800 sample-live candidates instead of our ten thousand.

## 38 · Repeat consumption & sequences

Repeat consumption has its own literature. Anderson and colleagues at WWW 2014 found that repeat
choices are driven by recency and quality. Benson, Kumar and Tomkins at WWW 2016 modeled repeats with
boredom, which matches our finding that people who just left rarely come right back. RepeatNet, at
AAAI 2019, explicitly switches between a repeat mode and an explore mode, much like our split. On
the sequential side, BPR and FPMC from Rendle introduced the implicit-feedback ranking loss and
Markov transitions we use, and SASRec and BERT4Rec brought attention to sequences.

## 39 · Live streaming beyond this dataset

On the social side, Hamilton and colleagues at CHI 2014 and Hilvert-Bruce and colleagues in 2018
found that Twitch viewing is social, and that viewers of small channels are driven by community,
which matches our map and our loyal small-streamer cases. Newer datasets, KuaiLive and YTLive from
2025, cite LiveRec and again stress dynamic availability. The gap we address is a careful comparison
of simple feature-based rankers against deep sequence models, with honest availability.

## 40 · How our results compare

COMPARE_SCRIPT

## 41 · Takeaways

TAKEAWAYS_SCRIPT

## 42 · Thank you

Thanks for watching. The code is on GitHub at stvngo/twitch-recommender, and every number in this
talk is reproduced in the notebook.
