# Presentation script: Who Will They Watch Next?

Read-along narration for `slides.md`. One heading per slide; the number matches the slide footer. ≈ 2,700 words:
~18 minutes of speech at 150 words/minute, ~20 minutes with pauses at figures. **[Notebook §x]** marks where to point the viewer at `workbook.html`.

---

## 1 · Title

Hi everyone. This project asks a simple question about Twitch: when a viewer opens the site, which of
the streamers live *right now* will they watch next? The answer depends on two things that make live
streaming different: what is available at that moment, and people's habit of coming back to streamers
they already watch.

## 2 · Roadmap

The talk follows the five graded sections in order: task, data and exploratory analysis, modeling,
evaluation, and related work. The notebook, `workbook.html`, uses the same section numbers, and I'll
point to the matching section as I go.

## 3 · Section 1 divider: Predictive Task

## 4 · The task

A viewer arrives at time *t*, and roughly ten thousand streamers are live. We rank all of them so the
one the viewer actually joins is as close to the top as possible. The input is the viewer's past viewing
and the set of streamers live at *t*; the output is a full ranking, of which an interface would show the
top ten. **[Notebook §1]**

## 5 · Why live streaming is different

Two things make this harder than recommending movies. First, *dynamic availability*: you can only watch
a streamer while they're live, so "didn't watch X" may just mean X was offline, and the candidate set
changes every ten minutes. Second, *repeat consumption*: about two thirds of the time, the next stream is
a streamer the viewer already watches. A good model has to balance favorites against discovery.

## 6 · How we evaluate

We use the same time-based split as the paper that released the data: training, then about 1.7 days of
validation, then the last 1.7 days as test. For each user, the query is their last watch in the window,
and their history is everything before it, so we never train on the future.

Each model ranks all live streamers, and we record where the true one landed. Hit@1: was our top pick
right? Hit@10: was it in the ten we'd show? NDCG@10 also rewards placing it near the top of those ten.
AUC is the fraction of other live streamers ranked below it; it judges the whole list and is exactly
what BPR optimizes. Every metric is also split into rewatches and new streamers. **[Notebook §1.2]**

## 7 · Why not Precision@k, Recall@k, or balanced error rate?

With exactly one correct streamer per query, Recall at k equals Hit at k, and Precision at k is Hit at
k divided by k, which ranks models in the same order. Balanced error rate needs a yes/no threshold, but
our output is a ranked list. AUC covers the whole list; Hit and NDCG cover the top.

## 8 · Baselines

All baselines come from the course. Random is the floor. Popularity and live viewers ask "how big is
this streamer?" Rewatch count and recency use only the user's history. Jaccard similarity is
item-to-item collaborative filtering. The Markov chain asks what usually follows your last streamer.
BPR learns latent tastes from implicit feedback. And SASRec, a self-attention sequence model, is our deep
comparison point, trained on a GPU. **[Notebook §1.3]**

## 9 · Is a result valid?

Features only use information from before the prediction time, and base models are fit on the training
window only. Who is live comes from the full crawl, not our sample; I'll show why in a minute. Tuning
uses validation only, and the test set is used once. We report 95% bootstrap intervals and a paired
bootstrap for model differences. And as a sanity check, we reproduce two of the paper's baseline numbers
under their own protocol.

## 10 · Section 2 divider: Data & Exploratory Analysis

## 11 · The dataset

The data comes from Rappaz, McAuley and Aberer, RecSys 2021. They crawled Twitch every ten minutes for
43 days, recording every live stream and every logged-in user in its chat. There's a full version with
15.5 million users and a 100,000-user benchmark, which we model: 162,000 streamers and three million
interactions. Each row is a user, a stream, a streamer, and the first and last step they were seen.
**[Notebook §2.1]**

## 12 · Preprocessing

Time is measured in ten-minute steps, 6,148 in total. The key step is deciding who is live. We reduced
the 6.9-gigabyte full crawl on a remote workstation to two small tables: broadcast start and end times,
and viewer counts per step. That gives, for every step, the live set and each streamer's viewers one step
earlier, before our user joined. We end up with 47,000 validation and 44,000 test queries, and every
target is live at its query time. **[Notebook §2.2]**

## 13 · The sample hides most live streamers

This is the most important data decision. Using only the 100k sample, about 730 streamers look live,
the orange line; the full crawl shows about 9,600. Worse, in 31% of test queries the target looks live
*only because our own user is in the chat*, so any "how many others are watching" feature would point
straight at the answer. These are established small channels with loyal viewers, not new ones, so rather
than drop them, we take availability from the full crawl. **[Notebook §2.3]**

## 14 · Watch time is extremely skewed

The top one percent of streamers get 61% of watch time, and nearly three quarters of streamers have
fewer than five interactions. Popularity is a real signal, and collaborative filtering will struggle on
the long tail.

## 15 · Audiences form communities

This map places the top ten percent of streamers so that streamers sharing viewers sit together; dot
size is watch time. We compress each streamer's viewers with SVD, as in class, then lay that out with
t-SNE. The audience splits into islands: a big English variety and Fortnite cluster, esports channels,
and outer islands that are likely language or game communities. Your next streamer is probably on your
island, which is why item-to-item similarity helps.

## 16 · Even the biggest streamers go offline

These are the ten biggest streamers' daily watch hours. Even they have days at zero, and riotgames
spikes with events. Overall popularity doesn't tell you who you can watch right now.

## 17 · The live set changes every hour

The number of live streamers swings between about 5,600 and 15,000 every day, so we always rank only the
streamers live at the query time.

## 18 · Viewers return on a daily cycle

Returns to the same streamer peak at one, two, three days, and so on. We tested a "same hour as usual"
feature, and once you know how often someone watched a streamer, it added nothing. The peaks come from
streamers' fixed schedules, which the live set already captures. That's a hypothesis we tested and
dropped. **[Notebook §2.4]**

## 19 · Recent, frequent favorites get rewatched

This plot shaped our features. On the right, the chance of rewatching a live favorite rises steadily
with visits, from 6% to 59%, so we use log visit count. On the left, recency is not monotonic: if you
left less than an hour ago, you're unlikely to return right away; the chance peaks at one to three days,
then fades. A single linear term can't capture that, so logistic regression gets day-sized buckets and
the boosted trees get raw hours.

## 20 · Section 3 divider: Modeling

## 21 · Formulation

The input is the user, the time, their history, and the live set; the output is a score for every live
streamer, which we sort. The positive is the streamer the user actually joined. BPR pushes a positive
above a sampled negative, SASRec predicts the next item with cross-entropy, and our rerankers minimize
log-loss on query–candidate pairs. **[Notebook §3.1]**

## 22 · Two-stage design

Scoring ten thousand streamers with a learned model for 91,000 queries is wasteful, so, like LiveRec's
top-k pre-ranking, we use two stages. Stage one builds a cheap pool: every past streamer that's live,
plus the top fifty by BPR, live viewers, Jaccard and Markov. That's about 141 candidates, and it contains
the true streamer 90% of the time. Stage two reranks the pool with logistic regression or boosted trees,
and streamers outside it follow by live viewers, so metrics still cover the full live set.
**[Notebook §3.2]**

## 23 · Features

Every feature traces back to the exploratory analysis. History features cover favorites and the recency
curve. Collaborative filtering covers the community structure: BPR, Markov, and Jaccard similarity to the
user's *other* recent streamers. We exclude self-similarity so this means "similar to what you watch",
not "you watched this". Live context covers skew and availability: recent viewers, training popularity,
and broadcast age. **[Notebook §3.3]**

## 24 · Models compared

Logistic regression is fast and readable but can't capture interactions. Boosted trees capture
interactions and rise-and-fall shapes but need SHAP to explain. BPR learns tastes from everyone but
ignores time and order. SASRec reads the whole sequence but needs a GPU and doesn't know what's live.
We skipped random forests, a weaker member of the tree family, and deep interaction models, which suit
huge sparse inputs rather than our ten dense features.

## 25 · Negatives: uniform vs. live

Implicit feedback needs negatives. Uniform sampling picks any streamer, but most are offline, so the model
partly learns "is this streamer ever on?" Sampling from streamers live at the same moment gives real
alternatives the user could have picked. We trained BPR and SASRec both ways; this is LiveRec's key
sampling idea. **[Notebook §3.4]**

## 26 · Implementation notes

BPR and SASRec were tuned on validation; the rerankers used three-fold cross-validation over validation
queries. The crawl reduction and the GPU models ran on a remote workstation. Three pitfalls we hit and
fixed: sampled live sets leaked the answer; Jaccard's self-similarity duplicated "watched before"; and a
lazy file read made scoring ten times slower. Ties are always broken at random, so no model gets a lucky
rank. **[Notebook §3.5]**

## 27 · Section 4 divider: Evaluation

## 28 · Results: who finds the right streamer?

This is Hit@10 on the test set, with 95% bootstrap intervals, which are tiny with 44,000 queries.
Random is essentially zero and popularity gets 13%. The personal signals, rewatch count and recency,
reach about 67%, and Jaccard is the best single baseline at 71.5%. Our learned rankers sit on top:
boosted trees at 77% and logistic regression at 76.5%. SASRec lands at 66%, below the simple rewatch
count. **[Notebook §4.1]**

## 29 · Results table

The boosted trees' first pick is right 40% of the time, and they lead on Hit@10 and NDCG. Since every
model ranks the same queries, we use a paired bootstrap: the trees beat rewatch count by 4.3 points of
Hit@1, Jaccard by 5.5 points of Hit@10, and SASRec by almost 13 points of Hit@1, all clearly above zero.
One honest caveat: trees versus logistic regression on Hit@1 is plus 0.2, and that interval crosses
zero, so it isn't significant. The simple linear model gets almost all the way there. Note that BPR with
live negatives has the best whole-list AUC; I'll come back to that. **[Notebook §4.2]**

## 30 · Rewatches are easy, discovery is hard

68% of test targets are rewatches. Models that use the user's history put about 98% of them in the top
ten; BPR and SASRec, which only see latent tastes or the sequence, manage about 80%. Among history-based
models, the real win is *ordering* favorites: among rewatches, the trees pick the right one first
57.6% of the time, versus 52.8% for rewatch count. For new streamers, every collaborative-filtering
model gets about a third into the top ten, and the rankers don't beat that. They rationally spend the
top slot on a favorite, because two thirds of the time that's the right bet. **[Notebook §4.3]**

## 31 · Uniform vs. live negatives

For BPR, live negatives win on every metric: Hit@10 rises from 57 to 63 percent, and AUC from 95.7 to
96.8, matching the paper. For SASRec it's mixed: live negatives still give the better AUC, but the top
ten drops from 66 to 60 percent. Our reading: live negatives teach the model to beat what was actually
on, improving the overall order, while easy uniform negatives let it concentrate on putting familiar
favorites on top. **[Notebook §4.4]**

## 32 · Which feature groups matter?

We refit the trees with one feature group removed at a time. Removing user history hurts most: Hit@1
drops from 40 to 26 percent. Removing collaborative filtering barely changes Hit@1 but costs seven points
of Hit@10, and new streamers reaching the top ten collapse from 32 to 9 percent. History decides the
number-one pick; collaborative filtering fills the rest of the top ten with discoveries. Live context
adds about two points of Hit@1. **[Notebook §4.4]**

## 33 · What logistic regression learned

On the left, standardized coefficients. BPR score and live viewers raise the odds most. Broadcast age is
negative: viewers tend to join near the *start* of a stream, consistent with go-live notifications,
though the data can't confirm why. Training popularity is negative *given* live viewers: the hard
negatives in the pool are huge streamers that aren't for you. On the right, recency relative to a
never-watched streamer: left less than an hour ago is minus 1.4, a day to two weeks is about plus 1.6,
fading after that. That's the same rise-then-fall shape the exploratory analysis found.
**[Notebook §4.5]**

## 34 · What the boosted trees learned

Only about 3% of candidates were watched before, so averaging SHAP over all rows hides the history
features. We measure the two groups separately. For previously watched candidates, visits and watch
share dominate; for new candidates, popularity, Jaccard and BPR decide. The model effectively runs two
decision processes. The dependence plots show recency pushing the score down within about twelve hours,
peaking at one to three days, and fading by a few weeks, the same shape again. **[Notebook §4.5]**

## 35 · Validity check: the paper's protocol

Re-running popularity and the last-sixteen rewatch count exactly as the paper does, with about 800
sample-live candidates, popularity matches their table to the third decimal and rewatch count is within
two points, a gap from random tie-breaking and dropping users with no history. Our pipeline agrees
with theirs; our main setting is just harder. **[Notebook §4.6]**

## 36 · Trade-offs & limitations

First, the pool holds the target 90% of the time: we get the best top ten while scoring 70 times fewer
candidates, but the 10% outside the pool are ordered only by viewers, which is why our AUC trails BPR's.
Second, about two thirds of new-streamer targets still miss the top ten. Third, logistic regression is
within 0.2 points of the trees and fully interpretable, a strong deployment candidate. Finally: 43 days
of 2019 data, a 100k-user sample, a pointwise rather than listwise loss, and a BPR grid whose best
setting sat at its edge.

## 37 · Section 5 divider: Related Work

## 38 · Where the data comes from: LiveRec

LiveRec, at RecSys 2021, released this dataset. Their model is SASRec plus attention over available
items plus embeddings for time since you last watched a streamer. We built on their takeaways: sample
negatives from live items, which gave them a 21% relative gain in a matrix-factorization test; take the
rewatch baseline seriously and split rewatch from new; and expect daily and weekly cycles. Their best
model reaches Hit@1 0.41 and Hit@10 0.77, on about 800 candidates.

## 39 · Repeat consumption & sequences

Anderson and colleagues, WWW 2014, found repeat choices are driven by recency and quality. Benson,
Kumar and Tomkins, WWW 2016, modeled repeats with boredom, which matches our "just left" dip. RepeatNet,
AAAI 2019, switches between repeat and explore modes, much like our split. BPR and FPMC from Rendle gave
us the implicit-feedback loss and Markov transitions, and SASRec and BERT4Rec brought attention to
sequences.

## 40 · Live streaming beyond this dataset

Hamilton and colleagues at CHI 2014, and Hilvert-Bruce and colleagues in 2018, found Twitch viewing is
social, and small-channel viewers are driven by community, matching our map and our loyal small-streamer
cases. Newer datasets, KuaiLive and YTLive from 2025, cite LiveRec and again stress dynamic availability.
Our contribution is a careful comparison of simple feature-based rankers against deep sequence models,
with honest availability.

## 41 · How our results compare

We agree with the paper that the rewatch baseline is strong, 0.357 versus 0.370 Hit@1, and that live
negatives help matrix factorization, plus five points of Hit@1 for BPR. We differ on SASRec: for us,
live negatives traded top-ten accuracy for better whole-list order. Differences in candidate sets,
negatives and model size could explain that; we flag it rather than claim a cause. Their best model
reaches 0.41 Hit@1 on about 800 candidates; our trees reach 0.40 on about ten thousand. That's not a
direct comparison, but course models with good features get close to a purpose-built deep model.

## 42 · Takeaways

Five takeaways. One: availability must be honest; a sampled live set leaks the answer in almost a third
of queries. Two: history picks the number-one streamer, and similarity fills the rest of the top ten.
Three: simple features plus course models beat a deep sequence model by thirteen points of Hit@1. Four:
recency rises then falls; a viewer who just left rarely comes straight back. Five: live negatives clearly
help BPR, while for SASRec they're a trade-off.

## 43 · Thank you

Thanks for watching. The code is on GitHub at stvngo/twitch-recommender, and every number in this talk
is reproduced in the notebook.
