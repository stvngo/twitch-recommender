# Presentation script: Who Will They Watch Next?

Read-along narration for `slides.md`. One heading per slide; the number matches the slide footer.
≈ 1,400 words: ~10 minutes of speech. The video should run ~20 minutes, so spend the rest at the
**[Notebook §x]** markers, scrolling `workbook.html` and walking through the code (graders score the code walkthrough).

---

## 1 · Title

Hi everyone. When a viewer opens Twitch, which of the streamers live *right now* will they watch next?
That's the question this project answers.

## 2 · Roadmap

The talk follows the five graded sections: task, data, modeling, evaluation, and related work. The
notebook, `workbook.html`, uses the same section numbers.

## 3 · Section 1 divider: Predictive Task

## 4 · The task

At any moment about ten thousand streamers are live. Given a viewer's history, we rank all of them so the
one they actually join lands as high as possible; an interface would show the top ten. **[Notebook §1]**

## 5 · Why live streaming is different

Two things make this unusual. You can only watch a streamer while they're live, so "didn't watch" may just
mean "was offline." And about two thirds of the time, viewers return to a streamer they already watch.

## 6 · Key terms

We only see what people watched, never ratings. The streamer someone joined is a *positive*; one they
didn't join is a *negative*. A *uniform* negative is any streamer, usually offline; a *live* negative was
live at that same moment. Collaborative filtering, or CF, predicts from what other users did.
**[Notebook §1.1]**

## 7 · How we evaluate

We split by time, like the dataset's paper: train, then 1.7 days of validation, then 1.7 days of test. For
each user we predict their last watch in the window from everything before it, and record where the true
streamer lands in our ranking. **[Notebook §1.2]**

## 8 · Ranking metrics

Hit at k asks whether the right streamer is in our top k. NDCG at 10 gives more credit the closer it is
to the top. AUC is the share of live streamers we ranked below it, which is what BPR is trained on.

## 9 · Why these metrics?

With ten thousand options and one right answer, plain accuracy is near zero for every model, so we
measure how high the right streamer lands. People scan short lists, so top-ten metrics fit. And labels
are noisy (a viewer might have liked several streamers), so forgiving top-k metrics averaged over 44,000
queries are fairer. Precision and recall at k add nothing with one right answer.

## 10 · Baselines

Every baseline is from the course: popularity, rewatch count and recency, Jaccard item-to-item similarity,
a Markov chain, BPR matrix factorization, and SASRec, a self-attention sequence model, as the deep
comparison point. **[Notebook §1.3]**

## 11 · Is a result valid?

Features only use the past, availability comes from the full dataset, tuning uses validation only, and the
test set is used once. We report bootstrap confidence intervals, compare models with a paired bootstrap,
and check that we reproduce the paper's own baseline numbers.

## 12 · Section 2 divider: Data & Exploratory Analysis

## 13 · The dataset

The data is from Rappaz, McAuley and Aberer, RecSys 2021: snapshots of every live stream and every
logged-in chat user, every ten minutes for 43 days. We model the 100,000-user sample, with 162,000
streamers and three million interactions. **[Notebook §2.1]**

## 14 · Preprocessing

The key step is knowing who is live. We reduced the 6.9-gigabyte full dataset to broadcast times and
viewer counts per step, giving the live set at every moment. That yields 47,000 validation and 44,000 test
queries. **[Notebook §2.2]**

## 15 · The sample hides most live streamers

This was our most important data decision. The sample alone sees about 730 live streamers; the full
dataset shows about 9,600. Worse, in 31% of test queries the target only looks live *because our user is
watching*, which leaks the answer. Using the full dataset fixes this. **[Notebook §2.3]**

## 16 · Watch time is extremely skewed

The top 1% of streamers get 61% of watch time. Popularity is a real signal, and collaborative filtering
will struggle on the long tail.

## 17 · Audiences form communities

Streamers that share viewers sit close together here. The audience splits into communities, so a viewer's
next streamer is likely in their own cluster, which is why item-to-item similarity helps.

## 18 · Even the biggest streamers go offline

Even the top ten streamers have days at zero. Overall popularity doesn't tell you who's watchable now.

## 19 · The live set changes every hour

The live set swings between about 5,600 and 15,000 streamers daily, so we only ever rank who is live.

## 20 · Viewers return on a daily cycle

Returns peak at one, two, three days. A "same hour as usual" feature added nothing once we knew visit
counts; the peaks reflect streamers' schedules. **[Notebook §2.4]**

## 21 · Recent, frequent favorites get rewatched

This plot shaped our features. Rewatch chance rises steadily with visits. But recency rises then falls:
someone who left under an hour ago rarely returns right away. So logistic regression gets recency in day
buckets, and the trees get raw hours.

## 22 · Section 3 divider: Modeling

## 23 · Formulation

Each model outputs a score for every live streamer, and we sort. BPR compares a positive against a
negative; SASRec predicts the next streamer; our rerankers classify each candidate as joined or not.
**[Notebook §3.1]**

## 24 · Two-stage design

Scoring ten thousand streamers for 91,000 queries is wasteful, so stage one picks about 141 plausible
candidates, which contain the right one 90% of the time. Stage two reranks them with logistic regression
or boosted trees. **[Notebook §3.2]**

## 25 · Features

Every feature comes from the exploratory analysis: the user's history, collaborative-filtering scores,
and live context like current viewers and broadcast age. **[Notebook §3.3]**

## 26 · Models compared

Logistic regression is fast and readable but linear. Boosted trees capture interactions but need SHAP to
explain. BPR ignores time; SASRec reads the sequence but needs a GPU and ignores who's live.

## 27 · Negatives: uniform vs. live

Only about 6% of streamers are live at once, so 94% of uniform negatives were simply offline, and the model
learns "is this streamer ever on?" A live negative asks the real question: if Alice picked A while B was
live, why A? We trained BPR and SASRec both ways. **[Notebook §3.4]**

## 28 · Implementation notes

We tuned on validation, ran the heavy jobs on a GPU workstation, and fixed three pitfalls: the leaking
live sets, a duplicated Jaccard signal, and a slow file read. **[Notebook §3.5]**

## 29 · Section 4 divider: Evaluation

## 30 · Results: who finds the right streamer?

Here is Hit at 10 on the test set. Popularity gets 13%, rewatch count 67%, and Jaccard is the best
baseline at 71.5%. Our boosted trees reach 77% and logistic regression 76.5%. SASRec gets 66%, below the
simple rewatch count. **[Notebook §4.1]**

## 31 · Results table

The trees' first pick is right 40% of the time. They beat the rewatch count by 4.3 points of Hit@1 and
SASRec by 13, both significant. But trees versus logistic regression on Hit@1 is not significant: the
simple linear model gets almost all the way. **[Notebook §4.2]**

## 32 · Rewatches are easy, discovery is hard

Two thirds of targets are rewatches, and history-based models find them almost always. The real win is
ordering favorites: the trees pick the right one first 58% of the time, versus 53% for rewatch count. New
streamers are hard: only about a third reach the top ten, for any model. **[Notebook §4.3]**

## 33 · Uniform vs. live negatives

For BPR, live negatives help on every metric, matching the paper. For SASRec, they improve the whole-list
ranking but hurt the top ten. **[Notebook §4.4]**

## 34 · Which feature groups matter?

Removing one feature group at a time: dropping user history cuts Hit@1 from 40% to 26%. Dropping
collaborative filtering barely changes the top pick, but new streamers in the top ten fall from 32% to
9%. History picks number one; similarity fills the rest of the list.

## 35 · What logistic regression learned

Someone who left under an hour ago is strongly penalized; one to fourteen days ago is boosted, the same
rise-then-fall as the EDA. Viewers also tend to join near the start of a broadcast. **[Notebook §4.5]**

## 36 · What the boosted trees learned

SHAP shows each feature's push on a score. For favorites, visit counts dominate; for new streamers,
popularity and similarity do. The trees learned the same recency curve. **[Notebook §4.5]**

## 37 · Validity check: the paper's protocol

Under the paper's own setup, our popularity baseline matches theirs exactly and rewatch count is within
two points, so our pipeline is consistent. Our main setting is harder: ten thousand candidates instead of
eight hundred. **[Notebook §4.6]**

## 38 · Trade-offs & limitations

The candidate pool gives the best top ten but slightly lowers whole-list AUC. Discovery is still hard.
Logistic regression is nearly as good and fully interpretable. And the data covers only 43 days in 2019.

## 39 · Section 5 divider: Related Work

## 40 · Where the data comes from: LiveRec

The dataset comes from the LiveRec paper. We built on its ideas: sample negatives from live streamers,
treat rewatching seriously, and expect daily cycles. Their best Hit@1 is 0.41 on about 800 candidates.

## 41 · Repeat consumption & sequences

Prior work finds repeats are driven by recency and quality, with boredom right after consumption,
matching our "just left" dip. BPR, Markov chains and SASRec come from this line of work.

## 42 · Live streaming beyond this dataset

Studies of Twitch find viewing is social, especially in small channels. Newer datasets from 2025 again
stress dynamic availability.

## 43 · How our results compare

We agree that rewatching is a strong baseline and that live negatives help BPR. We differ on SASRec.
And our trees reach 0.40 Hit@1 on a setting 13 times larger than the paper's.

## 44 · Takeaways

Five takeaways: availability must come from the full data; history picks the top streamer while similarity
fills the list; simple course models beat SASRec by 13 points; a viewer who just left rarely returns
right away; and live negatives clearly help BPR.

## 45 · Thank you

Thanks for watching. The code is on GitHub, and every number here is reproduced in the notebook.
