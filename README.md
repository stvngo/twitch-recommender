# twitch-recommender

Predicting which streamer a Twitch viewer will watch next, ranking only the streamers that are
live at that moment. CSE 158 (Web Mining and Recommender Systems) Assignment 2.

Data: the Twitch live-streaming dataset from Rappaz, McAuley & Aberer,
*Recommendation on Live-Streaming Platforms: Dynamic Availability and Repeat Consumption* (RecSys 2021).
Download `100k_a.csv` (benchmark, 100k users) and `full_a.csv.gz` (full crawl) from
<https://mcauleylab.ucsd.edu/public_datasets/gdrive/twitch/> into `data/raw/`.

## Pipeline (`scripts/`)
| Script | What it does |
|---|---|
| `00_reduce_full_crawl.py` | Reduce the 6.9 GB full crawl to live-streamer sets and viewer counts (run on a large-memory machine) |
| `01_preprocess.py` | Encode the 100k sample, build per-step live sets, define validation/test queries |
| `02_eda.py`, `02b_popular_map.py`, `02c_top10_lines.py` | Exploratory statistics and figures (`visuals/`) |
| `03_bpr.py` | BPR matrix factorization, uniform vs live-only negatives |
| `04_baselines.py` | Course baselines ranked over all live streamers |
| `05_features.py`, `06_rankers.py` | Candidate pool + logistic regression / gradient-boosted reranker |
| `08_sasrec.py` | SASRec sequential model (GPU) |

Environment: Python 3.12 with numpy, pandas, scipy, scikit-learn, matplotlib, torch, shap.
