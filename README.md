# twitch-recommender

Predicting which streamer a Twitch viewer will watch next, ranking only the streamers that are
live at that moment. CSE 158 (Web Mining and Recommender Systems) Assignment 2.

Data: the Twitch live-streaming dataset from Rappaz, McAuley & Aberer,
*Recommendation on Live-Streaming Platforms: Dynamic Availability and Repeat Consumption* (RecSys 2021).
Download `100k_a.csv` (benchmark, 100k users) and `full_a.csv.gz` (full dataset) from
<https://mcauleylab.ucsd.edu/public_datasets/gdrive/twitch/> into `data/raw/`.

## Pipeline (`scripts/`)
| Script | What it does |
|---|---|
| `00_reduce_full_dataset.py` | Reduce the 6.9 GB full dataset to live-streamer sets and viewer counts (run on a large-memory machine) |
| `01_preprocess.py` | Encode the 100k sample, build per-step live sets, define validation/test queries |
| `02_eda.py`, `02b_popular_map.py`, `02c_top10_lines.py` | Exploratory statistics and figures (`visuals/`) |
| `03_bpr.py` | BPR matrix factorization, uniform vs live-only negatives (GPU) |
| `04_baselines.py` | Course baselines ranked over all live streamers |
| `05_features.py`, `06_rankers.py` | Candidate pool + logistic regression / gradient-boosted reranker, ablations |
| `06b_shap.py` | SHAP for the boosted trees, stratified by watched-before vs never-watched candidates |
| `07_paper_protocol.py` | Validity check: reproduce LiveRec's POP/REP numbers under their protocol |
| `08_sasrec.py` | SASRec sequential model, uniform vs live negatives (GPU) |
| `09_evaluate.py`, `10_interpret.py` | Test results, bootstrap CIs, paired tests, result and interpretation figures |
| `build_notebook.py` | Assembles `workbook.ipynb` from the scripts above |

Shared modules: `common.py` (paths, split, metrics), `context.py` (per-query history, live sets, item-item models),
`plotstyle.py` (figure style).

## Deliverables
- `workbook.ipynb` / `workbook.html`: the notebook (every code cell is a script above)
- `slides.md`: presentation in [Marp](https://marp.app) Markdown. Preview with the Marp for VS Code extension, or
  export with Marp CLI: `npx @marp-team/marp-cli@4.5.1 slides.md --allow-local-files --pdf` (or `--html`, `--pptx`)
- `script.md`: read-along narration, one heading per slide

## Headline results (test, ~10k live candidates per query)
| Model | Hit@1 | Hit@10 | NDCG@10 |
|---|---|---|---|
| Boosted trees | 0.400 | 0.770 | 0.584 |
| Logistic regression | 0.398 | 0.765 | 0.580 |
| Jaccard (best single baseline, Hit@10) | 0.245 | 0.715 | 0.475 |
| Rewatch count | 0.357 | 0.668 | 0.517 |
| SASRec (uniform negatives) | 0.271 | 0.662 | 0.456 |

Environment: Python 3.12 with numpy, pandas, scipy, scikit-learn, matplotlib, torch, shap, nbformat, nbconvert.
