"""Sections 3-4: learned rerankers over the candidate pool (logistic regression, boosted trees).

Formulation: pointwise binary classification. Each (query, pooled streamer) row has label 1 if
it is the streamer the user actually watched next. At test time we sort the pool by the
predicted probability. Only the order inside a query matters, so class imbalance does not
need reweighting (it only shifts the intercept).

Training data = validation queries only (their features use base models fit on the training
window, exactly like the test queries). Hyperparameters: 3-fold cross-validation over
validation queries (grouped by query), selected by Hit@10. The test set is used once.

Logistic regression gets recency as day-sized buckets because the EDA showed the effect of
recency rises then falls (a single linear term cannot do that). Boosted trees get raw hours.
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import PROC, RES, SEED, rank_of_target, summarize_ranks

HISTORY = ["log_cnt", "watch_share", "log_hours_since", "is_new"]
CF = ["bpr", "jaccard", "markov"]
CONTEXT = ["log_viewers", "log_pop", "log_age"]
GBDT_FEATS = HISTORY + CF + CONTEXT
REC_EDGES = [1, 24, 48, 72, 168, 336]            # hours: <1h, 1h-1d, 1-2d, 2-3d, 3-7d, 1-2w, >2w
REC_NAMES = ["rec_<1h", "rec_1h-1d", "rec_1-2d", "rec_2-3d", "rec_3-7d", "rec_1-2w", "rec_>2w"]
LR_FEATS = ["log_cnt", "watch_share"] + REC_NAMES + CF + CONTEXT   # 'never watched' = all buckets 0

X = pd.read_parquet(PROC / "features.parquet")
ps = pd.read_parquet(PROC / "pool_stats.parquet").set_index("qid")
q = pd.read_parquet(PROC / "queries.parquet").set_index("qid")
hours = np.expm1(X.log_hours_since.values)
b = np.digitize(hours, REC_EDGES)
for k, name in enumerate(REC_NAMES):
    X[name] = ((b == k) & (X.is_new.values == 0)).astype(np.float32)
X["split"] = q.split.reindex(X.qid).values
tr, te = X[X.split == "val"].reset_index(drop=True), X[X.split == "test"].reset_index(drop=True)
print(f"train rows {len(tr):,} ({tr.qid.nunique():,} queries), test rows {len(te):,} ({te.qid.nunique():,} queries)")


def make(kind, p):
    if kind == "lr":
        # standardize continuous features only; recency indicators stay 0/1 so each coefficient is
        # "log-odds relative to a never-watched streamer", directly comparable across buckets
        cont = [f for f in LR_FEATS if f not in REC_NAMES]
        prep = ColumnTransformer([("z", StandardScaler(), cont), ("bin", "passthrough", REC_NAMES)])
        return make_pipeline(prep, LogisticRegression(C=p["C"], max_iter=500))
    return HistGradientBoostingClassifier(learning_rate=p["lr"], max_leaf_nodes=p["leaves"], max_iter=400,
                                          l2_regularization=1.0, early_stopping=True,
                                          validation_fraction=0.1, n_iter_no_change=20, random_state=SEED)


def pool_ranks(df, scores, rng):
    """0-based rank of the positive inside each query's pool (random tie-break)."""
    out = {}
    df = df.assign(s=scores)
    for qid, g in df.groupby("qid", sort=False):
        lab = g.label.values
        if lab.any():
            out[qid] = rank_of_target(g.s.values, int(np.flatnonzero(lab)[0]), rng)
    return out


def full_ranks(df, scores, rng):
    """Rank over the full live set: pool ranked by the model, then out-of-pool streamers."""
    pr = pool_ranks(df, scores, rng)
    qids = df.qid.unique()
    s = ps.loc[qids]
    r = np.where(s.target_in_pool, [pr.get(qq, -1) for qq in qids], s.pool_size + s.fallback_rank)
    return pd.DataFrame({"qid": qids, "rank": r, "n_cands": s.n_cands.values, "is_rep": q.is_rep.reindex(qids).values})


def cv_score(kind, p, feats):
    rng = np.random.default_rng(SEED)
    hits = []
    for f_tr, f_va in GroupKFold(n_splits=3).split(tr, groups=tr.qid):
        m = make(kind, p).fit(tr.loc[f_tr, feats], tr.label.iloc[f_tr])
        pr = pool_ranks(tr.loc[f_va], m.predict_proba(tr.loc[f_va, feats])[:, 1], rng)
        hits.append(np.mean(np.array(list(pr.values())) < 10))
    return float(np.mean(hits))


grids = {"lr": [{"C": c} for c in (0.01, 0.1, 1.0)],
         "gbdt": [{"lr": 0.1, "leaves": 15}, {"lr": 0.1, "leaves": 63}, {"lr": 0.05, "leaves": 63}]}
feats_of = {"lr": LR_FEATS, "gbdt": GBDT_FEATS}
tuning, best = {}, {}
for kind in ("lr", "gbdt"):
    tuning[kind] = []
    for p in grids[kind]:
        t0 = time.time()
        h = cv_score(kind, p, feats_of[kind])
        tuning[kind].append({**p, "cv_hit10_in_pool": h, "secs": round(time.time() - t0)})
        print(kind, p, f"CV Hit@10 (pool) {h:.4f}  [{time.time()-t0:.0f}s]", flush=True)
    best[kind] = max(tuning[kind], key=lambda r: r["cv_hit10_in_pool"])

# ------------------------------------------------------------------ final fits + test evaluation
rng = np.random.default_rng(SEED)
models, ranks, summaries = {}, [], {}
for kind in ("lr", "gbdt"):
    p = {k: v for k, v in best[kind].items() if k in ("C", "lr", "leaves")}
    models[kind] = make(kind, p).fit(tr[feats_of[kind]], tr.label)
    r = full_ranks(te, models[kind].predict_proba(te[feats_of[kind]])[:, 1], rng).assign(model=kind)
    ranks.append(r)
    summaries[kind] = summarize_ranks(r["rank"], r.n_cands, r.is_rep)
    print(kind, json.dumps(summaries[kind]["all"]))

# feature-group ablations with the boosted trees: drop one group, refit, evaluate
for name, drop in {"gbdt_no_history": HISTORY, "gbdt_no_cf": CF, "gbdt_no_context": CONTEXT}.items():
    feats = [f for f in GBDT_FEATS if f not in drop]
    p = {k: v for k, v in best["gbdt"].items() if k in ("lr", "leaves")}
    m = make("gbdt", p).fit(tr[feats], tr.label)
    r = full_ranks(te, m.predict_proba(te[feats])[:, 1], rng).assign(model=name)
    ranks.append(r)
    summaries[name] = summarize_ranks(r["rank"], r.n_cands, r.is_rep)
    print(name, json.dumps(summaries[name]["all"]))

pd.concat(ranks).to_parquet(RES / "ranks_rankers.parquet", index=False)
pool = ps[ps.split == "test"]
json.dump({"tuning": tuning, "best": best, "test": summaries,
           "pool": {"mean_pool_size": float(pool.pool_size.mean()), "mean_live": float(pool.n_cands.mean()),
                    "target_in_pool": float(pool.target_in_pool.mean()),
                    "target_in_pool_rep": float(pool.target_in_pool[q.is_rep.reindex(pool.index)].mean()),
                    "target_in_pool_new": float(pool.target_in_pool[~q.is_rep.reindex(pool.index)].mean())}},
          open(RES / "rankers.json", "w"), indent=2, default=float)

# ------------------------------------------------------------------ interpretation
lr = models["lr"]
# column order after the ColumnTransformer: continuous (per 1 std. dev.), then 0/1 recency indicators
coef = pd.Series(lr[-1].coef_[0], index=[f for f in LR_FEATS if f not in REC_NAMES] + REC_NAMES)
coef.to_csv(RES / "lr_coefficients.csv")
import shap                                                      # noqa: E402

sample = te.sample(20_000, random_state=SEED)
sv = shap.TreeExplainer(models["gbdt"]).shap_values(sample[GBDT_FEATS])
pd.DataFrame(sv, columns=GBDT_FEATS).assign(**{f"x_{c}": sample[c].values for c in GBDT_FEATS},
                                            label=sample.label.values).to_parquet(RES / "gbdt_shap.parquet")
print("LR coefficients:\n", coef.round(3))
print("mean |SHAP|:\n", pd.Series(np.abs(sv).mean(0), index=GBDT_FEATS).sort_values(ascending=False).round(3))
