"""Section 4: SHAP for the boosted trees on a *stratified* sample of test candidates.

Only ~3% of pool rows are streamers the user watched before, so a random sample of rows
barely contains them, and history features look unimportant on average even though the
ablation shows they decide the #1 pick. We therefore explain two groups separately:
  seen   : 20k test candidates the user watched before
  unseen : 20k test candidates the user never watched
The model is refit with the hyperparameters chosen in 06_rankers.py (same seed -> same model)
and saved so later analyses do not need to refit.
"""
import json

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import HistGradientBoostingClassifier

from common import PROC, RES, SEED

FEATS = ["log_cnt", "watch_share", "log_hours_since", "is_new", "bpr", "jaccard", "markov",
         "log_viewers", "log_pop", "log_age"]
best = json.load(open(RES / "rankers.json"))["best"]["gbdt"]
X = pd.read_parquet(PROC / "features.parquet")
q = pd.read_parquet(PROC / "queries.parquet").set_index("qid")
split = q.split.reindex(X.qid).values
tr, te = X[split == "val"], X[split == "test"]

model = HistGradientBoostingClassifier(learning_rate=best["lr"], max_leaf_nodes=best["leaves"], max_iter=400,
                                       l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
                                       n_iter_no_change=20, random_state=SEED).fit(tr[FEATS], tr.label)
joblib.dump(model, PROC / "gbdt.joblib")

parts = []
for name, g in (("seen", te[te.is_new == 0]), ("unseen", te[te.is_new == 1])):
    s = g.sample(min(20_000, len(g)), random_state=SEED)
    sv = shap.TreeExplainer(model).shap_values(s[FEATS])
    parts.append(pd.DataFrame(sv, columns=FEATS).assign(
        group=name, label=s.label.values, **{f"x_{c}": s[c].values for c in FEATS}))
S = pd.concat(parts, ignore_index=True)
S.to_parquet(RES / "gbdt_shap.parquet", index=False)
print(S.groupby("group")[FEATS].apply(lambda d: d.abs().mean()).T.round(3))
