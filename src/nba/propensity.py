"""Propensity, spend and segmentation models, trained on earlier dates than they are tested on."""
import json

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.calibration import calibration_curve
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .config import PROCESSED, REPORTS
from .data import FEATURES, features_at, load_transactions

TRAIN = ["2010-06-01", "2010-09-01", "2010-12-01", "2011-03-01"]
VALID = "2011-06-01"
TEST = "2011-09-10"  # its 90-day label window ends on the last day of data
SEG_FEATURES = ["recency", "orders_180", "spend_180", "active_months", "avg_order"]


def signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def lift_at(y, s, frac=0.1):
    k = int(len(y) * frac)
    return float(np.asarray(y)[np.argsort(-np.asarray(s))[:k]].mean() / np.mean(y))


def scores(y, p, prob=True):
    out = dict(roc_auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p), lift_top10=lift_at(y, p))
    if prob:
        out["brier"] = brier_score_loss(y, p)
    return {k: round(float(v), 4) for k, v in out.items()}


def bootstrap_auc_gap(y, a, b, n=500, seed=0):
    r, y, a, b = np.random.default_rng(seed), np.asarray(y), np.asarray(a), np.asarray(b)
    d = []
    for _ in range(n):
        i = r.integers(0, len(y), len(y))
        d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    return [round(float(q), 4) for q in np.percentile(d, [2.5, 97.5])]


def train():
    PROCESSED.mkdir(exist_ok=True, parents=True)
    tx = load_transactions()
    tr = pd.concat([features_at(tx, c) for c in TRAIN])
    va, te = features_at(tx, VALID), features_at(tx, TEST)
    log = FunctionTransformer(signed_log)
    models = {
        "logistic_regression": make_pipeline(log, StandardScaler(), LogisticRegression(max_iter=2000)),
        "gradient_boosting": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                                            l2_regularization=5, random_state=0),
    }
    res = {"recency_rule_baseline": {"valid": scores(va.y_active, -va.recency, False),
                                     "test": scores(te.y_active, -te.recency, False)}}
    pred = {}
    for name, m in models.items():
        m.fit(tr[FEATURES], tr.y_active)
        pred[name] = m.predict_proba(te[FEATURES])[:, 1]
        res[name] = {"valid": scores(va.y_active, m.predict_proba(va[FEATURES])[:, 1]),
                     "test": scores(te.y_active, pred[name])}
    # Choose on validation only. Test is reported, never used to choose.
    best = max(models, key=lambda n: res[n]["valid"]["roc_auc"])

    reg = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, random_state=0)
    reg.fit(tr[FEATURES], np.log1p(tr.y_spend))
    spend = {"model_spearman": spearmanr(reg.predict(te[FEATURES]), te.y_spend)[0],
             "baseline_last_180d_spearman": spearmanr(te.spend_180, te.y_spend)[0]}

    scaler = make_pipeline(log, StandardScaler()).fit(tr[SEG_FEATURES])
    z = scaler.transform(tr[SEG_FEATURES])
    sil = {k: float(silhouette_score(z, KMeans(k, n_init=5, random_state=0).fit_predict(z),
                                     sample_size=3000, random_state=0)) for k in (3, 4, 5, 6)}
    k = max(sil, key=sil.get)
    km = KMeans(k, n_init=10, random_state=0).fit(z)
    te["segment"] = km.predict(scaler.transform(te[SEG_FEATURES]))
    prof = te.groupby("segment").agg(customers=("customer_id", "size"), spend_180=("spend_180", "median"),
                                     orders=("orders_180", "median"), recency=("recency", "median"),
                                     repeat_rate=("y_active", "mean")).round(2)
    names = [f"Tier {i + 1}" for i in range(k)]
    seg_names = {int(s): names[i] for i, s in enumerate(prof.sort_values("spend_180", ascending=False).index)}
    prof.index = [seg_names[i] for i in prof.index]

    frac, mean = calibration_curve(te.y_active, pred[best], n_bins=8, strategy="quantile")
    report = dict(
        rows=dict(transactions=len(tx), customers=int(tx.customer_id.nunique()), train=len(tr), valid=len(va), test=len(te)),
        test_base_rate=round(float(te.y_active.mean()), 4), classifiers=res, chosen=best,
        auc_gain_over_recency_rule_95ci=bootstrap_auc_gap(te.y_active, pred[best], -te.recency),
        spend_ranking={a: round(float(b), 4) for a, b in spend.items()},
        calibration=[dict(predicted=round(float(a), 3), observed=round(float(b), 3)) for a, b in zip(mean, frac)],
        silhouette={str(a): round(b, 3) for a, b in sil.items()}, segments=prof.reset_index().to_dict("records"))
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "ml_metrics.json").write_text(json.dumps(report, indent=2))

    joblib.dump(dict(clf=models[best], clf_name=best, reg=reg, scaler=scaler, km=km, seg_names=seg_names),
                PROCESSED / "models.joblib")
    te.drop(columns=["y_spend", "y_active", "segment"]).to_parquet(PROCESSED / "customers.parquet")
    return report

