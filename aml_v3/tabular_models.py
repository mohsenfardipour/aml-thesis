"""
Branch A: tabular features + simple rules (the real-time feature set).

  * "xgboost"     - cost-sensitive XGBoost (scale_pos_weight), early stopping on
                    validation. Trains in about a minute.
  * "rf_adaboost" - the previous Tier 1 (soft voting of Random Forest + AdaBoost).
"""
import time
import numpy as np
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, VotingClassifier
from sklearn.tree import DecisionTreeClassifier

import config as C


def fit_xgboost(X_tr, y_tr, X_es=None, y_es=None, seed=C.SEED):
    """Fixed number of trees (no early stopping): early stopping on the
    noisy validation PR-AUC once stopped a seed after 7 trees."""
    pos = max(int(y_tr.sum()), 1)
    model = XGBClassifier(
        n_estimators=C.XGB_N_TREES, max_depth=6, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, min_child_weight=5, tree_method='hist',
        scale_pos_weight=(len(y_tr) - pos) / pos,
        n_jobs=C.XGB_N_JOBS, random_state=seed,
    )
    model.fit(X_tr, y_tr)
    print(f"  Branch A (XGBoost): {C.XGB_N_TREES} trees, seed {seed}")
    return model


def fit_rf_adaboost(X_tr, y_tr, seed=C.SEED):
    pos = max(int(y_tr.sum()), 1)
    w = np.where(y_tr == 1, (len(y_tr) - pos) / pos, 1.0)
    rf = RandomForestClassifier(n_estimators=150, max_depth=14, min_samples_leaf=5,
                                n_jobs=-1, random_state=seed)
    ada = AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=3),
                             n_estimators=150, learning_rate=0.5, random_state=seed)
    model = VotingClassifier([('rf', rf), ('ada', ada)], voting='soft', n_jobs=1)
    model.fit(X_tr, y_tr, sample_weight=w)
    return model


def predict_in_chunks(model, X, chunk=200_000):
    return np.concatenate([model.predict_proba(X[i:i + chunk])[:, 1]
                           for i in range(0, len(X), chunk)]).astype(np.float32)


def measure_latency(model, X_sample, n_single=200):
    """Latency of scoring ONE transaction (single-threaded, as in a live
    stream), and batch throughput (multi-threaded)."""
    saved = []
    for m in [model] + list(getattr(model, 'estimators_', [])):
        if hasattr(m, 'get_params') and 'n_jobs' in m.get_params(deep=False):
            saved.append((m, m.get_params(deep=False)['n_jobs']))
            m.set_params(n_jobs=1)
    rows = X_sample[:n_single]
    t0 = time.perf_counter()
    for i in range(len(rows)):
        model.predict_proba(rows[i:i + 1])
    single_ms = (time.perf_counter() - t0) / max(len(rows), 1) * 1000
    for m, v in saved:
        m.set_params(n_jobs=v)
    batch = X_sample[:min(len(X_sample), 100_000)]
    t0 = time.perf_counter()
    model.predict_proba(batch)
    throughput = len(batch) / max(time.perf_counter() - t0, 1e-9)
    return {'single_txn_latency_ms': round(single_ms, 3), 'batch_txn_per_second': round(throughput)}
