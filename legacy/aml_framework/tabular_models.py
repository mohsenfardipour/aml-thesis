"""
Tree-based models:
  * Branch A  - XGBoost on tabular + graph (GNN/VAE) + sequence-AE embeddings,
                cost-sensitive via scale_pos_weight.
  * Tier 1    - low-latency real-time model: soft-voting AdaBoost + Random Forest
                on REAL-TIME features only (no label-derived history fields).
  * Tier 2    - offline audit model: StackingClassifier with ExtraTrees,
                AdaBoost and XGBoost base learners and a logistic meta-learner,
                on the full MI-selected multi-view feature set.
"""
import time
import numpy as np
from xgboost import XGBClassifier
from sklearn.ensemble import (RandomForestClassifier, AdaBoostClassifier,
                              ExtraTreesClassifier, VotingClassifier, StackingClassifier)
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

import config as C


def balanced_weights(y):
    pos = max(int(y.sum()), 1)
    neg = max(len(y) - pos, 1)
    return np.where(y == 1, neg / pos, 1.0)


def fit_branch_a(X_tr, y_tr, X_es, y_es):
    pos = max(int(y_tr.sum()), 1)
    model = XGBClassifier(
        n_estimators=800, max_depth=6, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, min_child_weight=5, tree_method='hist',
        scale_pos_weight=(len(y_tr) - pos) / pos, eval_metric='aucpr',
        early_stopping_rounds=50, n_jobs=-1, random_state=C.SEED,
    )
    model.fit(X_tr, y_tr, eval_set=[(X_es, y_es)], verbose=False)
    print(f"  Branch A (XGBoost): best iteration {model.best_iteration}")
    return model


def fit_tier1(X_tr, y_tr):
    rf = RandomForestClassifier(n_estimators=150, max_depth=14, min_samples_leaf=5,
                                n_jobs=-1, random_state=C.SEED)
    ada = AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=3),
                             n_estimators=150, learning_rate=0.5, random_state=C.SEED)
    model = VotingClassifier([('rf', rf), ('ada', ada)], voting='soft', n_jobs=1)
    model.fit(X_tr, y_tr, sample_weight=balanced_weights(y_tr))
    return model


def measure_latency(model, X_sample, n_single=200):
    """Average latency of scoring ONE transaction, and batch throughput."""
    # real-time scoring is one transaction at a time: disable thread fan-out,
    # whose start-up cost would otherwise dominate single-row latency
    for est in getattr(model, 'estimators_', []):
        if hasattr(est, 'n_jobs'):
            est.n_jobs = 1
    rows = X_sample[:n_single]
    t0 = time.perf_counter()
    for i in range(len(rows)):
        model.predict_proba(rows[i:i + 1])
    single_ms = (time.perf_counter() - t0) / max(len(rows), 1) * 1000
    batch = X_sample[:min(len(X_sample), 100_000)]
    t0 = time.perf_counter()
    model.predict_proba(batch)
    throughput = len(batch) / max(time.perf_counter() - t0, 1e-9)
    return {'single_txn_latency_ms': round(single_ms, 3), 'batch_txn_per_second': round(throughput)}


def fit_tier2(X_tr, y_tr):
    base = [
        ('extratrees', ExtraTreesClassifier(n_estimators=300, max_depth=20, min_samples_leaf=3,
                                            n_jobs=-1, random_state=C.SEED)),
        ('adaboost', AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=3),
                                        n_estimators=200, learning_rate=0.5, random_state=C.SEED)),
        ('xgboost', XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
                                  colsample_bytree=0.8, tree_method='hist',
                                  n_jobs=-1, random_state=C.SEED)),
    ]
    model = StackingClassifier(
        estimators=base,
        final_estimator=LogisticRegression(max_iter=2000),
        cv=3, stack_method='predict_proba', n_jobs=1,
    )
    # one balanced sample-weight vector is passed to every base learner and the
    # meta-learner, so all of them see the same cost-sensitive objective
    model.fit(X_tr, y_tr, sample_weight=balanced_weights(y_tr))
    return model


def predict_in_chunks(model, X, chunk=200_000):
    return np.concatenate([model.predict_proba(X[i:i + chunk])[:, 1]
                           for i in range(0, len(X), chunk)]).astype(np.float32)
