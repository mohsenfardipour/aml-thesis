"""
Lightweight dual-view AML pipeline.

    import run_light
    run_light.main()

  Branch A : tabular features + simple rules -> XGBoost (or RF + AdaBoost)
  Branch B : 1D-CNN-LSTM over each account's last 16 transactions (Focal Loss)
  Ensemble : rank averaging of A and B
  Split    : time-based (train on the past, validate and test on the future)

Removed from the full framework: graph VGAE, sequence autoencoder, HDBSCAN,
One-Class SVM, mutual-information selection, Tier 2 stacking and NSGA-II.

Stages are cached in ARTIFACT_DIR. Because the split and Branch B use the same
stage names and settings as the full framework, results from that run are
reused, so only Branch A is trained on a first light run.
"""
import os
import json
import time

import joblib
import numpy as np
import pandas as pd

import config as C
import data_features as DF
import tabular_models as TM
import evaluation as EV

_STATE = {'recomputed': False, 'dir': None, 'timings': {}}

# test-set results of the full multi-view run, for side-by-side comparison
PREVIOUS_FULL_RUN = [
    {'model': 'full: hybrid A(+graph)+B', 'roc_auc': 0.9719, 'pr_auc': 0.2300, 'recall@1000': 0.2770, 'precision@1000': 0.2080},
    {'model': 'full: branch B CNN-LSTM', 'roc_auc': 0.9644, 'pr_auc': 0.2202, 'recall@1000': 0.2903, 'precision@1000': 0.2180},
    {'model': 'full: branch A XGB + graph', 'roc_auc': 0.9685, 'pr_auc': 0.1624, 'recall@1000': 0.2210, 'precision@1000': 0.1660},
    {'model': 'full: tier 1 RF+AdaBoost', 'roc_auc': 0.9599, 'pr_auc': 0.0965, 'recall@1000': 0.1518, 'precision@1000': 0.1140},
    {'model': 'full: tier 2 stacking', 'roc_auc': 0.9397, 'pr_auc': 0.0593, 'recall@1000': 0.1345, 'precision@1000': 0.1010},
]


def stage(name, fn):
    path = os.path.join(_STATE['dir'], f"{name}.joblib")
    force = name in C.FORCE_RERUN_STAGES or (C.CASCADE_RECOMPUTE and _STATE['recomputed'])
    if os.path.exists(path) and not force:
        print(f"\n[stage {name}] loaded from cache")
        _STATE['timings'][name] = 'cached'
        return joblib.load(path)
    print(f"\n[stage {name}] running ...")
    t0 = time.time()
    out = fn()
    joblib.dump(out, path)
    _STATE['recomputed'] = True
    _STATE['timings'][name] = round(time.time() - t0, 1)
    print(f"[stage {name}] done in {time.time() - t0:.0f} s")
    return out


def main():
    t_start = time.time()
    for d in (C.RESULTS_DIR, C.MODEL_DIR):
        os.makedirs(d, exist_ok=True)

    df, meta = DF.load_or_build_features()
    _STATE['dir'] = os.path.join(C.ARTIFACT_DIR, DF._fingerprint(C.CSV_PATH, C.FEATURE_VERSION))
    os.makedirs(_STATE['dir'], exist_ok=True)

    y = df['label'].to_numpy().astype(np.int64)
    tr, va, te = DF.time_split(len(df))
    print("\nTime-based split:")
    for nm, idx in [('train', tr), ('validation', va), ('test', te)]:
        print(f"  {nm:<11} {len(idx):>10,} rows | {int(y[idx].sum()):>6,} laundering ({y[idx].mean() * 100:.3f}%)")

    sub = stage('split', lambda: DF.training_subsample(tr, y, np.random.RandomState(C.SEED)))
    y_sub, y_va, y_te = y[sub], y[va], y[te]
    print(f"Training subsample: {len(sub):,} rows ({int(y_sub.sum()):,} laundering)")

    # early-stopping subset of validation (all fraud + a legit sample)
    rng_es = np.random.RandomState(C.SEED + 1)
    es_neg = rng_es.choice(np.flatnonzero(y_va == 0),
                           size=min(C.EARLY_STOP_VAL_LEGIT, int((y_va == 0).sum())), replace=False)
    es_local = np.sort(np.r_[np.flatnonzero(y_va == 1), es_neg])

    # ----------------------------------------------------- Branch B: CNN-LSTM
    def run_branch_b():
        import torch
        import sequence_models as SM
        steps = df[DF.SEQ_STEP_COLS].to_numpy(np.float32)
        mu, sd = steps[tr].mean(0), steps[tr].std(0) + 1e-6
        seq = SM.SequenceIndex(df['src_id'].to_numpy(), (steps - mu) / sd)
        model = SM.train_classifier(seq, sub, y_sub, va[es_local], y_va[es_local],
                                    np.random.RandomState(C.SEED))
        lat = SM.measure_latency(model, seq, te)
        torch.save({'state_dict': model.state_dict(), 'step_mean': mu, 'step_std': sd,
                    'step_cols': DF.SEQ_STEP_COLS}, os.path.join(C.MODEL_DIR, 'branch_b_cnn_lstm.pt'))
        print(f"  Branch B latency: {lat}")
        return {'val': SM.predict_proba(model, seq, va), 'test': SM.predict_proba(model, seq, te), 'latency': lat}

    branch_b = stage('seq_clf', run_branch_b)

    # ------------------------------------------------- Branch A: tabular + rules
    cols = [c for c in DF.TABULAR_REALTIME_COLS if c not in C.DROP_FEATURES]
    feat = df[cols]
    X_sub = feat.iloc[sub].to_numpy(np.float32)
    X_va = feat.iloc[va].to_numpy(np.float32)
    X_te = feat.iloc[te].to_numpy(np.float32)
    del feat

    a_name = f"branch_a_tab_{C.BRANCH_A_MODEL}" + (f"_drop-{'-'.join(sorted(C.DROP_FEATURES))}" if C.DROP_FEATURES else "")

    def run_branch_a():
        if C.BRANCH_A_MODEL == 'xgboost':
            model = TM.fit_xgboost(X_sub, y_sub, X_va[es_local], y_va[es_local])
        else:
            model = TM.fit_rf_adaboost(X_sub, y_sub)
        lat = TM.measure_latency(model, X_te)
        joblib.dump({'model': model, 'features': cols}, os.path.join(C.MODEL_DIR, f'{a_name}.joblib'))
        print(f"  Branch A latency: {lat}")
        return {'val': TM.predict_in_chunks(model, X_va), 'test': TM.predict_in_chunks(model, X_te), 'latency': lat}

    branch_a = stage(a_name, run_branch_a)
    print(f"Branch A features ({len(cols)}): {cols}")

    # --------------------------------------------------- ensemble: rank average
    print("\nRank-average weight check on VALIDATION (information only; WEIGHT_B from config is used):")
    for w in [0.0, 0.25, 0.5, 0.75, 1.0]:
        ens_v = EV.rank_average(branch_a['val'], branch_b['val'], branch_a['val'], branch_b['val'], w)
        print(f"  weight_B={w:.2f} -> validation PR-AUC {EV.ranking_metrics(y_va, ens_v)['pr_auc']:.4f}")

    ens_val = EV.rank_average(branch_a['val'], branch_b['val'], branch_a['val'], branch_b['val'])
    ens_test = EV.rank_average(branch_a['val'], branch_b['val'], branch_a['test'], branch_b['test'])

    scores = {
        f'A: tabular {C.BRANCH_A_MODEL}': (branch_a['val'], branch_a['test']),
        'B: CNN-LSTM': (branch_b['val'], branch_b['test']),
        f'Ensemble A+B (rank avg, w_B={C.WEIGHT_B})': (ens_val, ens_test),
    }

    rows = []
    for name, (s_val, s_test) in scores.items():
        r = {'model': name, **EV.ranking_metrics(y_te, s_test)}
        thr = EV.threshold_for_fpr(y_va, s_val)
        r.update({f'at_fpr_budget_{k}': v for k, v in EV.decision_metrics(y_te, s_test >= thr).items()})
        rows.append(r)
    summary = pd.DataFrame(rows)

    show = ['model', 'roc_auc', 'pr_auc', 'recall@1000', 'precision@1000',
            'at_fpr_budget_recall', 'at_fpr_budget_precision', 'at_fpr_budget_fpr', 'at_fpr_budget_alerts']
    print("\n" + "=" * 100)
    print(f"TEST RESULTS - LIGHT PIPELINE (decision columns: FPR budget {C.FPR_BUDGET}, threshold chosen on validation)")
    print("=" * 100)
    print(summary[show].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    budget_cols = ['model'] + [c for K in C.ALERT_BUDGETS for c in (f'recall@{K}', f'precision@{K}')]
    print("\nRecall / precision by investigation budget (top-K alerts on test):")
    print(summary[budget_cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    prev = pd.DataFrame(PREVIOUS_FULL_RUN)
    light = summary[['model', 'roc_auc', 'pr_auc', 'recall@1000', 'precision@1000']].copy()
    light['model'] = 'light: ' + light['model']
    print("\nComparison with the full multi-view run (same time split, same test set):")
    print(pd.concat([light, prev], ignore_index=True).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    lat_a = branch_a.get('latency', 'not measured')
    lat_b = branch_b.get('latency', 'not measured (Branch B loaded from an earlier run)')
    total = round(time.time() - t_start, 1)
    print(f"\nLatency  A: {lat_a}\n         B: {lat_b}")
    print(f"Stage timings (s): {_STATE['timings']} | total wall time this run: {total} s")

    summary.to_csv(os.path.join(C.RESULTS_DIR, 'test_summary_light.csv'), index=False)
    with open(os.path.join(C.RESULTS_DIR, 'run_info_light.json'), 'w') as f:
        json.dump({'branch_a_model': C.BRANCH_A_MODEL, 'branch_a_features': cols,
                   'weight_b': C.WEIGHT_B, 'latency_a': lat_a, 'latency_b': lat_b,
                   'stage_timings_s': _STATE['timings'], 'total_wall_time_s': total}, f, indent=2, default=str)
    EV.plot_curves(y_te, {k: v[1] for k, v in scores.items()},
                   os.path.join(C.RESULTS_DIR, 'curves_light.png'))
    print(f"\nSaved results to {os.path.abspath(C.RESULTS_DIR)} and models to {os.path.abspath(C.MODEL_DIR)}")


if __name__ == '__main__':
    main()
