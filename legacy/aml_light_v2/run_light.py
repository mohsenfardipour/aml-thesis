"""
Lightweight dual-view AML pipeline - v2 (multi-seed).

    import run_light
    run_light.main()

What changed vs v1
  * Each branch is trained once per seed in C.SEEDS (PyTorch AND numpy seeded),
    and every seed is cached as its own stage: adding a seed later trains only
    the new one.
  * Branch B selects its best epoch on the FULL validation set (configurable),
    which is far less noisy than the 100k-row subset used before.
  * Reported:
      (1) per-seed results of A, B and the A+B ensemble, with mean +/- std
          (the format used by the dataset authors), and
      (2) the SEED ENSEMBLE: ranks averaged over all seeds within each branch,
          then A and B combined - the model to actually use.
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

_STATE = {'split_recomputed': False, 'dir': None, 'timings': {}}

# earlier single-seed test results, for comparison
PREVIOUS_RUNS = [
    {'model': 'light v1, run 1: ensemble', 'pr_auc': 0.2531, 'recall@1000': 0.3009},
    {'model': 'light v1, run 2: ensemble', 'pr_auc': 0.2309, 'recall@1000': 0.2929},
    {'model': 'full multi-view: hybrid', 'pr_auc': 0.2300, 'recall@1000': 0.2770},
]


def stage(name, fn, depends_on_split=True):
    """Cached stage. Recomputed if missing, forced, or if the training split
    itself was rebuilt in this run (then every cached model is stale)."""
    path = os.path.join(_STATE['dir'], f"{name}.joblib")
    force = name in C.FORCE_RERUN_STAGES or (depends_on_split and _STATE['split_recomputed'])
    if os.path.exists(path) and not force:
        print(f"[stage {name}] loaded from cache")
        _STATE['timings'][name] = 'cached'
        return joblib.load(path)
    print(f"\n[stage {name}] running ...")
    t0 = time.time()
    out = fn()
    joblib.dump(out, path)
    _STATE['timings'][name] = round(time.time() - t0, 1)
    print(f"[stage {name}] done in {time.time() - t0:.0f} s")
    return out


def main():
    t_start = time.time()
    for d in (C.RESULTS_DIR, C.MODEL_DIR):
        os.makedirs(d, exist_ok=True)
    seeds = list(C.SEEDS)
    print(f"Seeds: {seeds}")

    df, meta = DF.load_or_build_features()
    _STATE['dir'] = os.path.join(C.ARTIFACT_DIR, DF._fingerprint(C.CSV_PATH, C.FEATURE_VERSION))
    os.makedirs(_STATE['dir'], exist_ok=True)

    y = df['label'].to_numpy().astype(np.int64)
    tr, va, te = DF.time_split(len(df))
    print("\nTime-based split:")
    for nm, idx in [('train', tr), ('validation', va), ('test', te)]:
        print(f"  {nm:<11} {len(idx):>10,} rows | {int(y[idx].sum()):>6,} laundering ({y[idx].mean() * 100:.3f}%)")

    split_path = os.path.join(_STATE['dir'], 'split.joblib')
    _STATE['split_recomputed'] = not os.path.exists(split_path) or 'split' in C.FORCE_RERUN_STAGES
    sub = stage('split', lambda: DF.training_subsample(tr, y, np.random.RandomState(C.SEED)),
                depends_on_split=False)
    y_sub, y_va, y_te = y[sub], y[va], y[te]
    print(f"Training subsample: {len(sub):,} rows ({int(y_sub.sum()):,} laundering)")

    # rows used to pick the best epoch / tree count
    if C.EARLY_STOP_ON_FULL_VALIDATION:
        es_local = np.arange(len(va))
        es_tag = "esfull"
    else:
        rng_es = np.random.RandomState(C.SEED + 1)
        es_neg = rng_es.choice(np.flatnonzero(y_va == 0),
                               size=min(C.EARLY_STOP_VAL_LEGIT, int((y_va == 0).sum())), replace=False)
        es_local = np.sort(np.r_[np.flatnonzero(y_va == 1), es_neg])
        es_tag = f"es{C.EARLY_STOP_VAL_LEGIT // 1000}k"

    # ------------------------------------------------------------ Branch B
    seq_cache = {}

    def seq_index():
        if 'idx' not in seq_cache:
            import sequence_models as SM
            steps = df[DF.SEQ_STEP_COLS].to_numpy(np.float32)
            mu, sd = steps[tr].mean(0), steps[tr].std(0) + 1e-6
            seq_cache['idx'] = SM.SequenceIndex(df['src_id'].to_numpy(), (steps - mu) / sd)
            seq_cache['mu'], seq_cache['sd'] = mu, sd
        return seq_cache['idx']

    def branch_b_for(seed):
        def _run():
            import torch
            import sequence_models as SM
            torch.manual_seed(seed)
            np.random.seed(seed)
            seq = seq_index()
            model = SM.train_classifier(seq, sub, y_sub, va[es_local], y_va[es_local],
                                        np.random.RandomState(seed))
            out = {'val': SM.predict_proba(model, seq, va), 'test': SM.predict_proba(model, seq, te)}
            if seed == seeds[0]:
                out['latency'] = SM.measure_latency(model, seq, te)
            torch.save({'state_dict': model.state_dict(), 'step_mean': seq_cache['mu'],
                        'step_std': seq_cache['sd'], 'step_cols': DF.SEQ_STEP_COLS},
                       os.path.join(C.MODEL_DIR, f'branch_b_cnn_lstm_seed{seed}.pt'))
            return out
        return stage(f'seq_clf_seed{seed}_{es_tag}_ep{C.SEQ_EPOCHS_CLF}_p{C.EARLY_STOP_PATIENCE}', _run)

    B = {s: branch_b_for(s) for s in seeds}
    seq_cache.clear()

    # ------------------------------------------------------------ Branch A
    cols = [c for c in DF.TABULAR_REALTIME_COLS if c not in C.DROP_FEATURES]
    feat = df[cols]
    X_sub = feat.iloc[sub].to_numpy(np.float32)
    X_va = feat.iloc[va].to_numpy(np.float32)
    X_te = feat.iloc[te].to_numpy(np.float32)
    del feat
    drop_tag = f"_drop-{'-'.join(sorted(C.DROP_FEATURES))}" if C.DROP_FEATURES else ""

    def branch_a_for(seed):
        def _run():
            if C.BRANCH_A_MODEL == 'xgboost':
                model = TM.fit_xgboost(X_sub, y_sub, X_va[es_local], y_va[es_local], seed=seed)
            else:
                model = TM.fit_rf_adaboost(X_sub, y_sub, seed=seed)
            out = {'val': TM.predict_in_chunks(model, X_va), 'test': TM.predict_in_chunks(model, X_te)}
            if seed == seeds[0]:
                out['latency'] = TM.measure_latency(model, X_te)
            joblib.dump({'model': model, 'features': cols},
                        os.path.join(C.MODEL_DIR, f'branch_a_{C.BRANCH_A_MODEL}_seed{seed}.joblib'))
            return out
        return stage(f'branch_a_{C.BRANCH_A_MODEL}{drop_tag}_seed{seed}_{es_tag}', _run)

    A = {s: branch_a_for(s) for s in seeds}

    # ------------------------------------------- (1) per-seed results, mean +/- std
    def evaluate(name, s_val, s_test):
        r = {'model': name, **EV.ranking_metrics(y_te, s_test)}
        thr = EV.threshold_for_fpr(y_va, s_val)
        r.update({f'at_fpr_budget_{k}': v for k, v in EV.decision_metrics(y_te, s_test >= thr).items()})
        return r

    per_seed = []
    for s in seeds:
        ens_v = EV.rank_average(A[s]['val'], B[s]['val'], A[s]['val'], B[s]['val'])
        ens_t = EV.rank_average(A[s]['val'], B[s]['val'], A[s]['test'], B[s]['test'])
        ra = EV.ranking_metrics(y_te, A[s]['test'])
        rb = EV.ranking_metrics(y_te, B[s]['test'])
        re_ = evaluate('ensemble', ens_v, ens_t)
        per_seed.append({'seed': s, 'A_pr_auc': ra['pr_auc'], 'B_pr_auc': rb['pr_auc'],
                         'ens_pr_auc': re_['pr_auc'], 'ens_recall@1000': re_['recall@1000'],
                         'ens_f1_at_budget': re_['at_fpr_budget_f1']})
    ps = pd.DataFrame(per_seed)

    print("\n" + "=" * 90)
    print("(1) PER-SEED TEST RESULTS (each row = one independent single-seed model)")
    print("=" * 90)
    print(ps.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nmean +/- std over seeds:")
    for c in ['A_pr_auc', 'B_pr_auc', 'ens_pr_auc', 'ens_recall@1000', 'ens_f1_at_budget']:
        print(f"  {c:<18} {ps[c].mean():.4f} +/- {ps[c].std(ddof=1) if len(ps) > 1 else 0.0:.4f}")

    # ------------------------------------------- (2) seed ensemble (the final model)
    def seed_avg(branch, split):
        return np.mean([EV.to_quantiles(branch[s]['val'], branch[s][split]) for s in seeds], axis=0)

    A_val, A_test = seed_avg(A, 'val'), seed_avg(A, 'test')
    B_val, B_test = seed_avg(B, 'val'), seed_avg(B, 'test')
    ens_val = (1 - C.WEIGHT_B) * A_val + C.WEIGHT_B * B_val
    ens_test = (1 - C.WEIGHT_B) * A_test + C.WEIGHT_B * B_test

    final = pd.DataFrame([
        evaluate(f'A: XGBoost, {len(seeds)}-seed average', A_val, A_test),
        evaluate(f'B: CNN-LSTM, {len(seeds)}-seed average', B_val, B_test),
        evaluate(f'Ensemble A+B ({len(seeds)} seeds each)', ens_val, ens_test),
    ])
    show = ['model', 'roc_auc', 'pr_auc', 'recall@500', 'recall@1000', 'precision@1000', 'recall@5000',
            'at_fpr_budget_recall', 'at_fpr_budget_precision', 'at_fpr_budget_f1']
    print("\n" + "=" * 90)
    print(f"(2) SEED-ENSEMBLE TEST RESULTS (decision columns: FPR budget {C.FPR_BUDGET} chosen on validation)")
    print("=" * 90)
    show = [c for c in show if c in final.columns]
    print(final[show].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\nComparison with earlier single-seed runs (same time split, same test set):")
    cmp_rows = [{'model': f'v2 seed ensemble', 'pr_auc': final.iloc[2]['pr_auc'],
                 'recall@1000': final.iloc[2]['recall@1000']},
                {'model': f'v2 single-seed mean ({len(seeds)} seeds)', 'pr_auc': ps['ens_pr_auc'].mean(),
                 'recall@1000': ps['ens_recall@1000'].mean()}] + PREVIOUS_RUNS
    print(pd.DataFrame(cmp_rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    lat_a = A[seeds[0]].get('latency', 'cached')
    lat_b = B[seeds[0]].get('latency', 'cached')
    total = round(time.time() - t_start, 1)
    print(f"\nLatency per model  A: {lat_a} | B: {lat_b}")
    print(f"(the seed ensemble runs {len(seeds)} models per branch: multiply single-transaction latency accordingly)")
    print(f"Stage timings (s): {_STATE['timings']}\nTotal wall time this run: {total} s")

    ps.to_csv(os.path.join(C.RESULTS_DIR, 'per_seed_results.csv'), index=False)
    final.to_csv(os.path.join(C.RESULTS_DIR, 'seed_ensemble_results.csv'), index=False)
    with open(os.path.join(C.RESULTS_DIR, 'run_info_v2.json'), 'w') as f:
        json.dump({'seeds': seeds, 'early_stop_full_validation': C.EARLY_STOP_ON_FULL_VALIDATION,
                   'latency_a': lat_a, 'latency_b': lat_b, 'stage_timings_s': _STATE['timings'],
                   'total_wall_time_s': total}, f, indent=2, default=str)
    EV.plot_curves(y_te, {'A (seed avg)': A_test, 'B (seed avg)': B_test, 'Ensemble A+B': ens_test},
                   os.path.join(C.RESULTS_DIR, 'curves_v2.png'))
    print(f"\nSaved results to {os.path.abspath(C.RESULTS_DIR)}")


if __name__ == '__main__':
    main()
