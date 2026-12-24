"""
v3 pipeline: light real-time stage + graph review stage.

    import run_v3
    run_v3.main()

Stage 1 (real-time):  A (XGBoost, tabular)  B (CNN-LSTM, sequence)  H (hybrid of both)
Stage 2 (review)   :  G (decoupled GNN with PNA-style aggregators + cycle counts)
Combinations reported on the test set:
  * stage 1 alone          ({A,B} or {A,B,H}, chosen on validation)
  * full fusion            every transaction scored by stage 1 + G
  * two-stage cascade      only the top-N stage-1 candidates are re-scored by G
All choices (stage-1 set, fusion weight, N and weight of the cascade) are made
on VALIDATION; the test set is only used for the final numbers.
"""
import os
import sys
import json
import hashlib
import time

import joblib
import numpy as np
import pandas as pd

import config as C
import data_features as DF
import tabular_models as TM
import evaluation as EV

_STATE = {'split_recomputed': False, 'dir': None, 'timings': {}}

PREVIOUS = [
    {'model': 'light v2: A+B, 5-seed ensemble', 'pr_auc': 0.2351, 'recall@1000': 0.2823},
    {'model': 'light v2: A+B, single-seed mean', 'pr_auc': 0.2355, 'recall@1000': 0.2855},
    {'model': 'full multi-view (heavy, 95 min)', 'pr_auc': 0.2300, 'recall@1000': 0.2770},
]


def settings_hash():
    """Short hash of every setting that can change a cached stage."""
    used = {k: v for k, v in vars(C).items() if k.isupper() and k not in C.NOT_IN_CACHE_KEY}
    return hashlib.md5(json.dumps(used, sort_keys=True, default=str).encode()).hexdigest()[:10]


def stage(name, fn, depends_on_split=True):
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
    print(f"Seeds: {seeds} | hybrid H: {C.RUN_HYBRID} | graph G: {C.RUN_GRAPH}")

    df, meta = DF.load_or_build_features()
    _STATE['dir'] = os.path.join(C.ARTIFACT_DIR, f"{DF._fingerprint(C.CSV_PATH, C.FEATURE_VERSION)}_{settings_hash()}")
    os.makedirs(_STATE['dir'], exist_ok=True)
    print(f"Artifact folder: {_STATE['dir']}")

    y = df['label'].to_numpy().astype(np.int64)
    tr, va, te = DF.time_split(len(df))
    print("\nTime-based split:")
    for nm, idx in [('train', tr), ('validation', va), ('test', te)]:
        print(f"  {nm:<11} {len(idx):>10,} rows | {int(y[idx].sum()):>6,} laundering ({y[idx].mean() * 100:.3f}%)")

    _STATE['split_recomputed'] = (not os.path.exists(os.path.join(_STATE['dir'], 'split.joblib'))
                                  or 'split' in C.FORCE_RERUN_STAGES)
    sub = stage('split', lambda: DF.training_subsample(tr, y, np.random.RandomState(C.SEED)),
                depends_on_split=False)
    y_sub, y_va, y_te = y[sub], y[va], y[te]
    print(f"Training subsample: {len(sub):,} rows ({int(y_sub.sum()):,} laundering)")

    if C.EARLY_STOP_ON_FULL_VALIDATION:
        es_local, es_tag = np.arange(len(va)), "esfull"
    else:
        rng_es = np.random.RandomState(C.SEED + 1)
        es_neg = rng_es.choice(np.flatnonzero(y_va == 0),
                               size=min(C.EARLY_STOP_VAL_LEGIT, int((y_va == 0).sum())), replace=False)
        es_local = np.sort(np.r_[np.flatnonzero(y_va == 1), es_neg])
        es_tag = f"es{C.EARLY_STOP_VAL_LEGIT // 1000}k"

    # ---------------------------------------------------- tabular matrices
    cols = [c for c in DF.TABULAR_REALTIME_COLS if c not in C.DROP_FEATURES]
    feat = df[cols]
    X_sub = feat.iloc[sub].to_numpy(np.float32)
    X_va = feat.iloc[va].to_numpy(np.float32)
    X_te = feat.iloc[te].to_numpy(np.float32)
    del feat
    tab_mu, tab_sd = X_sub.mean(axis=0), X_sub.std(axis=0) + 1e-6
    std = lambda X: ((X - tab_mu) / tab_sd).astype(np.float32)
    drop_tag = f"_drop-{'-'.join(sorted(C.DROP_FEATURES))}" if C.DROP_FEATURES else ""

    # ------------------------------------------------------------ Branch A
    def branch_a_for(seed):
        def _run():
            model = (TM.fit_xgboost(X_sub, y_sub, seed=seed) if C.BRANCH_A_MODEL == 'xgboost'
                     else TM.fit_rf_adaboost(X_sub, y_sub, seed=seed))
            out = {'val': TM.predict_in_chunks(model, X_va), 'test': TM.predict_in_chunks(model, X_te)}
            if seed == seeds[0]:
                out['latency'] = TM.measure_latency(model, X_te)
            joblib.dump({'model': model, 'features': cols},
                        os.path.join(C.MODEL_DIR, f'branch_a_{C.BRANCH_A_MODEL}_seed{seed}.joblib'))
            return out
        return stage(f'branch_a_{C.BRANCH_A_MODEL}{drop_tag}_seed{seed}_trees{C.XGB_N_TREES}', _run)

    A = {s: branch_a_for(s) for s in seeds}

    # ---------------------------------------------- Branches B and H (torch)
    cache = {}

    def seq_index():
        if 'seq' not in cache:
            import sequence_models as SM
            steps = df[DF.SEQ_STEP_COLS].to_numpy(np.float32)
            mu, sd = steps[tr].mean(0), steps[tr].std(0) + 1e-6
            cache['seq'] = SM.SequenceIndex(df['src_id'].to_numpy(), (steps - mu) / sd)
            cache['seq_mu'], cache['seq_sd'] = mu, sd
        return cache['seq']

    def tab_matrix():
        if 'tab' not in cache:
            import sequence_models as SM
            rows = np.r_[sub, va, te]
            cache['tab'] = SM.TabMatrix(rows, np.vstack([std(X_sub), std(X_va), std(X_te)]))
        return cache['tab']

    def neural_branch_for(seed, kind):
        def _run():
            import torch
            import sequence_models as SM
            torch.manual_seed(seed)
            np.random.seed(seed)
            seq = seq_index()
            if kind == 'B':
                model = SM.SeqClassifier(seq.n_feat)
                inputs = seq.batch
            else:
                tab = tab_matrix()
                model = SM.HybridClassifier(seq.n_feat, tab.n_feat)
                inputs = lambda r: (*seq.batch(r), tab.get(r))
            model = SM.train(model, inputs, sub, y_sub, va[es_local], y_va[es_local],
                             np.random.RandomState(seed), tag=f"{kind} seed {seed}")
            out = {'val': SM.predict(model, inputs, va), 'test': SM.predict(model, inputs, te)}
            if seed == seeds[0]:
                out['latency'] = SM.measure_latency(model, inputs, te)
            torch.save({'state_dict': model.state_dict(), 'step_mean': cache['seq_mu'], 'step_std': cache['seq_sd'],
                        'tab_mean': tab_mu, 'tab_std': tab_sd, 'tab_cols': cols, 'step_cols': DF.SEQ_STEP_COLS},
                       os.path.join(C.MODEL_DIR, f'branch_{kind}_seed{seed}.pt'))
            return out
        name = 'seq_clf' if kind == 'B' else 'hybrid'
        return stage(f'{name}_seed{seed}_{es_tag}_ep{C.SEQ_EPOCHS_CLF}_p{C.EARLY_STOP_PATIENCE}', _run)

    B = {s: neural_branch_for(s, 'B') for s in seeds}
    H = {s: neural_branch_for(s, 'H') for s in seeds} if C.RUN_HYBRID else {}
    cache.clear()

    # ------------------------------------------------------- Branch G (graph)
    G = {}
    if C.RUN_GRAPH:
        def run_graph_features():
            import graph_features as GF
            src_all = df['src_id'].to_numpy()
            dst_all = df['dst_id'].to_numpy()
            R_all = GF.edge_attributes(df)
            n_nodes = int(meta['n_accounts'])
            W = len(tr)
            windows = {'train': np.arange(0, W),
                       'val': np.arange(va[-1] + 1 - W, va[-1] + 1),
                       'test': np.arange(len(df) - W, len(df))}
            paths = {}
            t0 = time.time()
            view = GF.build_view(src_all, dst_all, R_all, windows['train'], n_nodes)
            h_mu, h_sd = GF.node_stats(view)
            print(f"  train window: {view['H'].shape[1]} node features per account ({time.time() - t0:.0f} s)")
            for split, rows, X_tab, dtype in [('sub', sub, X_sub, np.float32),
                                              ('val', va, X_va, np.float16),
                                              ('test', te, X_te, np.float16)]:
                if split != 'sub':
                    del view
                    view = GF.build_view(src_all, dst_all, R_all, windows[split], n_nodes)
                Xg = GF.edge_features(view, rows, src_all, dst_all, std(X_tab), h_mu, h_sd, dtype=dtype)
                paths[split] = os.path.join(_STATE['dir'], f'graph_features_{split}.npy')
                np.save(paths[split], Xg)
                print(f"  {split}: {Xg.shape[0]:,} transactions x {Xg.shape[1]} graph features "
                      f"({time.time() - t0:.0f} s)")
                del Xg
            del view, R_all
            return {'paths': paths}

        gpaths = stage(f'graph_features_cap{C.G_CYCLE_DEGREE_CAP}', run_graph_features)['paths']

        def graph_for(seed):
            def _run():
                import torch
                import graph_model as GM
                Xs = np.load(gpaths['sub'])
                Xv = np.load(gpaths['val'], mmap_mode='r')
                Xt = np.load(gpaths['test'], mmap_mode='r')
                X_es = Xv if C.EARLY_STOP_ON_FULL_VALIDATION else np.asarray(Xv[es_local])
                model = GM.train(Xs, y_sub, X_es, y_va[es_local], seed)
                out = {'val': GM.predict(model, Xv), 'test': GM.predict(model, Xt)}
                if seed == seeds[0]:
                    out['latency'] = GM.measure_latency(model, Xt)
                torch.save(model.state_dict(), os.path.join(C.MODEL_DIR, f'branch_G_seed{seed}.pt'))
                return out
            return stage(f'graph_mlp_seed{seed}_cap{C.G_CYCLE_DEGREE_CAP}_{es_tag}', _run)

        G = {s: graph_for(s) for s in seeds}

    # ============================================================ evaluation
    keep = np.ones(len(te), bool)
    if C.REPORT_LAST_DAY:
        end = (pd.Timestamp(C.REPORT_LAST_DAY) + pd.Timedelta(days=1) - pd.Timestamp('1970-01-01')).total_seconds()
        keep = df['ts'].to_numpy()[te] < end
        print(f"Test rows after {C.REPORT_LAST_DAY}: {(~keep).sum():,} ({int(y_te[~keep].sum())} laundering)")
        if y_te[keep].sum() == 0:
            raise ValueError("No laundering is left in the test set up to REPORT_LAST_DAY. "
                             "Set REPORT_LAST_DAY in config.py for this dataset, or None.")

    def evaluate(name, s_val, s_test):
        r = {'model': name, **EV.ranking_metrics(y_te, s_test)}
        thr = EV.threshold_for_fpr(y_va, s_val)
        r.update({f'at_fpr_budget_{k}': v for k, v in EV.decision_metrics(y_te, s_test >= thr).items()})
        thr_f1 = EV.threshold_for_best_f1(y_va, s_val)
        r['f1_val_tuned'] = EV.decision_metrics(y_te, s_test >= thr_f1)['f1']
        if not keep.all():                                    # same scores and threshold, sparse last days left out
            k = {**EV.ranking_metrics(y_te[keep], s_test[keep]),
                 'f1_at_budget': EV.decision_metrics(y_te[keep], s_test[keep] >= thr)['f1'],
                 'f1_val_tuned': EV.decision_metrics(y_te[keep], s_test[keep] >= thr_f1)['f1']}
            r.update({f'notail_{m}': v for m, v in k.items()})
        return r

    def seed_avg(branch, split):
        return np.mean([EV.to_quantiles(branch[s]['val'], branch[s][split]) for s in seeds], axis=0)

    branches = {'A': A, 'B': B}
    if H:
        branches['H'] = H
    if G:
        branches['G'] = G
    avg = {k: (seed_avg(v, 'val'), seed_avg(v, 'test')) for k, v in branches.items()}

    # stage-1 set chosen on validation
    s1_options = {'A+B': ['A', 'B']}
    if H:
        s1_options['A+B+H'] = ['A', 'B', 'H']
    s1_scores = {}
    for name, members in s1_options.items():
        sv = EV.rank_mean([avg[m][0] for m in members], [avg[m][0] for m in members])
        st = EV.rank_mean([avg[m][0] for m in members], [avg[m][1] for m in members])
        s1_scores[name] = (sv, st, EV.ranking_metrics(y_va, sv)['pr_auc'])
    s1_name = max(s1_scores, key=lambda k: s1_scores[k][2])
    print("\nStage-1 choice on VALIDATION (PR-AUC): " +
          ", ".join(f"{k}={v[2]:.4f}" for k, v in s1_scores.items()) + f" -> using {s1_name}")
    s1_val, s1_test = s1_scores[s1_name][0], s1_scores[s1_name][1]
    q1_val, q1_test = EV.to_quantiles(s1_val, s1_val), EV.to_quantiles(s1_val, s1_test)

    rows = [evaluate(f'A: XGBoost', *avg['A']), evaluate(f'B: CNN-LSTM', *avg['B'])]
    if H:
        rows.append(evaluate('H: hybrid seq+tab network', *avg['H']))
    for name, (sv, st, _) in s1_scores.items():
        rows.append(evaluate(f'Stage 1: {name} (rank avg)', sv, st))

    cascade_info = {}
    if G:
        rows.append(evaluate('G: graph (decoupled GNN)', *avg['G']))
        qg_val, qg_test = EV.to_quantiles(avg['G'][0], avg['G'][0]), EV.to_quantiles(avg['G'][0], avg['G'][1])
        (w_f, ap_f), grid = EV.select_on_validation(y_va, q1_val, qg_val)
        n_c, w_c = int(grid.iloc[0]['n_candidates']), float(grid.iloc[0]['w_graph'])
        print(f"Full fusion on VALIDATION: best graph weight {w_f} (PR-AUC {ap_f:.4f})")
        print(f"Cascade on VALIDATION: best N={n_c}, graph weight {w_c} "
              f"(PR-AUC {grid.iloc[0]['val_pr_auc']:.4f}); top of the grid:")
        print(grid.head(6).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

        rows.append(evaluate(f'Full fusion: {s1_name} + G (w={w_f})',
                             EV.fuse(q1_val, qg_val, w_f), EV.fuse(q1_test, qg_test, w_f)))
        casc_val, _ = EV.cascade(q1_val, qg_val, n_c, w_c)
        casc_test, cand = EV.cascade(q1_test, qg_test, n_c, w_c)
        rows.append(evaluate(f'Cascade: top-{n_c} of {s1_name} re-scored by G (w={w_c})', casc_val, casc_test))
        cand_recall = y_te[cand].sum() / max(y_te.sum(), 1)
        cascade_info = {'stage1': s1_name, 'n_candidates': n_c, 'w_graph': w_c, 'fusion_w': w_f,
                        'test_laundering_inside_candidates': float(cand_recall)}
        print(f"Test laundering inside the {n_c} stage-1 candidates: {cand_recall * 100:.1f}% "
              f"(the most the cascade can recover)")
        grid.to_csv(os.path.join(C.RESULTS_DIR, 'cascade_grid_validation.csv'), index=False)

    final = pd.DataFrame(rows)
    show = ['model', 'roc_auc', 'pr_auc', 'recall@500', 'recall@1000', 'precision@1000', 'recall@5000',
            'at_fpr_budget_recall', 'at_fpr_budget_precision', 'at_fpr_budget_f1', 'f1_val_tuned']
    show = [c for c in show if c in final.columns]
    print("\n" + "=" * 110)
    print(f"TEST RESULTS ({len(seeds)}-seed averages; decision columns: FPR budget {C.FPR_BUDGET} chosen on validation)")
    print("=" * 110)
    print(final[show].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    if not keep.all():
        show = ['model'] + [f'notail_{c}' for c in ['roc_auc', 'pr_auc', 'recall@500', 'recall@1000',
                                                    'precision@1000', 'recall@5000', 'f1_at_budget']]
        print(f"\nSAME MODELS, TEST ROWS UP TO {C.REPORT_LAST_DAY} ONLY")
        print(final[show].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # ------------------------------------------------ per-seed mean +/- std
    per_seed = []
    for s in seeds:
        r = {'seed': s}
        for k, br in branches.items():
            e = evaluate(k, br[s]['val'], br[s]['test'])
            r[f'{k}_pr_auc'], r[f'{k}_f1_val_tuned'] = e['pr_auc'], e['f1_val_tuned']
            r[f'{k}_notail_pr_auc'] = e.get('notail_pr_auc', e['pr_auc'])
        mem = s1_options[s1_name]
        sv = EV.rank_mean([branches[m][s]['val'] for m in mem], [branches[m][s]['val'] for m in mem])
        st = EV.rank_mean([branches[m][s]['val'] for m in mem], [branches[m][s]['test'] for m in mem])
        e1 = evaluate('s1', sv, st)
        r['stage1_pr_auc'], r['stage1_f1_at_budget'] = e1['pr_auc'], e1['at_fpr_budget_f1']
        r['stage1_notail_pr_auc'] = e1.get('notail_pr_auc', e1['pr_auc'])
        r['stage1_f1_val_tuned'] = e1['f1_val_tuned']
        r['stage1_notail_f1_val_tuned'] = e1.get('notail_f1_val_tuned', e1['f1_val_tuned'])
        if G:
            q1v, q1t = EV.to_quantiles(sv, sv), EV.to_quantiles(sv, st)
            qgv = EV.to_quantiles(G[s]['val'], G[s]['val'])
            qgt = EV.to_quantiles(G[s]['val'], G[s]['test'])
            cv, _ = EV.cascade(q1v, qgv, cascade_info['n_candidates'], cascade_info['w_graph'])
            ct, _ = EV.cascade(q1t, qgt, cascade_info['n_candidates'], cascade_info['w_graph'])
            e2 = evaluate('cascade', cv, ct)
            r['cascade_pr_auc'], r['cascade_f1_at_budget'] = e2['pr_auc'], e2['at_fpr_budget_f1']
            r['cascade_notail_pr_auc'] = e2.get('notail_pr_auc', e2['pr_auc'])
            r['cascade_f1_val_tuned'] = e2['f1_val_tuned']
            r['cascade_notail_f1_val_tuned'] = e2.get('notail_f1_val_tuned', e2['f1_val_tuned'])
        per_seed.append(r)
    ps = pd.DataFrame(per_seed)
    print("\nPER-SEED TEST RESULTS (each row = one independent single-seed system):")
    print(ps.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("mean +/- std over seeds:")
    for c in [c for c in ps.columns if c != 'seed']:
        print(f"  {c:<22} {ps[c].mean():.4f} +/- {ps[c].std(ddof=1) if len(ps) > 1 else 0.0:.4f}")

    same_split = abs(C.TRAIN_FRAC - 0.70) < 1e-9 and abs(C.VAL_FRAC - 0.15) < 1e-9
    print("\nComparison with earlier results (same time split, whole test set):" if same_split else "\nBest model:")
    best = final.sort_values('pr_auc', ascending=False).iloc[0]
    cmp_rows = [{'model': f'v3 best: {best["model"]}', 'pr_auc': best['pr_auc'],
                 'recall@1000': best['recall@1000']}] + (PREVIOUS if same_split else [])
    print(pd.DataFrame(cmp_rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    lat = {k: br[seeds[0]].get('latency', 'cached') for k, br in branches.items()}
    total = round(time.time() - t_start, 1)
    print(f"\nLatency per model (one seed): {lat}")
    print(f"Stage timings (s): {_STATE['timings']}\nTotal wall time this run: {total} s")

    final.to_csv(os.path.join(C.RESULTS_DIR, 'test_results_v3.csv'), index=False)
    ps.to_csv(os.path.join(C.RESULTS_DIR, 'per_seed_results_v3.csv'), index=False)
    with open(os.path.join(C.RESULTS_DIR, 'run_info_v3.json'), 'w') as f:
        json.dump({'seeds': seeds, 'stage1': s1_name, 'cascade': cascade_info, 'latency': lat,
                   'stage_timings_s': _STATE['timings'], 'total_wall_time_s': total}, f, indent=2, default=str)
    curves = {f'Stage 1 ({s1_name})': s1_test}
    if G:
        curves['G alone'] = avg['G'][1]
        curves['Cascade'] = casc_test
    EV.plot_curves(y_te, curves, os.path.join(C.RESULTS_DIR, 'curves_v3.png'))
    print(f"\nSaved results to {os.path.abspath(C.RESULTS_DIR)}")


def literature_split():
    """60/20/20 split of the AMLworld papers, with the seeds of the protocol. Results go to their own folder."""
    C.TRAIN_FRAC, C.VAL_FRAC = 0.60, 0.20
    C.SEEDS = C.PROTOCOL_SEEDS
    C.RESULTS_DIR, C.MODEL_DIR = C.RESULTS_DIR + '_60_20_20', C.MODEL_DIR + '_60_20_20'
    main()


if __name__ == '__main__':
    if '--literature-split' in sys.argv:
        literature_split()
    else:
        main()
