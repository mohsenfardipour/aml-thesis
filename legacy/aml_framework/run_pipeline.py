"""
End-to-end multi-view AML pipeline.

    python run_pipeline.py

Stages (each cached in ARTIFACT_DIR; a re-run skips finished stages):
  1. features      view (a): tabular metadata + heuristic rules  (feature cache)
  2. split         time-based train / validation / test + training subsample
  3. seq_ae        view (b): 1D-CNN-LSTM autoencoder embeddings (legit-only training)
  4. seq_clf       Branch B: 1D-CNN-LSTM classifier with Focal Loss
  5. graph_vgae    view (c): GNN + VAE account embeddings (training-period graph)
  6. clusters      HDBSCAN behavioral clusters of accounts
  7. novelty       One-Class SVM on normal embeddings (novel typologies)
  8. mi_select     mRMR mutual-information selection across all views
  9. tier1         real-time AdaBoost + Random Forest (no label-history fields)
 10. branch_a      XGBoost on tabular + graph embeddings
 11. tier2         offline Stacking (ExtraTrees + AdaBoost + XGBoost -> logistic)
 12. evaluation    hybrid fusion, NSGA-II Pareto thresholds, test-set report
"""
import os
import json
import time

import joblib
import numpy as np
import pandas as pd

import config as C
import data_features as DF
import representation_tools as RT
import tabular_models as TM
import pareto_eval as PE

_STATE = {'recomputed': False, 'dir': None}


def stage(name, fn):
    path = os.path.join(_STATE['dir'], f"{name}.joblib")
    force = name in C.FORCE_RERUN_STAGES or (C.CASCADE_RECOMPUTE and _STATE['recomputed'])
    if os.path.exists(path) and not force:
        print(f"\n[stage {name}] loaded from cache")
        return joblib.load(path)
    print(f"\n[stage {name}] running ...")
    t0 = time.time()
    out = fn()
    joblib.dump(out, path)
    _STATE['recomputed'] = True
    print(f"[stage {name}] done in {time.time() - t0:.0f} s")
    return out


def main():
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    df, meta = DF.load_or_build_features()
    fp = DF._fingerprint(C.CSV_PATH, C.FEATURE_VERSION)
    _STATE['dir'] = os.path.join(C.ARTIFACT_DIR, fp)
    os.makedirs(_STATE['dir'], exist_ok=True)

    y = df['label'].to_numpy().astype(np.int64)
    n, n_nodes = len(df), int(meta['n_accounts'])
    tr, va, te = DF.time_split(n)
    print("\nTime-based split:")
    for nm, idx in [('train', tr), ('validation', va), ('test', te)]:
        print(f"  {nm:<11} {len(idx):>10,} rows | {int(y[idx].sum()):>6,} laundering "
              f"({y[idx].mean() * 100:.3f}%)")

    # ------------------------------------------------------------------ split
    sub = stage('split', lambda: DF.training_subsample(tr, y, np.random.RandomState(C.SEED)))
    work = np.r_[sub, va, te]                       # rows that need every view
    s_sub = slice(0, len(sub))
    s_va = slice(len(sub), len(sub) + len(va))
    s_te = slice(len(sub) + len(va), len(work))
    y_sub, y_va, y_te = y[sub], y[va], y[te]
    print(f"Training subsample: {len(sub):,} rows ({int(y_sub.sum()):,} laundering)")

    rng_es = np.random.RandomState(C.SEED + 1)
    es_pos = np.flatnonzero(y_va == 1)
    es_neg = rng_es.choice(np.flatnonzero(y_va == 0), size=min(C.EARLY_STOP_VAL_LEGIT, int((y_va == 0).sum())), replace=False)
    es_local = np.sort(np.r_[es_pos, es_neg])        # positions inside the validation block

    # ------------------------------------------------- sequence index (shared)
    seq_cache = {}

    def seq_index():
        if 'idx' not in seq_cache:
            import sequence_models as SM
            steps = df[DF.SEQ_STEP_COLS].to_numpy(np.float32)
            mu, sd = steps[tr].mean(0), steps[tr].std(0) + 1e-6
            seq_cache['idx'] = SM.SequenceIndex(df['src_id'].to_numpy(), (steps - mu) / sd)
        return seq_cache['idx']

    def run_seq_ae():
        import sequence_models as SM
        rng = np.random.RandomState(C.SEED)
        legit_tr = tr[y[tr] == 0]
        rows = rng.choice(legit_tr, size=min(C.SEQ_AE_TRAIN_SAMPLES, len(legit_tr)), replace=False)
        model = SM.train_autoencoder(seq_index(), rows, rng)
        return SM.encode(model, seq_index(), work)

    seq_emb = stage('seq_ae', run_seq_ae)

    def run_seq_clf():
        import sequence_models as SM
        model = SM.train_classifier(seq_index(), sub, y_sub, va[es_local], y_va[es_local],
                                    np.random.RandomState(C.SEED))
        return {'val': SM.predict_proba(model, seq_index(), va),
                'test': SM.predict_proba(model, seq_index(), te)}

    branch_b = stage('seq_clf', run_seq_clf)
    seq_cache.clear()

    # ------------------------------------------------------------------ graph
    def run_graph():
        import graph_models as GM
        X, seen = GM.build_node_features(df, tr, n_nodes)
        A, edges = GM.build_adjacency(df, tr, n_nodes)
        print(f"  graph: {n_nodes:,} accounts ({int(seen.sum()):,} active in training), "
              f"{len(edges):,} undirected edges")
        Z = GM.train_vgae(X, A, edges, seen, np.random.RandomState(C.SEED))
        return {'Z': Z, 'seen': seen}

    graph = stage('graph_vgae', run_graph)
    Z, seen = graph['Z'], graph['seen']

    clusters = stage('clusters', lambda: RT.cluster_accounts(Z, seen, np.random.RandomState(C.SEED)))

    # ------------------------------------------------------- assemble views
    import graph_models as GM_light  # only numpy helpers are used here
    tab_cols = list(DF.TABULAR_REALTIME_COLS)
    hist_cols = list(DF.LABEL_HISTORY_COLS) if C.USE_LABEL_HISTORY else []
    X_tab = df[tab_cols + hist_cols].to_numpy(np.float32)[work]
    X_graph, graph_names = GM_light.transaction_graph_features(df, work, Z, seen)
    src_cl = clusters[df['src_id'].to_numpy()[work]].astype(np.float32)
    dst_cl = clusters[df['dst_id'].to_numpy()[work]].astype(np.float32)
    X_graph = np.hstack([X_graph, src_cl[:, None], dst_cl[:, None]])
    graph_names = graph_names + ['src_behavior_cluster', 'dst_behavior_cluster']
    seq_names = [f'seq_emb_{i}' for i in range(seq_emb.shape[1])]

    # ---------------------------------------------------------------- novelty
    def run_novelty():
        g_emb = X_graph[:, :2 * Z.shape[1]]
        E = np.hstack([seq_emb, g_emb])
        legit_sub = np.flatnonzero(y_sub == 0)
        det = RT.NoveltyDetector().fit(E[s_sub][legit_sub], np.random.RandomState(C.SEED))
        return det.score(E)

    novelty = stage('novelty', run_novelty)

    X_all = np.hstack([X_tab, X_graph, seq_emb, novelty[:, None]])
    names_all = tab_cols + hist_cols + graph_names + seq_names + ['ocsvm_novelty_score']
    n_tab_graph = len(tab_cols) + len(hist_cols) + len(graph_names)

    # ---------------------------------------------------- MI feature selection
    selected = stage('mi_select', lambda: RT.mrmr_select(
        X_all[s_sub], y_sub, names_all, C.MI_TOP_K, np.random.RandomState(C.SEED))[0])
    sel_names = [names_all[i] for i in selected]
    branch_a_cols = [i for i in selected if i < n_tab_graph] or list(range(n_tab_graph))
    print(f"Selected features ({len(selected)}): {sel_names}")

    # -------------------------------------------------------------- Tier 1
    def run_tier1():
        rt_idx = list(range(len(tab_cols)))                 # real-time tabular only
        model = TM.fit_tier1(X_all[s_sub][:, rt_idx], y_sub)
        lat = TM.measure_latency(model, X_all[s_te][:, rt_idx])
        joblib.dump(model, os.path.join(_STATE['dir'], 'tier1_model_for_deployment.joblib'))
        print(f"  Tier 1 latency: {lat}")
        return {'val': TM.predict_in_chunks(model, X_all[s_va][:, rt_idx]),
                'test': TM.predict_in_chunks(model, X_all[s_te][:, rt_idx]), 'latency': lat}

    tier1 = stage('tier1', run_tier1)

    # ------------------------------------------------------------ Branch A
    def run_branch_a():
        X_va = X_all[s_va][:, branch_a_cols]
        model = TM.fit_branch_a(X_all[s_sub][:, branch_a_cols], y_sub, X_va[es_local], y_va[es_local])
        return {'val': TM.predict_in_chunks(model, X_va),
                'test': TM.predict_in_chunks(model, X_all[s_te][:, branch_a_cols])}

    branch_a = stage('branch_a', run_branch_a)

    # -------------------------------------------------------------- Tier 2
    def run_tier2():
        model = TM.fit_tier2(X_all[s_sub][:, selected], y_sub)
        return {'val': TM.predict_in_chunks(model, X_all[s_va][:, selected]),
                'test': TM.predict_in_chunks(model, X_all[s_te][:, selected])}

    tier2 = stage('tier2', run_tier2)

    # ----------------------------------------------------------- evaluation
    scores = {
        'tier1_realtime': tier1,
        'tier2_stacking': tier2,
        'branch_a_xgboost': branch_a,
        'branch_b_cnn_lstm': branch_b,
        'ocsvm_novelty': {'val': novelty[s_va], 'test': novelty[s_te]},
    }
    qa_v = PE.to_quantiles(branch_a['val'], branch_a['val'])
    qb_v = PE.to_quantiles(branch_b['val'], branch_b['val'])
    qa_t = PE.to_quantiles(branch_a['val'], branch_a['test'])
    qb_t = PE.to_quantiles(branch_b['val'], branch_b['test'])
    scores['hybrid_A+B'] = {'val': (qa_v + qb_v) / 2, 'test': (qa_t + qb_t) / 2}

    rows = []
    for name, s in scores.items():
        r = {'model': name, **PE.ranking_metrics(y_te, s['test'])}
        thr = PE.threshold_for_fpr(y_va, s['val'], C.FPR_BUDGET)
        d = PE.decision_metrics(y_te, s['test'] >= thr)
        r.update({f'at_fpr_budget_{k}': v for k, v in d.items()})
        rows.append(r)

    # NSGA-II over the base model scores (hybrid is derived, so not re-used)
    fusion_names = ['tier1_realtime', 'tier2_stacking', 'branch_a_xgboost', 'branch_b_cnn_lstm', 'ocsvm_novelty']
    S_val = np.column_stack([PE.to_quantiles(scores[m]['val'], scores[m]['val']) for m in fusion_names])
    S_te = np.column_stack([PE.to_quantiles(scores[m]['val'], scores[m]['test']) for m in fusion_names])
    cl_va = clusters[df['src_id'].to_numpy()[va]]
    cl_te = clusters[df['src_id'].to_numpy()[te]]
    g_va, g_te, group_names = PE.cluster_groups(cl_va, cl_te, C.NSGA_MAX_CLUSTER_GROUPS)

    print("\n[NSGA-II] optimizing fusion weights + per-cluster thresholds on validation ...")
    front, M = PE.run_nsga2(S_val, y_va, g_va, len(group_names))
    front_df = PE.front_table(front, M, fusion_names, group_names)
    picks = PE.pick_operating_points(front)

    for label, idx in picks.items():
        fused_te, alert_te = PE.apply_solution(front[idx], M, S_te, g_te)
        r = {'model': f'nsga2_{label}', **PE.ranking_metrics(y_te, fused_te)}
        r.update({f'at_fpr_budget_{k}': v for k, v in PE.decision_metrics(y_te, alert_te).items()})
        r['val_objectives(recall,fpr,recall@K)'] = tuple(round(v, 4) for v in front[idx].fitness.values)
        rows.append(r)

    summary = pd.DataFrame(rows)
    k_show = C.RECALL_AT_K if C.RECALL_AT_K in C.ALERT_BUDGETS else C.ALERT_BUDGETS[0]
    show = ['model', 'roc_auc', 'pr_auc', f'recall@{k_show}', f'precision@{k_show}',
            'at_fpr_budget_recall', 'at_fpr_budget_precision', 'at_fpr_budget_fpr', 'at_fpr_budget_alerts']
    print("\n" + "=" * 100)
    print(f"TEST-SET RESULTS  (decision columns use FPR budget {C.FPR_BUDGET} chosen on validation;"
          f" NSGA-II rows use their own Pareto thresholds)")
    print("=" * 100)
    print(summary[show].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nTier 1 latency: {tier1['latency']}")

    # cluster profile (descriptive, training period)
    cl_tr = clusters[df['src_id'].to_numpy()[tr]]
    prof = (pd.DataFrame({'cluster': cl_tr, 'label': y[tr]}).groupby('cluster')['label']
            .agg(train_transactions='size', train_laundering_rate='mean').reset_index())

    summary.to_csv(os.path.join(C.RESULTS_DIR, 'test_summary.csv'), index=False)
    front_df.to_csv(os.path.join(C.RESULTS_DIR, 'pareto_front_validation.csv'), index=False)
    prof.to_csv(os.path.join(C.RESULTS_DIR, 'behavior_cluster_profile.csv'), index=False)
    with open(os.path.join(C.RESULTS_DIR, 'selected_features.json'), 'w') as f:
        json.dump(sel_names, f, indent=2)
    _plot_front(front_df, front, picks)
    print(f"\nSaved results to {os.path.abspath(C.RESULTS_DIR)}")


def _plot_front(front_df, front, picks):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    sc = ax.scatter(front_df['val_fpr'], front_df['val_recall'], c=front_df['val_recall_at_k'],
                    cmap='viridis', s=25)
    for label, idx in picks.items():
        r, f, _ = front[idx].fitness.values
        ax.scatter([f], [r], marker='*', s=220, edgecolor='black', label=label)
    ax.axvline(C.FPR_BUDGET, ls='--', c='gray', lw=1, label=f'FPR budget {C.FPR_BUDGET}')
    ax.set_xlabel('False-positive rate (validation)')
    ax.set_ylabel('Recall (validation)')
    ax.set_title('NSGA-II Pareto front: detection vs. investigation workload')
    fig.colorbar(sc, label=f'Recall@{C.RECALL_AT_K}')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(C.RESULTS_DIR, 'pareto_front.png'), dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    main()
