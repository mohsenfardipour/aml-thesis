"""
Checks of aml_v3/rivals.py on made-up data (less than 1 minute). The scores mean nothing.

    python tests/check_rivals.py
"""
import os
import sys
import tempfile

import joblib
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, 'aml_v3'), os.path.join(ROOT, 'tests')]
import config as C
import protocol as P
import graph_ablation as GA
import rivals as R


def check_verdict():
    for (lo, hi), expected in {(0.001, 0.05): 'the rival is better', (0.001, 0.01): 'the rival is better',
                               (-0.01, 0.015): 'the same level', (-0.015, -0.005): 'the same level',
                               (-0.05, -0.001): 'the cascade is better', (-0.03, -0.01): 'the cascade is better',
                               (-0.03, 0.01): 'not decided', (-0.01, 0.03): 'not decided',
                               (-0.02, 0.01): 'not decided', (0.0, 0.03): 'not decided'}.items():
        assert R.verdict(lo, hi, 0.02) == expected, f"wrong verdict for [{lo}, {hi}]: {R.verdict(lo, hi, 0.02)}"
    print("[ok] decision rule")


def expected_matrix(folder, rows, variant):
    """The inputs built row by row, without the classes of the pipeline."""
    tab, day = np.load(os.path.join(folder, 'tab.npy')), np.load(os.path.join(folder, 'day.npy'))
    graph, place = {}, {}
    for d in np.unique(day[rows]):
        graph[d] = np.load(os.path.join(folder, f'graph_{d}.npy'))
        place.update({r: i for i, r in enumerate(np.load(os.path.join(folder, f'graph_rows_{d}.npy')))})
    X = np.array([np.r_[tab[r], graph[day[r]][place[r]].astype(np.float32)] for r in rows], np.float32)
    if variant == 'day':
        return X
    h = (X.shape[1] - 28 - 2) // 6                         # 28 tabular, 2 cycles, 3 blocks per account
    return np.hstack([X[:, :28], X[:, 30:30 + h], X[:, 30 + 3 * h:30 + 4 * h]])


def check_inputs_and_scores(folder):
    import data_features as DF
    import tabular_models as TM
    P.init_worker(folder, {'XGB_N_JOBS': 1}, 1)
    td, seed = C.PROTOCOL_TEST_DAYS[1], C.PROTOCOL_SEEDS[1]
    y, day, rows = R.window_rows(td)
    t = P.day_number(td)
    assert day[rows['sub']].max() < t - 1 and set(day[rows['val']]) == {t - 1} and set(day[rows['test']]) == {t}
    assert y[rows['sub']].sum() == y[day < t - 1].sum() and len(rows['test']) == (day == t).sum()

    # the first 'stats' column is log(1 + outgoing transactions of the source, last 3 days up to the END of the day)
    src, few = np.load(os.path.join(folder, 'src.npy')), rows['test'][::50]
    full_day = [np.log1p(((src == src[r]) & (day > t - C.GRAPH_WINDOW_DAYS) & (day <= t)).sum()) for r in few]
    so_far = [np.log1p(((src[:r + 1] == src[r]) & (day[:r + 1] > t - C.GRAPH_WINDOW_DAYS)).sum()) for r in few]
    assert np.allclose(R.matrix('stats', few, day)[np.arange(len(few))][:, 28], full_day, atol=2e-3), "wrong statistics"
    assert np.allclose(R.matrix('day', few, day)[np.arange(len(few))][:, 30], full_day, atol=2e-3), "wrong graph columns"
    assert not np.allclose(so_far, full_day, atol=2e-3), "this check cannot see the rest of the day"

    n_graph = np.load(os.path.join(folder, f'graph_{t}.npy'), mmap_mode='r').shape[1]
    for name, width in [('A_stats', 28 + (n_graph - 2) // 3), ('A_graph', 28 + n_graph)]:
        variant = R.COLUMNS[name]
        X = {k: expected_matrix(folder, r, variant) for k, r in rows.items()}
        assert X['sub'].shape[1] == width
        saved = joblib.load(R.job_path(folder, name, td, seed))
        model = TM.fit_xgboost(X['sub'], y[rows['sub']], seed=seed)
        for k in ('val', 'test'):
            assert np.array_equal(saved[k], model.predict_proba(X[k])[:, 1]), f"{name}: {k} scores do not belong to these rows"
        # small chunks must give the same result
        old, R.CHUNK = R.CHUNK, 700
        os.remove(R.job_path(folder, name, td, seed))
        R.run_job((name, td, seed))
        R.CHUNK = old
        again = joblib.load(R.job_path(folder, name, td, seed))
        assert np.array_equal(saved['test'], again['test']) and np.array_equal(saved['val'], again['val']), "chunks change the scores"
    print("[ok] columns, rows and scores of A_stats and A_graph")

    # the statistics that are timed are the real ones; other rows than in the timing
    import graph_features as GF
    df, meta = DF.load_or_build_features()
    F = R.stats_features(df['src_id'].to_numpy(), df['dst_id'].to_numpy(), GF.edge_attributes(df), day, t, few, int(meta['n_accounts']))
    X = expected_matrix(folder, few, 'stats')[:, 28:]
    assert np.array_equal(F.astype(np.float32), X), "the timed statistics are wrong"
    print("[ok] timed statistics = the 'stats' columns")


def check_report(folder, res, tests, times, val):
    import evaluation as EV
    from sklearn.metrics import average_precision_score as AP
    n = len(C.PROTOCOL_TEST_DAYS) * len(C.PROTOCOL_SEEDS)
    for t in (res, val):
        assert (t.groupby('model').size() == n).all() and set(t['model']) == set(R.ORDER), "results are missing"
    y, day = np.load(os.path.join(folder, 'y.npy')), np.load(os.path.join(folder, 'day.npy'))
    value = res.set_index(['test_day', 'seed', 'model'])['pr_auc']
    v_value = val.set_index(['test_day', 'seed', 'model'])['val_pr_auc']
    for d in C.PROTOCOL_TEST_DAYS:
        _, va, te = P.split_days(day, d)
        for v in ('stats', 'day'):
            _, choice = P.score_window(folder, d, C.PROTOCOL_SEEDS, None if v == 'day' else GA.g_path(v))
            for s in C.PROTOCOL_SEEDS:
                r = joblib.load(P.job_path(folder, d, s))
                g = r['G'] if v == 'day' else joblib.load(GA.g_path(v)(folder, d, s))
                for m, x in R.old_scores(r, g, choice, 'test').items():     # same as the reused protocol code
                    assert np.isclose(AP(y[te], x), value[d, s, m if m == 'Stage 1' else f'{m} {v}']), f"{m} {v} is not the old one"
        for s in C.PROTOCOL_SEEDS:
            r, x = joblib.load(P.job_path(folder, d, s)), joblib.load(R.job_path(folder, 'A_graph', d, s))
            assert np.isclose(AP(y[te], x['test']), value[d, s, 'A_graph']) and np.isclose(AP(y[va], x['val']), v_value[d, s, 'A_graph'])
            mix = R.rival_scores(r, {'A_graph': x})['A_graph+B'][1]
            q = EV.rank_average(x['val'], r['B']['val'], x['test'], r['B']['test'], 0.5)
            assert np.abs(mix - q).max() < 2 / len(va), "A_graph+B is not the equal mean of validation ranks"

    assert tests.groupby(['group', 'metric']).size().to_dict() == {(g, m): k for g, k in [('primary', 2), ('secondary', 6)] for m in R.METRICS}
    row = tests[(tests['comparison'] == 'A_stats - Cascade stats') & (tests['metric'] == 'pr_auc')].iloc[0]
    mean = res.groupby('model')['pr_auc'].mean()
    assert mean.nunique() == len(mean) and mean.max() < 0.95, "the scores are too similar for these checks"
    assert np.isclose(row['mean_diff'], mean['A_stats'] - mean['Cascade stats']) and row['verdict'] == R.verdict(row['ci_low'], row['ci_high'])
    assert (tests['verdict'] != '').sum() == 4, "the rule is for PR-AUC against the cascades only"
    for name in ('metrics', 'comparisons', 'times', 'validation'):
        assert os.path.exists(os.path.join(C.RESULTS_DIR, f'rivals_{name}.csv'))

    t = times.set_index('model')
    assert t['score_day_total_s'].notna().all(), "a time is missing"
    assert (t.loc[['A', 'B', 'Stage 1'], 'score_day_end_of_day_s'] == 0).all()
    assert (t.drop(index=['A', 'B', 'Stage 1'])['score_day_end_of_day_s'] > 0).all()
    assert list(t.index[t['train_s_4_workers'].isna()]) == ['G stats', 'Cascade stats']
    print("[ok] report: old models unchanged, comparisons, times")


def check_resume(folder):
    files = [os.path.join(folder, f) for f in os.listdir(folder) if f.startswith('rival')]
    assert len(files) == 2 * len(C.PROTOCOL_TEST_DAYS) * len(C.PROTOCOL_SEEDS) + 1
    gone = R.job_path(folder, 'A_graph', C.PROTOCOL_TEST_DAYS[0], C.PROTOCOL_SEEDS[1])
    before, old = {f: os.stat(f).st_mtime_ns for f in files}, joblib.load(gone)
    os.remove(gone)
    res, *_ = R.main(report_only=True)                     # one seed is complete
    assert set(res['seed']) == {C.PROTOCOL_SEEDS[0]} and os.path.exists(os.path.join(C.RESULTS_DIR, 'rivals_partial_metrics.csv'))
    R.main()
    changed = [f for f in files if os.stat(f).st_mtime_ns != before[f]]
    assert changed == [gone], f"resume trained {len(changed)} files again"
    assert np.array_equal(old['test'], joblib.load(gone)['test']), "the resumed job gives other scores"
    print("[ok] resume and partial report")


def main():
    from run_checks import make_data
    check_verdict()
    saved, here = GA.all_settings(), os.getcwd()
    try:
        with tempfile.TemporaryDirectory(prefix='aml_rivals_') as work:
            os.chdir(work)                                 # caches and results stay out of the project
            raw = make_data()                              # its laundering is trivially easy: every PR-AUC would be 1
            raw.loc[np.random.RandomState(0).choice(len(raw), 1500, replace=False), 'Is Laundering'] = 1
            raw.to_csv('a.csv', index=False)
            C.CSV_PATH = os.path.join(work, 'a.csv')
            C.PROTOCOL_TEST_DAYS, C.PROTOCOL_SEEDS, C.PROTOCOL_WORKERS = ['2022-09-10', '2022-09-12'], [42, 100], 2
            C.SEQ_EPOCHS_CLF = C.G_EPOCHS = 1
            C.SEQ_CLF_SAMPLES_PER_EPOCH = C.G_SAMPLES_PER_EPOCH = C.LEGIT_TRAIN_SAMPLE = 10_000
            C.XGB_N_TREES = 20
            C.FUSION_W_GRID, C.CASCADE_FRAC_GRID = [0.5, 0.75], [0.05, 0.1]   # without 0: the cascade is never just stage 1
            P.main()
            try:
                R.main()
                raise AssertionError("rivals.py must ask for graph_ablation.py --structure first")
            except RuntimeError:
                pass
            GA.main(question='structure')
            out = R.main()
            folder = os.path.join(C.ARTIFACT_DIR, os.listdir(C.ARTIFACT_DIR)[0])
            check_report(folder, *out)
            check_inputs_and_scores(folder)
            check_resume(folder)
            os.chdir(here)
    finally:
        os.chdir(here)
        P.W.clear()
        for k, v in saved.items():
            setattr(C, k, v)
    print("\n[ok] RIVALS: ALL CHECKS PASSED")


if __name__ == '__main__':
    main()
