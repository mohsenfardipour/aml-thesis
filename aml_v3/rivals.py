"""
Simple rivals of the cascade: is the second stage needed? (track A of docs/EXPERIMENT_PLAN.md)

    python rivals.py            # after protocol.py and graph_ablation.py --structure; run again to resume
    python rivals.py --report   # only the tables, from the finished jobs

Two new models. Both are the XGBoost of branch A with more columns, same rows, seeds and settings, no tuning:
  A_stats : 28 features + full-day statistics of both accounts (the columns of G 'stats')
  A_graph : 28 features + all graph columns (the columns of G 'day')
Both know the rest of the day, like stage 2 of the cascade and unlike stage 1.
One job = (model, test day, seed). The jobs are ordered by seed, so a stopped run still has complete seeds,
and --report then uses only those seeds.
One A_graph job on LI-Small took 86 s with one thread. A worker needs about 1.3 GB, plus shared file pages.
"""
import os
import sys
import time
import json
import multiprocessing as mp

import joblib
import numpy as np
import pandas as pd

import config as C
import protocol as P
import graph_ablation as GA

COLUMNS = {'A_stats': 'stats', 'A_graph': 'day'}          # model -> graph columns, names of graph_ablation.py
CHUNK = 50_000                                            # rows in memory at once; 522 columns are wide
TIMING_REPEATS = 3                                        # the median is reported
METRICS = ['pr_auc', 'recall@500', 'recall@1000', 'recall@5000']
CASCADE_PAIRS = {'primary': [('A_stats', 'Cascade stats'), ('A_graph', 'Cascade day')],
                 'secondary': [('A_stats+B', 'Cascade stats'), ('A_graph+B', 'Cascade day')]}
STAGE1_PAIRS = [(m, 'Stage 1') for m in ('A_stats', 'A_graph', 'A_stats+B', 'A_graph+B')]
KNOWS_REST_OF_DAY = {
    'A': 'no', 'B': 'no', 'Stage 1': 'no', 'A_stats': 'yes, for every row', 'A_graph': 'yes, for every row',
    'A_stats+B': 'yes, for every row (B: no)', 'A_graph+B': 'yes, for every row (B: no)',
    'G stats': 'yes, for every row', 'G day': 'yes, for every row',
    'Cascade stats': 'only stage 2, for the candidates', 'Cascade day': 'only stage 2, for the candidates'}
ORDER = list(KNOWS_REST_OF_DAY)


# ---------------------------------------------------------------------------
# Step 1: training
# ---------------------------------------------------------------------------
def job_path(folder, model, test_day, seed):
    return os.path.join(folder, f'rival_{model}_{test_day}_seed{seed}.joblib')


def read_rows(X):
    """All rows of a lazy matrix, read in chunks, so that only one full copy is in memory."""
    out = np.empty(X.shape, np.float32)
    for i in range(0, len(X), CHUNK):
        out[i:i + CHUNK] = X[i:i + CHUNK]
    return out


def window_rows(test_day):
    """Labels, days and the same training, validation and test rows as protocol.run_job."""
    y, day = np.asarray(P.W['y']), np.asarray(P.W['day'])
    tr, va, te = P.split_days(day, test_day)
    return y, day, {'sub': P.training_rows(tr, y, P.W['priority']), 'val': va, 'test': te}


def matrix(variant, rows, day, mu=None, sd=None):
    return GA.graph_rows(variant, rows, day, np.asarray(P.W['tab'][rows]), mu, sd)


def run_job(job):
    name, test_day, seed = job
    import tabular_models as TM
    y, day, rows = window_rows(test_day)
    X = {k: matrix(COLUMNS[name], r, day) for k, r in rows.items()}
    Xs = read_rows(X['sub'])
    t0 = time.time()
    model = TM.fit_xgboost(Xs, y[rows['sub']], seed=seed)
    t1 = time.time()
    del Xs
    out = {k: TM.predict_in_chunks(model, X[k], CHUNK) for k in ('val', 'test')}
    out['seconds'] = {'fit': t1 - t0, 'predict': time.time() - t1}
    path = job_path(P.W['folder'], name, test_day, seed)
    joblib.dump(out, path + '.tmp')
    os.replace(path + '.tmp', path)
    return f"{name} {test_day} seed {seed}: fit {t1 - t0:.0f} s, predict {out['seconds']['predict']:.0f} s"


# ---------------------------------------------------------------------------
# Step 2: time, measured alone with one thread. No metric is computed here
# ---------------------------------------------------------------------------
def timing_path(folder):
    return os.path.join(folder, 'rivals_timing.json')


def stats_features(src, dst, R, day, d, rows, n_nodes):
    """Only the 'stats' columns of protocol.graph_day, without the work for neighbours and cycles."""
    import graph_features as GF
    window = np.flatnonzero((day > d - C.GRAPH_WINDOW_DAYS) & (day <= d))
    s, t, R = src[window], dst[window], R[window]
    cnt_o, *out_stats = GF._group_stats(s, R, n_nodes)
    cnt_i, *in_stats = GF._group_stats(t, R, n_nodes)
    keys = np.unique(s.astype(np.int64) * n_nodes + t)                 # distinct pairs
    counts = [cnt_o, cnt_i, np.bincount(keys // n_nodes, minlength=n_nodes), np.bincount(keys % n_nodes, minlength=n_nodes)]
    H = np.hstack([np.log1p(c)[:, None] for c in counts] + out_stats + in_stats).astype(np.float32)
    return np.hstack([H[src[rows]], H[dst[rows]]]).astype(np.float16)


def measure_times(test_day):
    """Seconds to score one whole day, step by step, and seconds to train the tabular and graph models."""
    import data_features as DF
    import graph_features as GF
    import tabular_models as TM
    import sequence_models as SM
    import graph_model as GM
    folder, seed = P.W['folder'], C.PROTOCOL_SEEDS[0]
    y, day, rows = window_rows(test_day)
    d, te = P.day_number(test_day), rows['test']
    T = {'test_day': test_day, 'rows': len(te)}

    def clock(name, f, repeats=TIMING_REPEATS):
        seconds = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            result = f()
            seconds.append(time.perf_counter() - t0)
        T[name] = float(np.median(seconds))
        print(f"  {name}: {T[name]:.2f} s", flush=True)
        return result

    # features at the end of the day, for all rows and for the candidates only
    score_a = joblib.load(P.job_path(folder, test_day, seed))['A']['test']
    n = max(int(max(C.CASCADE_FRAC_GRID) * len(te)), 1)
    where = {'all': np.arange(len(te)), 'candidates': np.sort(np.argsort(-score_a)[:n])}
    T['candidates'] = n
    df, meta = DF.load_or_build_features()
    args = (df['src_id'].to_numpy(), df['dst_id'].to_numpy(), GF.edge_attributes(df), day, d)
    n_nodes = int(meta['n_accounts'])
    del df
    F = {}
    for part, pos in where.items():
        F['stats', part] = clock(f'features_stats_{part}', lambda: stats_features(*args, te[pos], n_nodes))
        F['day', part] = clock(f'features_day_{part}', lambda: P.graph_day(*args, te[pos], n_nodes)[1])
        cols = GA.structure_columns('stats', F['day', part].shape[1])
        assert np.array_equal(F['stats', part], F['day', part][:, cols]), "the timed statistics are not the 'stats' columns"
    del args

    tab = np.asarray(P.W['tab'][te])

    def score(predict, variant, part):
        """Joins the tabular and the graph features in chunks, like a daily job would do."""
        t, g = tab[where[part]], F[variant, part]
        return np.concatenate([predict(np.hstack([t[i:i + CHUNK], g[i:i + CHUNK]])) for i in range(0, len(t), CHUNK)])

    sub, va = rows['sub'], rows['val']
    Xs = np.asarray(P.W['tab'][sub])
    model = clock('train_A', lambda: TM.fit_xgboost(Xs, y[sub], seed=seed), 1)
    clock('predict_A', lambda: TM.predict_in_chunks(model, tab, CHUNK))
    for name, variant in COLUMNS.items():
        Xs = read_rows(matrix(variant, sub, day))
        model = clock(f'train_{name}', lambda: TM.fit_xgboost(Xs, y[sub], seed=seed), 1)
        clock(f'predict_{name}', lambda: score(lambda X: TM.predict_in_chunks(model, X), variant, 'all'))
        mu, sd = Xs.mean(0), Xs.std(0) + 1e-6
        Xs = (Xs - mu) / sd
        net = clock(f'train_G {variant}', lambda: GM.train(Xs, y[sub], matrix(variant, va, day, mu, sd), y[va], seed), 1)
        for part in where:
            clock(f'predict_G {variant}_{part}', lambda: score(lambda X: GM.predict(net, (X - mu) / sd), variant, part))
    del Xs, F

    # the speed of these two networks does not depend on their weights, so they are not trained here
    steps = np.asarray(P.W['steps'])
    seq = SM.SequenceIndex(np.asarray(P.W['src']), (steps - steps.mean(0)) / (steps.std(0) + 1e-6))
    std_tab = SM.TabMatrix(te, (tab - tab.mean(0)) / (tab.std(0) + 1e-6))
    clock('predict_B', lambda: SM.predict(SM.SeqClassifier(seq.n_feat), seq.batch, te))
    clock('predict_H', lambda: SM.predict(SM.HybridClassifier(seq.n_feat, tab.shape[1]),
                                          lambda r: (*seq.batch(r), std_tab.get(r)), te))
    with open(timing_path(folder) + '.tmp', 'w') as f:
        json.dump(T, f, indent=2)
    os.replace(timing_path(folder) + '.tmp', timing_path(folder))
    return T


def time_table(folder, choices, seeds):
    """One row per model. choices: the table of the report, for the members of stage 1."""
    stage1 = choices.drop_duplicates('test_day').set_index('test_day')['stage1'].str.split('+')
    jobs = [(d, s) for d in C.PROTOCOL_TEST_DAYS for s in seeds]
    sec = {j: dict(joblib.load(P.job_path(folder, *j))['seconds']) for j in jobs}
    for d, s in jobs:
        for m in COLUMNS:
            sec[d, s][m] = sum(joblib.load(job_path(folder, m, d, s))['seconds'].values())
    T = {}
    if os.path.exists(timing_path(folder)):
        with open(timing_path(folder)) as f:
            T = json.load(f)
    nan = float('nan')
    t = lambda *names: sum(T.get(n, nan) for n in names)
    rows = []
    for model in ORDER:
        def parts(d):                                     # the trained models inside this model
            out = []
            for p in model.replace('Cascade ', 'Stage 1+G ').split('+'):
                out += stage1[d] if p == 'Stage 1' else ['G' if p == 'G day' else p]
            return out
        # G stats was trained by graph_ablation.py, which did not save its seconds -> empty
        train = np.mean([sum(sec[d, s].get(p, nan) for p in parts(d)) for d, s in jobs])
        members = parts(T['test_day']) if T and T['test_day'] in stage1 else []
        live = t(*[f'predict_{p}' for p in members if p in ('A', 'B', 'H')]) if members else nan
        end = 0.0
        variant = {'A_stats': 'stats', 'A_stats+B': 'stats', 'A_graph': 'day', 'A_graph+B': 'day'}.get(model, model.split()[-1])
        if model.startswith('A_'):
            end = t(f'features_{variant}_all', f"predict_{model.split('+')[0]}")
        elif model.startswith(('G', 'Cascade')):
            part = 'all' if model.startswith('G') else 'candidates'
            end = t(f'features_{variant}_{part}', f'predict_G {variant}_{part}')
        rows.append({'model': model, 'train_s_4_workers': train, 'train_s_alone': T.get(f'train_{model}', nan),
                     'score_day_stage1_s': live, 'score_day_end_of_day_s': end, 'score_day_total_s': live + end})
    return pd.DataFrame(rows), T


# ---------------------------------------------------------------------------
# Step 3: report
# ---------------------------------------------------------------------------
def verdict(lo, hi, margin=None):
    """Decision rule of the plan for d = rival - cascade in PR-AUC, from the 95% interval of d."""
    margin = C.EQUIVALENCE_MARGIN if margin is None else margin
    if lo > 0:
        return 'the rival is better'
    if -margin < lo and hi < margin:
        return 'the same level'
    if hi < 0:
        return 'the cascade is better'
    return 'not decided'


def finished_seeds(folder):
    return [s for s in C.PROTOCOL_SEEDS
            if all(os.path.exists(job_path(folder, m, d, s)) for m in COLUMNS for d in C.PROTOCOL_TEST_DAYS)]


def rival_scores(r, rivals):
    """Validation and test scores of the rivals, alone and as the mean rank with B."""
    out = {}
    for m, x in rivals.items():
        out[m] = (x['val'], x['test'])
        out[m + '+B'] = tuple(np.mean([P.rank01(a['val'], a[p]) for a in (x, r['B'])], axis=0) for p in ('val', 'test'))
    return out


def old_scores(r, g, choice, part):
    """Scores of Stage 1, G and Cascade on 'val' or 'test', built again from the saved choice of P.score_window
    (which returns test metrics only). r, g: saved scores of a protocol job and of branch G."""
    members = choice['stage1'].split('+')
    s1 = {p: np.mean([P.rank01(r[k]['val'], r[k][p]) for k in members], axis=0) for p in ('val', part)}
    q1, qg = P.rank01(s1['val'], s1[part]), P.rank01(g['val'], g[part])
    return {'Stage 1': s1[part], 'G': g[part], 'Cascade': P.cascade(q1, qg, choice['cascade_share'], choice['cascade_w'])}


def report(folder):
    import evaluation as EV
    from sklearn.metrics import average_precision_score as AP
    seeds = finished_seeds(folder)
    if not seeds:
        raise RuntimeError("No seed is finished for all test days. Run rivals.py first.")
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    partial = len(seeds) < len(C.PROTOCOL_SEEDS)
    if partial:
        print(f"\nPARTIAL REPORT: only {len(seeds)} of {len(C.PROTOCOL_SEEDS)} seeds are finished. Do not decide with it.")
    y, day = np.load(os.path.join(folder, 'y.npy')), np.load(os.path.join(folder, 'day.npy'))
    res, val, choices = [], [], []
    for d in C.PROTOCOL_TEST_DAYS:
        _, va, te = P.split_days(day, d)
        yv, yt = y[va], y[te]
        ch = {}
        for v in ('stats', 'day'):                        # the cascade exactly as before, chosen with all seeds
            rows, ch[v] = P.score_window(folder, d, list(C.PROTOCOL_SEEDS), None if v == 'day' else GA.g_path(v))
            keep = ['G', 'Cascade'] + (['A', 'B', 'Stage 1'] if v == 'day' else [])
            res += [{**r, 'model': f"{r['model']} {v}" if r['model'] in ('G', 'Cascade') else r['model']}
                    for r in rows if r['model'] in keep and r['seed'] in seeds]
            choices.append({'graph': v, **ch[v]})
        for s in seeds:
            r = joblib.load(P.job_path(folder, d, s))
            new = rival_scores(r, {m: joblib.load(job_path(folder, m, d, s)) for m in COLUMNS})
            V = {'A': r['A']['val'], 'B': r['B']['val'], **{m: x[0] for m, x in new.items()}}
            for v, g in [('stats', joblib.load(GA.g_path('stats')(folder, d, s))), ('day', r['G'])]:
                for m, x in old_scores(r, g, ch[v], 'val').items():
                    V[m if m == 'Stage 1' else f'{m} {v}'] = x
            val += [{'test_day': d, 'seed': s, 'model': m, 'val_pr_auc': AP(yv, V[m])} for m in ORDER]
            for m, (sv, st) in new.items():
                f1 = EV.decision_metrics(yt, st >= EV.threshold_for_fpr(yv, sv))['f1']
                res.append({'test_day': d, 'seed': s, 'model': m, **EV.ranking_metrics(yt, st), 'f1_at_budget': f1})
    res, val, choices = pd.DataFrame(res), pd.DataFrame(val), pd.DataFrame(choices)
    val.insert(1, 'val_day', (pd.to_datetime(val['test_day']) - pd.Timedelta(days=1)).dt.strftime('%Y-%m-%d'))

    fmt = lambda x: f"{x:.4f}"
    print("\nWHICH MODEL KNOWS THE REST OF THE DAY (also later transactions of the same day)?")
    print(pd.Series(KNOWS_REST_OF_DAY).to_string())
    print("\nCHOICES OF THE CASCADE, MADE ON THE VALIDATION DAYS (the rivals have no choice)")
    print(choices.to_string(index=False))
    print(f"\nVALIDATION PR-AUC PER VALIDATION DAY (mean over {len(seeds)} seeds)")
    table = val.pivot_table(index='model', columns='val_day', values='val_pr_auc').loc[ORDER]
    print(table.assign(mean=table.mean(axis=1)).to_string(float_format=fmt))
    print("Slightly optimistic for every model except A, A_stats and A_graph: the best epochs of B, H and G and the share and\n"
          "weight of the cascade were chosen on this same day. All days but the first are also test days of another window.")
    print(f"\nTEST PR-AUC PER DAY (exploratory; mean over {len(seeds)} seeds)")
    print(res.pivot_table(index='model', columns='test_day', values='pr_auc').loc[ORDER].to_string(float_format=fmt))
    per_seed = res.drop(columns='test_day').groupby(['model', 'seed']).mean().groupby('model')
    m, sd = per_seed.mean().loc[ORDER], per_seed.std().loc[ORDER]
    for title, cols in [("MEAN OVER TEST DAYS, +/- std over seeds", ['pr_auc'] + [f'recall@{k}' for k in C.ALERT_BUDGETS] + ['f1_at_budget']),
                        ("PRECISION AT FIXED RECALL, mean over test days, +/- std over seeds",
                         [f'precision@recall{r * 100:g}%' for r in C.RECALL_LEVELS])]:
        print("\n" + title)
        print(pd.DataFrame({c: [f"{a:.4f} +/- {b:.4f}" for a, b in zip(m[c], sd[c])] for c in cols}, index=ORDER).to_string())

    tests = []
    for group, pairs in [('primary', CASCADE_PAIRS['primary']), ('secondary', CASCADE_PAIRS['secondary'] + STAGE1_PAIRS)]:
        for metric in METRICS:
            t = [P.compare(res, a, b, metric) for a, b in pairs]
            for r, (a, b), p in zip(t, pairs, P.holm([r['wilcoxon_p'] for r in t])):
                r.update(group=group, p_holm=p,
                         verdict=verdict(r['ci_low'], r['ci_high']) if metric == 'pr_auc' and b != 'Stage 1' else '')
            tests += t
    tests = pd.DataFrame(tests)
    tests.insert(0, 'group', tests.pop('group'))
    for group in ('primary', 'secondary'):
        print(f"\n{group.upper()} COMPARISONS (95% interval: bootstrap over the test days; Holm within this group and metric)")
        print(tests[tests['group'] == group].drop(columns=['group', 'verdict']).to_string(index=False, float_format=fmt))
    print(f"\nDECISION RULE OF THE PLAN, d = rival - cascade in PR-AUC, this dataset, margin {C.EQUIVALENCE_MARGIN}")
    rule = tests[tests['verdict'] != '']
    for _, r in rule.iterrows():
        print(f"  [{r['group']}] {r['comparison']}: d = {r['mean_diff']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}], "
              f"better on {r['days_better']} days -> {r['verdict'].upper()}; mean d >= 0: {'yes' if r['mean_diff'] >= 0 else 'no'}")
    stop = rule['verdict'].isin(['the rival is better', 'the same level']).any()
    print("  STOP AND ASK THE OWNER: " + ("YES, because of this dataset alone." if stop else
          "not because of this dataset alone. Still YES if a rival has mean d >= 0 in both datasets: compare the two reports."))

    times, T = time_table(folder, choices, seeds)
    print("\nTIME IN SECONDS (one dataset)")
    print(times.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    print("train_s_4_workers: mean per job, scoring of both days included, 4 jobs at a time with one thread each. Noisy: the jobs\n"
          "  shared the CPU, and the runs were on different days. NaN for G stats: its seconds were not saved.\n"
          "train_s_alone: one training, nothing else of this script running, one thread. No graph feature time in both columns.")
    if T:
        print(f"score_day: {T['rows']:,} rows of {T['test_day']}, one thread, median of {TIMING_REPEATS}. stage1 = A, B, H: this work can be\n"
              "  done during the day. end_of_day = work that must wait for the last transaction: statistics of ALL accounts of the\n"
              f"  window, features of the scored rows, prediction. The cascade scores {T['candidates']:,} candidates (largest share).\n"
              "  Not included: the 28 tabular features, the sequence index, loading of files; every model needs the first one.")
        with open(os.path.join(folder, 'prepared.json')) as f:
            cost = pd.DataFrame(json.load(f)['cost'])
        cost['all_features_s'] = cost['account_statistics_s'] + cost['features_all_rows_s']
        print("End-of-day time of all graph features as measured by protocol.py. 'account_statistics' holds the neighbour averages too,\n"
              f"so the time of 'stats' alone cannot be read from it; measured here: {T['features_stats_all']:.1f} s against "
              f"{T['features_day_all']:.1f} s for all columns.")
        print(cost[['day', 'rows', 'account_statistics_s', 'features_all_rows_s', 'all_features_s']].to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    for name, t in [('metrics', res), ('comparisons', tests), ('times', times), ('validation', val)]:
        t.to_csv(os.path.join(C.RESULTS_DIR, f"rivals_{'partial_' if partial else ''}{name}.csv"), index=False)
    return res, tests, times, val


def main(report_only=False):
    import data_features as DF
    from run_v3 import settings_hash
    folder = os.path.abspath(os.path.join(
        C.ARTIFACT_DIR, f"protocol_{DF._fingerprint(C.CSV_PATH, C.FEATURE_VERSION)}_{settings_hash()}"))
    print(f"Artifact folder: {folder}")
    needed = [f(folder, d, s) for f in (P.job_path, GA.g_path('stats')) for d in C.PROTOCOL_TEST_DAYS for s in C.PROTOCOL_SEEDS]
    missing = [p for p in [os.path.join(folder, 'prepared.json')] + needed if not os.path.exists(p)]
    if missing:
        raise RuntimeError(f"{len(missing)} files are missing, for example {missing[0]}. "
                           "Run protocol.py and graph_ablation.py --structure with the same settings first.")
    if not report_only:
        t0 = time.time()
        threads = max(1, (os.cpu_count() or 1) // C.PROTOCOL_WORKERS)
        os.environ.update({k: str(threads) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')},
                          OMP_WAIT_POLICY='PASSIVE')              # see protocol.py
        jobs = [(m, d, s) for s in C.PROTOCOL_SEEDS for d in C.PROTOCOL_TEST_DAYS for m in COLUMNS
                if not os.path.exists(job_path(folder, m, d, s))]
        print(f"{len(jobs)} jobs to run", flush=True)
        if jobs:
            settings = {**GA.all_settings(), 'XGB_N_JOBS': threads}
            with mp.get_context('spawn').Pool(C.PROTOCOL_WORKERS, P.init_worker, (folder, settings, threads)) as pool:
                for i, msg in enumerate(pool.imap_unordered(run_job, jobs, chunksize=1), 1):
                    print(f"[{i}/{len(jobs)}, {(time.time() - t0) / 60:.0f} min] {msg}", flush=True)
        if not os.path.exists(timing_path(folder)):
            y_day = np.load(os.path.join(folder, 'day.npy'), mmap_mode='r')
            largest = max(C.PROTOCOL_TEST_DAYS, key=lambda d: int((y_day == P.day_number(d)).sum()))
            print(f"Time measurement on {largest}, one process with one thread", flush=True)
            os.environ.update({k: '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')})
            with mp.get_context('spawn').Pool(1, P.init_worker, (folder, {**GA.all_settings(), 'XGB_N_JOBS': 1}, 1)) as pool:
                pool.apply(measure_times, (largest,))
    return report(folder)


if __name__ == '__main__':
    main(report_only='--report' in sys.argv)
