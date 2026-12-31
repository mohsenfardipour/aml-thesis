"""
Final evaluation protocol: rolling origin, several seeds, daily review, paired statistics.

    python protocol.py            # train everything that is missing, then report
    python protocol.py --report   # only the report, from the finished jobs

Each test window is one whole day. The day before it is the validation day, and all
earlier days are the training period. One job = one (test day, seed) pair; it trains
A, B, H and G and is saved, so an interrupted run continues where it stopped.

Graph branch: daily review. The features of a transaction come from the last
GRAPH_WINDOW_DAYS days, up to the end of its own day, for training, validation and test alike.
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

DAY = 86_400
W = {}                                        # arrays opened by a worker process


def day_number(text):
    return int((pd.Timestamp(text) - pd.Timestamp('1970-01-01')).days)


def split_days(day, test_day):
    """Row numbers of the training period, the validation day and the test day."""
    t = day_number(test_day)
    return np.flatnonzero(day < t - 1), np.flatnonzero(day == t - 1), np.flatnonzero(day == t)


def training_rows(train_idx, y, priority):
    """All laundering + the LEGIT_TRAIN_SAMPLE legitimate rows with the smallest random
    number. This is a uniform random sample, and the windows share most of their rows."""
    legit = train_idx[y[train_idx] == 0]
    n = min(C.LEGIT_TRAIN_SAMPLE, len(legit))
    legit = legit[np.argpartition(priority[legit], n - 1)[:n]]
    return np.sort(np.r_[train_idx[y[train_idx] == 1], legit])


# ---------------------------------------------------------------------------
# Step 1: arrays shared by all jobs
# ---------------------------------------------------------------------------
def graph_day(src, dst, R, day, d, rows, n_nodes):
    """Graph features (cycles + node vectors of both accounts) of `rows`, all on day d."""
    import graph_features as GF
    window = np.flatnonzero((day > d - C.GRAPH_WINDOW_DAYS) & (day <= d))
    t0 = time.time()
    view = GF.build_view(src, dst, R, window, n_nodes)
    t1 = time.time()
    empty = np.empty((len(rows), 0), np.float32)
    X = GF.edge_features(view, rows, src, dst, empty, 0.0, 1.0, dtype=np.float16)
    return view, X, t1 - t0, time.time() - t1


def prepare(folder):
    import data_features as DF
    import graph_features as GF
    done = os.path.join(folder, 'prepared.json')
    if os.path.exists(done):
        print("Shared arrays: loaded from cache")
        return
    df, meta = DF.load_or_build_features()
    y = df['label'].to_numpy().astype(np.int64)
    day = df['ts'].to_numpy() // DAY
    src, dst = df['src_id'].to_numpy(), df['dst_id'].to_numpy()
    priority = np.random.RandomState(C.SEED).rand(len(df))
    cols = [c for c in DF.TABULAR_REALTIME_COLS if c not in C.DROP_FEATURES]
    for name, a in [('y', y), ('day', day), ('src', src), ('priority', priority),
                    ('tab', df[cols].to_numpy(np.float32)), ('steps', df[DF.SEQ_STEP_COLS].to_numpy(np.float32))]:
        np.save(os.path.join(folder, f'{name}.npy'), a)

    # every row of the validation and test days, but only the sampled rows of other days
    needed = np.zeros(len(df), bool)
    for td in C.PROTOCOL_TEST_DAYS:
        tr, va, te = split_days(day, td)
        needed[training_rows(tr, y, priority)] = needed[va] = needed[te] = True
    R = GF.edge_attributes(df)
    n_nodes = int(meta['n_accounts'])
    del df
    test_days = {day_number(d) for d in C.PROTOCOL_TEST_DAYS}
    cost = []
    for d in range(int(day[0]), max(test_days) + 1):
        rows = np.flatnonzero((day == d) & needed)
        if not len(rows):
            continue
        view, X, t_view, t_rows = graph_day(src, dst, R, day, d, rows, n_nodes)
        np.save(os.path.join(folder, f'graph_{d}.npy'), X)
        np.save(os.path.join(folder, f'graph_rows_{d}.npy'), rows)
        if d in test_days:                    # what does scoring only 1% of the day save?
            few = np.sort(np.random.RandomState(0).choice(rows, max(len(rows) // 100, 1), replace=False))
            t0 = time.time()
            GF.edge_features(view, few, src, dst, np.empty((len(few), 0), np.float32), 0.0, 1.0)
            cost.append({'day': str(pd.Timestamp(d, unit='D').date()), 'rows': len(rows),
                         'account_statistics_s': t_view, 'features_all_rows_s': t_rows,
                         'features_1pct_rows_s': time.time() - t0})
        print(f"  graph day {pd.Timestamp(d, unit='D').date()}: {len(rows):,} rows, {t_view + t_rows:.0f} s", flush=True)
        del view, X
    with open(done, 'w') as f:
        json.dump({'cost': cost}, f, indent=2)


# ---------------------------------------------------------------------------
# Step 2: one job = one test day and one seed
# ---------------------------------------------------------------------------
class GraphRows:
    """Graph features + tabular features of the given rows, standardized when they are read."""

    def __init__(self, folder, rows, day, tab, mu=None, sd=None):
        self.parts, self.where = [], np.empty((len(rows), 2), np.int64)
        d_rows = day[rows]
        for d in np.unique(d_rows):
            m = d_rows == d
            all_rows = np.load(os.path.join(folder, f'graph_rows_{d}.npy'))
            pos = np.searchsorted(all_rows, rows[m])
            assert np.array_equal(all_rows[pos], rows[m]), "graph features are missing for some rows"
            self.where[m] = np.c_[np.full(m.sum(), len(self.parts)), pos]
            self.parts.append(np.load(os.path.join(folder, f'graph_{d}.npy'), mmap_mode='r'))
        self.tab, self.mu, self.sd = tab, mu, sd
        self.shape = (len(rows), tab.shape[1] + self.parts[0].shape[1])

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, i):
        w = self.where[i]
        G = np.empty((len(w), self.shape[1] - self.tab.shape[1]), np.float32)
        for p in np.unique(w[:, 0]):
            m = w[:, 0] == p
            G[m] = self.parts[p][w[m, 1]]
        X = np.hstack([self.tab[i], G])
        return X if self.mu is None else (X - self.mu) / self.sd


def init_worker(folder, settings, threads):
    for k, v in settings.items():
        setattr(C, k, v)
    import torch
    import sequence_models                    # its import sets the thread count, so ours comes after
    torch.set_num_threads(threads)
    W['folder'] = folder
    for name in ['y', 'day', 'src', 'priority', 'tab', 'steps']:
        W[name] = np.load(os.path.join(folder, f'{name}.npy'), mmap_mode='r')


def job_path(folder, test_day, seed):
    return os.path.join(folder, f'job_{test_day}_seed{seed}.joblib')


def run_job(job):
    test_day, seed = job
    import torch
    import tabular_models as TM
    import sequence_models as SM
    import graph_model as GM
    y, day = np.asarray(W['y']), np.asarray(W['day'])
    tr, va, te = split_days(day, test_day)
    sub = training_rows(tr, y, W['priority'])
    X = {k: np.asarray(W['tab'][r]) for k, r in [('sub', sub), ('val', va), ('test', te)]}
    mu, sd = X['sub'].mean(0), X['sub'].std(0) + 1e-6
    out = {'seconds': {}}

    t0 = time.time()
    model = TM.fit_xgboost(X['sub'], y[sub], seed=seed)
    out['A'] = {k: TM.predict_in_chunks(model, X[k]) for k in ('val', 'test')}
    out['seconds']['A'] = time.time() - t0

    if W.get('seq_day') != test_day:          # the sequences are standardized with the training period
        steps = np.asarray(W['steps'])
        s_mu, s_sd = steps[tr].mean(0), steps[tr].std(0) + 1e-6
        W['seq'], W['seq_day'] = SM.SequenceIndex(np.asarray(W['src']), (steps - s_mu) / s_sd), test_day
    seq = W['seq']
    tab = SM.TabMatrix(np.r_[sub, va, te], (np.vstack([X['sub'], X['val'], X['test']]) - mu) / sd)
    for kind in ('B', 'H'):
        t0 = time.time()
        torch.manual_seed(seed)
        np.random.seed(seed)
        if kind == 'B':
            model, inputs = SM.SeqClassifier(seq.n_feat), seq.batch
        else:
            model, inputs = SM.HybridClassifier(seq.n_feat, tab.n_feat), lambda r: (*seq.batch(r), tab.get(r))
        model = SM.train(model, inputs, sub, y[sub], va, y[va], np.random.RandomState(seed), tag=f"{kind} {test_day} {seed}")
        out[kind] = {'val': SM.predict(model, inputs, va), 'test': SM.predict(model, inputs, te)}
        out['seconds'][kind] = time.time() - t0
    del tab

    t0 = time.time()
    Xs = GraphRows(W['folder'], sub, day, X['sub'])[np.arange(len(sub))]
    g_mu, g_sd = Xs.mean(0), Xs.std(0) + 1e-6
    Xs = (Xs - g_mu) / g_sd
    G = {k: GraphRows(W['folder'], r, day, X[k], g_mu, g_sd) for k, r in [('val', va), ('test', te)]}
    model = GM.train(Xs, y[sub], G['val'], y[va], seed)
    out['G'] = {k: GM.predict(model, G[k]) for k in ('val', 'test')}
    out['seconds']['G'] = time.time() - t0

    path = job_path(W['folder'], test_day, seed)
    joblib.dump(out, path + '.tmp')
    os.replace(path + '.tmp', path)           # a half-written file can never look finished
    return f"{test_day} seed {seed}: " + ", ".join(f"{k} {v:.0f} s" for k, v in out['seconds'].items())


# ---------------------------------------------------------------------------
# Step 3: scores of every system, and statistics
# ---------------------------------------------------------------------------
def rank01(ref, score):
    """Rank (0..1) within the validation scores, like evaluation.to_quantiles but without ties:
    scores that fall between the same two validation scores keep their own order."""
    ref = np.sort(ref)
    score = np.asarray(score, np.float64)                  # all scores lie in 0..1
    return (np.searchsorted(ref, score, side='right') + 0.5 * score) / (len(ref) + 1)


def cascade(q1, qg, share, w):
    """The top `share` of stage 1 is re-ordered and stays above the rest; w = 0 is exactly stage 1."""
    n = max(int(share * len(q1)), 1)
    cand = np.argpartition(-q1, n - 1)[:n]
    out = q1.copy()
    out[cand] = 1.0 + (1 - w) * q1[cand] + w * qg[cand]
    return out


def score_window(folder, test_day, seeds, g_path=None):
    """Metrics of every system for all seeds of one test day. The stage-1 set, the fusion weight,
    N and w are chosen once per window, by the mean validation PR-AUC over the seeds.
    g_path(folder, test_day, seed): file with other scores for branch G (graph_ablation.py)."""
    import evaluation as EV
    from sklearn.metrics import average_precision_score as AP
    y, day = np.load(os.path.join(folder, 'y.npy')), np.load(os.path.join(folder, 'day.npy'))
    _, va, te = split_days(day, test_day)
    yv, yt = y[va], y[te]
    sets = {'A+B': ['A', 'B'], 'A+B+H': ['A', 'B', 'H']}
    S, val_ap = {}, {k: [] for k in sets}
    for s in seeds:
        r = joblib.load(job_path(folder, test_day, s))
        if g_path:
            r['G'] = joblib.load(g_path(folder, test_day, s))
        S[s] = {k: (r[k]['val'], r[k]['test']) for k in 'ABHG'}
        for name, m in sets.items():
            S[s][name] = tuple(np.mean([rank01(r[k]['val'], r[k][part]) for k in m], axis=0) for part in ('val', 'test'))
            val_ap[name].append(AP(yv, S[s][name][0]))
    s1 = max(sets, key=lambda k: np.mean(val_ap[k]))

    grid, fus = {}, {}
    for s in seeds:
        q = S[s]['q'] = [rank01(S[s][k][0], S[s][k][i]) for k in (s1, 'G') for i in (0, 1)]
        for w in C.FUSION_W_GRID:
            fus.setdefault(w, []).append(AP(yv, (1 - w) * q[0] + w * q[2]))
            for f in C.CASCADE_FRAC_GRID:
                grid.setdefault((f, w), []).append(AP(yv, cascade(q[0], q[2], f, w)))
    w_f = max(fus, key=lambda k: np.mean(fus[k]))
    f_c, w_c = max(grid, key=lambda k: np.mean(grid[k]))

    rows = []
    for s in seeds:
        q = S[s].pop('q')
        S[s]['Stage 1'] = S[s][s1]
        S[s]['Fusion'] = ((1 - w_f) * q[0] + w_f * q[2], (1 - w_f) * q[1] + w_f * q[3])
        S[s]['Cascade'] = (cascade(q[0], q[2], f_c, w_c), cascade(q[1], q[3], f_c, w_c))
        for name, (sv, st) in S[s].items():
            m = EV.ranking_metrics(yt, st)
            m['f1_at_budget'] = EV.decision_metrics(yt, st >= EV.threshold_for_fpr(yv, sv))['f1']
            rows.append({'test_day': test_day, 'seed': s, 'model': name, **m})
    choice = {'test_day': test_day, 'test_rows': len(te), 'laundering': int(yt.sum()), 'stage1': s1,
              'fusion_w': w_f, 'cascade_share': f_c, 'cascade_w': w_c}
    return rows, choice


COMPARISONS = [('A+B', 'A'), ('A+B', 'B'), ('A+B+H', 'A+B'), ('H', 'A+B'), ('Cascade', 'Stage 1'), ('Fusion', 'Cascade')]


def compare(res, a, b, metric, n_boot=10_000):
    """Paired difference a - b. Rows of `diff`: seeds; columns: test days."""
    from scipy.stats import wilcoxon, rankdata
    p = res.pivot(index='seed', columns=['model', 'test_day'], values=metric)
    diff = (p[a] - p[b]).to_numpy()
    x = diff.ravel()
    nz = x[x != 0]
    if len(nz):
        ranks = rankdata(np.abs(nz))
        effect = float((ranks * np.sign(nz)).sum() / ranks.sum())        # rank-biserial, -1..1
        pval = float(wilcoxon(nz).pvalue)
    else:
        effect, pval = 0.0, 1.0
    by_day = diff.mean(axis=0)
    pick = np.random.RandomState(0).randint(0, len(by_day), (n_boot, len(by_day)))
    lo, hi = np.percentile(by_day[pick].mean(axis=1), [2.5, 97.5])
    return {'comparison': f'{a} - {b}', 'metric': metric, 'mean_diff': x.mean(), 'ci_low': lo, 'ci_high': hi,
            'days_better': f'{int((by_day > 0).sum())}/{len(by_day)}', 'pairs_better': f'{int((x > 0).sum())}/{len(x)}',
            'effect': effect, 'wilcoxon_p': pval,
            'equivalent': bool(lo > -C.EQUIVALENCE_MARGIN and hi < C.EQUIVALENCE_MARGIN)}


def holm(p):
    """Holm correction for testing several comparisons."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty(len(p))
    out[order] = np.minimum(adj, 1)
    return out


def report(folder):
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    seeds = list(C.PROTOCOL_SEEDS)
    missing = [(d, s) for d in C.PROTOCOL_TEST_DAYS for s in seeds if not os.path.exists(job_path(folder, d, s))]
    if missing:
        raise RuntimeError(f"{len(missing)} jobs are not finished, for example {missing[0]}. Run protocol.py first.")
    rows, choices = [], []
    for d in C.PROTOCOL_TEST_DAYS:
        r, c = score_window(folder, d, seeds)
        rows += r
        choices.append(c)
    res, choices = pd.DataFrame(rows), pd.DataFrame(choices)
    order = list(dict.fromkeys(res['model']))
    fmt = lambda v: f"{v:.4f}"

    print("\nCHOICES MADE ON THE VALIDATION DAYS")
    print(choices.to_string(index=False))
    print(f"\nPR-AUC PER TEST DAY (mean over {len(seeds)} seeds)")
    print(res.pivot_table(index='model', columns='test_day', values='pr_auc').loc[order].to_string(float_format=fmt))
    # mean over days first; the std is over seeds, each seed averaged over the days
    per_seed = res.drop(columns='test_day').groupby(['model', 'seed']).mean()
    m, sd = per_seed.groupby('model').mean().loc[order], per_seed.groupby('model').std().loc[order]
    keep = ['pr_auc'] + [f'recall@{k}' for k in C.ALERT_BUDGETS] + ['f1_at_budget']
    summary = pd.DataFrame({c: [f"{a:.4f} +/- {b:.4f}" for a, b in zip(m[c], sd[c])] for c in keep}, index=order)
    print("\nMEAN OVER TEST DAYS, +/- std over seeds (Recall@K: K alerts per day)")
    print(summary.to_string())
    levels = [f'precision@recall{r * 100:g}%' for r in C.RECALL_LEVELS]
    print("\nPRECISION AT FIXED RECALL, mean over test days, +/- std over seeds")
    print(pd.DataFrame({c: [f"{a:.4f} +/- {b:.4f}" for a, b in zip(m[c], sd[c])] for c in levels}, index=order).to_string())

    tests = []
    for metric in ['pr_auc', 'recall@1000']:
        t = [compare(res, a, b, metric) for a, b in COMPARISONS]
        for r, p in zip(t, holm([r['wilcoxon_p'] for r in t])):
            r['p_holm'] = p
        tests += t
    tests = pd.DataFrame(tests)
    print(f"\nPAIRED COMPARISONS (95% interval: bootstrap over the test days; equivalent: interval inside "
          f"+/-{C.EQUIVALENCE_MARGIN})")
    print(tests.to_string(index=False, float_format=fmt))
    print("Read the interval and days_better first. The seeds of one day share the same data, so the seed-day pairs are\n"
          "not independent and the Wilcoxon p-value is too optimistic. With few test days the interval is rough too.")

    with open(os.path.join(folder, 'prepared.json')) as f:
        cost = pd.DataFrame(json.load(f)['cost'])
    print("\nCOST OF THE GRAPH FEATURES PER REVIEW DAY (seconds)")
    print(cost.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    for name, t in [('metrics', res), ('choices', choices), ('comparisons', tests), ('graph_cost', cost)]:
        t.to_csv(os.path.join(C.RESULTS_DIR, f'protocol_{name}.csv'), index=False)
    return res, tests


def main(report_only=False):
    import data_features as DF
    from run_v3 import settings_hash
    folder = os.path.abspath(os.path.join(
        C.ARTIFACT_DIR, f"protocol_{DF._fingerprint(C.CSV_PATH, C.FEATURE_VERSION)}_{settings_hash()}"))
    os.makedirs(folder, exist_ok=True)
    print(f"Artifact folder: {folder}")
    if not report_only:
        t0 = time.time()
        prepare(folder)
        jobs = [(d, s) for d in C.PROTOCOL_TEST_DAYS for s in C.PROTOCOL_SEEDS
                if not os.path.exists(job_path(folder, d, s))]
        print(f"{len(jobs)} jobs to run with {C.PROTOCOL_WORKERS} processes", flush=True)
        if jobs:
            settings = {k: v for k, v in vars(C).items() if k.isupper()}
            threads = max(1, (os.cpu_count() or 1) // C.PROTOCOL_WORKERS)
            settings['XGB_N_JOBS'] = threads
            # Without these limits the workers fight for the same cores and become ~100x slower.
            # They must be set before a worker starts; this process has already loaded its libraries.
            os.environ.update({k: str(threads) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')},
                              OMP_WAIT_POLICY='PASSIVE')
            with mp.get_context('spawn').Pool(C.PROTOCOL_WORKERS, init_worker, (folder, settings, threads)) as pool:
                for i, msg in enumerate(pool.imap_unordered(run_job, jobs, chunksize=1), 1):
                    print(f"[{i}/{len(jobs)}, {(time.time() - t0) / 60:.0f} min] {msg}", flush=True)
    return report(folder)


if __name__ == '__main__':
    main(report_only='--report' in sys.argv)
