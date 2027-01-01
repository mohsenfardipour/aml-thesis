"""
How much do the models depend on the payment format? Every branch is trained again without it.

    python no_format.py             # after protocol.py and graph_ablation.py --structure; run again to resume
    python no_format.py --report    # only the tables
    python no_format.py --indirect  # can the other features still tell the payment format? (training days only)

The payment format is removed from every input: the tabular column, the step column of the sequences, and the one-hot
columns inside the graph features (mean, std and max at hop 1 and hop 2, for both accounts).
Nothing else changes: the jobs run the code of protocol.py and graph_ablation.py. They are saved as noformat_* files.

Some features that stay can still tell a part of it. They are kept on purpose, because they have their own meaning:
  payment_currency, receiving_currency : the currency Bitcoin goes together with the format Bitcoin
  rule_self_transfer, is_cross_bank    : every Reinvestment is a transfer to the same account
  rule_cross_currency                  : happens only with ACH and Wire
  amounts and rule_round_amount        : their distribution differs between the formats
The same information is in the statistics of these columns inside the graph features.
So the test shows what the models lose without the format column, not without all knowledge about the format.
"""
import os
import sys
import time
import multiprocessing as mp
from contextlib import contextmanager

import numpy as np
import pandas as pd

import config as C
import data_features as DF
import graph_ablation as GA
import graph_features as GF
import protocol as P

SEEDS = [42, 100, 255]
COLUMN = 'payment_format'
MOSTLY, LITTLE = 0.5, 0.8                     # limits of the verdict, fixed in docs/EXPERIMENT_PLAN.md
FullGraphRows = P.GraphRows


def job_path(folder, test_day, seed):
    return os.path.join(folder, f'noformat_job_{test_day}_seed{seed}.joblib')


def g_path(variant):
    return lambda folder, test_day, seed: os.path.join(folder, f'noformat_g_{variant}_{test_day}_seed{seed}.joblib')


# ---------------------------------------------------------------------------
# Inputs without the payment format
# ---------------------------------------------------------------------------
def graph_columns(n_graph):
    """Graph columns that stay. Order of graph_features.py: 2 cycle columns, then 6 blocks (two accounts x hop 1,
    hop 2 out, hop 2 in). One block = 4 counts + 6 statistics of the edge attributes; the one-hot is their end."""
    n_block = (n_graph - 2) // 6
    n_attr = (n_block - 4) // 6
    n_keep = len(GF.EDGE_ATTR_COLS) + 1                            # the attributes before the one-hot; +1 is the hour
    assert n_graph == 2 + 6 * (4 + 6 * n_attr) and n_attr > n_keep, "unknown order of the graph features"
    block = np.r_[np.ones(4, bool), np.tile(np.arange(n_attr) < n_keep, 6)]
    return np.flatnonzero(np.r_[np.ones(2, bool), np.tile(block, 6)])


class SomeTabColumns:
    """The saved tabular matrix without some columns; rows are read when they are needed."""

    def __init__(self, X, cols):
        self.X, self.cols = X, cols

    def __getitem__(self, rows):
        return np.asarray(self.X[rows])[:, self.cols]


class NoFormatRows:
    """P.GraphRows without the one-hot columns of the payment format."""

    def __init__(self, folder, rows, day, tab, mu=None, sd=None):
        self.G, self.tab, self.mu, self.sd = FullGraphRows(folder, rows, day, tab), tab, mu, sd
        n_tab = tab.shape[1]
        self.cols = np.r_[0:n_tab, n_tab + graph_columns(self.G.shape[1] - n_tab)]
        self.shape = (len(rows), len(self.cols))

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, i):
        X = self.G[i][:, self.cols]
        return X if self.mu is None else (X - self.mu) / self.sd


def init_worker(folder, settings, threads):
    """Like protocol.py, but this process sees only inputs without the format and writes other files."""
    P.init_worker(folder, settings, threads)
    tab_cols = [c for c in DF.TABULAR_REALTIME_COLS if c not in C.DROP_FEATURES]
    P.W['tab'] = SomeTabColumns(P.W['tab'], [i for i, c in enumerate(tab_cols) if c != COLUMN])
    P.W['steps'] = np.asarray(P.W['steps'][:, [i for i, c in enumerate(DF.SEQ_STEP_COLS) if c != COLUMN]])
    P.GraphRows, P.job_path, GA.g_path = NoFormatRows, job_path, g_path


def run_job(job):
    kind, test_day, seed = job
    return P.run_job((test_day, seed)) if kind == 'all' else GA.run_job((kind, test_day, seed))


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
@contextmanager
def noformat_files():
    """P.score_window reads the files of P.job_path; for a moment these are the noformat files."""
    old, P.job_path = P.job_path, job_path
    try:
        yield
    finally:
        P.job_path = old


def score_all(folder):
    """Metrics with and without the format for the SAME seeds. In both cases the stage-1 set, the share and the weight
    are chosen again on the validation day with these seeds, so the numbers differ a little from the 10-seed tables."""
    rows, choices = [], []
    for d in C.PROTOCOL_TEST_DAYS:
        for variant in ('day', 'stats'):
            runs = {'with': P.score_window(folder, d, SEEDS, None if variant == 'day' else GA.g_path(variant))}
            with noformat_files():
                runs['without'] = P.score_window(folder, d, SEEDS, None if variant == 'day' else g_path(variant))
            for inputs, (r, c) in runs.items():
                r = pd.DataFrame(r)
                r = r[r['model'].isin(['G', 'Cascade'] + (['A', 'B', 'H', 'Stage 1'] if variant == 'day' else []))]
                r['model'] = r['model'].replace({'G': f'G {variant}', 'Cascade': f'Cascade {variant}'})
                rows.append(r.assign(format=inputs))
                choices.append({'format': inputs, 'graph': variant, **c})
    return pd.concat(rows, ignore_index=True), pd.DataFrame(choices)


def ratio(res, model, metric, n_boot=10_000):
    """Score without the format / score with it. Both are averaged over the seeds and days first."""
    m = res[res['model'] == model].groupby(['format', 'test_day'])[metric].mean().unstack()
    a, b = m.loc['without'].to_numpy(), m.loc['with'].to_numpy()
    pick = np.random.RandomState(0).randint(0, len(a), (n_boot, len(a)))
    lo, hi = np.percentile(a[pick].mean(1) / b[pick].mean(1), [2.5, 97.5])
    r = a.mean() / b.mean()
    return {'model': model, 'metric': metric, 'with': b.mean(), 'without': a.mean(), 'ratio': r, 'ci_low': lo, 'ci_high': hi,
            'lowest_day': (a / b).min(), 'highest_day': (a / b).max(),
            'verdict': 'depends mostly on the payment format' if r < MOSTLY else
                       'depends little' if r > LITTLE else 'depends partly'}


def report(folder):
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    res, choices = score_all(folder)
    fmt = lambda v: f"{v:.4f}"
    order = ['A', 'B', 'H', 'Stage 1', 'G stats', 'G day', 'Cascade stats', 'Cascade day']
    print("\nCHOICES MADE ON THE VALIDATION DAYS")
    print(choices.to_string(index=False))
    print(f"\nPR-AUC PER TEST DAY (mean over {len(SEEDS)} seeds)")
    print(res.pivot_table(index=['model', 'format'], columns='test_day', values='pr_auc').loc[order].to_string(float_format=fmt))
    per_seed = res.drop(columns='test_day').groupby(['model', 'format', 'seed']).mean().groupby(['model', 'format'])
    m, sd = per_seed.mean().loc[order], per_seed.std().loc[order]
    keep = ['pr_auc'] + [f'recall@{k}' for k in C.ALERT_BUDGETS]
    print("\nMEAN OVER TEST DAYS, +/- std over seeds")
    print(pd.DataFrame({c: [f"{a:.4f} +/- {b:.4f}" for a, b in zip(m[c], sd[c])] for c in keep}, index=m.index).to_string())

    ratios = pd.DataFrame([ratio(res, k, metric) for metric in ('pr_auc', 'recall@1000') for k in order])
    ratios.loc[ratios['metric'] != 'pr_auc', 'verdict'] = ''       # the plan gives the limits for PR-AUC only
    print("\nRATIO WITHOUT / WITH THE FORMAT (95% interval: bootstrap over the test days). Primary: Stage 1 and Cascade day, PR-AUC")
    print(ratios.to_string(index=False, float_format=fmt))

    # does the gain of the cascade stay without the format? and the paired loss of every model
    tests = []
    for metric in ('pr_auc', 'recall@1000'):
        for inputs in ('with', 'without'):
            r = res[res['format'] == inputs].drop(columns='format')
            tests += [{'format': inputs, **P.compare(r, a, 'Stage 1', metric)} for a in ('Cascade stats', 'Cascade day')]
        both = res.assign(model=res['model'] + ' ' + res['format'])
        tests += [{'format': 'both', **P.compare(both, f'{k} without', f'{k} with', metric)} for k in order]
    tests = pd.DataFrame(tests).drop(columns=['wilcoxon_p', 'effect'])       # 12 dependent pairs: no p-value
    print("\nPAIRED DIFFERENCES (95% interval: bootstrap over the test days)")
    print(tests.to_string(index=False, float_format=fmt))
    for name, t in [('metrics', res), ('choices', choices), ('ratios', ratios), ('comparisons', tests)]:
        t.to_csv(os.path.join(C.RESULTS_DIR, f'no_format_{name}.csv'), index=False)
    return res, ratios


def indirect(folder):
    """Can a small decision tree tell the payment format from the other tabular features?
    Legitimate training rows of the first window only; one half to fit, the other half to measure."""
    from sklearn.metrics import roc_auc_score
    from sklearn.tree import DecisionTreeClassifier
    y, day = np.load(os.path.join(folder, 'y.npy')), np.load(os.path.join(folder, 'day.npy'))
    rows = P.training_rows(P.split_days(day, C.PROTOCOL_TEST_DAYS[0])[0], y, np.load(os.path.join(folder, 'priority.npy')))
    rows = np.random.RandomState(0).permutation(rows[y[rows] == 0])
    cols = [c for c in DF.TABULAR_REALTIME_COLS if c not in C.DROP_FEATURES]
    X = np.load(os.path.join(folder, 'tab.npy'), mmap_mode='r')[np.sort(rows)][np.argsort(np.argsort(rows))]
    f = X[:, cols.index(COLUMN)].astype(int)
    others = [c for c in cols if c != COLUMN]
    X, half, out = X[:, [cols.index(c) for c in others]], len(rows) // 2, []
    with open(DF._cache_paths()[1]) as file:
        import json
        names = json.load(file)['categories'][COLUMN]
    for k in np.unique(f):
        tree = DecisionTreeClassifier(max_depth=8, min_samples_leaf=50, random_state=0).fit(X[:half], f[:half] == k)
        best = np.argsort(-tree.feature_importances_)[:3]
        out.append({'payment_format': names[k], 'share': (f == k).mean(),
                    'roc_auc': roc_auc_score(f[half:] == k, tree.predict_proba(X[half:])[:, 1]),
                    'main_features': ', '.join(f'{others[i]} {tree.feature_importances_[i]:.2f}' for i in best)})
    out = pd.DataFrame(out)
    print("\nCAN THE OTHER FEATURES TELL THE FORMAT? (ROC-AUC: 0.5 = not at all, 1 = completely)")
    print(out.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    out.to_csv(os.path.join(C.RESULTS_DIR, 'no_format_indirect.csv'), index=False)
    return out


def main(mode='run'):
    from pattern_analysis import protocol_folder
    folder = protocol_folder()
    if mode == 'indirect':
        return indirect(folder)
    if mode == 'run':
        t0 = time.time()
        path = lambda k, d, s: job_path(folder, d, s) if k == 'all' else g_path(k)(folder, d, s)
        jobs = [(k, d, s) for k in ('all', 'stats') for d in C.PROTOCOL_TEST_DAYS for s in SEEDS if not os.path.exists(path(k, d, s))]
        print(f"{len(jobs)} jobs to run with {C.PROTOCOL_WORKERS} processes", flush=True)
        if jobs:
            threads = max(1, (os.cpu_count() or 1) // C.PROTOCOL_WORKERS)
            settings = {**GA.all_settings(), 'XGB_N_JOBS': threads}
            os.environ.update({k: str(threads) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')},
                              OMP_WAIT_POLICY='PASSIVE')              # see protocol.py
            with mp.get_context('spawn').Pool(C.PROTOCOL_WORKERS, init_worker, (folder, settings, threads)) as pool:
                for i, msg in enumerate(pool.imap_unordered(run_job, jobs, chunksize=1), 1):
                    print(f"[{i}/{len(jobs)}, {(time.time() - t0) / 60:.0f} min] {msg}", flush=True)
    return report(folder)


if __name__ == '__main__':
    main('report' if '--report' in sys.argv else 'indirect' if '--indirect' in sys.argv else 'run')
