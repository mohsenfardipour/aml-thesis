"""
Ablation of the graph branch: where does the gain of the graph review come from?

    python graph_ablation.py            # after protocol.py is finished
    python graph_ablation.py --structure            # second question, see below
    python graph_ablation.py --report               # only the tables (also with --structure)

First question (time): three versions of branch G. Everything else (stage 1, training rows, seeds) is the same:
  day  : the graph of protocol.py; it holds the whole day, so also LATER transactions of that day
  past : for every block of GRAPH_BLOCK_MINUTES, a graph of the GRAPH_WINDOW_DAYS days before the block.
         It holds only earlier transactions (not even those of the same block)
  none : the same network with the tabular features only, without any graph
If 'past' keeps the gain, it does not need later transactions. If 'none' has the same gain,
it comes from adding one more model, not from the graph.

Second question (--structure): does the end-of-day graph 'day' need the graph structure? Parts of its features:
  stats  : hop 1 only = counts, distinct counterparties, mean, std, max of the transactions of both accounts
  cycles : stats + the 2-cycle and 3-cycle counts
  hop2   : stats + the average statistics of the neighbours
  day    : everything
If 'stats' is as good as 'day', simple account statistics are enough.
"""
import os
import sys
import time
import multiprocessing as mp

import joblib
import numpy as np
import pandas as pd

import config as C
import protocol as P

TIME = ['past', 'none']                       # 'day' is already trained by protocol.py
STRUCTURE = ['stats', 'cycles', 'hop2']
PAIRS = {'time': [('Cascade past', 'Cascade none'), ('Cascade day', 'Cascade past'), ('G past', 'G none'), ('G day', 'G past')],
         'structure': [('Cascade day', 'Cascade stats'), ('Cascade cycles', 'Cascade stats'), ('Cascade hop2', 'Cascade stats'),
                       ('G day', 'G stats'), ('G cycles', 'G stats'), ('G hop2', 'G stats')]}


def past_file(folder, d):
    return os.path.join(folder, f'graph_past{C.GRAPH_BLOCK_MINUTES}_{d}.npy')


def g_path(variant):
    tag = f'past{C.GRAPH_BLOCK_MINUTES}' if variant == 'past' else variant
    return lambda folder, test_day, seed: os.path.join(folder, f'g_{tag}_{test_day}_seed{seed}.joblib')


# ---------------------------------------------------------------------------
# Step 1: graph features from earlier transactions only
# ---------------------------------------------------------------------------
def past_features(src, dst, R, ts, rows, n_nodes):
    """Graph features of `rows` (sorted, ts is sorted too). A row of a block that starts at time b
    sees the transactions with b - window <= ts < b."""
    import graph_features as GF
    step, length = C.GRAPH_BLOCK_MINUTES * 60, C.GRAPH_WINDOW_DAYS * P.DAY
    n_feat = 2 + 2 * 3 * (4 + 6 * R.shape[1])          # cycles + (hop 1, two hop-2 parts) of both accounts
    X = np.zeros((len(rows), n_feat), np.float16)      # no earlier transactions: all zero
    block = ts[rows] // step
    for b in np.unique(block):
        lo, hi = np.searchsorted(ts, [b * step - length, b * step])
        if hi == lo:
            continue
        m = np.flatnonzero(block == b)
        view = GF.build_view(src, dst, R, np.arange(lo, hi), n_nodes)
        X[m] = GF.edge_features(view, rows[m], src, dst, np.empty((len(m), 0), np.float32), 0.0, 1.0, dtype=np.float16)
    return X


def past_day(args):
    folder, d = args
    t0 = time.time()
    a = {k: np.load(os.path.join(folder, f'past_{k}.npy'), mmap_mode='r') for k in ('src', 'dst', 'R', 'ts')}
    rows = np.load(os.path.join(folder, f'graph_rows_{d}.npy'))
    X = past_features(np.asarray(a['src']), np.asarray(a['dst']), a['R'], np.asarray(a['ts']), rows,
                      int(np.load(os.path.join(folder, 'past_n_nodes.npy'))))
    tmp = past_file(folder, d) + '.tmp.npy'
    np.save(tmp, X)
    os.replace(tmp, past_file(folder, d))
    return f"past graph, day {pd.Timestamp(d, unit='D').date()}: {len(rows):,} rows, {time.time() - t0:.0f} s"


def prepare(folder):
    days = sorted(int(f[11:-4]) for f in os.listdir(folder) if f.startswith('graph_rows_'))
    todo = [d for d in days if not os.path.exists(past_file(folder, d))]
    if not todo:
        return
    import data_features as DF
    import graph_features as GF
    df, meta = DF.load_or_build_features()
    ts = df['ts'].to_numpy()
    assert (np.diff(ts) >= 0).all(), "rows must be in time order"
    for k, v in [('src', df['src_id'].to_numpy()), ('dst', df['dst_id'].to_numpy()), ('R', GF.edge_attributes(df)),
                 ('ts', ts), ('n_nodes', int(meta['n_accounts']))]:
        np.save(os.path.join(folder, f'past_{k}.npy'), v)
    del df
    with mp.get_context('spawn').Pool(C.PROTOCOL_WORKERS, set_settings, (all_settings(),)) as pool:
        for msg in pool.imap_unordered(past_day, [(folder, d) for d in reversed(todo)], chunksize=1):
            print("  " + msg, flush=True)


# ---------------------------------------------------------------------------
# Step 2: train branch G again, one job = (version, test day, seed)
# ---------------------------------------------------------------------------
def all_settings():
    return {k: v for k, v in vars(C).items() if k.isupper()}


def set_settings(settings):
    for k, v in settings.items():
        setattr(C, k, v)


def structure_columns(variant, n_graph):
    """Columns of the graph features used by a structure version. Order in graph_features.edge_features:
    2 cycle columns, then for the source and for the destination account: hop 1, hop 2 out, hop 2 in."""
    h = (n_graph - 2) // 6
    assert n_graph == 2 + 6 * h
    hop1 = np.r_[2:2 + h, 2 + 3 * h:2 + 4 * h]
    return {'stats': hop1, 'cycles': np.r_[0:2, hop1], 'hop2': np.arange(2, n_graph)}[variant]


class SomeColumns:
    """The tabular features and only some of the graph features of P.GraphRows."""

    def __init__(self, G, variant, mu, sd):
        n_tab = G.tab.shape[1]
        self.G, self.mu, self.sd = G, mu, sd
        self.cols = np.r_[0:n_tab, n_tab + structure_columns(variant, G.shape[1] - n_tab)]
        self.shape = (len(G), len(self.cols))

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, i):
        X = self.G[i][:, self.cols]
        return X if self.mu is None else (X - self.mu) / self.sd


def graph_rows(variant, rows, day, tab, mu=None, sd=None):
    if variant == 'none':
        return tab if mu is None else (tab - mu) / sd
    if variant in STRUCTURE:
        return SomeColumns(P.GraphRows(P.W['folder'], rows, day, tab), variant, mu, sd)
    G = P.GraphRows(P.W['folder'], rows, day, tab, mu, sd)
    if variant == 'past':                              # same rows, other features
        G.parts = [np.load(past_file(P.W['folder'], d), mmap_mode='r') for d in np.unique(day[rows])]
    return G


def run_job(job):
    variant, test_day, seed = job
    import graph_model as GM
    t0 = time.time()
    W = P.W
    y, day = np.asarray(W['y']), np.asarray(W['day'])
    tr, va, te = P.split_days(day, test_day)
    sub = P.training_rows(tr, y, W['priority'])
    tab = {k: np.asarray(W['tab'][r]) for k, r in [('sub', sub), ('val', va), ('test', te)]}
    Xs = graph_rows(variant, sub, day, tab['sub'])[np.arange(len(sub))]
    mu, sd = Xs.mean(0), Xs.std(0) + 1e-6
    X = {k: graph_rows(variant, r, day, tab[k], mu, sd) for k, r in [('val', va), ('test', te)]}
    model = GM.train((Xs - mu) / sd, y[sub], X['val'], y[va], seed)
    out = {k: GM.predict(model, X[k]) for k in ('val', 'test')}
    path = g_path(variant)(W['folder'], test_day, seed)
    joblib.dump(out, path + '.tmp')
    os.replace(path + '.tmp', path)
    return f"{variant} {test_day} seed {seed}: {time.time() - t0:.0f} s"


# ---------------------------------------------------------------------------
# Step 3: report
# ---------------------------------------------------------------------------
def report(folder, question='time'):
    variants = {'time': TIME, 'structure': STRUCTURE}[question]
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    seeds = list(C.PROTOCOL_SEEDS)
    parts, choices = [], []
    for v in ['day'] + variants:
        for d in C.PROTOCOL_TEST_DAYS:
            rows, c = P.score_window(folder, d, seeds, None if v == 'day' else g_path(v))
            r = pd.DataFrame(rows)
            if v == 'day':
                parts.append(r[r['model'] == 'Stage 1'])
            r = r[r['model'].isin(['G', 'Cascade', 'Fusion'])]
            parts.append(r.assign(model=r['model'] + ' ' + v))
            choices.append({'graph': v, **c})
    res, choices = pd.concat(parts, ignore_index=True), pd.DataFrame(choices)
    fmt = lambda x: f"{x:.4f}"
    order = ['Stage 1'] + [f'{m} {v}' for m in ('G', 'Cascade', 'Fusion') for v in ['day'] + variants]

    print("\nCHOICES MADE ON THE VALIDATION DAYS")
    print(choices.to_string(index=False))
    print(f"\nPR-AUC PER TEST DAY (mean over {len(seeds)} seeds)")
    print(res.pivot_table(index='model', columns='test_day', values='pr_auc').loc[order].to_string(float_format=fmt))
    per_seed = res.drop(columns='test_day').groupby(['model', 'seed']).mean().groupby('model')
    m, sd = per_seed.mean().loc[order], per_seed.std().loc[order]
    keep = ['pr_auc'] + [f'recall@{k}' for k in C.ALERT_BUDGETS] + ['f1_at_budget']
    print("\nMEAN OVER TEST DAYS, +/- std over seeds")
    print(pd.DataFrame({c: [f"{a:.4f} +/- {b:.4f}" for a, b in zip(m[c], sd[c])] for c in keep}, index=order).to_string())
    print("\nPRECISION AT FIXED RECALL, mean over test days, +/- std over seeds")
    print(pd.DataFrame({c: [f"{a:.4f} +/- {b:.4f}" for a, b in zip(m[c], sd[c])]
                        for c in [f'precision@recall{r * 100:g}%' for r in C.RECALL_LEVELS]}, index=order).to_string())

    pairs = [(f'Cascade {v}', 'Stage 1') for v in ['day'] + variants] + \
            PAIRS[question]
    tests = []
    for metric in ['pr_auc', 'recall@1000']:
        t = [P.compare(res, a, b, metric) for a, b in pairs]
        for r, p in zip(t, P.holm([r['wilcoxon_p'] for r in t])):
            r['p_holm'] = p
        tests += t
    tests = pd.DataFrame(tests)
    print("\nPAIRED COMPARISONS (95% interval: bootstrap over the test days)")
    print(tests.to_string(index=False, float_format=fmt))
    for name, t in [('metrics', res), ('choices', choices), ('comparisons', tests)]:
        t.to_csv(os.path.join(C.RESULTS_DIR, f'graph_ablation_{question}_{name}.csv'), index=False)
    return res, tests


def main(report_only=False, question='time'):
    import data_features as DF
    from run_v3 import settings_hash
    folder = os.path.abspath(os.path.join(
        C.ARTIFACT_DIR, f"protocol_{DF._fingerprint(C.CSV_PATH, C.FEATURE_VERSION)}_{settings_hash()}"))
    print(f"Artifact folder: {folder}")
    if not os.path.exists(os.path.join(folder, 'prepared.json')):
        raise RuntimeError("Run protocol.py with the same settings first.")
    if not report_only:
        t0 = time.time()
        threads = max(1, (os.cpu_count() or 1) // C.PROTOCOL_WORKERS)
        os.environ.update({k: str(threads) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')},
                          OMP_WAIT_POLICY='PASSIVE')              # see protocol.py
        if question == 'time':
            prepare(folder)
        jobs = [(v, d, s) for v in (TIME if question == 'time' else STRUCTURE) for d in C.PROTOCOL_TEST_DAYS for s in C.PROTOCOL_SEEDS
                if not os.path.exists(g_path(v)(folder, d, s))]
        print(f"{len(jobs)} jobs to run", flush=True)
        if jobs:
            with mp.get_context('spawn').Pool(C.PROTOCOL_WORKERS, P.init_worker, (folder, all_settings(), threads)) as pool:
                for i, msg in enumerate(pool.imap_unordered(run_job, jobs, chunksize=1), 1):
                    print(f"[{i}/{len(jobs)}, {(time.time() - t0) / 60:.0f} min] {msg}", flush=True)
    return report(folder, question)


if __name__ == '__main__':
    main(report_only='--report' in sys.argv, question='structure' if '--structure' in sys.argv else 'time')
