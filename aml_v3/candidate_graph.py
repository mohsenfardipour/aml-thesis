"""
Graph features for the stage-1 candidates only. What does it save compared with the graph of all accounts?

    python candidate_graph.py            # after protocol.py and graph_ablation.py; run again to resume
    python candidate_graph.py --report   # only the tables

`candidate_features` gives the same numbers, bit for bit, as graph_features.build_view + edge_features for the
same rows, but it touches only:
  hop 1          : the transactions of the two accounts of every candidate
  hop 2          : the transactions of all distinct neighbours of those accounts
  2- and 3-cycles: the neighbour lists of those accounts (at most G_CYCLE_DEGREE_CAP neighbours each)
Why the numbers can be equal to the last bit: sums of float32 numbers depend on the order of the terms. Here the
transactions of an account keep their time order, and its neighbours keep the order of their account number.

mode 'all'   : every graph feature (cycles, hop 1, hop 2)
mode 'stats' : hop 1 only, the 'stats' columns of graph_ablation.py

Two ways to find the transactions of some accounts:
  scan  : look at every transaction of the window once (hop 1) or twice (hop 1, then neighbours)
  index : a list of transactions per account. It must be built first; its time is reported separately,
          because a running system could keep it up to date instead of building it again.
"""
import os
import sys
import time
import json
import subprocess

import numpy as np
import scipy.sparse as sp

import config as C
import graph_features as GF

BENCH_SEED = 42                              # model seed whose stage-1 scores give the candidates
BENCH_SHARES = [0.002, 0.005, 0.01, 0.02, 1.0]
INDEX_SHARES = [0.002, 0.02]                 # the index is measured for these only, to keep the run short
BENCH_DAY = '2022-09-09'                     # the busiest day; used for the other windows and other data sizes
BENCH_WINDOWS = [1, 7]                       # besides GRAPH_WINDOW_DAYS, which is measured on every day
BENCH_KEEP = [0.25, 0.5]                     # random part of the window
BENCH_COPIES = [2, 4]                        # made-up larger data: copies of the window with other accounts
MAIN_SHARE = 0.02
MIN_RATIO, MIN_SECONDS = 2.0, 10.0           # decision rule of docs/EXPERIMENT_PLAN.md
MIN_REPEATS, MAX_REPEATS, ENOUGH_SECONDS = 3, 9, 3.0


# ---------------------------------------------------------------------------
# Features of the candidates
# ---------------------------------------------------------------------------
class AccountIndex:
    """Positions of the outgoing and of the incoming transactions of every account, in time order."""

    def __init__(self, src, dst, n_nodes):
        self.parts = []
        for a in (src, dst):
            first = np.r_[0, np.cumsum(np.bincount(a, minlength=n_nodes))]
            self.parts.append((np.argsort(a, kind='stable'), first))

    def find(self, accounts):
        out = []
        for order, first in self.parts:
            n = first[accounts + 1] - first[accounts]
            shift = np.repeat(first[accounts] - np.r_[0, np.cumsum(n)[:-1]], n)
            out.append(order[shift + np.arange(len(shift))])
        return out


def find_transactions(src, dst, wanted, index=None):
    """Positions of the transactions sent by the wanted accounts (True in `wanted`), received by them, and both together."""
    if index is None:
        sent, received = wanted[src], wanted[dst]
        return np.flatnonzero(sent), np.flatnonzero(received), np.flatnonzero(sent | received)
    sent, received = index.find(np.flatnonzero(wanted))
    either = np.zeros(len(src), bool)
    either[sent] = either[received] = True
    return sent, received, np.flatnonzero(either)


def positions(wanted):
    """The wanted accounts in increasing order, and the position of every account in that list."""
    accounts = np.flatnonzero(wanted)
    place = np.zeros(len(wanted), np.int64)
    place[accounts] = np.arange(len(accounts))
    return accounts, place


def hop1(src, dst, R, accounts, place, sent, received, either):
    """The hop-1 part of build_view, one row per account of the list `accounts`. The last three arguments come from
    find_transactions. Also returns the distinct (payer, payee) pairs of these transactions, sorted."""
    n, n_nodes = len(accounts), len(place)
    keys = np.unique(src[either].astype(np.int64) * n_nodes + dst[either])
    us, vs = keys // n_nodes, keys % n_nodes
    cnt, moments = [], []
    for a, rows in ((src, sent), (dst, received)):
        g = place[a[rows]]
        if len(g):
            c, *m = GF._group_stats(g, R[rows], n)
        else:                                                  # no transaction at all: zeros, as in build_view
            c, m = np.zeros(n, np.int64), list(np.zeros((3, n, R.shape[1]), np.float32))
        cnt.append(c)
        moments += m
    cnt += [np.bincount(x, minlength=n_nodes)[accounts] for x in (us, vs)]           # distinct counterparties
    return np.hstack([np.log1p(c)[:, None] for c in cnt] + moments).astype(np.float32), us, vs


def neighbour_mean(row, col, shape, H1):
    """Mean hop-1 vector of the neighbours; the same matrix products as in build_view."""
    A = sp.csr_matrix((np.ones(len(row), np.float32), (row, col)), shape=shape)
    deg = np.maximum(np.asarray(A.sum(axis=1)).ravel(), 1)
    return sp.diags(1.0 / deg).dot(A).dot(H1)


def capped(row, col, shape):
    """The first G_CYCLE_DEGREE_CAP neighbours of every account; (row, col) is sorted. Same rule as graph_features._capped."""
    first = np.r_[0, np.cumsum(np.bincount(row, minlength=shape[0]))[:-1]]
    keep = (np.arange(len(row)) - first[row]) < C.G_CYCLE_DEGREE_CAP
    return sp.csr_matrix((np.ones(int(keep.sum()), np.float32), (row[keep], col[keep])), shape=shape)


def candidate_features(src, dst, R, u, v, n_nodes, mode='all', index=None, dtype=np.float16):
    """Graph features of the candidate transactions u -> v. src, dst, R: all transactions of the window, in time order.
    Returns the matrix and how much was touched."""
    is_end = np.zeros(n_nodes, bool)                           # the accounts of the candidates
    is_end[u] = is_end[v] = True
    ends, place = positions(is_end)
    u, v, n = place[u], place[v], len(ends)
    found = find_transactions(src, dst, is_end, index)
    if mode == 'stats':
        H, _, _ = hop1(src, dst, R, ends, place, *found)
        return np.hstack([H[u], H[v]]).astype(dtype), {'accounts': n, 'with_neighbours': n, 'transactions': len(found[2])}

    is_near = is_end.copy()                                    # these accounts and all their neighbours
    is_near[dst[found[0]]] = is_near[src[found[1]]] = True
    near, near_place = positions(is_near)
    found = find_transactions(src, dst, is_near, index)
    H1, us, vs = hop1(src, dst, R, near, near_place, *found)

    out, inc = is_end[us], is_end[vs]                          # pairs that start / end at an account of a candidate
    out_row, out_col = place[us[out]], near_place[vs[out]]
    in_row, in_col = place[vs[inc]], near_place[us[inc]]
    order = np.argsort(in_row, kind='stable')                  # sorted by account, then by neighbour
    in_row, in_col = in_row[order], in_col[order]
    shape = (n, len(near))
    H = np.hstack([H1[near_place[ends]], neighbour_mean(out_row, out_col, shape, H1),
                   neighbour_mean(in_row, in_col, shape, H1)]).astype(np.float32)
    both = out & inc                                           # enough for the 2-cycles
    keys = place[us[both]] * n + place[vs[both]]
    view = {'H': H, 'keys': keys if len(keys) else np.array([-1]), 'n': n,
            'A_cap': capped(out_row, out_col, shape), 'AT_cap': capped(in_row, in_col, shape)}
    X = GF.edge_features(view, np.arange(len(u)), u, v, np.empty((len(u), 0), np.float32), 0.0, 1.0, dtype=dtype)
    return X, {'accounts': n, 'with_neighbours': len(near), 'transactions': len(found[2])}


def full_features(src, dst, R, rows, n_nodes, mode='all', dtype=np.float16):
    """The current way: first all accounts of the window, then the wanted rows. `slice(None)` spares build_view
    a copy of the window, so this is a little faster than in protocol.py."""
    if mode == 'all':
        view = GF.build_view(src, dst, R, slice(None), n_nodes)
        return GF.edge_features(view, rows, src, dst, np.empty((len(rows), 0), np.float32), 0.0, 1.0, dtype=dtype)
    every, accounts = slice(None), np.arange(n_nodes)
    H, _, _ = hop1(src, dst, R, accounts, accounts, every, every, every)
    return np.hstack([H[src[rows]], H[dst[rows]]]).astype(dtype)


# ---------------------------------------------------------------------------
# Benchmark. Every measurement is its own process, so that its peak memory is its own.
# ---------------------------------------------------------------------------
def top_share(q, share):
    """Positions of the best `share` of one day, as in protocol.cascade."""
    n = max(int(share * len(q)), 1)
    return np.sort(np.argpartition(-q, n - 1)[:n])


def load_window(folder, d, window, keep=1.0, copies=1):
    """The transactions of the window in memory, the position of every row of day d, and their stage-1 rank."""
    day = np.load(os.path.join(folder, 'day.npy'), mmap_mode='r')
    lo, start, hi = np.searchsorted(day, [d - window + 1, d, d + 1])
    src, dst, R = (np.array(np.load(os.path.join(folder, f'past_{k}.npy'), mmap_mode='r')[lo:hi]) for k in ('src', 'dst', 'R'))
    n_nodes = int(np.load(os.path.join(folder, 'past_n_nodes.npy')))
    q = np.load(rank_file(folder, d))
    rows = np.arange(start - lo, hi - lo)
    if keep < 1:
        m = np.random.RandomState(0).rand(len(src)) < keep
        q, rows = q[m[rows]], (np.cumsum(m) - 1)[rows[m[rows]]]
        src, dst, R = src[m], dst[m], R[m]
    if copies > 1:
        n = len(src)
        src, dst = (np.concatenate([a + i * n_nodes for i in range(copies)]) for a in (src, dst))
        R, q = np.tile(R, (copies, 1)), np.tile(q, copies)
        rows = np.concatenate([rows + i * n for i in range(copies)])
        n_nodes *= copies
    return src, dst, R, n_nodes, rows, q


def memory_mb(name):
    """Memory of this process: 'VmRSS' = now, 'VmHWM' = highest since the last reset. Linux only, elsewhere nan.
    (resource.getrusage is not usable here: its peak also holds the memory of the program that started this one.)"""
    if not os.path.exists('/proc/self/status'):
        return float('nan')
    with open('/proc/self/status') as f:
        return next(int(line.split()[1]) for line in f if line.startswith(name)) / 1024


def reset_peak():
    if os.path.exists('/proc/self/clear_refs'):
        with open('/proc/self/clear_refs', 'w') as f:
            f.write('5')


def measure(job):
    """One line of the result table."""
    src, dst, R, n_nodes, rows, q = load_window(job['folder'], job['d'], job['window'], job['keep'], job['copies'])
    cand = rows if job['method'] == 'current' else rows[top_share(q, job['share'])]
    u, v = src[cand], dst[cand]
    reset_peak()                                               # reading the files must not count
    before = memory_mb('VmRSS')
    times, index_times, info = [], [], {}
    while len(times) < MIN_REPEATS or (len(times) < MAX_REPEATS and sum(times) + sum(index_times) < ENOUGH_SECONDS):
        index = None
        if job['method'] == 'index':
            t0 = time.perf_counter()
            index = AccountIndex(src, dst, n_nodes)
            index_times.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        if job['method'] in ('current', 'full'):
            X = full_features(src, dst, R, cand, n_nodes, job['mode'])
        else:
            X, info = candidate_features(src, dst, R, u, v, n_nodes, job['mode'], index)
        times.append(time.perf_counter() - t0)
        del X, index
    peak = memory_mb('VmHWM')
    return {'seconds': np.median(times), 'seconds_min': min(times), 'seconds_max': max(times), 'repeats': len(times),
            'index_build_seconds': np.median(index_times) if index_times else 0.0, 'peak_mb': peak, 'extra_mb': peak - before,
            'window_rows': len(src), 'day_rows': len(rows), 'candidates': len(cand), **info}


def compare_with_full(job):
    """Largest difference between the candidates-only features and the current ones, on real data."""
    import graph_ablation as GA
    src, dst, R, n_nodes, rows, q = load_window(job['folder'], job['d'], job['window'])
    cand = rows[top_share(q, job['share'])]
    full = full_features(src, dst, R, cand, n_nodes, dtype=np.float32)
    stats_cols = GA.structure_columns('stats', full.shape[1])
    out = {'numbers': full.size}
    for way, index in (('scan', None), ('index', AccountIndex(src, dst, n_nodes))):
        for mode, want in (('all', full), ('stats', full[:, stats_cols])):
            X, _ = candidate_features(src, dst, R, src[cand], dst[cand], n_nodes, mode, index, np.float32)
            out[f'{way}_{mode}_different'] = int((X.view(np.uint32) != want.view(np.uint32)).sum())
            out[f'{way}_{mode}_max_diff'] = float(np.abs(X - want).max())
    X = full_features(src, dst, R, cand, n_nodes, 'stats', np.float32)
    out['full_stats_different'] = int((X.view(np.uint32) != full[:, stats_cols].view(np.uint32)).sum())
    if job['window'] == C.GRAPH_WINDOW_DAYS:                   # also against the file that protocol.py trained on
        saved = np.load(os.path.join(job['folder'], f"graph_{job['d']}.npy"), mmap_mode='r')[cand - rows[0]]
        out['saved_file_different'] = int((saved.view(np.uint16) != full.astype(np.float16).view(np.uint16)).sum())
    return out


def rank_file(folder, d):
    return os.path.join(folder, f'stage1_rank_{d}_seed{BENCH_SEED}.npy')


def save_ranks(folder):
    """Stage-1 rank of every row of the test days. Which branches: the validation choice of protocol.py."""
    import joblib
    import pandas as pd
    import protocol as P
    choices = os.path.join(C.RESULTS_DIR, 'protocol_choices.csv')
    for td in C.PROTOCOL_TEST_DAYS:
        path = rank_file(folder, P.day_number(td))
        if os.path.exists(path):
            continue
        if os.path.exists(choices):
            s1 = pd.read_csv(choices).set_index('test_day').loc[td, 'stage1']
        else:
            s1 = P.score_window(folder, td, C.PROTOCOL_SEEDS)[1]['stage1']
        r = joblib.load(P.job_path(folder, td, BENCH_SEED))
        q = np.mean([P.rank01(r[k]['val'], r[k]['test']) for k in s1.split('+')], axis=0)
        np.save(path + '.tmp.npy', q)
        os.replace(path + '.tmp.npy', path)
        print(f"  candidates of {td}: {s1}, seed {BENCH_SEED}")


def all_jobs():
    """(day, window, keep, copies, share, mode, method) of every measurement."""
    jobs = []

    def add(day, window, keep, copies, shares):
        for mode in ('all', 'stats'):
            jobs.append((day, window, keep, copies, 1.0, mode, 'current'))
            jobs.append((day, window, keep, copies, MAIN_SHARE, mode, 'full'))
            jobs.extend((day, window, keep, copies, s, mode, 'scan') for s in shares)
            jobs.extend((day, window, keep, copies, s, mode, 'index') for s in shares if s in INDEX_SHARES)

    w = C.GRAPH_WINDOW_DAYS
    for td in C.PROTOCOL_TEST_DAYS:
        add(td, w, 1.0, 1, BENCH_SHARES)
    for other in BENCH_WINDOWS:
        add(BENCH_DAY, other, 1.0, 1, BENCH_SHARES)
    for keep in BENCH_KEEP:
        add(BENCH_DAY, w, keep, 1, [MAIN_SHARE])
    for copies in BENCH_COPIES:
        add(BENCH_DAY, w, 1.0, copies, [MAIN_SHARE])
    return jobs


KEYS = ['test_day', 'window', 'keep', 'copies', 'share', 'mode', 'method']


def run_alone(task, job):
    env = {**os.environ, **{k: '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')}}
    r = subprocess.run([sys.executable, os.path.abspath(__file__), task, json.dumps(job)], env=env, capture_output=True, text=True)
    return json.loads(r.stdout.splitlines()[-1]) if r.returncode == 0 else {'error': (r.stderr.strip() or 'killed').splitlines()[-1]}


def run_missing(path, task, jobs, folder):
    """Runs the jobs that are not in the csv yet, and saves after every one."""
    import pandas as pd
    import protocol as P
    done = pd.read_csv(path).to_dict('records') if os.path.exists(path) else []
    done = [r for r in done if 'error' not in r or r['error'] != r['error']]       # failed ones are tried again
    have = {tuple(r.get(k) for k in KEYS) for r in done}
    todo = [j for j in jobs if tuple(j.get(k) for k in KEYS) not in have]
    t0 = time.time()
    for i, j in enumerate(todo, 1):
        res = run_alone(task, {**j, 'folder': folder, 'd': P.day_number(j['test_day'])})
        done.append({**j, **res})
        pd.DataFrame(done).to_csv(path + '.tmp', index=False)
        os.replace(path + '.tmp', path)
        print(f"[{i}/{len(todo)}, {(time.time() - t0) / 60:.1f} min] {j}: {res}", flush=True)
    return pd.DataFrame(done)


def report(cost, equal):
    """Tables and the decision rule of the plan."""
    import pandas as pd
    fmt = lambda x: f"{x:.3f}"
    if 'error' in cost:
        for r in cost[cost['error'].notna()].to_dict('records'):
            print(f"NOT MEASURED: {[r[k] for k in KEYS]}: {r['error']}")
        cost = cost[cost['error'].isna()]
    bad = equal.filter(like='_different')
    total = bad.fillna(0).to_numpy().sum()
    print(f"\nSAME NUMBERS AS THE CURRENT VERSION? {int(equal['numbers'].sum()):,} numbers compared per way, {int(total)} different")
    if total:
        print(equal.to_string(index=False))

    size = ['test_day', 'window', 'keep', 'copies', 'mode']
    t = cost.pivot_table(index=size + ['share'], columns='method', values='seconds').reset_index()
    for m in ('current', 'full'):                              # these two do not depend on the share of the candidates
        base = cost[cost['method'] == m].set_index(size)['seconds']
        t[m] = [base.get(tuple(k), np.nan) for k in t[size].to_numpy()]
    t['index_build'] = t[size + ['share']].merge(cost[cost['method'] == 'index'], on=size + ['share'], how='left')['index_build_seconds']
    t['current/scan'], t['full/scan'] = t['current'] / t['scan'], t['full'] / t['scan']
    t['saved_s_per_day'] = t['current'] - t['scan']
    print("\nSECONDS PER REVIEWED DAY (median; one thread; the window is already in memory)\n"
          "current: all accounts, all rows of the day (protocol.py). full: all accounts, but only 2% of the rows.\n"
          "scan, index: only the candidates. keep < 1: random part of the window. copies > 1: MADE-UP larger data.")
    print(t[t['scan'].notna()].to_string(index=False, float_format=fmt))

    show = size + ['share', 'method', 'peak_mb', 'extra_mb', 'window_rows', 'candidates', 'accounts', 'with_neighbours', 'transactions']
    print("\nPEAK MEMORY (extra_mb: above the window itself) AND WHAT WAS TOUCHED")
    print(cost[show].sort_values(size + ['method', 'share']).to_string(index=False, float_format=lambda x: f"{x:g}" if x < 10 else f"{x:.0f}"))

    print(f"\nDECISION RULE: ratio >= {MIN_RATIO:g} and >= {MIN_SECONDS:g} s saved per day "
          f"({MAIN_SHARE:.0%} share, {C.GRAPH_WINDOW_DAYS}-day window, scan)")
    m = t[(t['window'] == C.GRAPH_WINDOW_DAYS) & (t['keep'] == 1) & (t['copies'] == 1) & (t['share'] == MAIN_SHARE)]
    rows = []
    for mode, g in m.groupby('mode'):
        for base in ('current', 'full'):
            ratio, saved = g[base].mean() / g['scan'].mean(), (g[base] - g['scan']).mean()
            word = 'saves nothing worth having' if ratio < MIN_RATIO else \
                   'SAVES' if saved >= MIN_SECONDS else 'a saving without practical value at this size'
            rows.append({'mode': mode, 'compared_with': base, 'days': len(g), 'baseline_s': g[base].mean(), 'candidates_s': g['scan'].mean(),
                         'ratio': ratio, 'lowest_day': (g[base] / g['scan']).min(), 'highest_day': (g[base] / g['scan']).max(),
                         'saved_s_per_day': saved, 'decision': word})
    rows = pd.DataFrame(rows)
    print(rows.to_string(index=False, float_format=fmt))
    print("The primary line is mode = all, compared_with = current. 'full' is the stricter comparison: it only skips\n"
          "writing rows that nobody asked for. The times do not include stage 1, reading the data or training.")
    return rows


def main(report_only=False):
    import pandas as pd
    import data_features as DF
    import protocol as P
    from run_v3 import settings_hash
    folder = os.path.abspath(os.path.join(
        C.ARTIFACT_DIR, f"protocol_{DF._fingerprint(C.CSV_PATH, C.FEATURE_VERSION)}_{settings_hash()}"))
    print(f"Artifact folder: {folder}")
    if not os.path.exists(os.path.join(folder, 'past_R.npy')):
        raise RuntimeError("Run protocol.py and graph_ablation.py with the same settings first.")
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    cost_csv, equal_csv = (os.path.join(C.RESULTS_DIR, f'candidate_{k}.csv') for k in ('cost', 'equality'))
    if report_only:
        cost, equal = pd.read_csv(cost_csv), pd.read_csv(equal_csv)
    else:
        save_ranks(folder)
        checks = [(d, C.GRAPH_WINDOW_DAYS) for d in C.PROTOCOL_TEST_DAYS] + [(BENCH_DAY, w) for w in BENCH_WINDOWS]
        equal = run_missing(equal_csv, '--compare', [{'test_day': d, 'window': w, 'share': MAIN_SHARE} for d, w in checks], folder)
        cost = run_missing(cost_csv, '--measure', [dict(zip(KEYS, j)) for j in all_jobs()], folder)
    return cost, equal, report(cost, equal)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] in ('--measure', '--compare'):
        result = {'--measure': measure, '--compare': compare_with_full}[sys.argv[1]](json.loads(sys.argv[2]))
        print(json.dumps({k: float(x) for k, x in result.items()}))
    else:
        main(report_only='--report' in sys.argv)
