"""
Check of aml_v3/candidate_graph.py on small made-up data (a few seconds).

    python tests/check_candidate_graph.py

The features of the candidates must be equal, bit for bit, to those of graph_features.py for the same rows. The data
has accounts that never appear in the window, self transfers, repeated transactions and accounts with more neighbours than the cap.
"""
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'aml_v3'))
import config as C
import candidate_graph as CG
import graph_ablation as GA
import graph_features as GF


def same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def make_edges():
    """Window of made-up transactions. Returns src, dst, R, number of accounts."""
    r = np.random.RandomState(0)
    n_acc, n = 3000, 30_000
    src, dst = r.randint(0, 2000, n), r.randint(0, 2000, n)
    k = C.G_CYCLE_DEGREE_CAP
    hub = 5                                                    # pays and is paid by far more accounts than the cap
    many = r.permutation(2000)[:3 * k]
    src, dst = np.r_[src, np.full(3 * k, hub), many], np.r_[dst, many, np.full(3 * k, hub)]
    a, b, c = 2100, 2101, 2102
    src = np.r_[src, 2200, 2201, 2201, 2203, a, a, b, c, hub, 7]       # 2200: only pays itself; 2201 -> 2202 twice, no other
    dst = np.r_[dst, 2200, 2202, 2202, 2203, b, b, c, a, 7, hub]       # neighbour; a -> b -> c -> a is a 3-cycle
    src, dst = np.r_[src, src[:3000]], np.r_[dst, dst[:3000]]          # repeated pairs
    order = r.permutation(len(src))
    R = np.c_[r.lognormal(2, 1, (len(src), 2)), r.rand(len(src), 11)].astype(np.float32)
    return src[order], dst[order], R, n_acc


def main():
    src, dst, R, n_acc = make_edges()
    view = GF.build_view(src, dst, R, np.arange(len(src)), n_acc)
    degree = np.bincount(view['keys'] // n_acc, minlength=n_acc)
    assert degree.max() > 2 * C.G_CYCLE_DEGREE_CAP and (src == dst).any(), "the made-up data misses an edge case"
    index = CG.AccountIndex(src, dst, n_acc)

    def compare(u, v, what):
        for dtype in (np.float32, np.float16):
            want = GF.edge_features(view, np.arange(len(u)), u, v, np.empty((len(u), 0), np.float32), 0.0, 1.0, dtype=dtype)
            stats = want[:, GA.structure_columns('stats', want.shape[1])]
            for ix in (None, index):
                assert same(CG.candidate_features(src, dst, R, u, v, n_acc, 'all', ix, dtype)[0], want), f"features differ: {what}"
                assert same(CG.candidate_features(src, dst, R, u, v, n_acc, 'stats', ix, dtype)[0], stats), f"statistics differ: {what}"
        return want

    r = np.random.RandomState(1)
    for n in (1, 30, 600, len(src)):
        rows = np.sort(r.choice(len(src), n, replace=False))
        compare(src[rows], dst[rows], f"{n} random rows")
    pick = lambda s, d: np.flatnonzero((src == s) & (dst == d))
    for s, d, what in [(2200, 2200, 'only a self transfer'), (2201, 2202, 'repeated transaction, one neighbour'), (5, 7, 'hub over the cap')]:
        rows = pick(s, d)
        assert len(rows), what
        compare(src[rows], dst[rows], what)
    X = compare(np.array([2100]), np.array([2101]), '3-cycle')
    assert X[0, 0] == 0 and X[0, 1] == np.float16(np.log1p(1)), "the 3-cycle was not counted"
    X = compare(np.array([2900, 2100, 2900]), np.array([2901, 2901, 2900]), 'accounts without any transaction')
    assert not X[0].any() and X[1].any()
    compare(np.array([2900]), np.array([2901]), 'no transaction at all')
    rows = np.flatnonzero((src == 5) | (dst == 5))
    X = compare(src[rows], dst[rows], 'all transactions of the hub')
    old, C.G_CYCLE_DEGREE_CAP = C.G_CYCLE_DEGREE_CAP, 10 ** 6
    free, _ = CG.candidate_features(src, dst, R, src[rows], dst[rows], n_acc)
    C.G_CYCLE_DEGREE_CAP = old
    assert not same(free, X), "this check cannot see the cap"

    # the check itself must be able to fail: the same transactions in another order give other float32 sums
    p = r.permutation(len(src))
    other, _ = CG.candidate_features(src[p], dst[p], R[p], src[rows], dst[rows], n_acc, dtype=np.float32)
    want = GF.edge_features(view, rows, src, dst, np.empty((len(rows), 0), np.float32), 0.0, 1.0)
    assert not same(other, want) and np.allclose(other, want, rtol=1e-3, atol=1e-3), "the comparison is not strict"
    print("[ok] features of the candidates are bit for bit those of the whole graph")

    # the benchmark: every way of measuring, in its own process, from files like those of protocol.py; then the report
    import protocol as P
    d = P.day_number(CG.BENCH_DAY)
    with tempfile.TemporaryDirectory() as folder:
        day = np.repeat([d - 2, d - 1, d], [5000, 10_000, len(src) - 15_000])
        today = np.flatnonzero(day == d)
        for k, a in [('day', day), ('past_src', src), ('past_dst', dst), ('past_R', R), ('past_n_nodes', n_acc),
                     (f'graph_{d}', P.graph_day(src, dst, R, day, d, today, n_acc)[1])]:
            np.save(os.path.join(folder, k + '.npy'), a)
        np.save(CG.rank_file(folder, d), r.rand(len(today)))
        equal = CG.run_missing(os.path.join(folder, 'e.csv'), '--compare',
                               [{'test_day': CG.BENCH_DAY, 'window': w, 'share': 0.02} for w in (1, 3)], folder)
        different = equal.filter(like='_different')
        assert different.shape[1] == 6 and not different.fillna(0).to_numpy().any(), equal.to_string()
        assert (equal['window'] == 3).sum() == 1 and equal['saved_file_different'].notna().sum() == 1
        jobs = [dict(zip(CG.KEYS, j)) for j in CG.all_jobs() if j[0] == CG.BENCH_DAY and j[1] == 3 and j[4] in (0.02, 1.0)]
        jobs = [j for j in jobs if j['mode'] == 'all' or (j['keep'], j['copies']) == (1.0, 1)]
        path = os.path.join(folder, 'c.csv')
        CG.run_missing(path, '--measure', jobs[:3], folder)
        cost = CG.run_missing(path, '--measure', jobs, folder)
        assert len(cost) == len(jobs) and 'error' not in cost, "a measurement failed or was made twice"
        assert (cost['repeats'] >= 3).all() and (cost['seconds'] > 0).all()
        big = cost[(cost['copies'] == 4) & (cost['method'] == 'current')].iloc[0]
        assert not big['extra_mb'] < 50, "the peak memory of the large window was not seen"
        want = np.where(cost['share'] == 1, cost['day_rows'], (0.02 * cost['day_rows']).astype(int))
        assert (cost['candidates'] == want).all(), "wrong number of candidates"
        assert len(CG.report(cost, equal)) == 4
    print("[ok] the benchmark and its report run")


if __name__ == '__main__':
    main()
