"""
Quick checks on small made-up data (a few minutes, no real dataset needed).

    python tests/run_checks.py

1. time      : timestamps are real Unix seconds (guards against the pandas-3 bug)
2. leakage   : changing FUTURE transactions (labels included) must not change the
               tabular features or the sequences of EARLIER transactions
3. smoke run : the whole v3 pipeline (A, B, H, G, cascade) runs end to end
4. the check files of the single experiments (EXTRA_CHECKS)
The scores printed by the smoke run are meaningless: the made-up fraud is trivially easy.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'aml_v3'))
import config as C
import data_features as DF

EXTRA_CHECKS = ['check_rivals', 'check_candidate_graph', 'check_latency', 'check_patterns', 'check_lowmem',
                'check_sensitivity']


def make_data(n=60_000, n_acc=3_000):
    r = np.random.RandomState(0)
    t = pd.Timestamp('2022-09-01') + pd.to_timedelta(np.sort(r.randint(0, 17 * 1440, n)), unit='min')
    s, d = r.randint(0, n_acc, n), r.randint(0, n_acc, n)
    amt = np.round(np.exp(r.normal(6, 2, n)), 2)
    fmt = r.choice(['ACH', 'Cheque', 'Wire', 'Cash', 'Credit Card', 'Reinvestment', 'Bitcoin'], n)
    cur = r.choice(['US Dollar', 'Euro'], n)
    y = np.zeros(n, int)
    for _ in range(150):                                   # 3-account cycles
        idx = r.randint(0, n - 60) + np.arange(3) * 15
        a = r.randint(0, n_acc, 3)
        s[idx], d[idx], y[idx], fmt[idx], amt[idx] = a, np.roll(a, -1), 1, 'ACH', 9000
    return pd.DataFrame({
        'Timestamp': t.strftime('%Y/%m/%d %H:%M'), 'From Bank': s % 50, 'Account': [f'A{x:X}' for x in s],
        'To Bank': d % 50, 'Account.1': [f'A{x:X}' for x in d], 'Amount Received': amt,
        'Receiving Currency': cur, 'Amount Paid': amt, 'Payment Currency': cur,
        'Payment Format': fmt, 'Is Laundering': y})


def main():
    work = tempfile.mkdtemp(prefix='aml_checks_')
    os.chdir(work)                                         # caches and results stay out of the project
    raw = make_data()
    raw.to_csv('a.csv', index=False)
    f, _ = DF.build_features('a.csv')

    # 1. time
    true0 = int((pd.to_datetime(raw['Timestamp'].iloc[0]) - pd.Timestamp('1970-01-01')).total_seconds())
    assert f['ts'].iloc[0] == true0, f"timestamps are not Unix seconds: {f['ts'].iloc[0]} vs {true0}"
    print(f"[ok] time units (pandas {pd.__version__})")

    # 2. leakage
    cut = 40_000
    fut = np.arange(cut, len(raw))
    perm = np.random.RandomState(1).permutation(fut)
    changed = raw.copy()
    cols = ['To Bank', 'Account.1', 'Amount Paid', 'Amount Received', 'Payment Format', 'Is Laundering']
    changed.loc[fut, cols] = raw.loc[perm, cols].to_numpy()
    for c in cols:
        changed[c] = changed[c].astype(raw[c].dtype)
    changed.to_csv('b.csv', index=False)
    g, _ = DF.build_features('b.csv')
    leaky = [c for c in DF.TABULAR_REALTIME_COLS if not np.array_equal(f[c][:cut], g[c][:cut])]
    assert not leaky, f"features that see the future: {leaky}"
    assert any(not np.array_equal(f[c][cut:], g[c][cut:]) for c in DF.TABULAR_REALTIME_COLS), "check is vacuous"
    import sequence_models as SM
    rows = np.arange(0, cut, 7)
    seqs = [SM.SequenceIndex(x['src_id'].to_numpy(), x[DF.SEQ_STEP_COLS].to_numpy(np.float32)).batch(rows)
            for x in (f, g)]
    assert all(np.array_equal(p.numpy(), q.numpy()) for p, q in zip(*seqs)), "sequences see the future"
    print("[ok] no future leakage in branch A features and branch B/H sequences")

    # graph review of a day must not change when LATER days change
    import graph_features as GF
    import protocol as P
    day = f['ts'].to_numpy() // P.DAY
    d = day[cut] - 1
    rows = np.flatnonzero(day == d)
    n_nodes = int(max(x[c].max() for x in (f, g) for c in ('src_id', 'dst_id'))) + 1
    views = [P.graph_day(x['src_id'].to_numpy(), x['dst_id'].to_numpy(), GF.edge_attributes(x), day, d, rows, n_nodes)[1]
             for x in (f, g)]
    assert np.array_equal(*views), "the graph review sees later days"
    # the 'past' graph of graph_ablation.py must not even change when later rows of the SAME day change
    import graph_ablation as GA
    rows = np.arange(cut - 400, cut)
    ts = f['ts'].to_numpy()
    past = [GA.past_features(x['src_id'].to_numpy(), x['dst_id'].to_numpy(), GF.edge_attributes(x), ts, rows, n_nodes)
            for x in (f, g)]
    assert np.array_equal(*past) and past[0].any(), "the past graph sees later transactions"
    same_day = [P.graph_day(x['src_id'].to_numpy(), x['dst_id'].to_numpy(), GF.edge_attributes(x), day, day[cut - 1],
                            rows[day[rows] == day[cut - 1]], n_nodes)[1] for x in (f, g)]
    assert not np.array_equal(*same_day), "this check cannot find a leak: the day graph should have changed"
    print("[ok] past graph sees earlier transactions only")
    # the column groups of the structure ablation must match the order in which edge_features builds them
    h = 4
    mark = {'H': np.tile(np.repeat([1., 2., 3.], h), (n_nodes, 1)), 'n': n_nodes, 'keys': np.array([0]),
            'A_cap': GF.sp.csr_matrix((n_nodes, n_nodes)), 'AT_cap': GF.sp.csr_matrix((n_nodes, n_nodes))}
    X = GF.edge_features(mark, rows, f['src_id'].to_numpy(), f['dst_id'].to_numpy(), np.empty((len(rows), 0)), 0.0, 1.0)
    col = lambda v: GA.structure_columns(v, X.shape[1])
    assert (X[:, col('stats')] == 1).all() and len(col('stats')) == 2 * h, "wrong hop-1 columns"
    assert set(col('cycles')) - set(col('stats')) == {0, 1} and set(col('hop2')) == set(range(2, X.shape[1]))
    print("[ok] column groups of the structure ablation")
    for td in ('2022-09-10', '2022-09-12'):
        a, b, c = P.split_days(day, td)
        assert day[a].max() < day[b].min() and day[b].max() < day[c].min(), "protocol split is not in time order"
    assert np.allclose(P.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    rng = np.random.RandomState(0)
    ref, s, g1 = rng.rand(500), rng.rand(5000).round(3) ** 0.1, rng.rand(5000)
    q = P.rank01(ref, s)
    assert np.array_equal(np.unique(s, return_inverse=True)[1], np.unique(q, return_inverse=True)[1]), "rank01 changed the order"
    c = P.cascade(q, g1, 0.01, 0.0)
    assert np.array_equal(np.unique(q, return_inverse=True)[1], np.unique(c, return_inverse=True)[1]), "w=0 is not stage 1"
    import evaluation as EV
    p = EV.precision_at_recall(np.array([1, 0, 1, 0, 0, 1, 0, 1]), np.array([.9, .8, .7, .6, .5, .4, .4, .1]), [0.01, 0.5, 0.75, 1.0])
    assert np.allclose(list(p.values()), [1, 2 / 3, 3 / 7, 4 / 8]), "precision at recall is wrong"
    print("[ok] daily graph review and protocol split do not see later days")

    # 3. smoke run
    C.CSV_PATH = os.path.join(work, 'a.csv')
    C.SEEDS, C.SEQ_EPOCHS_CLF, C.G_EPOCHS = [42, 100], 2, 2
    C.SEQ_CLF_SAMPLES_PER_EPOCH = C.G_SAMPLES_PER_EPOCH = 20_000
    C.CASCADE_N_GRID = [200, 1000]
    C.REPORT_LAST_DAY = '2022-09-16'                       # the made-up data ends on 09-17
    import run_v3
    h = run_v3.settings_hash()
    for k, v in [('TRAIN_FRAC', 0.6), ('SEQ_LR', 5e-4), ('G_HIDDEN', (8,)), ('SEQ_LEN', 8), ('LEGIT_TRAIN_SAMPLE', 7)]:
        old = getattr(C, k)
        setattr(C, k, v)
        assert run_v3.settings_hash() != h, f"{k} is not part of the cache key"
        setattr(C, k, old)
    C.SEEDS = C.SEEDS + [7]
    assert run_v3.settings_hash() == h, "adding a seed must keep the cache"
    C.SEEDS = C.SEEDS[:-1]
    print("[ok] cache key follows the model settings")
    run_v3.main()
    assert os.path.exists(os.path.join(C.RESULTS_DIR, 'test_results_v3.csv'))
    C.PROTOCOL_TEST_DAYS, C.PROTOCOL_SEEDS, C.PROTOCOL_WORKERS = ['2022-09-10', '2022-09-12'], [42, 100], 2
    res, _ = P.main()
    assert len(res) == 2 * 2 * 9, "the protocol lost some results"
    res, _ = GA.main()
    assert len(res) == 2 * 2 * 10, "the graph ablation lost some results"
    res, _ = GA.main(question='structure')
    assert len(res) == 2 * 2 * 13, "the structure ablation lost some results"
    print("\n[ok] smoke run finished")
    for name in EXTRA_CHECKS:                              # each one in its own process, with fresh settings
        print(f"\n--- tests/{name}.py", flush=True)
        subprocess.run([sys.executable, os.path.join(ROOT, 'tests', name + '.py')], check=True)
    print("\nALL CHECKS PASSED")


if __name__ == '__main__':
    main()
