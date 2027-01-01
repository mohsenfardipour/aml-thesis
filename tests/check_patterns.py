"""
Checks of pattern_analysis.py and no_format.py on made-up data (about 1 minute).

    python tests/check_patterns.py

1. patterns : equal rows, reordered rows and missing rows are matched to the right time-sorted row
2. ties     : Recall@K of the format baseline is the expected value under random order
3. no format: when the payment formats are shuffled, no input that stays changes, and every removed column does
4. smoke run: both scripts run end to end; wrong recorded metrics are noticed; finished files are not touched
"""
import os
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, 'aml_v3'), os.path.join(ROOT, 'tests')]
import config as C
import data_features as DF
import graph_ablation as GA
import no_format as NF
import pattern_analysis as PA
import protocol as P
from run_checks import make_data

KINDS = ['FAN-OUT', 'CYCLE', 'GATHER-SCATTER']


def write_patterns(path, blocks):
    with open(path, 'w') as f:
        for kind, lines in blocks:
            f.write(f'BEGIN LAUNDERING ATTEMPT - {kind}:  Max 3 hops\n' + ''.join(x + '\n' for x in lines)
                    + f'END LAUNDERING ATTEMPT - {kind}\n\n')


def check_matching():
    raw = make_data(n=5_000, n_acc=500)
    fraud = np.flatnonzero(raw['Is Laundering'] == 1)
    for c in ('Amount Paid', 'Amount Received'):                   # every laundering row can be recognised by its amount
        raw.loc[fraud, c] = 50_000.0 + np.arange(len(fraud)) * 100
    a, b, c = fraud[:3]
    raw = pd.concat([raw, raw.loc[[a, b, c]]], ignore_index=True)  # three laundering rows exist twice
    raw = raw.sample(frac=1, random_state=3).reset_index(drop=True)          # the CSV is not in time order
    raw.columns = [x.replace('Account.1', 'Account') for x in raw.columns]   # two columns "Account", as in the real file
    raw.to_csv('m.csv', index=False)
    with open('m.csv') as f:
        text = f.read().splitlines()[1:]
    by_amount = {}
    for line in text:
        if line.endswith(',1'):
            by_amount.setdefault(float(line.split(',')[7]), []).append(line)
    amounts = sorted(by_amount)
    want, blocks = {}, []
    for i, amt in enumerate(amounts[3:-10]):                       # the last 10 are in no pattern
        want[amt] = [KINDS[i % 3]]
        t, bank, rest = by_amount[amt][0].split(',', 2)
        blocks.append((want[amt][0], [f'{t},0{bank},{rest}']))     # the same bank code, written with a zero in front
    two = by_amount[amounts[0]]
    blocks += [('CYCLE', two), ('CYCLE', by_amount[amounts[1]][:1]),         # both equal rows / only one of them
               ('CYCLE', by_amount[amounts[2]][:1]), ('FAN-OUT', by_amount[amounts[2]][:1]),     # two types
               ('FAN-OUT', [two[0].replace(two[0].split(',')[2], 'NOT_THERE')])]                 # not in the CSV
    want.update({amounts[0]: ['CYCLE'] * 2, amounts[1]: ['CYCLE', 'no pattern'], amounts[2]: ['CYCLE', 'FAN-OUT']})
    want.update({x: ['no pattern'] for x in amounts[-10:]})
    write_patterns('m.txt', blocks)
    f, _ = DF.build_features('m.csv')
    got, info = PA.pattern_of_rows('m.txt', 'm.csv', f['label'].to_numpy())
    amount = f['amount_paid_log'].to_numpy()
    for amt, kinds in want.items():
        rows = (amount == np.float32(np.log1p(amt))) & (f['label'] == 1)
        assert sorted(got[rows]) == sorted(kinds), f"wrong pattern for the row with amount {amt}: {got[rows]}, not {kinds}"
    assert (got[f['label'] == 0] == '').all()
    assert info['ambiguous_rows'] == 4 and info['rows_with_an_equal_row'] == 6, info
    assert info['pattern_lines'] - info['matched_lines'] == 1, info
    print("[ok] pattern lines are matched to the right rows, equal rows are counted")


def check_ties():
    y = np.array([1, 0, 0, 1, 1, 0, 0, 0])
    s = np.array([.9, .5, .5, .5, .1, .5, .1, .1])
    r = np.random.RandomState(0)
    for k in (1, 3, 5, 6, 8):
        order = [np.lexsort((r.rand(8), -s))[:k] for _ in range(20_000)]
        assert abs(y[np.array(order)].sum(1).mean() - PA.expected_hits(y, s, k)) < 0.02, f"wrong expected hits for K={k}"
    fmt, day = np.repeat([0, 1], 50), np.r_[np.full(40, P.day_number('2022-09-05')), np.full(60, P.day_number('2022-09-07'))]
    label = np.zeros(100, int)
    label[[0, 1, 45, 60]] = 1                                      # training: only format 0 has laundering
    old, C.PROTOCOL_TEST_DAYS = C.PROTOCOL_TEST_DAYS, ['2022-09-07']
    b = PA.format_baseline(label, day, fmt, ['ACH', 'Wire']).iloc[0]
    C.PROTOCOL_TEST_DAYS = old
    assert b['top_format'] == 'ACH' and np.isclose(b['recall@1000'], 1)
    assert np.isclose(b['pr_auc'], 0.5 * 1 / 10 + 0.5 * 2 / 60), "average precision with ties is wrong"
    # pooled recall: days with 10 and 30 laundering rows
    hits = pd.DataFrame([{'test_day': d, 'seed': s, 'model': m, 'grouping': 'g', 'group': 'x', 'laundering': n, 'hits': h + up, 'alerts': 9}
                         for m, up in zip(PA.SYSTEMS, (0, 0, 4)) for s in (1, 2) for d, n, h in (('a', 10, 5), ('b', 30, 3))])
    r = PA.pooled_recall(hits).iloc[0]
    assert np.allclose([r['Stage 1 recall'], r['Cascade day diff'], r['Cascade day ci_low'], r['Cascade day ci_high']],
                       [8 / 40, 8 / 40, 4 / 30, 4 / 10]), "pooled recall or its interval is wrong"
    print("[ok] equal scores are handled as a random order, pooled recall")


def model_inputs(folder):
    """Exactly what the jobs of no_format.py read (taken after its init_worker), and the full graph file."""
    saved = P.GraphRows, P.job_path, GA.g_path
    try:
        NF.init_worker(folder, {}, 1)
        day, td = np.asarray(P.W['day']), C.PROTOCOL_TEST_DAYS[-1]
        te = P.split_days(day, td)[2]
        tab = P.W['tab'][te]
        G = P.GraphRows(folder, te, day, tab)
        part = GA.SomeColumns(G, 'stats', None, None)
        i = np.arange(len(te))
        return {'tab': P.W['tab'][np.arange(len(day))], 'steps': P.W['steps'], 'graph': G[i], 'stats': part[i]}, \
            np.load(os.path.join(folder, f'graph_{P.day_number(td)}.npy'))
    finally:
        P.GraphRows, P.job_path, GA.g_path = saved
        P.W.clear()


def check_no_format(raw):
    changed = raw.copy()
    changed['Payment Format'] = np.random.RandomState(5).permutation(raw['Payment Format'].to_numpy())
    got = []
    for name, x in [('a', raw), ('b', changed)]:
        x.to_csv(f'{name}.csv', index=False)
        C.CSV_PATH = os.path.abspath(f'{name}.csv')
        os.makedirs(f'arrays_{name}')
        P.prepare(f'arrays_{name}')
        got.append(model_inputs(f'arrays_{name}'))
    (a, full_a), (b, full_b) = got
    for k in a:
        assert np.array_equal(a[k], b[k]), f"input '{k}' still holds the payment format"
    n_tab, n_step = len(DF.TABULAR_REALTIME_COLS), len(DF.SEQ_STEP_COLS)
    assert a['tab'].shape[1] == n_tab - 1 and a['steps'].shape[1] == n_step - 1
    keep = NF.graph_columns(full_a.shape[1])
    differs = np.flatnonzero((full_a != full_b).any(0))            # graph columns that depend on the payment format
    assert np.array_equal(differs, np.setdiff1d(np.arange(full_a.shape[1]), keep)), "the mask is not exactly the format columns"
    assert len(differs) == 6 * 6 * raw['Payment Format'].nunique()
    for k, old in [('tab', DF.TABULAR_REALTIME_COLS), ('steps', DF.SEQ_STEP_COLS)]:
        f = np.load(os.path.join('arrays_a', f'{k}.npy'))
        assert np.array_equal(a[k], np.delete(f, old.index('payment_format'), axis=1)), f"wrong column removed from {k}"
    # 'stats' = the other 27 features + hop 1 of both accounts without the format: 4 counts + 3 statistics x 6 attributes
    assert a['stats'].shape[1] == n_tab - 1 + 2 * (4 + 3 * 2 * 6)
    print("[ok] without the format: the inputs that stay do not change when the formats are shuffled, all removed ones do")


def smoke_run(raw):
    C.CSV_PATH = os.path.abspath('a.csv')
    fraud = raw.index[raw['Is Laundering'] == 1]
    with open('a.csv') as f:
        lines = f.read().splitlines()[1:]
    write_patterns('a.txt', [(KINDS[i % 3], [lines[r]]) for i, r in enumerate(fraud[:-20])])
    os.environ['AML_PATTERNS_PATH'] = os.path.abspath('a.txt')
    C.PROTOCOL_SEEDS = NF.SEEDS = [42, 100]
    C.PROTOCOL_WORKERS = 2
    C.SEQ_EPOCHS_CLF = C.G_EPOCHS = 1
    C.SEQ_CLF_SAMPLES_PER_EPOCH = C.G_SAMPLES_PER_EPOCH = 5_000
    C.XGB_N_TREES, PA.TOP_K = 20, 1000
    P.main()
    GA.main(question='structure')
    folder = PA.protocol_folder()
    before = {f: os.stat(os.path.join(folder, f)).st_mtime_ns for f in os.listdir(folder)}

    recorded = os.path.join(C.RESULTS_DIR, 'graph_ablation_structure')
    res = PA.main(recorded)
    hits = pd.read_csv(os.path.join(C.RESULTS_DIR, 'pattern_hits.csv'))
    total = hits.groupby(['grouping', 'test_day', 'seed', 'model'])[['laundering', 'hits']].sum().unstack('grouping')
    for k in ('laundering', 'hits'):
        assert total[k].nunique(axis=1).eq(1).all(), "the groups of one grouping do not add up to all laundering rows"
    assert (hits.loc[hits['grouping'] == 'all', 'alerts'] == 1000).all() and (hits['alerts'] >= hits['hits']).all()
    assert set(res['grouping']) == {'all', 'amount', 'pattern', 'payment format'}
    bad = pd.read_csv(recorded + '_metrics.csv')
    bad.loc[bad['model'] == 'Cascade stats', 'pr_auc'] += 1e-4
    bad.to_csv('bad_metrics.csv', index=False)
    pd.read_csv(recorded + '_choices.csv').to_csv('bad_choices.csv', index=False)
    try:
        PA.main('bad')
    except AssertionError as e:
        assert 'Cascade stats' in str(e), e
    else:
        raise AssertionError("wrong recorded metrics were not noticed")

    res, ratios = NF.main()
    assert len(res) == 2 * 2 * 2 * 8 and len(ratios) == 16, "no_format lost some results"
    import joblib
    a, b = (joblib.load(p(folder, C.PROTOCOL_TEST_DAYS[0], 42)) for p in (P.job_path, NF.job_path))
    assert all(not np.array_equal(a[k]['test'], b[k]['test']) for k in 'ABHG'), "a branch was trained with the same inputs"
    NF.main('indirect')
    after = {f: os.stat(os.path.join(folder, f)).st_mtime_ns for f in os.listdir(folder)}
    assert all(after[f] == t for f, t in before.items()), "a finished file was changed"
    new = set(after) - set(before)
    assert len(new) == 2 * 2 * 2 and all(f.startswith('noformat_') for f in new), new
    print("[ok] smoke run of pattern_analysis.py and no_format.py")


def main():
    old = {k: getattr(C, k) for k in dir(C) if k.isupper()}
    old_dir, old_mod, old_env = os.getcwd(), (NF.SEEDS, PA.TOP_K), os.environ.get('AML_PATTERNS_PATH')
    os.chdir(tempfile.mkdtemp(prefix='aml_patterns_'))
    try:
        check_matching()
        check_ties()
        C.PROTOCOL_TEST_DAYS = ['2022-09-10', '2022-09-12']
        raw = make_data(n=20_000, n_acc=1_500)
        check_no_format(raw)
        smoke_run(raw)
    finally:                                                       # leave the settings as they were for the other checks
        os.chdir(old_dir)
        for k, v in old.items():
            setattr(C, k, v)
        NF.SEEDS, PA.TOP_K = old_mod
        os.environ.pop('AML_PATTERNS_PATH', None)
        if old_env:
            os.environ['AML_PATTERNS_PATH'] = old_env
    print("\n[ok] ALL CHECKS OF TRACK C PASSED")


if __name__ == '__main__':
    main()
