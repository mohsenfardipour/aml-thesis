"""
What does the graph review find? An analysis of SAVED scores; nothing is trained here.

    python pattern_analysis.py            # after protocol.py and graph_ablation.py --structure

1. Recall@1000 per day of Stage 1, Cascade stats and Cascade day, split by
     - pattern type (fan-out, cycle, ...) from the Patterns file of the dataset,
     - payment format,
     - amount (quartiles of the laundering amounts of the training days).
   The top 1000 is the top 1000 of the whole day, not one list per group.
2. A simple baseline: the score of a transaction is the laundering rate of its payment format in the training period.

Pattern types come from the answer key of the dataset. They are used here to read the results and must never become
an input of a model. Without the Patterns file, only the pattern part is left out.
The Patterns file is expected next to the CSV (HI-Small_Trans.csv -> HI-Small_Patterns.txt), or in AML_PATTERNS_PATH.
"""
import os
from collections import defaultdict

import joblib
import numpy as np
import pandas as pd

import config as C
import data_features as DF
import evaluation as EV
import graph_ablation as GA
import protocol as P

TOP_K = 1000
MIN_ROWS = 30                                 # smaller groups are shown but not interpreted
SYSTEMS = ['Stage 1', 'Cascade stats', 'Cascade day']
HISTORY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results_history')
# choices (made on validation) and metrics of the finished runs; the key is the start of the CSV file name
RECORDED = {'LI-Small': '14_graph_structure', 'HI-Small': '16_hi_small_graph_ablation_structure'}


# ---------------------------------------------------------------------------
# Pattern type of every laundering transaction
# ---------------------------------------------------------------------------
def line_key(line):
    """All columns of one CSV line, written in one fixed way (011 = 11, 5.0 = 5.00)."""
    f = [x.strip() for x in line.split(',')]
    f[1], f[3] = f[1].lstrip('0'), f[3].lstrip('0')                # bank codes
    f[5], f[7] = f'{float(f[5]):.6f}', f'{float(f[7]):.6f}'        # amounts
    return tuple(f)


def read_patterns(path):
    """List of (pattern type, transaction line) in the order of the file."""
    out, kind = [], None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith('BEGIN LAUNDERING ATTEMPT'):
                kind = line.split(' - ', 1)[1].split(':')[0].strip().upper()
            elif line.startswith('END LAUNDERING ATTEMPT'):
                kind = None
            elif line:
                assert kind is not None, f"transaction outside a BEGIN/END block: {line}"
                out.append((kind, line))
    return out


def laundering_lines(csv_path):
    """{key: [row numbers in the CSV]} of the laundering rows, and the number of all rows."""
    found, n = defaultdict(list), 0
    with open(csv_path) as f:
        next(f)                                                    # header
        for n, line in enumerate(f, 1):
            if line.rstrip().endswith(',1'):
                found[line_key(line)].append(n - 1)
    return found, n


def match_patterns(patterns, csv_rows):
    """Give every pattern line its own CSV row. Returns {CSV row: type} and the counts.
    Equal lines are matched in order (first with first). If equal rows could have different types, or if only some
    of them are in a pattern, the type of each row is a guess: such rows are counted as ambiguous."""
    lines = defaultdict(list)
    for kind, line in patterns:
        lines[line_key(line)].append(kind)
    row_type, ambiguous = {}, 0
    for key, kinds in lines.items():
        rows = csv_rows.get(key, [])
        row_type.update(zip(rows, kinds))
        if len(set(kinds)) > 1 or len(rows) > len(kinds):
            ambiguous += len(rows)
    n_rows = sum(len(r) for r in csv_rows.values())
    info = {'pattern_lines': len(patterns), 'matched_lines': len(row_type),
            'match_rate': len(row_type) / max(len(patterns), 1),
            'laundering_rows': n_rows, 'with_pattern': len(row_type), 'no_pattern': n_rows - len(row_type),
            'rows_with_an_equal_row': sum(len(r) for r in csv_rows.values() if len(r) > 1), 'ambiguous_rows': ambiguous}
    return row_type, info


def sorted_position(csv_path):
    """Row number after the time sort of data_features.build_features, for every row of the CSV."""
    t = pd.read_csv(csv_path, usecols=['Timestamp'])['Timestamp']
    order = np.argsort(pd.to_datetime(t, format='%Y/%m/%d %H:%M').to_numpy(), kind='stable')
    pos = np.empty(len(order), np.int64)
    pos[order] = np.arange(len(order))
    return pos


def pattern_of_rows(patterns_path, csv_path, y):
    """Array with the pattern type of every time-sorted row ('' for legitimate rows), and the match counts."""
    csv_rows, n = laundering_lines(csv_path)
    pos = sorted_position(csv_path)
    assert n == len(pos) == len(y), "the CSV and the saved arrays have different lengths"
    row_type, info = match_patterns(read_patterns(patterns_path), csv_rows)
    fraud = pos[[r for rows in csv_rows.values() for r in rows]]
    assert np.array_equal(np.sort(fraud), np.flatnonzero(y == 1)), "the row numbers do not fit the saved labels"
    out = np.full(len(y), '', dtype=object)
    out[fraud] = 'no pattern'
    for r, kind in row_type.items():
        out[pos[r]] = kind
    return out, info


# ---------------------------------------------------------------------------
# Scores of the finished runs, one number per transaction
# ---------------------------------------------------------------------------
def test_scores(folder, test_day, seed, choices):
    """Test scores of SYSTEMS. `choices` is the recorded table of graph_ablation.py --structure: the stage-1 set,
    the share and the weight were chosen on validation then, and nothing is chosen here."""
    r = joblib.load(P.job_path(folder, test_day, seed))
    out = {}
    for variant in ('day', 'stats'):
        c = choices[(choices['graph'] == variant) & (choices['test_day'] == test_day)].iloc[0]
        s1 = [np.mean([P.rank01(r[k]['val'], r[k][part]) for k in c['stage1'].split('+')], axis=0) for part in ('val', 'test')]
        g = r['G'] if variant == 'day' else joblib.load(GA.g_path(variant)(folder, test_day, seed))
        q1, qg = P.rank01(s1[0], s1[1]), P.rank01(g['val'], g['test'])
        out['Stage 1'] = s1[1]
        out[f'Cascade {variant}'] = P.cascade(q1, qg, c['cascade_share'], c['cascade_w'])
    return out


def check_recorded(y, score, recorded, test_day, seed, name):
    """The scores must give exactly the metrics that the finished run wrote down."""
    old = recorded[(recorded['test_day'] == test_day) & (recorded['seed'] == seed) & (recorded['model'] == name)]
    assert len(old) == 1, f"no recorded metrics for {name} {test_day} seed {seed}"
    for k, v in EV.ranking_metrics(y, score).items():
        assert abs(v - old.iloc[0][k]) < 1e-9, f"{name} {test_day} seed {seed}: {k} is {v}, recorded {old.iloc[0][k]}"


# ---------------------------------------------------------------------------
# Recall per group
# ---------------------------------------------------------------------------
def group_hits(folder, groups, y, day, choices, recorded, seeds):
    """One row per test day, seed, system, grouping and group: laundering rows, how many of them are in
    the top 1000, and how many of the 1000 alerts belong to the group (for pattern types only laundering rows count)."""
    out = []
    for td in C.PROTOCOL_TEST_DAYS:
        te = P.split_days(day, td)[2]
        fraud = y[te] == 1
        for s in seeds:
            for name, score in test_scores(folder, td, s, choices).items():
                check_recorded(y[te], score, recorded, td, s, name)
                top = np.zeros(len(te), bool)
                top[np.argsort(-score)[:TOP_K]] = True             # same order as evaluation.ranking_metrics
                for grouping, g in groups(td).items():
                    t = pd.DataFrame({'group': g[te][fraud], 'hits': top[fraud]}).groupby('group')['hits'].agg(['size', 'sum'])
                    out += [{'test_day': td, 'seed': s, 'model': name, 'grouping': grouping, 'group': k,
                             'laundering': int(v['size']), 'hits': int(v['sum']), 'alerts': int((g[te][top] == k).sum())}
                            for k, v in t.iterrows()]
        print(f"  {td}: scores equal the recorded metrics for {len(seeds)} seeds", flush=True)
    return pd.DataFrame(out)


def pooled_recall(hits, n_boot=10_000):
    """Recall of a group = hits of the 4 days together / laundering rows of the 4 days together, for every seed.
    Mean and std are over the seeds. Interval of the difference to Stage 1: the days are drawn again with
    replacement, and the pooled recall is computed again from the drawn days (hits averaged over the seeds)."""
    rows = []
    for (grouping, group), t in hits.groupby(['grouping', 'group']):
        n = t[t['model'] == 'Stage 1'].pivot(index='seed', columns='test_day', values='laundering').iloc[0].to_numpy()
        h = {m: t[t['model'] == m].pivot(index='seed', columns='test_day', values='hits').to_numpy() for m in SYSTEMS}
        pick = np.random.RandomState(0).randint(0, len(n), (n_boot, len(n)))
        row = {'grouping': grouping, 'group': group, 'laundering': int(n.sum()), 'days': len(n),
               'interpret': bool(n.sum() >= MIN_ROWS)}
        for m in SYSTEMS:
            rec = h[m].sum(1) / n.sum()
            row[f'{m} recall'], row[f'{m} std'] = rec.mean(), rec.std(ddof=1)
            row[f'{m} alerts_per_day'] = t.loc[t['model'] == m, 'alerts'].mean()
        for m in SYSTEMS[1:]:
            d = (h[m] - h['Stage 1']).mean(0)
            lo, hi = np.percentile(d[pick].sum(1) / n[pick].sum(1), [2.5, 97.5])
            row.update({f'{m} diff': d.sum() / n.sum(), f'{m} ci_low': lo, f'{m} ci_high': hi,
                        f'{m} days_better': f'{int((d > 0).sum())}/{len(n)}'})
        rows.append(row)
    return pd.DataFrame(rows).sort_values(['grouping', 'laundering'], ascending=[True, False])


# ---------------------------------------------------------------------------
# Baseline that knows only the payment format
# ---------------------------------------------------------------------------
def expected_hits(y, score, k):
    """Expected number of laundering rows in the top k if rows with equal scores are in random order."""
    k = min(k, len(y))
    edge = np.partition(score, len(score) - k)[len(score) - k]     # the k-th highest score
    above, tie = score > edge, score == edge
    return y[above].sum() + (k - above.sum()) * y[tie].mean()


def format_baseline(y, day, fmt, names):
    """Score = laundering rate of the payment format among ALL rows of the training period."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    rows = []
    for td in C.PROTOCOL_TEST_DAYS:
        tr, _, te = P.split_days(day, td)
        n = np.bincount(fmt[tr], minlength=len(names))
        rate = np.bincount(fmt[tr], y[tr], minlength=len(names)) / np.maximum(n, 1)
        s, yt = rate[fmt[te]], y[te]
        row = {'test_day': td, 'top_format': names[int(rate.argmax())], 'laundering_share': yt.mean(),
               'roc_auc': roc_auc_score(yt, s), 'pr_auc': average_precision_score(yt, s)}
        for k in sorted(set(C.ALERT_BUDGETS) | {1000}):
            e = expected_hits(yt, s, k)
            row[f'recall@{k}'], row[f'precision@{k}'] = e / yt.sum(), e / k
        row.update(EV.precision_at_recall(yt, s))
        rows.append(row)
    return pd.DataFrame(rows)


def format_share(y, day, fmt, names):
    """Share of every format among all rows and among laundering rows, in the 4 test days and in the days before them."""
    first = P.day_number(min(C.PROTOCOL_TEST_DAYS))
    last = P.day_number(max(C.PROTOCOL_TEST_DAYS))
    rows = []
    for period, m in [('before the test days', day < first), ('test days', (day >= first) & (day <= last))]:
        n = np.bincount(fmt[m], minlength=len(names))
        f = np.bincount(fmt[m], y[m], minlength=len(names))
        rows += [{'period': period, 'payment_format': names[i], 'rows': int(n[i]), 'share_of_rows': n[i] / n.sum(),
                  'laundering': int(f[i]), 'share_of_laundering': f[i] / max(f.sum(), 1), 'laundering_rate': f[i] / max(n[i], 1)}
                 for i in range(len(names))]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
def protocol_folder():
    from run_v3 import settings_hash
    folder = os.path.abspath(os.path.join(
        C.ARTIFACT_DIR, f"protocol_{DF._fingerprint(C.CSV_PATH, C.FEATURE_VERSION)}_{settings_hash()}"))
    print(f"Artifact folder: {folder}")
    if not os.path.exists(os.path.join(folder, 'prepared.json')):
        raise RuntimeError("Run protocol.py with the same settings first.")
    return folder


def main(recorded_prefix=None):
    import json
    folder = protocol_folder()
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    name = os.path.basename(C.CSV_PATH)
    prefix = recorded_prefix or os.path.join(HISTORY, RECORDED[name[:8]])
    choices, recorded = pd.read_csv(prefix + '_choices.csv'), pd.read_csv(prefix + '_metrics.csv')
    with open(DF._cache_paths()[1]) as f:
        names = json.load(f)['categories']['payment_format']
    y, day = np.load(os.path.join(folder, 'y.npy')), np.load(os.path.join(folder, 'day.npy'))
    tab = np.load(os.path.join(folder, 'tab.npy'), mmap_mode='r')
    cols = [c for c in DF.TABULAR_REALTIME_COLS if c not in C.DROP_FEATURES]
    fmt = np.asarray(tab[:, cols.index('payment_format')]).astype(np.int64)
    amount = np.asarray(tab[:, cols.index('amount_paid_log')])
    show = lambda t: print(t.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    path = os.environ.get('AML_PATTERNS_PATH', C.CSV_PATH.replace('_Trans.csv', '_Patterns.txt'))
    pattern = None
    if path != C.CSV_PATH and os.path.exists(path):
        pattern, info = pattern_of_rows(path, C.CSV_PATH, y)
        info = pd.DataFrame([info])
        print("\nMATCH OF THE PATTERNS FILE WITH THE CSV")
        show(info)
        info.to_csv(os.path.join(C.RESULTS_DIR, 'pattern_match.csv'), index=False)
    else:
        print(f"\nNO PATTERNS FILE at {path}: the results by pattern type are left out")

    share, base = format_share(y, day, fmt, names), format_baseline(y, day, fmt, names)
    print("\nPAYMENT FORMATS")
    show(share)
    print("\nBASELINE: ONLY THE PAYMENT FORMAT (Recall@K = expected value with equal scores in random order)")
    show(base)
    share.to_csv(os.path.join(C.RESULTS_DIR, 'format_share.csv'), index=False)
    base.to_csv(os.path.join(C.RESULTS_DIR, 'format_baseline.csv'), index=False)

    fmt_name = np.array(names, dtype=object)[fmt]
    if pattern is not None:                                        # pattern type and format can go together
        m = (y == 1) & np.isin(day, [P.day_number(d) for d in C.PROTOCOL_TEST_DAYS])
        both = pd.crosstab(pd.Series(pattern[m], name='pattern'), pd.Series(fmt_name[m], name='payment_format')).reset_index()
        print("\nLAUNDERING ROWS OF THE TEST DAYS BY PATTERN AND PAYMENT FORMAT")
        show(both)
        both.to_csv(os.path.join(C.RESULTS_DIR, 'pattern_by_format.csv'), index=False)
    everything = np.full(len(y), 'all', dtype=object)

    def groups(test_day):
        train = P.split_days(day, test_day)[0]
        edges = np.percentile(amount[train][y[train] == 1], [25, 50, 75])
        quartile = np.array(['Q1 (small)', 'Q2', 'Q3', 'Q4 (large)'], dtype=object)[np.searchsorted(edges, amount)]
        g = {'all': everything, 'payment format': fmt_name, 'amount': quartile}
        return g if pattern is None else {**g, 'pattern': pattern}

    print("\nReading the saved scores")
    hits = group_hits(folder, groups, y, day, choices, recorded, list(C.PROTOCOL_SEEDS))
    res = pooled_recall(hits)
    print(f"\nRECALL@{TOP_K} PER DAY BY GROUP (4 days pooled, mean and std over the seeds)")
    show(res)
    print(f"Groups with fewer than {MIN_ROWS} laundering rows are not interpreted. The amounts are in different currencies\n"
          "and are not converted, so an amount quartile is also partly a currency. With many groups, one group alone is no finding.")
    hits.to_csv(os.path.join(C.RESULTS_DIR, 'pattern_hits.csv'), index=False)
    res.to_csv(os.path.join(C.RESULTS_DIR, 'pattern_recall.csv'), index=False)
    return res


if __name__ == '__main__':
    main()
