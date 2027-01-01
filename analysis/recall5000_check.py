"""
Why does the cascade find less laundering than stage 1 at 5000 alerts per day on HI-Small?
Uses only the saved scores of protocol.py; the cascade choices are read from protocol_choices.csv.

    python analysis/recall5000_check.py <protocol artifact folder> <protocol_choices.csv> <output.csv>
"""
import os
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'aml_v3'))
import protocol as P
import config as C

K = 5000


def top(score, k):
    m = np.zeros(len(score), bool)
    m[np.argsort(-score)[:k]] = True
    return m


def main(folder, choices, out):
    y, day = np.load(f'{folder}/y.npy'), np.load(f'{folder}/day.npy')
    rows = []
    for c in pd.read_csv(choices, dtype={'test_day': str}).itertuples():
        _, va, te = P.split_days(day, c.test_day)
        hit, pos = y[te] == 1, max(y[te].sum(), 1)
        for s in C.PROTOCOL_SEEDS:
            r = joblib.load(P.job_path(folder, c.test_day, s))
            parts = {'A+B': 'AB', 'A+B+H': 'ABH'}[c.stage1]
            s1 = [np.mean([P.rank01(r[k]['val'], r[k][p]) for k in parts], axis=0) for p in ('val', 'test')]
            q1, qg = P.rank01(s1[0], s1[1]), P.rank01(r['G']['val'], r['G']['test'])
            n = max(int(c.cascade_share * len(q1)), 1)
            cand = top(q1, n)
            a = top(s1[1], K)
            row = {'test_day': c.test_day, 'seed': s, 'candidates': n, 'candidate_recall': hit[cand].sum() / pos,
                   'stage1': hit[a].sum() / pos,
                   'cascade': hit[top(P.cascade(q1, qg, c.cascade_share, c.cascade_w), K)].sum() / pos,
                   'graph_alone': hit[top(qg, K)].sum() / pos}
            b = top(P.cascade(q1, qg, c.cascade_share, c.cascade_w), K)
            row['lost'] = (hit & a & ~b).sum() / pos                # found by stage 1, pushed out by the cascade
            row['gained'] = (hit & b & ~a).sum() / pos
            row['graph_hits_outside_candidates'] = (hit & top(qg, K) & ~cand).sum() / pos
            for w in (0.25, 0.5, 0.75, 1.0):                        # same candidates, other weights: only to see the trend
                row[f'cascade_w{w}'] = hit[top(P.cascade(q1, qg, c.cascade_share, w), K)].sum() / pos
            rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(out, index=False)
    t = d.drop(columns='seed').groupby('test_day').mean()
    t.loc['mean'] = t.mean()
    print(t.T.to_string(float_format=lambda v: f'{v:.3f}'))
    print(P.compare(d.melt(['test_day', 'seed'], ['cascade', 'stage1'], 'model', 'recall'), 'cascade', 'stage1', 'recall'))


if __name__ == '__main__':
    main(*sys.argv[1:])
