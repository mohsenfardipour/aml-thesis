"""
Check of aml_v3/latency.py on small made-up data (well below a minute).

    python tests/check_latency.py

Online features, sequences and scores (one transaction at a time) must equal the batch versions.
"""
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, 'aml_v3'), os.path.join(ROOT, 'tests')]
import config as C
import data_features as DF
import latency as L
import protocol as P
import torch
from run_checks import make_data


def main():
    with tempfile.TemporaryDirectory() as work:
        path = os.path.join(work, 'a.csv')
        raw = make_data(n=20_000, n_acc=400)
        raw.loc[5000:5200, ['From Bank', 'Account']] = raw.loc[5000, ['From Bank', 'Account']].to_numpy()     # a busy sender
        raw.loc[7000:7010, ['To Bank', 'Account.1']] = raw.loc[7000:7010, ['From Bank', 'Account']].to_numpy()   # self transfers
        raw.loc[9000:9100, 'Amount Paid'] = 5000.0                                                         # round amounts
        raw.loc[9050:9500, 'Payment Currency'] = 'Yen'
        raw.rename(columns={'Account.1': 'Account'}).to_csv(path, index=False)            # two 'Account' columns, as in the real file
        f, meta = DF.build_features(path)
        cols = L.load_raw(path)
    tab, steps = f[DF.TABULAR_REALTIME_COLS].to_numpy(np.float32), f[DF.SEQ_STEP_COLS].to_numpy(np.float32)
    assert (tab.max(axis=0) > tab.min(axis=0)).all(), "a feature is constant, so the made-up data cannot check it"
    src, y, day = f['src_id'].to_numpy(), f['label'].to_numpy().astype(np.int64), f['ts'].to_numpy() // P.DAY
    threads, jobs = torch.get_num_threads(), C.XGB_N_JOBS
    torch.set_num_threads(1)                                   # the data is tiny; more threads only wait for each other
    C.XGB_N_JOBS = 1
    old = C.SEQ_CLF_SAMPLES_PER_EPOCH, C.LEGIT_TRAIN_SAMPLE
    C.SEQ_CLF_SAMPLES_PER_EPOCH, C.LEGIT_TRAIN_SAMPLE = 5000, 5000
    m = L.train_models(y, day, src, np.random.RandomState(0).rand(len(y)), tab, steps, '2022-09-12')
    C.SEQ_CLF_SAMPLES_PER_EPOCH, C.LEGIT_TRAIN_SAMPLE = old

    timed = np.arange(3, len(y), 41)
    with torch.inference_mode():
        check, scores, times = L.replay(cols, tab, steps, src, L.OnlineScorer(L.OnlineFeatures(meta['categories']), m), len(y), timed, 6000)
    assert check['rows_checked'] == len(y) and check['feature_rows_different'] == 0, check
    assert check['sequences_checked'] > 400 and check['sequences_different'] == 0, check
    batch = L.batch_scores(m, src, tab, steps, timed)
    torch.set_num_threads(threads)
    C.XGB_N_JOBS = jobs
    diff, same = L.check_scores(scores, batch, len(m['ref_A']))
    assert same, diff
    assert not L.check_scores(scores[1:], batch[:-1], len(m['ref_A']))[1], "the score comparison cannot fail"
    assert (batch.std(axis=0) > 1e-4).all(), "all scores are equal, so the comparison means nothing"
    t = L.summary(times).set_index('step')
    assert len(times) == len(timed) and (times >= 0).all() and t.loc['TOTAL A+B', 'median_ms'] < t.loc['TOTAL A+B+H', 'median_ms']

    # the check itself must be able to fail: lose one transaction, and later rows must differ
    online, wrong = L.OnlineFeatures(meta['categories']), 0
    for i, tx in enumerate(zip(*[c[:3000].tolist() for c in cols])):
        x, s, d = online.features(tx)
        if i != 100:
            online.update(tx, x, s, d)
        wrong += not np.array_equal(x, tab[i])
    assert wrong, "this check does not notice a lost transaction"
    print("[ok] one transaction at a time: features, sequences and scores are those of the batch version")


if __name__ == '__main__':
    main()
