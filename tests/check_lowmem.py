"""
Check of features_lowmem.py and day_counts.py on made-up data (a few seconds).

    python tests/check_lowmem.py

The made-up file is not in time order and holds duplicate times, transfers to the same account, hub accounts,
missing times (also next to chunk borders) and text columns where not every value occurs in both currencies.
The result must be exactly equal to data_features.build_features for several chunk sizes.
"""
import os
import sys
import tempfile
import zipfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'aml_v3'))
import data_features as DF
import day_counts as DC
import features_lowmem as FL


def make_data(n=12_000, n_acc=400, chunk=1_000):
    r = np.random.RandomState(0)
    minutes = np.sort(r.randint(0, 6 * 1440, n) // 4 * 4)              # many equal times
    swap = r.permutation(n)[:n // 5]
    minutes[np.sort(swap)] = minutes[swap]                             # not in time order
    t = (pd.Timestamp('2022-09-01') + pd.to_timedelta(minutes, unit='min')).strftime('%Y/%m/%d %H:%M').to_numpy(object).copy()
    hub = lambda: np.where(r.rand(n) < 0.3, r.randint(0, 5, n), r.randint(0, n_acc, n))
    s, d = hub(), hub()
    same = r.rand(n) < 0.1
    d[same] = s[same]
    border = np.arange(chunk, n, chunk)
    t[np.r_[border - 1, border, border[::3] + 1, 0, n - 1]] = None      # 30 missing times: less than 1%
    paid = np.round(np.exp(r.normal(7, 3, n)), 2)
    paid[::9] = np.round(paid[::9], -2)
    return pd.DataFrame({
        'Timestamp': t, 'From Bank': [f'{x % 7:03d}' for x in s], 'Account': [f'8{x:05X}' for x in s],
        'To Bank': [f'{x % 7:03d}' for x in d], 'Account.1': [f'8{x:05X}' for x in d],
        'Amount Received': np.round(paid * r.uniform(0.5, 1.5, n), 2),
        'Receiving Currency': r.choice(['US Dollar', 'Euro', 'Yuan'], n), 'Amount Paid': paid,
        'Payment Currency': r.choice(['Yen', 'US Dollar', 'Euro'], n),
        'Payment Format': r.choice(['Wire', 'ACH', 'Cheque'], n), 'Is Laundering': (r.rand(n) < 0.05).astype(int)})


def main():
    with tempfile.TemporaryDirectory(prefix='aml_lowmem_') as work:
        raw = make_data()
        path = os.path.join(work, 'a.csv')
        raw.rename(columns={'Account.1': 'Account'}).to_csv(path, index=False)          # the same header as the real files
        with np.errstate(invalid='ignore'):                                           # missing times give invalid gaps
            df, meta = DF.build_features(path)
            assert df['hour'].isna().sum() == raw['Timestamp'].isna().sum() > 0, "the check has no missing times"
            for csv_chunk, row_block in [(1_000, 1_000), (777, 1_301), (50_000, 50_000), (5_000, 1)]:
                folder = os.path.join(work, f'low_{csv_chunk}_{row_block}')
                FL.build_features_lowmem(path, folder, csv_chunk, row_block)
                bad = FL.differences(folder, df, meta)
                assert not bad, f"different from build_features (chunks {csv_chunk}, {row_block}): {bad}"
        # the comparison must be able to fail: change one value a little
        changed = df.copy()
        changed.loc[5_000, 'src_cum_sent_log'] = np.nextafter(changed.loc[5_000, 'src_cum_sent_log'], np.float32(99))
        assert FL.differences(folder, changed, meta) == ['src_cum_sent_log'], "the comparison does not see a change"
        assert FL.differences(folder, df.astype({'label': np.int64}), meta) == ['label'], "the comparison ignores the type"
        print("[ok] low-memory features are exactly equal to build_features")

        expect = raw.groupby(raw['Timestamp'].str[:10].fillna('missing'))['Is Laundering'].agg(['size', 'sum'])
        with zipfile.ZipFile(os.path.join(work, 'z.bin'), 'w') as z:
            z.write(path, 'a.csv')
        for p in (path, os.path.join(work, 'z.bin')):
            t = DC.count_days(p, chunk=999).set_index('day')
            assert np.array_equal(t[['transactions', 'laundering']], expect.loc[t.index]) and len(t) == len(expect)
        print("[ok] transactions and laundering per day")


if __name__ == '__main__':
    main()
