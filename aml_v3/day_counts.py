"""
Number of transactions and of laundering transactions per day. Nothing else is read from the file.

    python day_counts.py /path/LI-Medium_Trans.csv li_medium      # writes results_v3/li_medium_day_counts.csv

Only the columns Timestamp and Is Laundering are used. This is all that may be looked at in LI-Medium before the
owner approves docs/LI_MEDIUM_PLAN.md. The file may be a CSV or a zip file with one CSV.
"""
import os
import sys
import zipfile

import pandas as pd

import config as C


def count_days(path, chunk=1_000_000):
    zipped = zipfile.is_zipfile(path)
    total = None
    for df in pd.read_csv(path, usecols=['Timestamp', 'Is Laundering'], chunksize=chunk, dtype={'Timestamp': str},
                          compression='zip' if zipped else None):
        g = df.groupby(df['Timestamp'].str[:10].fillna('missing'))['Is Laundering']
        part = pd.DataFrame({'transactions': g.size(), 'laundering': g.sum()})
        total = part if total is None else total.add(part, fill_value=0)
    total = total.astype('int64').sort_index().rename_axis('day').reset_index()
    total.insert(1, 'weekday', pd.to_datetime(total['day'], format='%Y/%m/%d', errors='coerce').dt.day_name().str[:3])
    return total


def main():
    path, name = sys.argv[1:3]
    t = count_days(path)
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    out = os.path.join(C.RESULTS_DIR, f'{name}_day_counts.csv')
    t.to_csv(out, index=False)
    print(t.to_string(index=False))
    print(f"{os.path.getsize(path) / 1e9:.2f} GB, {t['transactions'].sum():,} transactions, {t['laundering'].sum():,} laundering -> {out}")


if __name__ == '__main__':
    main()
