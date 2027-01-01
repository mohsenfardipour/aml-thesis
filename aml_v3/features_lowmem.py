"""
The same features as data_features.build_features, built with little memory.

    python features_lowmem.py                         # build for C.CSV_PATH
    python features_lowmem.py --compare features.pkl  # build, then compare with the normal feature cache

Why: build_features keeps every text column, one dictionary per kind of account state and one set of partners per
account in memory. That does not fit in 15 GB for 31 million transactions. Here
  * the CSV is read in chunks, and text becomes small integers at once,
  * the state of the accounts is kept in arrays (one number per account) instead of dictionaries and sets,
  * every finished block of rows goes straight to disk, one .npy file per column.
The sums are added in the same order as in build_features, so the numbers are exactly equal, not only close.

Result: a folder with <column>.npy files and meta.json. open_features(folder) opens it without loading it.
Not supported (stops with an error, build_features would go on): a missing account, bank, currency, format or
label, and a file where more than 1% of the times cannot be read.
"""
import os
import sys
import json
import time
import shutil

import numpy as np
import pandas as pd

import config as C
import data_features as DF

CSV_CHUNK = 500_000            # rows of the CSV read at once
ROW_BLOCK = 500_000            # rows computed and written at once
NO_TIME = np.iinfo(np.int64).min // 10**9          # what build_features stores as the time of an unreadable date


class Codes:
    """Gives every new text the next number: 0, 1, 2, ..."""

    def __init__(self):
        self.number = {}

    def get(self, texts):
        codes, unique = pd.factorize(texts)
        if (codes < 0).any():
            raise ValueError("missing text value in the CSV")
        table = [self.number.setdefault(u, len(self.number)) for u in unique]
        return np.array(table, np.int32)[codes]


# ---------------------------------------------------------------------------
# Step 1: CSV -> small arrays in time order
# ---------------------------------------------------------------------------
def read_small(path, csv_chunk):
    """All columns as small numbers, in the order of the file, and the three code tables."""
    account, currency, fmt = Codes(), Codes(), Codes()
    parts = {k: [] for k in ('t', 'from_bank', 'to_bank', 'src', 'dst', 'paid', 'recv',
                             'receiving_currency', 'payment_currency', 'payment_format', 'label')}
    dtype = {'From Bank': np.int64, 'To Bank': np.int64, 'Account': str, 'Account.1': str,
             'Amount Paid': np.float64, 'Amount Received': np.float64, 'Is Laundering': np.int8,
             'Receiving Currency': str, 'Payment Currency': str, 'Payment Format': str}
    for df in pd.read_csv(path, chunksize=csv_chunk, dtype=dtype):
        ts = pd.to_datetime(df['Timestamp'], format='%Y/%m/%d %H:%M', errors='coerce')
        parts['t'].append((ts.astype('datetime64[ns]').astype('int64') // 10**9).to_numpy())
        for side, bank, acc in [('src', 'From Bank', 'Account'), ('dst', 'To Bank', 'Account.1')]:
            number = df[bank].to_numpy()
            if number.min() < 0 or number.max() >= 2**31:
                raise ValueError("bank code does not fit in 32 bits")
            parts['from_bank' if side == 'src' else 'to_bank'].append(number.astype(np.int32))
            parts[side].append(account.get(df[bank].astype(str) + '_' + df[acc]))
        parts['paid'].append(df['Amount Paid'].to_numpy())
        parts['recv'].append(df['Amount Received'].to_numpy())
        parts['receiving_currency'].append(currency.get(df['Receiving Currency']).astype(np.int16))
        parts['payment_currency'].append(currency.get(df['Payment Currency']).astype(np.int16))
        parts['payment_format'].append(fmt.get(df['Payment Format']).astype(np.int16))
        parts['label'].append(df['Is Laundering'].to_numpy())
    a = {k: np.concatenate(parts.pop(k)) for k in list(parts)}         # pop: frees the pieces one by one
    if (a['t'] == NO_TIME).mean() > 0.01:
        raise ValueError("more than 1% of the times cannot be read: check the time format")
    return a, len(account.number), list(currency.number), list(fmt.number)


def sort_by_time(a):
    """Stable sort, unreadable times last (the same order as in build_features)."""
    order = np.argsort(np.where(a['t'] == NO_TIME, np.iinfo(np.int64).max, a['t']), kind='stable')
    for k in a:
        a[k] = a[k][order]


def number_accounts(src, dst, n_accounts):
    """Account ids in the order of first appearance: first all sources, then all destinations."""
    n = len(src)
    first = np.empty(n_accounts, np.int64)
    for ids, shift in [(dst, n), (src, 0)]:                 # sources last, so that they win
        first[ids[::-1]] = np.arange(n + shift - 1, shift - 1, -1)      # backwards: the earliest row wins
    new_id = np.empty(n_accounts, np.int32)
    new_id[np.argsort(first)] = np.arange(n_accounts, dtype=np.int32)
    return new_id[src], new_id[dst]


def first_time_pairs(src, dst, n_accounts):
    """1 where this source pays this destination for the first time. Replaces the sets of partners."""
    key = src.astype(np.int64) * n_accounts + dst
    order = np.argsort(key, kind='stable')
    key = key[order]
    new = np.zeros(len(key), np.int8)
    new[order[np.r_[True, key[1:] != key[:-1]]]] = 1
    return new


# ---------------------------------------------------------------------------
# Step 2: the pass over all rows, block by block
# ---------------------------------------------------------------------------
class AccountState:
    """What is known about every account before the current row."""

    def __init__(self, t, n_accounts):
        zeros = lambda dtype, size=n_accounts: memoryview(np.zeros(size, dtype))     # memoryview: fast single reads
        self.t = memoryview(t)
        self.recv_total, self.sent_total = zeros(np.float64), zeros(np.float64)
        self.n_out, self.n_in = zeros(np.int32), zeros(np.int32)                     # transactions
        self.partners_out, self.partners_in = zeros(np.int32), zeros(np.int32)
        self.fraud_out, self.fraud_in = zeros(np.int32), zeros(np.int32)
        self.last_in_time = zeros(np.int64)
        # payments of the last hour: a chain of rows per account (first row, last row, length)
        self.chain_first, self.chain_last, self.chain_len = zeros(np.int64), zeros(np.int64), zeros(np.int32)
        self.next_row = zeros(np.int32, len(t))

    def run(self, lo, src, dst, paid, recv, new_pair, label):
        """Values BEFORE each row of the block that starts at row `lo`; then the row is added to the state."""
        m = len(src)
        names_f = ['src_recv', 'src_sent', 'dst_recv', 'dst_sent', 'since_prev', 'pass_gap']
        names_i = ['fan_out', 'fan_in', 'cnt_1h', 'n_out', 'n_in', 'fraud_out', 'fraud_in']
        out = {k: np.full(m, np.nan) for k in names_f}
        out.update({k: np.empty(m, np.int32) for k in names_i})
        (src_recv, src_sent, dst_recv, dst_sent, since_prev, pass_gap, fan_out, fan_in, cnt_1h,
         o_n_out, o_n_in, o_fraud_out, o_fraud_in) = [memoryview(out[k]) for k in names_f + names_i]
        t_of, recv_total, sent_total, n_out, n_in = self.t, self.recv_total, self.sent_total, self.n_out, self.n_in
        partners_out, partners_in = self.partners_out, self.partners_in
        fraud_out, fraud_in, last_in_time = self.fraud_out, self.fraud_in, self.last_in_time
        first, last, length, next_row = self.chain_first, self.chain_last, self.chain_len, self.next_row

        rows = zip(src.tolist(), dst.tolist(), paid.tolist(), recv.tolist(), new_pair.tolist(), label.tolist())
        for i, (s, d, p, r, new, lab) in enumerate(rows):
            row = lo + i
            t = t_of[row]
            src_recv[i], src_sent[i] = recv_total[s], sent_total[s]
            dst_recv[i], dst_sent[i] = recv_total[d], sent_total[d]
            fan_out[i], fan_in[i] = partners_out[s], partners_in[d]
            o_n_out[i], o_n_in[i] = n_out[s], n_in[d]
            o_fraud_out[i], o_fraud_in[i] = fraud_out[s], fraud_in[d]
            if n_out[s]:
                since_prev[i] = (t - t_of[last[s]]) / 3600.0
            if n_in[s]:
                pass_gap[i] = (t - last_in_time[s]) / 3600.0
            k, f = length[s], first[s]
            while k and t - t_of[f] > 3600:                 # drop payments older than one hour
                f = next_row[f]
                k -= 1
            cnt_1h[i] = k

            # add the current transaction (used by LATER rows only)
            if k:
                next_row[last[s]] = row
            else:
                f = row
            first[s], last[s], length[s] = f, row, k + 1
            sent_total[s] += p
            recv_total[d] += r
            partners_out[s] += new
            partners_in[d] += new
            n_out[s] += 1
            n_in[d] += 1
            fraud_out[s] += lab
            fraud_in[d] += lab
            last_in_time[d] = t
        return out


def block_columns(a, s, lo, hi, codes):
    """The columns of build_features for the rows lo..hi. s = values from AccountState.run."""
    b = {k: v[lo:hi] for k, v in a.items()}
    f32 = lambda x: np.asarray(x).astype(np.float32)
    log = lambda x: f32(np.log1p(x.astype(np.float64)))
    t, paid, recv = b['t'], b['paid'], b['recv']
    big = 24.0 * 365
    gap = np.nan_to_num(s['pass_gap'], nan=big)
    hour = np.where(t == NO_TIME, np.nan, t // 3600 % 24)
    share = lambda fraud, n: f32(np.where(n > 0, fraud / np.maximum(n, 1), 0.0))

    out = {k: f32(codes[k][b[k]]) for k in ['payment_format', 'receiving_currency', 'payment_currency']}
    out['from_bank'], out['to_bank'] = f32(b['from_bank']), f32(b['to_bank'])
    out['amount_paid_log'], out['amount_received_log'] = log(paid), log(recv)
    out['hour'] = f32(hour)
    out['dayofweek'] = f32(np.where(t == NO_TIME, np.nan, (t // 86_400 + 3) % 7))          # 1970-01-01 was a Thursday
    out['is_cross_bank'] = f32(b['from_bank'] != b['to_bank'])
    out['src_log_flow_ratio'] = f32(np.log1p(s['src_recv']) - np.log1p(s['src_sent']))
    out['dst_log_flow_ratio'] = f32(np.log1p(s['dst_recv']) - np.log1p(s['dst_sent']))
    out['src_cum_sent_log'], out['dst_cum_received_log'] = log(s['src_sent']), log(s['dst_recv'])
    out['src_fan_out_log'], out['dst_fan_in_log'] = log(s['fan_out']), log(s['fan_in'])
    out['src_txn_count_1h'] = f32(s['cnt_1h'])
    out['time_since_prev_out_log'] = log(np.nan_to_num(s['since_prev'], nan=big))
    out['pass_through_gap_log'] = log(gap)
    out['src_out_degree_log'], out['dst_in_degree_log'] = log(s['n_out']), log(s['n_in'])
    out['src_fraud_rate_so_far'] = share(s['fraud_out'], s['n_out'])
    out['dst_fraud_rate_so_far'] = share(s['fraud_in'], s['n_in'])
    out['rule_round_amount'] = f32((paid >= 1000) & np.isclose(np.mod(paid, 100), 0))
    out['rule_high_velocity'] = f32(s['cnt_1h'] >= 3)
    out['rule_fast_pass_through'] = f32(gap <= 1.0)
    out['rule_fan_out_burst'] = f32(s['fan_out'] >= 10)
    out['rule_cross_currency'] = f32(b['receiving_currency'] != b['payment_currency'])
    out['rule_self_transfer'] = f32(b['src'] == b['dst'])
    out['rule_night'] = f32(hour < 6)
    out['ts'] = t
    out['src_id'], out['dst_id'] = b['src'].astype(np.int64), b['dst'].astype(np.int64)
    out['label'] = b['label']
    return out


def build_features_lowmem(path, folder, csv_chunk=CSV_CHUNK, row_block=ROW_BLOCK):
    """Write the features to `folder`. meta.json has the same content as in the normal cache."""
    t0 = time.time()
    say = lambda text: print(f"  [{time.time() - t0:.0f} s, peak {peak_gb():.2f} GB] {text}", flush=True)
    a, n_accounts, currencies, formats = read_small(path, csv_chunk)
    say(f"CSV read: {len(a['t']):,} rows, {n_accounts:,} accounts")
    sort_by_time(a)
    a['src'], a['dst'] = number_accounts(a['src'], a['dst'], n_accounts)
    new_pair = first_time_pairs(a['src'], a['dst'], n_accounts)
    say("sorted by time, accounts numbered")

    # the code of a category = its place in the sorted list of the values that occur in this column
    cat_maps, codes = {}, {}
    for col, names in [('payment_format', formats), ('receiving_currency', currencies), ('payment_currency', currencies)]:
        used = np.flatnonzero(np.bincount(a[col], minlength=len(names)))
        cat_maps[col] = sorted(names[i] for i in used)
        codes[col] = np.array([cat_maps[col].index(x) if x in cat_maps[col] else -1 for x in names])

    tmp = folder + '.tmp'
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    n, files = len(a['t']), {}
    state = AccountState(a['t'], n_accounts)
    for lo in range(0, n, row_block):
        hi = min(lo + row_block, n)
        s = state.run(lo, *[x[lo:hi] for x in (a['src'], a['dst'], a['paid'], a['recv'], new_pair, a['label'])])
        for name, x in block_columns(a, s, lo, hi, codes).items():
            if name not in files:
                files[name] = open(os.path.join(tmp, name + '.npy'), 'wb')
                np.lib.format.write_array_header_1_0(
                    files[name], {'descr': np.lib.format.dtype_to_descr(x.dtype), 'fortran_order': False, 'shape': (n,)})
            files[name].write(x.tobytes())
        if hi == n or hi // 5_000_000 > lo // 5_000_000:
            say(f"{hi:,} rows done")
    for f in files.values():
        f.close()
    meta = {'n_accounts': n_accounts, 'categories': cat_maps, 'version': C.FEATURE_VERSION,
            'build_seconds': round(time.time() - t0, 1), 'columns': list(files), 'rows': n}
    with open(os.path.join(tmp, 'meta.json'), 'w') as f:
        json.dump(meta, f)
    os.replace(tmp, folder)                                # a half-written folder can never look finished
    return meta


def open_features(folder, columns=None):
    """Dictionary of memory-mapped columns (a column is read from disk only when it is used), and meta."""
    with open(os.path.join(folder, 'meta.json')) as f:
        meta = json.load(f)
    return {c: np.load(os.path.join(folder, c + '.npy'), mmap_mode='r') for c in columns or meta['columns']}, meta


def differences(folder, df, meta):
    """Names of everything that is not exactly equal to the result (df, meta) of build_features."""
    cols, m = open_features(folder)
    bad = [k for k in ('n_accounts', 'categories', 'version') if m[k] != meta[k]]
    bad += sorted(set(cols) ^ set(df.columns))
    for c in df.columns.intersection(list(cols)):
        x, y = df[c].to_numpy(), cols[c]
        if x.dtype != y.dtype or not np.array_equal(x, y, equal_nan=x.dtype.kind == 'f'):
            bad.append(c)
    return bad


def peak_gb():
    try:
        import resource                                    # does not exist on Windows
    except ImportError:
        return float('nan')
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6          # Linux: kilobytes


def main():
    folder = os.path.splitext(DF._cache_paths()[0])[0] + '_lowmem'
    if os.path.exists(folder):
        print("Already built:", folder)
    else:
        os.makedirs(C.FEATURE_CACHE_DIR, exist_ok=True)
        meta = build_features_lowmem(C.CSV_PATH, folder)
        size = sum(os.path.getsize(os.path.join(folder, f)) for f in os.listdir(folder))
        print(f"Built {folder}: {meta['rows']:,} rows, {meta['build_seconds']} s, peak memory {peak_gb():.2f} GB, disk {size / 1e9:.2f} GB")
    if '--compare' in sys.argv:
        pkl = sys.argv[sys.argv.index('--compare') + 1]
        with open(pkl[:-4] + '.meta.json') as f:
            meta = json.load(f)
        bad = differences(folder, pd.read_pickle(pkl), meta)
        print("Different from the normal cache: " + ', '.join(bad) if bad else "Equal to the normal cache: every column, type and id")
        sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
