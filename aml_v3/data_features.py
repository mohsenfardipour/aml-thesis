"""
View (a): tabular transaction metadata + heuristic rules.

All behavioral features use ONLY transactions that happened BEFORE the current
one (rows are processed in time order), so nothing leaks from the future.
Output is cached on disk (fingerprint = CSV path + size + mtime + version).
"""
import os
import json
import time
import hashlib
from collections import deque

import numpy as np
import pandas as pd

import config as C

# ---------------------------------------------------------------------------
# Feature groups (names are produced by build_features below)
# ---------------------------------------------------------------------------
RULE_COLS = [
    'rule_round_amount', 'rule_high_velocity', 'rule_fast_pass_through',
    'rule_fan_out_burst', 'rule_cross_currency', 'rule_self_transfer', 'rule_night',
]

# Known at the moment the transaction arrives -> allowed in the real-time tier
TABULAR_REALTIME_COLS = [
    'amount_paid_log', 'amount_received_log', 'payment_format', 'receiving_currency',
    'payment_currency', 'from_bank', 'to_bank', 'hour', 'dayofweek', 'is_cross_bank',
    'src_out_degree_log', 'dst_in_degree_log', 'src_cum_sent_log', 'dst_cum_received_log',
    'src_log_flow_ratio', 'dst_log_flow_ratio', 'src_fan_out_log', 'dst_fan_in_log',
    'src_txn_count_1h', 'time_since_prev_out_log', 'pass_through_gap_log',
] + RULE_COLS

# Derived from LABELS of past transactions (needs confirmed investigations)
LABEL_HISTORY_COLS = ['src_fraud_rate_so_far', 'dst_fraud_rate_so_far']

# Per-step inputs of the sequence branch
SEQ_STEP_COLS = [
    'amount_paid_log', 'payment_format', 'is_cross_bank', 'hour',
    'time_since_prev_out_log', 'rule_cross_currency', 'rule_round_amount', 'rule_self_transfer',
]

AUX_COLS = ['ts', 'src_id', 'dst_id', 'label']

RAW_RENAME = {
    'Timestamp': 'timestamp', 'From Bank': 'from_bank', 'Account': 'from_account',
    'To Bank': 'to_bank', 'Account.1': 'to_account', 'Amount Received': 'amount_received',
    'Receiving Currency': 'receiving_currency', 'Amount Paid': 'amount_paid',
    'Payment Currency': 'payment_currency', 'Payment Format': 'payment_format',
    'Is Laundering': 'label',
}


def _fingerprint(path, version):
    st = os.stat(path)
    raw = f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime}|{version}"
    return hashlib.md5(raw.encode()).hexdigest()


def _cache_paths():
    fp = _fingerprint(C.CSV_PATH, C.FEATURE_VERSION)
    base = os.path.join(C.FEATURE_CACHE_DIR, f"features_{C.FEATURE_VERSION}_{fp}")
    return base + ".pkl", base + ".meta.json"


def build_features(path):
    t0 = time.time()
    print("Loading CSV ...")
    df = pd.read_csv(path).rename(columns=RAW_RENAME)

    ts = pd.to_datetime(df['timestamp'], format='%Y/%m/%d %H:%M', errors='coerce')
    if ts.isna().mean() > 0.01:
        ts = pd.to_datetime(df['timestamp'], errors='coerce')
    df['timestamp'] = ts
    df = df.sort_values('timestamp', kind='mergesort').reset_index(drop=True)
    n = len(df)

    # accounts: bank + account id -> integer node id (shared by source and destination)
    src_key = df['from_bank'].astype(str) + '_' + df['from_account'].astype(str)
    dst_key = df['to_bank'].astype(str) + '_' + df['to_account'].astype(str)
    codes, uniques = pd.factorize(pd.concat([src_key, dst_key], ignore_index=True))
    src = codes[:n].astype(np.int64)
    dst = codes[n:].astype(np.int64)
    n_accounts = len(uniques)

    # Convert to nanoseconds explicitly: pandas >= 3 parses to microseconds, and the
    # old `astype('int64') // 10**9` then gave values 1000x too small without any error.
    t_sec = (df['timestamp'].astype('datetime64[ns]').astype('int64') // 10**9).to_numpy()
    paid = df['amount_paid'].to_numpy(np.float64)
    recv = df['amount_received'].to_numpy(np.float64)
    label = df['label'].to_numpy(np.int8)

    cat_maps = {}
    out = pd.DataFrame(index=np.arange(n))
    for col in ['payment_format', 'receiving_currency', 'payment_currency']:
        cats = sorted(df[col].astype(str).unique())
        cat_maps[col] = cats
        out[col] = pd.Categorical(df[col].astype(str), categories=cats).codes.astype(np.float32)
    out['from_bank'] = df['from_bank'].to_numpy(np.float32)
    out['to_bank'] = df['to_bank'].to_numpy(np.float32)
    out['amount_paid_log'] = np.log1p(paid).astype(np.float32)
    out['amount_received_log'] = np.log1p(recv).astype(np.float32)
    out['hour'] = df['timestamp'].dt.hour.to_numpy(np.float32)
    out['dayofweek'] = df['timestamp'].dt.dayofweek.to_numpy(np.float32)
    out['is_cross_bank'] = (df['from_bank'].to_numpy() != df['to_bank'].to_numpy()).astype(np.float32)

    # --- one sequential pass: stateful, prior-only account features ---
    print("Computing sequential account features (one pass over all rows) ...")
    recv_total, sent_total = {}, {}
    out_partners, in_partners = {}, {}
    last_out_time, last_in_time = {}, {}
    recent_out = {}

    src_recv = np.zeros(n); src_sent = np.zeros(n)
    dst_recv = np.zeros(n); dst_sent = np.zeros(n)
    fan_out = np.zeros(n); fan_in = np.zeros(n)
    cnt_1h = np.zeros(n)
    since_prev = np.full(n, np.nan)
    pass_gap = np.full(n, np.nan)

    for i in range(n):
        s, d, t = src[i], dst[i], t_sec[i]
        src_recv[i] = recv_total.get(s, 0.0)
        src_sent[i] = sent_total.get(s, 0.0)
        dst_recv[i] = recv_total.get(d, 0.0)
        dst_sent[i] = sent_total.get(d, 0.0)

        op = out_partners.get(s)
        if op is None:
            op = set(); out_partners[s] = op
        fan_out[i] = len(op)
        ip = in_partners.get(d)
        if ip is None:
            ip = set(); in_partners[d] = ip
        fan_in[i] = len(ip)

        dq = recent_out.get(s)
        if dq is None:
            dq = deque(); recent_out[s] = dq
        while dq and t - dq[0] > 3600:
            dq.popleft()
        cnt_1h[i] = len(dq)

        lo = last_out_time.get(s)
        if lo is not None:
            since_prev[i] = (t - lo) / 3600.0
        li = last_in_time.get(s)
        if li is not None:
            pass_gap[i] = (t - li) / 3600.0

        # update state with the current transaction (used by LATER rows only)
        sent_total[s] = src_sent[i] + paid[i]
        recv_total[d] = recv_total.get(d, 0.0) + recv[i]
        op.add(d); ip.add(s)
        dq.append(t)
        last_out_time[s] = t
        last_in_time[d] = t

    big = 24.0 * 365
    out['src_log_flow_ratio'] = (np.log1p(src_recv) - np.log1p(src_sent)).astype(np.float32)
    out['dst_log_flow_ratio'] = (np.log1p(dst_recv) - np.log1p(dst_sent)).astype(np.float32)
    out['src_cum_sent_log'] = np.log1p(src_sent).astype(np.float32)
    out['dst_cum_received_log'] = np.log1p(dst_recv).astype(np.float32)
    out['src_fan_out_log'] = np.log1p(fan_out).astype(np.float32)
    out['dst_fan_in_log'] = np.log1p(fan_in).astype(np.float32)
    out['src_txn_count_1h'] = cnt_1h.astype(np.float32)
    out['time_since_prev_out_log'] = np.log1p(np.nan_to_num(since_prev, nan=big)).astype(np.float32)
    out['pass_through_gap_log'] = np.log1p(np.nan_to_num(pass_gap, nan=big)).astype(np.float32)

    src_s, dst_s = pd.Series(src), pd.Series(dst)
    out['src_out_degree_log'] = np.log1p(src_s.groupby(src_s).cumcount().to_numpy()).astype(np.float32)
    out['dst_in_degree_log'] = np.log1p(dst_s.groupby(dst_s).cumcount().to_numpy()).astype(np.float32)

    # label history: share of laundering among the account's EARLIER transactions
    lab = pd.Series(label.astype(np.float64))
    for name, key in [('src_fraud_rate_so_far', src_s), ('dst_fraud_rate_so_far', dst_s)]:
        prior_cnt = key.groupby(key).cumcount().to_numpy()
        prior_sum = lab.groupby(key).cumsum().to_numpy() - label
        out[name] = np.where(prior_cnt > 0, prior_sum / np.maximum(prior_cnt, 1), 0.0).astype(np.float32)

    # heuristic rules (view a)
    out['rule_round_amount'] = ((paid >= 1000) & np.isclose(np.mod(paid, 100), 0)).astype(np.float32)
    out['rule_high_velocity'] = (cnt_1h >= 3).astype(np.float32)
    out['rule_fast_pass_through'] = (np.nan_to_num(pass_gap, nan=big) <= 1.0).astype(np.float32)
    out['rule_fan_out_burst'] = (fan_out >= 10).astype(np.float32)
    out['rule_cross_currency'] = (df['receiving_currency'].to_numpy() != df['payment_currency'].to_numpy()).astype(np.float32)
    out['rule_self_transfer'] = (src == dst).astype(np.float32)
    out['rule_night'] = (out['hour'].to_numpy() < 6).astype(np.float32)

    out['ts'] = t_sec.astype(np.int64)
    out['src_id'] = src
    out['dst_id'] = dst
    out['label'] = label

    meta = {'n_accounts': int(n_accounts), 'categories': cat_maps,
            'version': C.FEATURE_VERSION, 'build_seconds': round(time.time() - t0, 1)}
    print(f"Features built in {meta['build_seconds']} s: {n:,} rows, {n_accounts:,} accounts")
    return out, meta


def load_or_build_features():
    os.makedirs(C.FEATURE_CACHE_DIR, exist_ok=True)
    data_path, meta_path = _cache_paths()
    if not C.FORCE_REBUILD_FEATURES and os.path.exists(data_path) and os.path.exists(meta_path):
        print(f"Feature cache HIT -> {data_path}")
        df = pd.read_pickle(data_path)
        with open(meta_path) as f:
            meta = json.load(f)
        if df['ts'].min() < 10**8:
            raise RuntimeError("This feature cache was built with the old pandas-3 time bug "
                               "(time features are wrong). Change FEATURE_VERSION in config.py "
                               "to rebuild the features and all model stages.")
        return df, meta
    print("Feature cache MISS -> building features (one-time cost)")
    df, meta = build_features(C.CSV_PATH)
    df.to_pickle(data_path)
    with open(meta_path, 'w') as f:
        json.dump(meta, f)
    return df, meta


def time_split(n):
    """Rows are in time order: train = earliest, then validation, then test."""
    a = int(n * C.TRAIN_FRAC)
    b = int(n * (C.TRAIN_FRAC + C.VAL_FRAC))
    return np.arange(0, a), np.arange(a, b), np.arange(b, n)


def training_subsample(train_idx, y, rng):
    """All training fraud + a random sample of training legit rows."""
    fraud = train_idx[y[train_idx] == 1]
    legit = train_idx[y[train_idx] == 0]
    legit = rng.choice(legit, size=min(C.LEGIT_TRAIN_SAMPLE, len(legit)), replace=False)
    return np.sort(np.r_[fraud, legit])
