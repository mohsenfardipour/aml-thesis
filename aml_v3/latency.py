"""
Response time of ONE transaction in stage 1 (one thread, one transaction at a time).

    python latency.py            # after protocol.py

Steps that are timed: find the state of the two accounts and make the 28 features; update the state and take the last
16 transactions of the sender; standardize; XGBoost (A); CNN-LSTM (B); hybrid network (H); ranks and average.

The stream is replayed from its first transaction, so the state has its real size when the clock starts. Two checks:
  * the online features of every replayed transaction are equal to the batch features of data_features.py
  * the scores of the timed transactions are equal to the batch scores
protocol.py saved scores, not models. Here A is trained as there; B and H have the same size but are trained for one
epoch only: the time depends on the size of a network, not on its weights. Their scores must not be used as results.
Not included: network, disk, database, reading the message, and sending the answer.
"""
import gc
import os
import time
from collections import deque

import numpy as np
import pandas as pd
import torch

import config as C
import data_features as DF
import protocol as P
import sequence_models as SM
import tabular_models as TM
from candidate_graph import memory_mb

LATENCY_DAY = '2022-09-09'                   # the busiest test day; the timed transactions are spread over it
N_TIMED, N_WARM_UP = 5000, 200
TARGET_MS = 10.0                             # for the 99th percentile
SEQ_CHECK_EVERY = 97                         # the sequence of every 97th transaction is compared with the batch version
NEVER = 24.0 * 365                           # hours; the value of data_features.py for 'no earlier transaction'
STEP_POS = [DF.TABULAR_REALTIME_COLS.index(c) for c in DF.SEQ_STEP_COLS]


# ---------------------------------------------------------------------------
# Online version of data_features.build_features
# ---------------------------------------------------------------------------
class Account:
    """What the system remembers about one account."""
    __slots__ = ('id', 'received', 'sent', 'n_in', 'n_out', 'payers', 'payees', 'last_in', 'last_out', 'last_hour', 'steps')

    def __init__(self, number):
        self.id = number
        self.received = self.sent = 0.0
        self.n_in = self.n_out = 0
        self.payers = self.payees = self.last_in = self.last_out = self.last_hour = self.steps = None


class OnlineFeatures:
    """Keeps the state of all accounts. For each transaction call `features`, then `update`."""

    def __init__(self, categories):
        assert not C.DROP_FEATURES, "the online version always makes all 28 features"
        self.accounts = {}
        self.codes = [{name: i for i, name in enumerate(categories[c])}
                      for c in ('payment_format', 'receiving_currency', 'payment_currency')]

    def account(self, bank, number):
        key = (bank, number)
        a = self.accounts.get(key)
        if a is None:
            a = self.accounts[key] = Account(len(self.accounts))
        return a

    def features(self, tx):
        """The 28 features, in the order of TABULAR_REALTIME_COLS, from EARLIER transactions and this one."""
        t, from_bank, from_acc, to_bank, to_acc, received, rec_cur, paid, paid_cur, fmt = tx
        s, d = self.account(from_bank, from_acc), self.account(to_bank, to_acc)
        recent = s.last_hour
        while recent and t - recent[0] > 3600:
            recent.popleft()
        in_hour = len(recent) if recent else 0
        fan_out = len(s.payees) if s.payees else 0
        fan_in = len(d.payers) if d.payers else 0
        since_out = (t - s.last_out) / 3600.0 if s.last_out is not None else NEVER
        since_in = (t - s.last_in) / 3600.0 if s.last_in is not None else NEVER
        # one call for all logarithms: fast, and the same numpy function as in the batch version
        (paid_l, rec_l, s_rec, s_sent, d_rec, d_sent, fo, fi, so, si, n_out, n_in) = np.log1p(np.array(
            [paid, received, s.received, s.sent, d.received, d.sent, fan_out, fan_in, since_out, since_in, s.n_out, d.n_in],
            np.float64)).tolist()
        hour = t // 3600 % 24
        x = np.array([
            paid_l, rec_l, self.codes[0][fmt], self.codes[1][rec_cur], self.codes[2][paid_cur], from_bank, to_bank,
            hour, (t // 86400 + 3) % 7, from_bank != to_bank, n_out, n_in, s_sent, d_rec, s_rec - s_sent, d_rec - d_sent,
            fo, fi, in_hour, so, si,
            paid >= 1000 and paid % 100 <= 1e-8, in_hour >= 3, since_in <= 1.0, fan_out >= 10, rec_cur != paid_cur, s is d, hour < 6,
        ], np.float32)
        return x, s, d

    def update(self, tx, x, s, d):
        """Add this transaction to the state. Returns the last SEQ_LEN steps of the sender and how many are real."""
        t, received, paid = tx[0], tx[5], tx[7]
        if s.steps is None:                                    # first outgoing transaction
            s.payees, s.last_hour, s.steps = set(), deque(), np.zeros((C.SEQ_LEN, len(STEP_POS)), np.float32)
        if d.payers is None:
            d.payers = set()
        s.sent += paid
        d.received += received
        s.n_out += 1
        d.n_in += 1
        s.payees.add(d.id)
        d.payers.add(s.id)
        s.last_hour.append(t)
        s.last_out = d.last_in = t
        s.steps[:-1] = s.steps[1:]
        s.steps[-1] = x[STEP_POS]
        return s.steps, min(s.n_out, C.SEQ_LEN)


# ---------------------------------------------------------------------------
# Scores of one transaction
# ---------------------------------------------------------------------------
def rank_one(sorted_ref, score):
    """protocol.rank01 for one score; the validation scores are already sorted."""
    return (sorted_ref.searchsorted(np.float32(score), side='right') + 0.5 * score) / (len(sorted_ref) + 1)


class OnlineScorer:
    STEPS = ['features', 'update', 'standardize', 'A', 'B', 'H', 'rank A+B', 'rank A+B+H']

    def __init__(self, online, m):
        self.online, self.m = online, m
        self.trees = m['A'].get_booster()
        self.trees.set_param({'nthread': 1})
        torch.set_num_threads(1)                               # more threads make one transaction slower, not faster
        self.positions = np.arange(C.SEQ_LEN)

    def score(self, tx):
        """(features, steps, number of real steps), (A, B, H, A+B, A+B+H), time of every step in ms."""
        m, clock = self.m, time.perf_counter_ns
        t = [clock()]
        x, s, d = self.online.features(tx)
        t.append(clock())
        steps, n = self.online.update(tx, x, s, d)
        t.append(clock())
        mask = (self.positions >= C.SEQ_LEN - n).astype(np.float32)[None]
        seq = torch.from_numpy(((steps - m['s_mu']) / m['s_sd'])[None] * mask[..., None])
        mask, tab = torch.from_numpy(mask), torch.from_numpy(((x - m['mu']) / m['sd'])[None])
        t.append(clock())
        a = float(self.trees.inplace_predict(x[None])[0])
        t.append(clock())
        b = torch.sigmoid(m['B'](seq, mask)).item()
        t.append(clock())
        h = torch.sigmoid(m['H'](seq, mask, tab)).item()
        t.append(clock())
        qa, qb = rank_one(m['ref_A'], a), rank_one(m['ref_B'], b)
        ab = (qa + qb) / 2
        t.append(clock())
        abh = (qa + qb + rank_one(m['ref_H'], h)) / 3
        t.append(clock())
        return (x, steps, n), (a, b, h, ab, abh), np.diff(t) / 1e6


# ---------------------------------------------------------------------------
# Data, models, replay
# ---------------------------------------------------------------------------
def load_raw(path):
    """The raw transactions in the same order as in data_features.build_features. Returns the columns of one `tx`."""
    df = pd.read_csv(path).rename(columns=DF.RAW_RENAME)
    ts = pd.to_datetime(df['timestamp'], format='%Y/%m/%d %H:%M')
    df['timestamp'] = ts.astype('datetime64[ns]').astype('int64') // 10 ** 9
    df = df.sort_values('timestamp', kind='mergesort')
    names = ['timestamp', 'from_bank', 'from_account', 'to_bank', 'to_account', 'amount_received', 'receiving_currency',
             'amount_paid', 'payment_currency', 'payment_format']
    return [df[c].astype(str) if 'account' in c or 'currency' in c or 'format' in c else df[c].to_numpy() for c in names]


def train_models(y, day, src, priority, tab, steps, test_day, seed=C.SEED):
    """A as in protocol.run_job; B and H with the same sizes, trained for one epoch."""
    tr, va, _ = P.split_days(day, test_day)
    sub = P.training_rows(tr, y, priority)
    X, Xv = np.asarray(tab[sub]), np.asarray(tab[va])
    m = {'mu': X.mean(0), 'sd': X.std(0) + 1e-6, 's_mu': steps[tr].mean(0), 's_sd': steps[tr].std(0) + 1e-6}
    m['A'] = TM.fit_xgboost(X, y[sub], seed=seed)
    m['ref_A'] = np.sort(TM.predict_in_chunks(m['A'], Xv))
    seq = SM.SequenceIndex(src, (steps - m['s_mu']) / m['s_sd'])
    T = SM.TabMatrix(np.r_[sub, va], (np.vstack([X, Xv]) - m['mu']) / m['sd'])
    epochs, C.SEQ_EPOCHS_CLF = C.SEQ_EPOCHS_CLF, 1
    torch.manual_seed(seed)
    for kind, model, inputs in [('B', SM.SeqClassifier(seq.n_feat), seq.batch),
                                ('H', SM.HybridClassifier(seq.n_feat, T.n_feat), lambda r: (*seq.batch(r), T.get(r)))]:
        m[kind] = SM.train(model, inputs, sub, y[sub], va, y[va], np.random.RandomState(seed), tag=f"{kind}, one epoch").eval()
        m['ref_' + kind] = np.sort(SM.predict(m[kind], inputs, va))
    C.SEQ_EPOCHS_CLF = epochs
    return m


def batch_scores(m, src, tab, steps, rows):
    """A, B, H, A+B, A+B+H of some rows with the batch code of the protocol."""
    seq = SM.SequenceIndex(src, (steps - m['s_mu']) / m['s_sd'])
    T = SM.TabMatrix(rows, (tab[rows] - m['mu']) / m['sd'])
    a = TM.predict_in_chunks(m['A'], tab[rows])
    b = SM.predict(m['B'], seq.batch, rows)
    h = SM.predict(m['H'], lambda r: (*seq.batch(r), T.get(r)), rows)
    q = [P.rank01(m['ref_' + k], s) for k, s in (('A', a), ('B', b), ('H', h))]
    return np.c_[a, b, h, np.mean(q[:2], axis=0), np.mean(q, axis=0)]


def check_scores(online, batch, n_ref):
    """Largest differences. A, B and H may differ by rounding (1e-5). That can move a score past a validation score
    that is almost equal to it, so the mean ranks may also move by two places in the validation list."""
    diff = np.abs(online - batch).max(axis=0)
    limit = np.array([1e-5] * 3 + [1e-5 + 2 / n_ref] * 2)
    return diff, bool((diff <= limit).all())


def replay(raw, tab, steps, src, scorer, n_rows, timed_rows, chunk=200_000):
    """Sends the first n_rows transactions one by one and compares the features with the batch version."""
    online = scorer.online
    timed, scores, times = set(timed_rows.tolist()), [], []
    seq = SM.SequenceIndex(src[:n_rows], steps[:n_rows])
    check = {'rows_checked': 0, 'feature_rows_different': 0, 'feature_max_diff': 0.0, 'sequences_checked': 0, 'sequences_different': 0}
    t0 = time.time()
    for lo in range(0, n_rows, chunk):
        hi = min(lo + chunk, n_rows)
        X = np.empty((hi - lo, len(DF.TABULAR_REALTIME_COLS)), np.float32)
        some, S, M = [], [], []
        for i, tx in enumerate(zip(*[c[lo:hi].tolist() for c in raw]), lo):
            if i in timed:
                (x, last, n), sc, ms = scorer.score(tx)
                scores.append(sc)
                times.append(ms)
            else:
                x, s, d = online.features(tx)
                last, n = online.update(tx, x, s, d)
            X[i - lo] = x
            if i in timed or i % SEQ_CHECK_EVERY == 0:
                some.append(i)
                S.append(last.copy())
                M.append(n)
        want = np.asarray(tab[lo:hi])
        check['rows_checked'] += hi - lo
        check['feature_rows_different'] += int((X != want).any(axis=1).sum())
        check['feature_max_diff'] = max(check['feature_max_diff'], float(np.abs(X - want).max()))
        if some:
            Sb, Mb = (a.numpy() for a in seq.batch(np.array(some)))
            real = (np.arange(C.SEQ_LEN) >= C.SEQ_LEN - np.array(M)[:, None]).astype(np.float32)
            check['sequences_checked'] += len(some)
            check['sequences_different'] += int(((np.array(S) != Sb).any(axis=(1, 2)) | (real != Mb).any(axis=1)).sum())
        print(f"  replayed {hi:,} of {n_rows:,}, {time.time() - t0:.0f} s, rows with different features: "
              f"{check['feature_rows_different']}", flush=True)
    return check, np.array(scores), np.array(times)


def summary(times):
    """Percentiles in ms of every step and of the two versions of stage 1."""
    col = {k: times[:, i] for i, k in enumerate(OnlineScorer.STEPS)}
    always = ['features', 'update', 'standardize', 'A', 'B', 'rank A+B']
    col['TOTAL A+B'] = sum(col[k] for k in always)
    col['TOTAL A+B+H'] = times.sum(axis=1)
    return pd.DataFrame([{'step': k, 'n': len(v), 'median_ms': np.median(v), 'p95_ms': np.percentile(v, 95),
                          'p99_ms': np.percentile(v, 99), 'max_ms': v.max()} for k, v in col.items()])


def main():
    import joblib
    from run_v3 import settings_hash
    folder = os.path.abspath(os.path.join(
        C.ARTIFACT_DIR, f"protocol_{DF._fingerprint(C.CSV_PATH, C.FEATURE_VERSION)}_{settings_hash()}"))
    print(f"Artifact folder: {folder}")
    y, day, src, priority, steps = (np.load(os.path.join(folder, f'{k}.npy')) for k in ('y', 'day', 'src', 'priority', 'steps'))
    tab = np.load(os.path.join(folder, 'tab.npy'), mmap_mode='r')
    path = os.path.join(folder, f'latency_models_{LATENCY_DAY}.joblib')
    if not os.path.exists(path):
        joblib.dump(train_models(y, day, src, priority, tab, steps, LATENCY_DAY), path + '.tmp')
        os.replace(path + '.tmp', path)
    m = joblib.load(path)

    te = P.split_days(day, LATENCY_DAY)[2]
    timed = te[np.linspace(0, len(te) - 1, N_TIMED + N_WARM_UP).astype(np.int64)]
    print("Reading the raw transactions ...", flush=True)
    raw = [c[:te[-1] + 1] for c in load_raw(C.CSV_PATH)]
    import json
    with open(DF._cache_paths()[1]) as f:
        online = OnlineFeatures(json.load(f)['categories'])
    gc.collect()
    before = memory_mb('VmRSS')
    with torch.inference_mode():
        check, scores, times = replay(raw, tab, steps, src, OnlineScorer(online, m), te[-1] + 1, timed)
    check['state_mb'] = memory_mb('VmRSS') - before
    check['accounts'] = len(online.accounts)
    diff, same_scores = check_scores(scores, batch_scores(m, src, tab, steps, timed), len(m['ref_A']))
    check.update({f'score_max_diff_{k}': d for k, d in zip(['A', 'B', 'H', 'A+B', 'A+B+H'], diff)})

    table = summary(times[N_WARM_UP:])
    table['target_ms'] = TARGET_MS
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    table.to_csv(os.path.join(C.RESULTS_DIR, 'latency.csv'), index=False)
    pd.DataFrame([check]).to_csv(os.path.join(C.RESULTS_DIR, 'latency_checks.csv'), index=False)
    print("\nONLINE = BATCH?")
    for k, v in check.items():
        print(f"  {k}: {v:,.6g}" if isinstance(v, float) else f"  {k}: {v:,}")
    print(f"\nRESPONSE TIME OF ONE TRANSACTION, one thread, {len(times) - N_WARM_UP:,} transactions of {LATENCY_DAY} after {N_WARM_UP} warm-up")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    for _, r in table[table['step'].str.startswith('TOTAL')].iterrows():
        print(f"{r['step']}: p99 {r['p99_ms']:.2f} ms, target {TARGET_MS:g} ms: {'met' if r['p99_ms'] <= TARGET_MS else 'NOT met'}")
    print("Not included: network, disk, database, reading the message. The state of all accounts is in the memory of this process.")
    assert check['feature_max_diff'] <= 1e-5 and not check['sequences_different'], "online features differ from the batch features"
    assert same_scores, "online scores differ from the batch scores"
    return table, check


if __name__ == '__main__':
    main()
