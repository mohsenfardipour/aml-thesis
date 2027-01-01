"""
Track E: how sensitive is the cascade to three settings? VALIDATION DAYS ONLY.

    python sensitivity.py --factor share     # no training, needs the finished jobs of protocol.py
    python sensitivity.py --factor window    # graph window 1, 3, 7 days: trains branch G again
    python sensitivity.py --factor seq       # sequence length 8, 16, 32: trains branches B and H again
    python sensitivity.py --report           # only the tables of all three (or of one, with --factor)

One setting changes at a time. The default values (3 days, 16 transactions, share up to 2%) are not trained
again: their validation scores come from the jobs of protocol.py. An interrupted run continues where it stopped.

A job reads no row after its validation day, so no test score can be computed here by accident.
Read the results with care:
- Early stopping, the stage-1 set, the share and the weight all use the same validation day that is reported.
  All levels are therefore too optimistic. Only differences between settings are of interest.
- A larger cap contains all smaller shares, so on validation it can never have a lower mean PR-AUC.
- The data starts on 2022-09-01, so a 7-day window is never full: read it as "up to 7 days".
"""
import os
import time
import shutil
import argparse
import multiprocessing as mp

import joblib
import numpy as np
import pandas as pd

import config as C
import protocol as P
import graph_ablation as GA

SEEDS = [42, 100, 255]
VALUES = {'window': [1, 3, 7], 'seq': [8, 16, 32], 'share': [0.002, 0.005, 0.01, 0.02, 0.05, 0.10]}
DEFAULT = {'window': 3, 'seq': 16, 'share': 0.02}
BRANCHES = {'window': ['G'], 'seq': ['B', 'H']}        # what has to be trained again
SENSITIVE = 0.02                                       # rule of docs/EXPERIMENT_PLAN.md, PR-AUC
METRICS = ['pr_auc', 'recall@1000', 'recall@5000']
NOTE = """NOTE: validation days only. Early stopping and all choices used the same day, so the levels are too optimistic.
A larger cap can never have a lower mean PR-AUC here, because it contains the smaller shares.
The 7-day window is never full (the data starts on 2022-09-01). Nothing is changed because of these tables."""


def val_day(test_day):
    return str((pd.Timestamp(test_day) - pd.Timedelta(days=1)).date())


def job_path(folder, factor, value, test_day, seed):
    return os.path.join(folder, f'sens_{factor}{value}_{test_day}_seed{seed}.joblib')


def missing_jobs(folder, factor, values=None):
    if factor == 'share':
        return []
    return [(factor, v, d, s) for v in (values or VALUES[factor]) if v != DEFAULT[factor]
            for d in C.PROTOCOL_TEST_DAYS for s in SEEDS if not os.path.exists(job_path(folder, factor, v, d, s))]


# ---------------------------------------------------------------------------
# Step 1: graph features with another window, for training and validation rows only
# ---------------------------------------------------------------------------
def window_folder(folder, value):
    return os.path.join(folder, f'sens_graph_window{value}')


def prepare_window(folder, value):
    a = {k: np.load(os.path.join(folder, f'{k}.npy'), mmap_mode='r') for k in ('y', 'priority', 'past_src', 'past_dst', 'past_R')}
    day = np.load(os.path.join(folder, 'day.npy'))
    n_nodes = int(np.load(os.path.join(folder, 'past_n_nodes.npy')))
    needed = np.zeros(len(day), bool)
    for td in C.PROTOCOL_TEST_DAYS:
        tr, va, _ = P.split_days(day, td)
        needed[P.training_rows(tr, a['y'], a['priority'])] = needed[va] = True
    n_feat = 2 + 2 * 3 * (4 + 6 * a['past_R'].shape[1])            # see graph_ablation.past_features
    print(f"Graph window {value}: {needed.sum():,} rows, {needed.sum() * n_feat * 2 / 1e9:.1f} GB on disk until its jobs are done", flush=True)
    out = window_folder(folder, value)
    os.makedirs(out, exist_ok=True)
    default = C.GRAPH_WINDOW_DAYS
    C.GRAPH_WINDOW_DAYS = value                                    # read by P.graph_day
    try:
        for d in np.unique(day[needed]):
            path = os.path.join(out, f'graph_{d}.npy')
            if os.path.exists(path):
                continue
            rows = np.flatnonzero(needed & (day == d))
            _, X, t1, t2 = P.graph_day(a['past_src'], a['past_dst'], a['past_R'], day, d, rows, n_nodes)
            np.save(os.path.join(out, f'graph_rows_{d}.npy'), rows)
            np.save(path + '.tmp.npy', X)
            os.replace(path + '.tmp.npy', path)
            print(f"  graph day {pd.Timestamp(d, unit='D').date()}: {len(rows):,} rows, {t1 + t2:.0f} s", flush=True)
            del X
    finally:
        C.GRAPH_WINDOW_DAYS = default


# ---------------------------------------------------------------------------
# Step 2: one job = (factor, value, test day of the protocol, seed). The training is that of protocol.run_job
# ---------------------------------------------------------------------------
def sequence_inputs(kind, seq, tab, length):
    """Model inputs for given rows. The length is passed on here, because the default of SequenceIndex.batch
    is fixed when its file is imported."""
    if kind == 'B':
        return lambda r: seq.batch(r, length)
    return lambda r: (*seq.batch(r, length), tab.get(r))


def train_sequences(length, y, tr, sub, va, tab_sub, tab_va, test_day, seed):
    import torch
    import sequence_models as SM
    W = P.W
    if W.get('sens_seq_day') != test_day:
        steps = np.asarray(W['steps'][:len(y)])
        mu, sd = steps[tr].mean(0), steps[tr].std(0) + 1e-6
        W['sens_seq'] = SM.SequenceIndex(np.asarray(W['src'][:len(y)]), (steps - mu) / sd)
        W['sens_seq_day'] = test_day
    seq = W['sens_seq']
    mu, sd = tab_sub.mean(0), tab_sub.std(0) + 1e-6
    tab = SM.TabMatrix(np.r_[sub, va], (np.vstack([tab_sub, tab_va]) - mu) / sd)
    out = {}
    for kind in BRANCHES['seq']:
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = SM.SeqClassifier(seq.n_feat) if kind == 'B' else SM.HybridClassifier(seq.n_feat, tab.n_feat)
        inputs = sequence_inputs(kind, seq, tab, length)
        model = SM.train(model, inputs, sub, y[sub], va, y[va], np.random.RandomState(seed),
                         tag=f"{kind} length {length} {test_day} {seed}")
        out[kind] = SM.predict(model, inputs, va)
    return out


def train_graph(features, y, day, sub, va, tab_sub, tab_va, seed):
    import graph_model as GM
    Xs = P.GraphRows(features, sub, day, tab_sub)[np.arange(len(sub))]
    mu, sd = Xs.mean(0), Xs.std(0) + 1e-6
    Xs = (Xs - mu) / sd
    Xv = P.GraphRows(features, va, day, tab_va, mu, sd)
    return {'G': GM.predict(GM.train(Xs, y[sub], Xv, y[va], seed), Xv)}


def run_job(job):
    factor, value, test_day, seed = job
    # Not only for branch G: importing graph_model sets the number of torch threads to all cores, also in the jobs of
    # protocol.py. With another number the scores differ by rounding, and the default could not be compared exactly.
    import graph_model  # noqa: F401
    t0 = time.time()
    W = P.W
    _, va, _ = P.split_days(np.asarray(W['day']), test_day)
    end = va[-1] + 1                                   # rows are in time order: nothing after the validation day is read
    y, day = np.asarray(W['y'][:end]), np.asarray(W['day'][:end])
    tr, va, none = P.split_days(day, test_day)
    assert len(none) == 0, "a job must not hold test rows"
    sub = P.training_rows(tr, y, W['priority'][:end])
    tab_sub, tab_va = np.asarray(W['tab'][sub]), np.asarray(W['tab'][va])
    if factor == 'seq':
        out = train_sequences(value, y, tr, sub, va, tab_sub, tab_va, test_day, seed)
    else:                                              # the default window uses the features of protocol.py
        features = W['folder'] if value == DEFAULT['window'] else window_folder(W['folder'], value)
        out = train_graph(features, y, day, sub, va, tab_sub, tab_va, seed)
    path = job_path(W['folder'], *job)
    joblib.dump(out, path + '.tmp')
    os.replace(path + '.tmp', path)
    return f"{factor} {value}, validation {val_day(test_day)}, seed {seed}: {time.time() - t0:.0f} s"


def run_jobs(folder, jobs):
    t0 = time.time()
    settings = GA.all_settings()
    threads = max(1, (os.cpu_count() or 1) // C.PROTOCOL_WORKERS)
    settings['XGB_N_JOBS'] = threads
    os.environ.update({k: str(threads) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')},
                      OMP_WAIT_POLICY='PASSIVE')       # see protocol.py
    with mp.get_context('spawn').Pool(C.PROTOCOL_WORKERS, P.init_worker, (folder, settings, threads)) as pool:
        for i, msg in enumerate(pool.imap_unordered(run_job, jobs, chunksize=1), 1):
            print(f"[{i}/{len(jobs)}, {(time.time() - t0) / 60:.0f} min] {msg}", flush=True)


def train_missing(folder, factor):
    total = (len(VALUES[factor]) - 1) * len(C.PROTOCOL_TEST_DAYS) * len(SEEDS) if factor != 'share' else 0
    print(f"\nFactor {factor}: {total} jobs in total, {len(missing_jobs(folder, factor))} still to run "
          f"with {C.PROTOCOL_WORKERS} processes", flush=True)
    if factor == 'seq' and missing_jobs(folder, factor):
        run_jobs(folder, missing_jobs(folder, factor))
    if factor == 'window':
        for v in VALUES['window']:
            jobs = missing_jobs(folder, factor, [v])
            if jobs:
                prepare_window(folder, v)
                run_jobs(folder, jobs)
            # features of two windows are 4.6 GB (HI-Small) to 6.3 GB (LI-Small): delete this file's own copy, it is rebuilt in 2 minutes
            if v != DEFAULT['window']:
                shutil.rmtree(window_folder(folder, v), ignore_errors=True)


# ---------------------------------------------------------------------------
# Step 3: scores on the validation day
# ---------------------------------------------------------------------------
def val_scores(folder, factor, value, test_day, seed):
    """Validation scores of A, B, H, G. mmap_mode: the test scores in the protocol file stay on disk, unread."""
    r = joblib.load(P.job_path(folder, test_day, seed), mmap_mode='r')
    S = {k: np.array(r[k]['val']) for k in 'ABHG'}
    if factor != 'share' and value != DEFAULT[factor]:
        S.update(joblib.load(job_path(folder, factor, value, test_day, seed)))
    return S


def best_choice(grid, shares):
    """(share, weight) with the best mean validation PR-AUC over the seeds, among these shares."""
    return max((k for k in grid if k[0] in shares), key=lambda k: np.mean(grid[k]))


def score_day(folder, factor, value, test_day, seeds):
    """Metrics of stage 1, G and the cascade on one validation day. The choices are made as in protocol.score_window,
    which cannot be used itself because it also scores the test day."""
    import evaluation as EV
    from sklearn.metrics import average_precision_score as AP
    day = np.load(os.path.join(folder, 'day.npy'), mmap_mode='r')
    _, va, _ = P.split_days(day, test_day)
    yv = np.load(os.path.join(folder, 'y.npy'), mmap_mode='r')[va]
    sets = {'A+B': ['A', 'B'], 'A+B+H': ['A', 'B', 'H']}
    S = {s: val_scores(folder, factor, value, test_day, s) for s in seeds}
    for s in seeds:
        for name, m in sets.items():
            S[s][name] = np.mean([P.rank01(S[s][k], S[s][k]) for k in m], axis=0)
    s1 = max(sets, key=lambda n: np.mean([AP(yv, S[s][n]) for s in seeds]))
    q = {s: [P.rank01(S[s][k], S[s][k]) for k in (s1, 'G')] for s in seeds}

    shares = VALUES['share'] if factor == 'share' else list(C.CASCADE_FRAC_GRID)
    grid = {(f, w): [AP(yv, P.cascade(*q[s], f, w)) for s in seeds] for w in C.FUSION_W_GRID for f in shares}
    if factor == 'share':
        picks = {f'cap {f * 100:g}%': best_choice(grid, [x for x in shares if x <= f]) for f in shares}
        picks.update({f'only {f * 100:g}%': best_choice(grid, [f]) for f in shares})
    else:
        picks = {f'{factor} {value}': best_choice(grid, shares)}

    rows, choices = [], []
    add = lambda setting, seed, model, score, **more: rows.append(
        {'val_day': val_day(test_day), 'setting': setting, 'seed': seed, 'model': model, **EV.ranking_metrics(yv, score), **more})
    for setting, (f, w) in picks.items():
        for s in seeds:
            score = P.cascade(*q[s], f, w)
            found = yv[score >= 1].sum() / yv.sum()                  # the candidates are the rows with a score of 1 or more
            add(setting, s, 'Cascade', score, candidate_recall=found)
            if factor != 'share':
                add(setting, s, 'G', S[s]['G'])
                add(setting, s, 'Stage 1', S[s][s1])
        choices.append({'val_day': val_day(test_day), 'setting': setting, 'stage1': s1, 'cascade_share': f, 'cascade_w': w,
                        'laundering': int(yv.sum())})
    if factor == 'share':                                            # these two do not depend on the share
        for s in seeds:
            add('any share', s, 'G', S[s]['G'])
            add('any share', s, 'Stage 1', S[s][s1])
    return rows, choices


def compare_settings(res, factor, settings, default, fresh_days):
    """Every setting minus the default, and every cascade minus its own stage 1."""
    r = res.assign(model=res['model'] + ' | ' + res['setting']).rename(columns={'val_day': 'test_day'})    # names used by P.compare
    models = {'share': ['Cascade'], 'window': ['Cascade', 'G'], 'seq': ['Cascade', 'Stage 1']}[factor]      # those that can change
    pairs = [(f'{m} | {s}', f'{m} | {default}') for m in models for s in settings if s != default]
    pairs += [(f'Cascade | {s}', 'Stage 1 | ' + ('any share' if factor == 'share' else s)) for s in settings]
    out = []
    for metric in METRICS:
        for a, b in pairs:
            t = P.compare(r, a, b, metric)
            row = {k: t[k] for k in ('comparison', 'metric', 'mean_diff', 'ci_low', 'ci_high', 'days_better')}
            by_day = r.pivot_table(index='test_day', columns='model', values=metric)
            d = by_day[a] - by_day[b]
            row['same_sign_all_days'] = bool((d > 0).all() or (d < 0).all())
            row.update({f'diff_{x}': d[x] for x in fresh_days})
            out.append(row)
    return pd.DataFrame(out)


def verdict(res, settings, default):
    """Plan: sensitive = best and default differ by more than 0.02 on average, in the same direction on all days."""
    t = res[(res['model'] == 'Cascade') & res['setting'].isin(settings)].pivot_table(index='val_day', columns='setting', values='pr_auc')
    best = t.mean().idxmax()
    d = t[best] - t[default]
    yes = bool(d.mean() > SENSITIVE and (d > 0).all())
    return {'best': best, 'default': default, 'mean_diff': d.mean(), 'days_better': f'{int((d > 0).sum())}/{len(d)}', 'sensitive': yes}


def report(folder, factor):
    missing = missing_jobs(folder, factor) + [(d, s) for d in C.PROTOCOL_TEST_DAYS for s in SEEDS
                                              if not os.path.exists(P.job_path(folder, d, s))]
    if missing:
        raise RuntimeError(f"{len(missing)} jobs are not finished, for example {missing[0]}. Run without --report first.")
    rows, choices = [], []
    for v in (['any'] if factor == 'share' else VALUES[factor]):
        for td in C.PROTOCOL_TEST_DAYS:
            r, c = score_day(folder, factor, v, td, SEEDS)
            rows += r
            choices += c
    res, choices = pd.DataFrame(rows), pd.DataFrame(choices)
    days = [val_day(d) for d in C.PROTOCOL_TEST_DAYS]
    fresh = [d for d in days if d not in C.PROTOCOL_TEST_DAYS]
    if factor == 'share':
        main_settings = [f'cap {f * 100:g}%' for f in VALUES['share']]
        settings, default = main_settings + [f'only {f * 100:g}%' for f in VALUES['share']], f"cap {DEFAULT['share'] * 100:g}%"
    else:
        main_settings = settings = [f'{factor} {v}' for v in VALUES[factor]]
        default = f'{factor} {DEFAULT[factor]}'
    fmt = lambda x: f"{x:.4f}"

    print(f"\n========== FACTOR {factor.upper()} (default: {default}), {len(days)} validation days, {len(SEEDS)} seeds ==========")
    print(NOTE)
    print("\nCHOICES, made on the same validation day")
    print(choices.to_string(index=False))
    print(f"\nVALIDATION PR-AUC PER DAY, mean over seeds. Never a test day: {', '.join(fresh)}")
    print(res.pivot_table(index=['model', 'setting'], columns='val_day', values='pr_auc', sort=False).to_string(float_format=fmt))
    for title, part in [("MEAN OVER THE DAYS, +/- std over seeds", res), (f"ONLY {', '.join(fresh)}, +/- std over seeds", res[res['val_day'].isin(fresh)])]:
        g = part.groupby(['model', 'setting', 'seed'], sort=False)[METRICS + ['candidate_recall']].mean().groupby(['model', 'setting'], sort=False)
        m, sd = g.mean(), g.std()
        print("\n" + title)
        print(pd.DataFrame({c: [f"{a:.4f} +/- {b:.4f}" if a == a else '-' for a, b in zip(m[c], sd[c])] for c in m}, index=m.index).to_string())
    comp = compare_settings(res, factor, settings, default, fresh)
    print("\nDIFFERENCES (95% interval: bootstrap over the validation days; few days, so it is rough)")
    print(comp.to_string(index=False, float_format=fmt))
    v = verdict(res, main_settings, default)
    print(f"\nRULE OF THE PLAN: best {v['best']} - default {v['default']} = {v['mean_diff']:+.4f} PR-AUC of the cascade, better on "
          f"{v['days_better']} days -> {'SENSITIVE' if v['sensitive'] else 'not sensitive'}")
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    for name, t in [('metrics', res), ('choices', choices), ('comparisons', comp), ('verdict', pd.DataFrame([v]))]:
        t.to_csv(os.path.join(C.RESULTS_DIR, f'sensitivity_{factor}_{name}.csv'), index=False)
    return res, choices, comp, v


def main(factors=('share', 'window', 'seq'), report_only=False):
    import data_features as DF
    from run_v3 import settings_hash
    assert (DEFAULT['window'], DEFAULT['seq'], DEFAULT['share']) == (C.GRAPH_WINDOW_DAYS, C.SEQ_LEN, max(C.CASCADE_FRAC_GRID)), \
        "DEFAULT does not match config.py"
    folder = os.path.abspath(os.path.join(
        C.ARTIFACT_DIR, f"protocol_{DF._fingerprint(C.CSV_PATH, C.FEATURE_VERSION)}_{settings_hash()}"))
    print(f"Artifact folder: {folder}")
    if not os.path.exists(os.path.join(folder, 'past_n_nodes.npy')):
        raise RuntimeError("Run protocol.py and graph_ablation.py with the same settings first.")
    out = {}
    for f in factors:
        if not report_only:
            train_missing(folder, f)
        out[f] = report(folder, f)
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--factor', choices=list(VALUES))
    p.add_argument('--report', action='store_true')
    a = p.parse_args()
    main([a.factor] if a.factor else ['share', 'window', 'seq'], a.report)
