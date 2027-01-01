"""
Checks of aml_v3/sensitivity.py on made-up data (about 1 minute):  python tests/check_sensitivity.py

1. the setting really changes what the models read (sequence length, graph window)
2. the default setting, trained by sensitivity.py, gives exactly the validation scores of protocol.py,
   and the choices made on them are those of protocol.score_window
3. test rows are never used: with garbage in all rows from the test day on, every number stays the same
"""
import os
import sys
import glob
import shutil
import tempfile

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_checks                                      # made-up data; also puts aml_v3 on the path
import config as C
import protocol as P
import graph_ablation as GA
import sensitivity as SE


def spoil(folder, test_day):
    """Overwrite everything that belongs to the test day or later."""
    later = np.load(os.path.join(folder, 'day.npy')) >= P.day_number(test_day)
    assert later.any()
    for name in ('y', 'src', 'priority', 'tab', 'steps', 'past_src', 'past_dst', 'past_R'):
        path = os.path.join(folder, f'{name}.npy')
        a = np.load(path)
        a[later] = np.nan if a.dtype.kind == 'f' else 7
        np.save(path, a)
    for path in glob.glob(os.path.join(folder, 'graph_[0-9]*.npy')):
        if int(os.path.basename(path)[6:-4]) >= P.day_number(test_day):
            np.save(path, np.full_like(np.load(path), np.nan))
    for path in glob.glob(os.path.join(folder, f'job_{test_day}_*.joblib')):
        r = joblib.load(path)
        for k in 'ABHG':
            r[k]['test'] = np.full_like(r[k]['test'], np.nan)
        joblib.dump(r, path)


def same(a, b):
    """Two result tables (metrics, choices, comparisons) with the same numbers."""
    for x, y in zip(a[:3], b[:3]):
        pd.testing.assert_frame_equal(x.reset_index(drop=True), y.reset_index(drop=True), check_exact=True)


def main():
    old_settings, old_dir = GA.all_settings(), os.getcwd()
    old_seeds, old_values = SE.SEEDS, SE.VALUES
    work = tempfile.mkdtemp(prefix='aml_sens_')
    os.chdir(work)
    try:
        run_checks.make_data(n=30_000, n_acc=1_500).to_csv('a.csv', index=False)
        C.CSV_PATH = os.path.join(work, 'a.csv')
        C.SEQ_EPOCHS_CLF = C.G_EPOCHS = 2
        C.SEQ_CLF_SAMPLES_PER_EPOCH = C.G_SAMPLES_PER_EPOCH = 10_000
        C.PROTOCOL_TEST_DAYS, C.PROTOCOL_SEEDS, C.PROTOCOL_WORKERS = ['2022-09-10', '2022-09-12'], [42, 100], 2
        SE.SEEDS = [42, 100]
        P.main()
        folder = glob.glob(os.path.join(work, 'artifacts', 'protocol_*'))[0]
        GA.prepare(folder)                             # only the arrays past_*.npy are needed

        # 1a. sequence length
        import sequence_models as SM
        day, src, steps = (np.load(os.path.join(folder, f'{k}.npy')) for k in ('day', 'src', 'steps'))
        rows = np.flatnonzero(day == day[-1] - 2)[:200]
        seq = SM.SequenceIndex(src, steps)
        tab = SM.TabMatrix(rows, np.ones((len(rows), 3)))
        for kind in ('B', 'H'):
            x = {n: SE.sequence_inputs(kind, seq, tab, n)(rows)[0].numpy() for n in (8, 16, 32)}
            assert [v.shape[1] for v in x.values()] == [8, 16, 32], "the sequence length does not reach the model"
            assert np.array_equal(x[32][:, -16:], x[16]) and np.array_equal(x[16][:, -8:], x[8]), "wrong transactions in the sequence"
            assert x[32][:, :16].any(), "this check needs accounts with more than 16 transactions"
        # 1b. graph window
        files = {}
        for w in (1, 3, 7):
            SE.prepare_window(folder, w)
            out = SE.window_folder(folder, w)
            names = sorted(glob.glob(os.path.join(out, 'graph_[0-9]*.npy')))
            assert int(os.path.basename(names[-1])[6:-4]) == P.day_number('2022-09-11'), "graph features after the last validation day"
            files[w] = np.load(names[-1])              # this validation day is no test day of another window
            if w == 3:
                d = P.day_number('2022-09-11')
                assert np.array_equal(np.load(os.path.join(out, f'graph_rows_{d}.npy')), np.load(os.path.join(folder, f'graph_rows_{d}.npy')))
                assert np.array_equal(files[3], np.load(os.path.join(folder, f'graph_{d}.npy'))), "window 3 is not the graph of protocol.py"
            shutil.rmtree(out)
        c = {w: files[w][:, 2].mean() for w in files}  # log number of outgoing transactions of the source
        assert c[1] < c[3] < c[7], "the graph window does not change the features"
        assert C.GRAPH_WINDOW_DAYS == 3, "the default window was not restored"
        print("[ok] sequence length and graph window change the inputs")

        # 2. default settings = protocol.py
        jobs = [('seq', 16, '2022-09-10', 42), ('window', 3, '2022-09-10', 42), ('seq', 16, '2022-09-12', 100)]
        SE.run_jobs(folder, jobs)
        for job in jobs:
            new, old = joblib.load(SE.job_path(folder, *job)), joblib.load(P.job_path(folder, *job[2:]))
            assert sorted(new) == sorted(SE.BRANCHES[job[0]]), "wrong branches"
            for k in new:
                assert np.array_equal(new[k], old[k]['val']), f"{job}: {k} is not the validation score of protocol.py"
            os.remove(SE.job_path(folder, *job))
        full = SE.main()
        for td in C.PROTOCOL_TEST_DAYS:
            want = P.score_window(folder, td, SE.SEEDS)[1]
            for f, s in [('window', 'window 3'), ('seq', 'seq 16'), ('share', 'cap 2%')]:
                ch = full[f][1]
                got = ch[(ch['val_day'] == SE.val_day(td)) & (ch['setting'] == s)].iloc[0]
                assert all(got[k] == want[k] for k in ('stage1', 'cascade_share', 'cascade_w')), "other choices than protocol.py"
        t = [full[f][0].query(f"model == 'Cascade' and setting == '{s}'")['pr_auc'].to_numpy()
             for f, s in [('window', 'window 3'), ('seq', 'seq 16'), ('share', 'cap 2%')]]
        assert np.array_equal(t[0], t[1]) and np.array_equal(t[0], t[2]), "the default differs between the factors"
        for a, b in [('seq8', 'seq32'), ('window1', 'window7')]:
            x, z = (joblib.load(os.path.join(folder, f'sens_{v}_2022-09-10_seed42.joblib')) for v in (a, b))
            assert all(not np.array_equal(x[k], z[k]) for k in x), f"{a} and {b} gave the same scores"
        caps = full['share'][0].query("model == 'Cascade'").groupby('setting')['pr_auc'].mean()
        assert caps['cap 0.2%'] <= caps['cap 2%'] <= caps['cap 10%'], "a larger cap must contain the smaller ones"
        assert not glob.glob(os.path.join(folder, 'sens_graph_window*')), "temporary graph features were not deleted"
        print("[ok] default setting = validation scores and choices of protocol.py")

        # the rule of the plan
        table = lambda d: pd.DataFrame([{'model': 'Cascade', 'setting': s, 'val_day': i, 'pr_auc': 0.2 + (x if s == 'b' else 0)}
                                        for i, x in enumerate(d) for s in 'ab'])
        for d, want in [([.03] * 4, True), ([.01] * 4, False), ([.2, .2, .2, -.01], False), ([-.1] * 4, False)]:
            assert SE.verdict(table(d), ['a', 'b'], 'a')['sensitive'] == want, "wrong rule for 'sensitive'"

        # 3. the same with garbage instead of the test day and everything after it
        C.PROTOCOL_TEST_DAYS = ['2022-09-10']
        clean = SE.main(report_only=True)
        os.makedirs('spoiled')
        C.ARTIFACT_DIR = os.path.join(work, 'spoiled')
        bad = os.path.join(C.ARTIFACT_DIR, os.path.basename(folder))
        shutil.copytree(folder, bad, ignore=shutil.ignore_patterns('sens_*'))
        spoil(bad, '2022-09-10')
        try:                                           # the garbage must be able to do harm
            P.score_window(bad, '2022-09-10', SE.SEEDS)
            raise AssertionError("this check cannot find a use of test rows")
        except ValueError:
            pass
        spoiled = SE.main()
        for f in SE.VALUES:
            same(clean[f], spoiled[f])
        print("[ok] test rows are never used")
    finally:
        SE.SEEDS, SE.VALUES = old_seeds, old_values
        GA.set_settings(old_settings)
        os.chdir(old_dir)
        shutil.rmtree(work, ignore_errors=True)
    print("ALL SENSITIVITY CHECKS PASSED")


if __name__ == '__main__':
    main()
