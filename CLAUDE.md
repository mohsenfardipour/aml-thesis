# AML detection on IBM AMLworld (PhD project)

Light two-stage detector of laundering transactions, extremely imbalanced data, CPU only.
Current code: `aml_v3/`. Everything in `legacy/` is history: read it, do not extend it.

Owner: Mohsen, PhD student (IUST), beginner programmer, writes in Persian. Reply in Persian,
explain commands step by step, and keep code and comments in simple English.

## Status
- Stage 1, branches A and B: evaluated on the real data (light v2, 5 seeds). See `docs/RESULTS.md`.
- Final protocol (4 test days, 10 seeds, `results_history/11_*`): the cascade gains +0.030 PR-AUC on 4 of 4 days, but the
  Recall@1000 gain (+0.008) is not certain. H adds nothing to A+B.
- HI-Small (`results_history/16_*`, A6, plan fixed beforehand): the end-of-day review gain was seen on 4 of 4 days (cascade `stats` +0.039,
  `day` +0.048 PR-AUC), A+B was better than A and B on 4 of 4 days. At 5,000 alerts per day the cascade is worse than stage 1. The earlier-only graph gives +0.019 there, but nothing on LI-Small.
- Graph ablation on LI-Small (`results_history/13_*`, `docs/RESULTS.md` A3): with earlier transactions only, the cascade gain is gone. Never
  present the end-of-day (`day`, `stats`) gain as real-time detection.
- Structure ablation (A4, A6): full-day statistics of the two accounts give most of the gain. Neighbour averages help G alone on
  HI-Small but not on LI-Small; cycles add nothing clear. Do not claim that graph structure causes the gain.
- Simple rivals (A7, `results_history/18_*`, exploratory): on HI-Small one XGBoost with end-of-day statistics is at the same level
  as the cascade; on LI-Small the cascade has the higher mean. The plan's stop rule fired: no model training for tracks C and E
  until the owner answers. Never claim that two stages are needed on HI-Small.
- Cost (A8): graph for candidates only is 13-14 times faster than today's code but saves only 4-7 s per day: no practical value at this
  size. Never present it as a large saving. One transaction in stage 1: p99 about 2 ms or less.
- Patterns (A9, exploratory): the review finds more laundering with a pattern and less without one; laundering that is not ACH is never
  in the top 1000. Candidate share (A10, validation): not sensitive.
- 60/20/20 split (10 seeds, `results_history/12_*`): F1 24.2 +/- 1.3. Validation gave the graph weight 0, so no cascade gain there.
- Synthetic-data part of the thesis: only legacy scripts, on the old random split.

## Run (Windows, Anaconda, no GPU)
```
pip install -r aml_v3/requirements.txt
python tests/run_checks.py        # about 1 minute, made-up data, run after every code change
cd aml_v3
python run_v3.py                  # or in Jupyter: import run_v3; run_v3.main()
python run_v3.py --literature-split   # 60/20/20 split, 10 seeds
python protocol.py                # final protocol, about 1.5 hours on 4 cores; run again to resume
python protocol.py --report       # only the tables, from saved jobs
python graph_ablation.py          # after protocol.py; day / past / no graph
python graph_ablation.py --structure   # account statistics / cycles / neighbours / all
```
Set `CSV_PATH` in `aml_v3/config.py` first. It has been both `C:\Users\user\AML\aml\LI-Small_Trans.csv`
and `C:\Users\user\Downloads\LI-Small_Trans.csv`; check which exists. The CSV is not in this folder.

## Rules that must not be broken
1. No feature may use labels of other transactions. `src/dst_fraud_rate_so_far` are still built
   (`LABEL_HISTORY_COLS`) but must stay out of every model.
2. Tabular and sequence features use only the current and earlier transactions.
   Branch G is the documented exception: it is a batch review and sees its whole window.
3. Split by time, never randomly.
4. Every choice (epochs, stage-1 set, N, w, threshold) is made on validation. Test is for reporting only.
5. Metrics are computed on the true class distribution. Main ones: PR-AUC and Recall@K, not ROC-AUC, not F1 at 0.5.
6. Report mean and std over seeds, not the best seed.
7. Never compare random-split numbers with time-split numbers.
8. Results are internal. Make no text, slide, chart or report for the proposal, a presentation or the supervisor, and do not
   change `docs/THESIS_METHOD_FA.md`. Results go only into `docs/RESULTS.md` and `results_history/`.
9. 2022-09-07 to 09-10 of LI-Small and HI-Small were seen many times: every new result on them is exploratory and
   chooses nothing. Choices use validation only.
10. With 4 test days never write "confirmed"; write "seen on 4 of 4 days".
11. Do not start the synthetic-data part until the owner says so.
12. Pattern types of the dataset (fan-out, cycle, ...) are for analysis only, never a feature.
13. Ask the owner before any run on LI-Medium, before deleting data or results, and before changing the main model structure.

## Module map (`aml_v3/`)
| File | Role |
| --- | --- |
| `config.py` | all settings |
| `data_features.py` | one chronological pass over all rows, 28 tabular features, feature cache, time split |
| `tabular_models.py` | A: XGBoost, 150 fixed trees |
| `sequence_models.py` | B: 1D-CNN-LSTM on the source account's last 16 transactions; H: B's encoder + tabular sub-network |
| `graph_features.py` | G: SIGN-style precomputed 1-2 hop statistics, 2- and 3-cycle counts |
| `graph_model.py` | G: MLP on those features |
| `evaluation.py` | ranks, metrics, fusion, cascade, validation grid |
| `protocol.py` | final protocol: rolling one-day tests, daily graph review, paired statistics |
| `graph_ablation.py` | branch G with the whole day, earlier transactions only, or no graph |
| `rivals.py` | track A: XGBoost with end-of-day columns against the cascade |
| `candidate_graph.py`, `latency.py` | track B: graph for candidates only; response time of one transaction |
| `pattern_analysis.py`, `no_format.py` | track C: recall by pattern, format, amount; training without the payment format |
| `sensitivity.py` | track E: graph window, sequence length, candidate share, on validation days only |
| `features_lowmem.py`, `day_counts.py` | track D: low-memory features and daily counts for LI-Medium |
| `run_v3.py` | cached stages, selection on validation, final report |

Cascade score of the top-N stage-1 candidates: `1 + (1-w)*q1 + w*qG`; all others keep `q1`.

## Traps
- **Sparse last days.** After 2022-09-10 LI-Small has 223 rows, 60% laundering, all in the test set. They raise A+B
  PR-AUC from about 0.17 to 0.24. See `docs/DATA_TAIL_FINDING.md`; the reporting rule is an open decision.
- **Cache key.** The artifact folder name holds a hash of every setting in `config.py` except `NOT_IN_CACHE_KEY`.
  Code changes are NOT in the hash: after editing model or feature code, use `FORCE_RERUN_STAGES` or a new `ARTIFACT_DIR`
  (and a new `FEATURE_VERSION` for feature code).
- **pandas 3.** Timestamps used to come out 1000x too small with no error, which broke all time features.
  Fixed in `aml_v3/data_features.py` in this package; the copies in `legacy/` still have the bug.
- **Account identity** is bank code + account number, not the account number alone.
- `'id' in column_name` also matches "Amount P**aid**". The legacy scripts dropped that column this way.
- `groupby().rolling()` returns rows in group order. Assigning `.to_numpy()` back scrambles them (legacy scripts).
- `val` and `test` graph feature files are about 1 GB each; keep them memory-mapped.
- `PREVIOUS` in `run_v3.py` holds LI-Small, 70/15/15 results. It is meaningless for another split or dataset.

## Next work
Current tracks A-E and their decision rules: `docs/EXPERIMENT_PLAN.md`. Older list in `docs/NEXT_STEPS.md`. Path so far in `docs/DEVELOPMENT_HISTORY.md`.
Thesis method text (Persian, the specification) in `docs/THESIS_METHOD_FA.md`.
