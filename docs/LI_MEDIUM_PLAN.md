# LI-Medium: plan of the final test. DRAFT, needs the owner's approval

Nothing was trained or scored on LI-Medium. Only the transactions and laundering transactions per day were looked at.

## 1. Test days: the rule (commit `e0d1c85`, written before any count of LI-Medium was seen and not changed afterwards)
Mon-Fri and Sat-Sun are compared separately.
1. A day is *normal* if it has at least 25% of the transactions of the largest day of its type, and its laundering share is at
   most 5 times the share of the whole file.
2. Test days = all days where the day and the day before (validation) are normal and at least 7 normal days lie before the
   validation day, so that training has seen every weekday once.
3. If this gives fewer than 6 test days, rule 2 uses 5 training days, as on LI-Small and HI-Small.

**What the counts give** (`results_history/21_li_medium_day_counts.csv`): 31,251,483 transactions, 16,041 laundering (0.051%), 2.98 GB.
- Normal: 09-01 to 09-16. Abnormal tail: 09-17 to 09-27, 1,370 rows, 771 laundering (56%). The tail is never used.
- **Test days: 2022-09-09 to 09-16, 8 days** (6 weekdays, 2 weekend days). Validation: the day before. Training: all earlier days.
- Each test day has 0.8-3.0 million rows and 882-1,158 laundering rows, about 3 times as many as on LI-Small.
- Unusual but normal by the rule: 09-01 (4.4 M) is the largest day; 09-16 (3.0 M) is 15% larger than the Friday before.

## 2. The test
- **Primary comparison (proposal): Cascade `stats` - Stage 1. Primary metric: PR-AUC**, mean over the 10 seeds, then over the 8 days.
- This tests an end-of-day review. Stage 1 does not know the rest of the day, so a gain is partly a gain of information.
- **Alternative, if track A shows that a single XGBoost with the same end-of-day statistics is as good: Cascade `stats` - A_stats.**
  Both know the whole day, so this asks whether two stages are needed. The owner picks one before the run, not after.
- Seeds: the 10 of `PROTOCOL_SEEDS`. Interval: 95%, bootstrap over days (`protocol.compare`).

| Result of the primary comparison | Reading |
| --- | --- |
| Interval above 0, mean at least 0.02, better on at least 7 of 8 days | supports the method |
| Upper end of the interval at or below 0.02 (also every negative interval) | **counts against the method**: no gain of useful size |
| Anything else | not decided, and written like that |

- Secondary, descriptive only: Recall@500/1000/5000 per day, precision at fixed recall, A+B - A, A+B - B, A_stats - Stage 1, time.
- Limits: 8 neighbouring days share most of their training data, so the interval is somewhat too narrow. The simulator is the same.

## 3. Frozen before the run
Code commit, features, network sizes, 150 trees, graph window of 3 days, grids for share and weight, `EQUIVALENCE_MARGIN`, the days and
the seeds. Choices inside a window use its validation day only. One run; a crash is resumed, never restarted with other settings. All
results are reported. `LEGIT_TRAIN_SAMPLE` stays 300,000: it keeps the method the same, but it is a smaller part of the legitimate training rows (1-2%) than on LI-Small.

## 4. Resources (15 GB RAM, about 20 GB free disk, 4 cores, 2 hours per process)
Measured on a made-up file of 31.1 M rows and 2.1 M accounts (copies of LI-Small), or calculated from array sizes (marked c).
| Step | Need | Fits? | Smallest fix (not done yet) |
| --- | --- | --- | --- |
| `build_features` | 25 GB RAM (c; 5.5 GB on LI-Small) | **no** | done: `features_lowmem.py`, 3.4 GB, 190 s, 4.5 GB disk |
| `protocol.prepare`: tables | 11-13 GB RAM (c) | **too tight** | read the columns with `open_features`, one at a time |
| Graph of one day | 9.3 GB RAM, 20-40 s per day | yes, alone | none |
| `graph_<d>.npy`, all 494 columns, 16.6 M rows | 16.4 GB disk (c) | **no** | save only the 164 `stats` columns: 5.5 GB (c) |
| Other files: shared arrays 5.5 GB, scores 5-7 GB (c) | 16-18 GB with `stats`, plus 4.5 GB features | **too tight** | delete the feature folder after `prepare` (rebuilt in 3 min) |
| Jobs with 4 workers | 6 GB peak per worker while the sequences are built | **no** | 2 workers; or build the sequence arrays once and share them on disk |
| Training, 80 jobs of 20-25 min | about 15 h with 2 workers (c) | **no, 8 or more sessions** | already resumable; a cut loses at most the 2 running jobs |
| A_stats, 80 runs | about 1-2 min each; validation + test as one matrix 3.7 GB (c) | yes, 2 workers | read the scored rows in chunks |
| Report | 3-4 GB, about 0.5 h per graph version (c) | yes for 1-3 versions | save the scores of each finished day |
| `past` graph (not needed here) | 9 GB and about 25 min per day (c) | **no** in parallel | leave it out |
| Cascade `day` (not planned) | 16.4 GB disk | **no** | keep the graph files of two days at a time |

## 5. Open decisions for the owner
1. Primary comparison: Stage 1 or A_stats as the opponent (wait for track A).
2. 10 seeds (about 15 h) or 5 (about 8 h). Proposal: 10.
3. Leave out Cascade `day` and `past`. Proposal: yes.
4. Allow the fixes of section 4; each must first give unchanged results on LI-Small.
5. Permission to build the features of LI-Medium and to start the run.
