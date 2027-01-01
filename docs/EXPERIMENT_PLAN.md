# Experiment plan, tracks A to E (written before any result of these tracks was seen)

## Rules for every track
- Same protocol as `RESULTS.md` A2 and A6 unless stated: LI-Small and HI-Small, test days 2022-09-07 to 09-10, the day before
  is validation, all earlier days are training, 10 seeds, same 300,000 legitimate training rows.
- These test days were already seen many times. **Every result on them is exploratory.** They choose nothing.
- The validation days of the four windows are 09-06 to 09-09, so three of them were also test days of another window.
  Only 09-06 was never a test day. Tuning inside a window (weights, share) still uses that window's validation day. A change
  of the *default design* is not made from tracks A-E at all: it is proposed to the owner, to be judged on new data.
- Wording: with 4 days write "seen on 4 of 4 days", never "confirmed".
- Every table: mean +/- std over seeds, difference with a 95% interval (bootstrap over days) and days better. The two
  datasets are reported separately and never averaged.
- Number of comparisons is large. Only the **primary** comparison of each track carries weight; the rest describes.
- Heavy training runs one at a time and can be resumed. Queue: checks, A, B, C, E. D prepares only.

## Track A: simple rivals. Is the second stage needed?
| Model | Inputs | Knows the rest of the day? |
| --- | --- | --- |
| A, B, H, Stage 1 | 28 features / last 16 transactions | no |
| A_stats | 28 features + `stats` columns (full-day statistics of both accounts) | yes |
| A_graph | 28 features + all graph columns | yes |
| A_stats+B, A_graph+B | rank average, equal weights | yes |
| Cascade stats, Cascade day | stage 1, then G on the candidates | only the second stage |

A_stats and A_graph: the XGBoost of branch A with the same fixed 150 trees and settings, no tuning.
- Primary metric: PR-AUC. Also Recall@500, 1000, 5000, training time and time to score one day (features included).
- **Primary comparisons** (same information on both sides): A_stats - Cascade stats; A_graph - Cascade day.
- Secondary: A_stats+B - Cascade stats; A_graph+B - Cascade day; all four rivals - Stage 1.
- Decision rule, per dataset, d = rival - cascade in PR-AUC:
  - interval of d above 0: the rival is better;
  - interval inside +/-0.02: the same level;
  - interval below 0 and not inside +/-0.02: the cascade is better;
  - anything else: not decided.
- **Stop and ask the owner** if any rival is "better" or "the same level" in any dataset, or if its mean d is >= 0 in both.
  Then the model training of the later tracks (C and E) waits for the answer.

## Track B: real cost of the cascade. Where does limiting the graph to candidates save anything?
- A version that computes statistics and graph features only for the accounts of the candidates and the neighbours they need.
  First condition: its output is bit-for-bit the output of `graph_features.py` for the same rows (automatic test).
- Time (median of repeated runs, one thread) and peak memory for a share of 0.2, 0.5, 1, 2 and 100%; window of 1, 3, 7 days and a
  growing number of transactions. Candidates are the real stage-1 candidates, not random rows.
- Primary number: time ratio full / candidates-only at the 2% share, 3-day window, all features. It includes the time to find
  the edges of the candidates. Also reported in seconds per day.
- Decision rule: "saves" only if the ratio is at least 2 **and** at least 10 seconds per day are saved at the measured size;
  a ratio >= 2 with fewer seconds is "a saving without practical value at this size". Extrapolation is marked as such.
- Full response time of one transaction in stage 1: update of account state, 28 features, sequence, A+B and A+B+H, one
  transaction at a time, one thread. Report median, p95, p99. Target: p99 <= 10 ms. Online features must equal the batch features.

## Track C: what does the graph find?
- Pattern types come from the dataset's Patterns file, matched to transactions. **Analysis only, never a model input.**
  Laundering rows without a pattern are reported as "no pattern". The match rate is reported first.
- Saved scores only: Recall@1000 per day of Stage 1, Cascade stats, Cascade day by pattern type, payment format and amount
  (quartiles of the laundering amounts of the training days). The top 1000 is that of the whole day, not one per group.
- Primary comparison: Cascade day - Stage 1 in Recall@1000 per pattern type. A group needs at least 30 laundering rows over the
  4 days; smaller groups are shown but not interpreted. This describes; with many groups, no group difference is a finding by itself.
- Payment format: (a) baseline that scores each transaction only by the laundering rate of its payment format in the training
  rows; (b) every branch trained again without payment format in any input (tabular, sequence and graph), 3 seeds (42, 100, 255),
  compared with the same 3 seeds of the normal run.
- Primary number: PR-AUC without the format divided by PR-AUC with it, for Stage 1 and Cascade day.
  Below 0.5: "depends mostly on the payment format". Above 0.8: "depends little". Between: "depends partly".

## Track D: preparation of LI-Medium. Nothing is trained and no score is computed
- Estimate memory, disk and time for about 31 million transactions; build the features with limited memory.
  Condition: on LI-Small the output equals the current one exactly (every column).
- Look only at the number of transactions and laundering transactions per day, to find the abnormal last days.
- Draft of the final test in `LI_MEDIUM_PLAN.md`: one primary comparison, one primary metric, days and seeds. It is a draft until
  the owner approves it. No run on LI-Medium before that.

## Track E: sensitivity, validation days only
- One factor at a time, others at their default: graph window 1, **3**, 7 days; sequence length 8, **16**, 32; maximum candidate
  share 0.2, 0.5, 1, **2**, 5, 10%. Seeds 42, 100, 255. Test scores are not computed or printed.
- Metric: validation PR-AUC (and Recall@1000) of the cascade; per validation day, with 09-06 shown separately.
- The data starts on 09-01, so a 7-day window is never full for these days. It is reported as "up to 7 days".
- The main cap stays 2%. Larger shares only show the trend. Nothing is changed because of E; a factor is called
  "sensitive" if the best and the default differ by more than 0.02 on average and in the same direction on all 4 days.
- The cascade weight is chosen on the same validation day that is reported, so the levels are slightly optimistic for all settings.

## Merging
One branch per track. A branch is merged only after `tests/run_checks.py` passes and after a review for test-day choices and leakage.
Numbers in `RESULTS.md` are computed again from the CSV files in `results_history/`.
