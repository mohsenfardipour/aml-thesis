# Recorded results (LI-Small; HI-Small in A6)

Data: 6,924,049 transactions, 705,907 accounts, 3,565 laundering (1 in 1,942).
Raw logs: `results_history/`.

## A. Time split 70/15/15 (current protocol)
Test: 1,038,608 transactions, 751 laundering (0.072%).

| Model | PR-AUC | Recall@1000 | Source |
| --- | --- | --- | --- |
| Heavy: Tier 1 (RF + AdaBoost) | 0.0965 | 0.152 | 05 |
| Heavy: Tier 2 stacking | 0.0593 | 0.134 | 05 |
| Heavy: A with graph embeddings | 0.1624 | 0.221 | 05 |
| Heavy: B | 0.2202 | 0.290 | 05 |
| Heavy: A+B | 0.2300 | 0.277 | 05 |
| Light v1, run 1: A+B | 0.2531 | 0.301 | 06 |
| Light v1, run 2: A+B | 0.2309 | 0.293 | 07 |
| Light v2, 5 seeds, early-stopped trees: A+B | 0.2107 +/- 0.0471 | 0.258 | 08 |
| **Light v2, 5 seeds, 150 trees: A** | **0.1868 +/- 0.0062** | - | 09 |
| **Light v2, 5 seeds, 150 trees: B** | **0.2009 +/- 0.0236** | - | 09 |
| **Light v2, 5 seeds, 150 trees: A+B** | **0.2355 +/- 0.0090** | **0.2855 +/- 0.0040** | 09 |
| v3: H, G, cascade | see the next table | | 10 |

Reference line for any new work: A+B, 0.2355 +/- 0.0090; F1 at FPR 0.1% = 0.2159 +/- 0.0071.
Do not quote 0.2531: it is one lucky seed.
Latency about 1 ms per transaction and model. First v2 run 35 min for 5 seeds; light v1 6.5 min for one seed.

### First v3 run on real data (log 10, 3 seeds, 2026-12-24, 13 min on 4 CPU cores)
PR-AUC, mean +/- std over seeds. "To 09-10" leaves out the 223 sparse last rows (`DATA_TAIL_FINDING.md`).

| Model | All test rows | Test rows to 09-10 |
| --- | --- | --- |
| A | 0.1815 +/- 0.0116 | 0.1218 +/- 0.0108 |
| B | 0.2048 +/- 0.0285 | 0.1083 +/- 0.0186 |
| H | 0.2433 +/- 0.0185 | 0.1365 +/- 0.0070 |
| G | 0.2435 +/- 0.0154 | 0.1383 +/- 0.0151 |
| Stage 1 (A+B) | 0.2487 +/- 0.0132 | 0.1684 +/- 0.0087 |
| Cascade (N=5000, w=0.75) | 0.2727 +/- 0.0094 | 0.1736 +/- 0.0035 |

- Validation chose A+B, not A+B+H (0.1537 vs 0.1534): H is the best single stage-1 model but adds nothing to A+B.
- All rows: the cascade beats stage 1 in 3 of 3 seeds (+0.024 on average).
- Rows to 09-10: +0.005 on average, 2 of 3 seeds, and Recall@1000 of the seed ensemble falls (0.238 to 0.229).
  Hypothesis 2 is therefore **still open**. Three seeds and one split are too few for a test.
- Only 50.6% of test laundering is inside the 5,000 candidates; the cascade cannot recover the rest.

## A2. Rolling-origin protocol (log 11, 4 test days x 10 seeds, 88 min on 4 CPU cores)
Test days 2022-09-07 to 09-10; validation = the day before; training = all earlier days. The graph review runs once per
day and sees the last 3 days. The sparse last days are never tested. These are one-day scores: do not compare them with
section A.

Mean over the 4 days, +/- std over seeds:

| Model | PR-AUC | Recall@500 per day | Recall@1000 per day | Recall@5000 per day | F1 at FPR 0.1% |
| --- | --- | --- | --- | --- | --- |
| A | 0.1334 +/- 0.0019 | 0.196 | 0.272 | 0.504 | 0.151 |
| B | 0.1171 +/- 0.0067 | 0.182 | 0.242 | 0.457 | 0.134 |
| H | 0.1382 +/- 0.0101 | 0.202 | 0.270 | 0.511 | 0.151 |
| G | 0.1659 +/- 0.0052 | 0.226 | 0.284 | 0.527 | 0.158 |
| A+B | 0.1499 +/- 0.0034 | 0.205 | 0.291 | 0.525 | 0.159 |
| Stage 1 (set chosen per day) | 0.1506 +/- 0.0034 | 0.205 | 0.293 | 0.525 | 0.158 |
| **Cascade** | **0.1808 +/- 0.0029** | 0.225 | 0.301 | 0.524 | 0.167 |
| Fusion (G on every row) | 0.1835 +/- 0.0030 | 0.228 | 0.306 | 0.547 | 0.169 |

Paired differences (interval: bootstrap over days):

| Comparison | PR-AUC | Days better | Recall@1000 | Days better |
| --- | --- | --- | --- | --- |
| A+B - A | +0.017 [-0.002, 0.042] | 3/4 | +0.019 [0.005, 0.041] | 4/4 |
| A+B - B | +0.033 [0.009, 0.073] | 4/4 | +0.049 [0.038, 0.061] | 4/4 |
| A+B+H - A+B | +0.004 [-0.002, 0.009], equivalent | 3/4 | +0.003, equivalent | 3/4 |
| Cascade - Stage 1 | **+0.030 [0.024, 0.036]** | 4/4 (40/40 pairs) | +0.008 [-0.006, 0.023] | 3/4 |
| Fusion - Cascade | +0.003 [0.000, 0.007], equivalent | 4/4 | +0.005, equivalent | 1/4 |

What this says about the hypotheses:
- **H1 (A+B beats each view): supported against B; against A only for Recall@1000.** The PR-AUC interval against A
  includes 0, and on 09-09 A alone was better because B was weak that day (0.065).
- **H2 (graph review helps): supported for PR-AUC, not for Recall@1000.** The gain is in the order at the very top of
  the list. At 5,000 alerts per day there is no gain. On 09-10 Recall@1000 went down (0.355 to 0.343).
- H still adds nothing useful to A+B.

Limits to state in the thesis:
- Only 4 test days, so the interval is rough. The seeds of one day share the same data, so the Wilcoxon p-values
  are too optimistic; the interval and "days better" are the main evidence.
- **Validation chose the largest candidate share (2%) on all 4 days**, the edge of the grid. A larger share may be better.
- **The candidates save almost no time with this light G.** Account statistics take 3-4 s per day whatever is scored;
  scoring every row adds only 1.5-4.7 s. The cost argument for the cascade is therefore weak.
- **G sees later transactions of the same day; stage 1 does not.** The next section shows that the gain depends on this.

## A3. Graph ablation (log 13, `graph_ablation.py`, same 4 days x 10 seeds)
`day` = graph of the whole day (A2). `past` = graph of the 3 days before each 15-minute block, earlier transactions only.
`none` = the same network on the tabular features, no graph.

| | day | past | none |
| --- | --- | --- | --- |
| G alone, PR-AUC | 0.1659 +/- 0.0052 | 0.1009 +/- 0.0070 | 0.0847 +/- 0.0090 |
| Cascade, PR-AUC (stage 1: 0.1506) | 0.1808 +/- 0.0029 | 0.1496 +/- 0.0024 | 0.1506 +/- 0.0034 |
| Cascade - Stage 1, interval | +0.030 [0.024, 0.036] | -0.001 [-0.002, 0.000] | 0.000 |
| Days better | 4/4 | 1/4 | no change |
| Days where validation gave the graph weight 0 | 0/4 | 2/4 | 4/4 |

- **With earlier transactions only, the graph adds nothing to stage 1.** The whole gain needs the rest of the day.
- The gain is not just "one more model": validation always gave the network without a graph weight 0.
- On LI-Small, hypothesis 2 therefore holds only for an **end-of-day batch review**, where the later transactions really are known.
  It must not be presented as real-time detection, and part of the gain over stage 1 is a difference in information.
- G `past` was better than G `none` on 3 of 4 days (+0.016 [-0.005, 0.035]): a weak, uncertain graph signal.
- Limits: `past` also misses the transactions of the same 15 minutes and the scored transaction itself, so it is a little
  too strict. Section A4 asks whether `day` needs the graph structure.
- F1 at the FPR budget differs slightly for a cascade with w = 0, because the cascade caps the alerts at its share of the day.

## A4. Structure ablation of the end-of-day review (log 14, `graph_ablation.py --structure`, 4 days x 10 seeds)
`stats` = full-day statistics of the two accounts only (hop 1, with distinct counterparties). `cycles` = stats + 2- and
3-cycles. `hop2` = stats + neighbour averages. `day` = everything.

| | stats | cycles | hop2 | day |
| --- | --- | --- | --- | --- |
| G alone, validation PR-AUC | **0.1904** | 0.1891 | 0.1881 | 0.1826 |
| G alone, PR-AUC | 0.1701 +/- 0.0079 | 0.1695 +/- 0.0065 | 0.1657 +/- 0.0059 | 0.1659 +/- 0.0052 |
| G alone, Recall@1000 | 0.299 | 0.306 | 0.280 | 0.284 |
| Cascade, PR-AUC | 0.1786 +/- 0.0072 | 0.1776 +/- 0.0049 | 0.1730 +/- 0.0049 | 0.1808 +/- 0.0029 |
| Cascade, Recall@1000 | 0.303 | 0.306 | 0.292 | 0.301 |
| Cascade - Stage 1, PR-AUC | +0.028 [-0.002, 0.045], 3/4 days | +0.027 [0.000, 0.044], 3/4 | +0.022 [-0.001, 0.037], 3/4 | +0.030 [0.024, 0.036], 4/4 |

- **No sign that these graph structure features help.** G alone with `day` minus `stats`: -0.004 [-0.013, 0.008], inside the
  equivalence margin. The end-of-day gain comes mostly from knowing the full-day behaviour of the two accounts.
- The neighbour averages lower Recall@1000 of G on 4 of 4 days (-0.018 [-0.022, -0.015]). Cycles raise it a little
  (+0.008 [0.001, 0.014], 3 of 4 days).
- For the cascade it is less certain: `day` minus `stats` is +0.002 [-0.013, 0.028]. On 09-09 the `stats` cascade fell below
  stage 1 (0.135 against 0.153), because validation gave G all the weight and that day's G was weak. `day` was steadier.
- This is about our precomputed features and an MLP on LI-Small. It does not show that a trained GNN (GIN, PNA) cannot help.

## A5. Precision at fixed recall (LI-Small, 10 seeds)
The measure of Johannessen & Jullum. Precision (%) of the shortest alert list that finds 1, 5, 10 or 50% of the laundering.
Per-seed values: `results_history/11_*`, `13_*`, `14_*` and `15_*`.

| Daily protocol, mean over 4 days | 1% | 5% | 10% | 50% |
| --- | --- | --- | --- | --- |
| A | 100.0 +/- 0.0 | 83.3 +/- 5.1 | 46.2 +/- 3.4 | 3.6 +/- 0.1 |
| B | 78.2 +/- 9.6 | 66.8 +/- 4.3 | 51.8 +/- 6.3 | 2.7 +/- 0.3 |
| A+B | 98.0 +/- 2.6 | 95.1 +/- 2.6 | 53.8 +/- 5.2 | 4.3 +/- 0.2 |
| Stage 1 | 98.0 +/- 2.6 | 94.6 +/- 2.5 | 56.3 +/- 6.3 | 4.3 +/- 0.2 |
| Cascade `day` | 97.2 +/- 3.9 | 94.2 +/- 1.8 | **87.3 +/- 2.2** | 4.5 +/- 0.3 |
| Cascade `stats` | 91.7 +/- 5.0 | 85.9 +/- 3.3 | 77.9 +/- 3.8 | 4.9 +/- 0.3 |
| Cascade `past` | 98.5 +/- 2.4 | 94.6 +/- 2.4 | 56.8 +/- 5.2 | 4.2 +/- 0.2 |

| 60/20/20 split, all rows (rows to 09-10) | 1% | 5% | 10% | 50% |
| --- | --- | --- | --- | --- |
| A | 100.0 (95.6) | 70.0 (42.9) | 41.9 (25.9) | 4.8 (3.4) |
| B | 84.0 (69.2) | 75.2 (54.2) | 64.0 (31.2) | 3.0 (1.7) |
| A+B | 100.0 (100.0) | 97.3 (93.4) | 89.1 (46.0) | 5.9 (3.8) |

- The gain of the review is clearest at 10% recall: 56% to 87%.
- The full graph has a higher mean than account statistics alone (87% against 78% at 10% recall, 94% against 86% at 5%), but
  this is **not certain**: it was better on only 2 of 4 days at 10% recall, and most of the gap comes from 09-09
  (+9.4 points [-2.9, 23.2]). HI-Small does not repeat it (A6).
- A day has only 301-402 laundering rows: 1% recall is 4 or 5 transactions, so that column is very noisy.
- Not a contest with Johannessen & Jullum: they classify customers of a real bank, we classify simulated transactions.
  Their full table still has to be copied from the paper; the thesis text quotes 84% at 1% recall for one variant.

## A6. HI-Small (log 16, plan fixed beforehand in `HI_SMALL_PLAN.md`)
Same settings, days and seeds as A2-A5; models trained again on HI-Small. 442-539 laundering rows per test day.
With 4 test days nothing here counts as confirmed; the table says on how many days an effect was seen.
The runs were stopped by a 2-hour limit of the machine and resumed from saved jobs; no setting changed.

| Mean over 4 days, +/- std over seeds | PR-AUC | Recall@1000 per day | Precision at recall 1% | 5% | 10% | 50% |
| --- | --- | --- | --- | --- | --- | --- |
| A | 0.4228 +/- 0.0035 | 0.491 | 100.0 | 98.0 | 96.2 | 24.2 |
| B | 0.4178 +/- 0.0107 | 0.502 | 93.5 | 91.7 | 89.5 | 26.7 |
| A+B | 0.4475 +/- 0.0050 | 0.524 | 99.6 | 96.8 | 95.8 | 29.8 |
| Stage 1 (A+B+H on every day) | 0.4636 +/- 0.0050 | 0.537 | 100.0 | 97.5 | 95.7 | 33.1 |
| **Cascade `stats` (main candidate)** | 0.5025 +/- 0.0044 | 0.566 | 97.1 | 95.4 | 94.5 | 49.8 |
| Cascade `day` | 0.5111 +/- 0.0044 | 0.574 | 96.4 | 93.1 | 93.0 | 60.1 |
| Cascade `past` | 0.4823 +/- 0.0043 | 0.546 | 99.2 | 96.1 | 95.4 | 40.5 |
| Cascade `none` | 0.4636 +/- 0.0050 | 0.537 | 100.0 | 97.5 | 95.6 | 33.1 |
| G `day` alone | 0.5106 +/- 0.0056 | 0.586 | 94.9 | 91.4 | 90.9 | 64.1 |
| G `stats` alone | 0.4938 +/- 0.0067 | 0.567 | 96.4 | 93.4 | 91.6 | 55.8 |

| Planned comparison, PR-AUC | HI-Small | Days better | LI-Small | Result on HI-Small |
| --- | --- | --- | --- | --- |
| 1. Cascade `stats` - Stage 1 | +0.039 [0.028, 0.050] | 4/4 | +0.028 [-0.002, 0.045] | seen on 4 of 4 days |
| 2. Cascade `day` - Stage 1 | +0.048 [0.030, 0.057] | 4/4 | +0.030 [0.024, 0.036] | seen on 4 of 4 days |
| 2. Cascade `day` - Cascade `stats` | +0.009 [-0.002, 0.021] | 3/4 | +0.002 [-0.013, 0.028] | not certain |
| 3. A+B - A | +0.025 [0.015, 0.032] | 4/4 | +0.017 [-0.002, 0.042] | seen on 4 of 4 days |
| 3. A+B - B | +0.030 [0.014, 0.053] | 4/4 | +0.033 [0.009, 0.073] | seen on 4 of 4 days |
| 4. Cascade `past` - Stage 1 | +0.019 [0.005, 0.034] | 4/4 | -0.001 [-0.002, 0.000] | seen on 4 of 4 days, unlike LI-Small |
| 4. Cascade `none` - Stage 1 | 0.000 (graph weight 0 on 4/4 days) | - | 0.000 | no gain |

- The end-of-day review also improves Recall@1000: `stats` +0.029 [0.020, 0.035], `day` +0.038 [0.025, 0.049], both 4/4 days.
  On LI-Small this gain was not certain.
- **Earlier transactions alone give part of the gain here** (0.019 of 0.048). The rest, `day` - `past` = +0.029
  [0.013, 0.044], needs the later transactions of the day. The A3 conclusion "nothing without the rest of the day" holds
  for LI-Small only. `past` was scored in a batch; a live system using it has not been built or timed.
- **Graph structure is not settled.** The cascades do not differ with certainty, but G alone is better with all features than
  with statistics only: +0.017 [0.006, 0.026], 4/4 days. The neighbour averages carry this (`hop2` - `stats` +0.015
  [0.003, 0.024]); cycles add nothing to PR-AUC (-0.001, equivalent). On LI-Small the same difference was -0.004.
- H adds +0.016 [0.013, 0.020] to A+B on 4/4 days, a small gain that still lies inside the 0.02 equivalence margin.
- Validation again chose the largest candidate share (2%) on 3 of 4 days for `day` and 4 of 4 for `stats`.

**At 5,000 alerts per day the cascade is worse than stage 1 on HI-Small** (log 17, `analysis/recall5000_check.py`, looked at after
the results). Recall@5000 of Cascade `day` - Stage 1: -0.016 [-0.025, -0.006], lower on 3 days and equal on 09-10.

| HI-Small, share of the day's laundering | 09-07 | 09-08 | 09-09 | 09-10 |
| --- | --- | --- | --- | --- |
| Candidates of the cascade | 9,655 | 9,655 | 13,089 | 2,083 |
| Recall@5000, stage 1 | 0.716 | 0.744 | 0.693 | 0.814 |
| Recall@5000, cascade | 0.694 | 0.732 | 0.665 | 0.814 |
| Found by stage 1, pushed out by the cascade | 0.047 | 0.053 | 0.052 | 0.000 |
| New in the cascade | 0.025 | 0.041 | 0.023 | 0.000 |
| In the top 5,000 of G, but not a candidate | 0.051 | 0.040 | 0.044 | 0.190 |

- Where it comes from: on 3 days the list of candidates is longer than 5,000, so G re-orders the places around the cut. There it pushes
  out more laundering than it brings in. On 09-10 only 2,083 rows were candidates, so the 5,000 alerts hold the same rows.
- G alone finds as much as stage 1 (0.742 both), but 0.081 of the laundering it finds lies outside the candidates, where the cascade
  cannot use it. Fusion, which scores every row, has 0.751.
- The weight of G was chosen by PR-AUC, which looks mostly at the top of the list. A smaller weight loses less (0.25: 0.735, chosen: 0.726,
  stage 1: 0.742), but no weight above 0 removes the loss. This only shows the trend; the weight is not changed because of it.
- LI-Small: -0.002 [-0.010, 0.008], no clear difference.
- So the gain of the review depends on the budget: 500-1,000 alerts per day yes, 5,000 no.

Precision at fixed recall, difference in points with an interval over days (looked at after the results, not in the plan):

| Comparison | Data | 1% | 5% | 10% | 50% |
| --- | --- | --- | --- | --- | --- |
| Cascade `day` - Stage 1 | HI | -3.6 [-5.7, -1.5] | -4.5 [-6.8, -1.3] | -2.7 [-3.7, -1.5] | **+27.0 [18.3, 33.7]** |
| Cascade `day` - Stage 1 | LI | -0.8 [-2.7, 1.0] | -0.4 [-1.7, 1.5] | **+31.1 [17.7, 41.5]** | +0.2 [-0.3, 0.7] |
| Cascade `day` - Cascade `stats` | HI | -0.7 [-2.3, 0.9] | -2.3 [-4.4, 0.3] | -1.5 [-3.3, 0.5] | +10.3 [6.3, 14.9] |
| Cascade `day` - Cascade `stats` | LI | +5.5 [-3.0, 15.7] | +8.3 [0.7, 20.2] | +9.4 [-2.9, 23.2] | -0.4 [-0.7, -0.1] |

- The review does not improve the very top of the list, where stage 1 is already precise; on HI-Small it costs 3-5 points
  there. The gain comes further down: around 10% recall on LI-Small, around 50% on HI-Small.
- Limits: 4 days, one simulator. PR-AUC levels of LI and HI must not be compared, because the laundering rates differ.

## A7. Simple rivals of the cascade (log 18, track A, `rivals.py`, 4 days x 10 seeds)
**Exploratory**: these 4 days were seen many times, and nothing is chosen from them. Question: is the second stage needed, or
is one XGBoost with the end-of-day columns enough? Rule fixed beforehand in `EXPERIMENT_PLAN.md`; d = rival - cascade.

`A_stats` / `A_graph` = XGBoost of branch A on the 28 features plus the account statistics / all graph columns. `+B` = rank
average with B. All four rivals and the second stage of the cascade know the **whole day**; A, B and Stage 1 do not.

| Mean over days, +/- std over seeds | LI PR-AUC | LI Recall@1000 | LI Recall@5000 | HI PR-AUC | HI Recall@1000 | HI Recall@5000 |
| --- | --- | --- | --- | --- | --- | --- |
| Stage 1 | 0.151 +/- 0.003 | 0.293 | 0.525 | 0.464 +/- 0.005 | 0.537 | 0.742 |
| A_stats | 0.137 +/- 0.003 | 0.283 | 0.535 | 0.499 +/- 0.002 | 0.568 | 0.771 |
| A_graph | 0.132 +/- 0.005 | 0.283 | 0.549 | 0.517 +/- 0.002 | 0.581 | 0.771 |
| A_stats+B | 0.154 +/- 0.005 | 0.297 | 0.541 | 0.489 +/- 0.005 | 0.549 | 0.755 |
| A_graph+B | 0.156 +/- 0.005 | 0.297 | 0.548 | 0.493 +/- 0.004 | 0.552 | 0.752 |
| Cascade stats | 0.179 +/- 0.007 | 0.303 | 0.534 | 0.503 +/- 0.004 | 0.566 | 0.735 |
| Cascade day | 0.181 +/- 0.003 | 0.301 | 0.524 | 0.511 +/- 0.004 | 0.574 | 0.727 |

| d in PR-AUC [95% interval], rival better on | LI-Small | By the rule | HI-Small | By the rule |
| --- | --- | --- | --- | --- |
| A_stats - Cascade stats (primary) | -0.042 [-0.079, +0.013], 1/4 | not decided | -0.003 [-0.010, +0.008], 1/4 | **same level** |
| A_graph - Cascade day (primary) | -0.048 [-0.076, -0.016], 0/4 | cascade better | +0.005 [-0.011, +0.024], 3/4 | not decided |
| A_stats+B - Cascade stats | -0.025 [-0.047, +0.011], 1/4 | not decided | -0.014 [-0.015, -0.013], 0/4 | same level |
| A_graph+B - Cascade day | -0.024 [-0.034, -0.012], 0/4 | cascade better | -0.018 [-0.028, -0.011], 0/4 | cascade better |

- **The stop rule of the plan fired on HI-Small.** There, one XGBoost with the end-of-day statistics is as good as the cascade,
  which suggests that the HI-Small gain of A6 comes from the end-of-day information, not from having two stages. On LI-Small the two primary
  rivals are not even better than Stage 1 (-0.014 and -0.018, intervals contain 0), and the cascade has the higher mean.
- **Long lists:** at 5,000 alerts `A_graph` finds more than Cascade `day` in both datasets: LI +0.025 [0.004, 0.046] (3 of 4 days),
  HI +0.044 [0.030, 0.058] (4 of 4 days). The cascade only re-ranks its candidates, see the Recall@5000 check in A6.
- Validation days (PR-AUC, mean of 4): LI `A_graph` 0.149, Cascade `day` 0.193; HI 0.512 and 0.517. The cascade is favoured here,
  because its share and weight were chosen on these same days and the rivals have no such choice.
- **Time**, one day, one thread: `A_graph` 14.3 s (LI) and 9.3 s (HI), Cascade `day` 18.5 s and 11.6 s. All of `A_graph` must wait for the
  end of the day; of the cascade only 5.4 s and 3.6 s. Training alone: `A_graph` 76 s (LI) and 72 s (HI); the jobs of the cascade
  took 468 s and 697 s with 4 at a time, which is not the same measurement.
- What a rival cannot do: score in real time. Without the full day it is only branch A.
- Limits: 4 days, so the intervals are rough; rivals not tuned (same fixed 150 trees as A); one simulator.

## A8. Real cost of the cascade (log 19, track B, `candidate_graph.py`, `latency.py`)
Question: does building the graph only for the 2% candidates save anything? The candidates-only features are bit for bit those of
`graph_features.py` on all 4 days of both datasets (`19_candidate_equality_*`). 3-day window, one thread, median of repeats, mean of 4 days.

| One day, graph features | LI seconds | LI extra memory | HI seconds | HI extra memory |
| --- | --- | --- | --- | --- |
| All columns, all rows (code of today) | 6.97 | 2.27 GB | 4.62 | 1.71 GB |
| All columns, whole graph, only candidate rows written | 3.49 | 2.26 GB | 2.39 | 1.71 GB |
| All columns, candidates only | 0.49 | 0.16 GB | 0.35 | 0.11 GB |
| `stats` columns, all rows (code of today) | 3.57 | 1.14 GB | 2.42 | 0.86 GB |
| `stats` columns, candidates only | 0.12 | 0.06 GB | 0.09 | 0.04 GB |

- By the rule of the plan (ratio >= 2 **and** >= 10 s per day) this is **a saving without practical value at this size**, in both
  datasets. All columns: 14.2 times faster but only 6.5 s per day on LI, 13.1 times and 4.3 s on HI. Against the stricter
  baseline (row 2): 7.1 times and 3.0 s, 6.8 times and 2.0 s. Memory falls by more than a factor of 10.
- Even a 2% share needs about 40% of the transactions of the window on 09-09, because busy accounts are shared.
- Growth, one day (09-09) copied 2 and 4 times, so artificial: today's code 9.5, 17.6, 30.4 s on LI; row 2 3.9, 12.5, 18.3 s;
  candidates only 0.7, 2.6, 4.8 s. From about 2-4 times the LI-Small volume the saving passes 10 s per day. HI: 6.6, 13.8, 26.2 s;
  2.9, 5.3, 12.8 s; 0.5, 1.2, 2.4 s. Single days are noisier than the 4-day mean.
- The times do not include stage 1 (see the time table in A7), loading or training.

**Response time of one transaction in stage 1** (5,000 transactions of 09-09, one thread, state update, features, sequence, models):

| | Median | p95 | p99 | Max |
| --- | --- | --- | --- | --- |
| LI, A+B | 0.62 ms | 0.84 | 1.15 | 31.8 |
| LI, A+B+H | 0.86 ms | 1.19 | 1.60 | 32.2 |
| HI, A+B | 0.88 ms | 1.35 | 1.46 | 41.4 |
| HI, A+B+H | 1.27 ms | 1.91 | 2.10 | 42.0 |

The target (p99 <= 10 ms) is met. Online features equal the batch features; scores differ by rounding only (below 1e-5). Not
included: network, disk, database. The state of all accounts must be in memory (1.2 GB for HI, about 1.6 GB for LI).

## A9. What does the graph review find? (log 20, track C, `pattern_analysis.py`, saved scores)
**Exploratory, analysis only.** Every line of the Patterns files was matched to one transaction (LI 1,023, HI 3,209). No pattern: 2,542
of 3,565 laundering rows on LI, 1,968 of 5,177 on HI. Top 1000 of the whole day, 4 days pooled, 10 seeds.

| Cascade `day` - Stage 1, Recall@1000 | LI rows | LI [95% interval], days | HI rows | HI [95% interval], days |
| --- | --- | --- | --- | --- |
| SCATTER-GATHER | 87 | +0.183 [0.141, 0.229], 4/4 | 244 | +0.117 [0.079, 0.160], 4/4 |
| CYCLE | 39 | +0.167 [0.073, 0.269], 4/4 | 121 | +0.087 [0.074, 0.101], 4/4 |
| FAN-OUT | 48 | +0.131 [0.043, 0.231], 4/4 | 129 | +0.081 [0.056, 0.128], 4/4 |
| FAN-IN | 12 | too few | 117 | +0.138 [0.063, 0.219], 4/4 |
| GATHER-SCATTER | 54 | +0.120 [0.036, 0.195], 3/4 | 223 | +0.108 [0.048, 0.162], 4/4 |
| STACK | 64 | +0.141 [0.047, 0.193], 3/4 | 234 | +0.067 [0.034, 0.101], 4/4 |
| RANDOM | 31 | +0.181 [0.020, 0.241], 3/4 | 81 | +0.110 [0.074, 0.142], 4/4 |
| BIPARTITE | 69 | +0.072 [0.030, 0.115], 4/4 | 93 | -0.020 [-0.050, 0.009], 1/4 |
| **no pattern** | 1,034 | **-0.043 [-0.058, -0.027], 0/4** | 750 | **-0.048 [-0.073, -0.026], 0/4** |

- The review finds more laundering that belongs to a pattern and **less** that does not. With a fixed list of 1,000 alerts one
  replaces the other. Cascade `stats` shows mostly the same picture, so this is no proof that graph structure is used. With many
  groups, no single difference is a finding by itself.
- **All patterns are paid by ACH** (one Bitcoin row in each dataset). Nearly the whole top 1000 is ACH, and no model finds any
  laundering by cheque, credit card or cash there: 27% of the laundering of the LI test days and 13% on HI is not ACH.
- By amount (quartiles; currencies not converted): the gain is mainly in Q3 (LI +0.041 [0.002, 0.073], HI +0.084 [0.066, 0.103])
  and on HI also in Q4 (+0.042 [0.034, 0.049]).
- **The payment format alone is a weak ranker:** PR-AUC 0.002-0.006 (LI) and 0.004-0.013 (HI), Recall@1000 at most 0.03,
  although its ROC-AUC is 0.79-0.90. So ROC-AUC flatters here.
- Open: training every branch without the format. Other features still reveal Bitcoin and Reinvestment almost perfectly and ACH
  partly (ROC-AUC 0.79-0.80, `20_no_format_indirect_*`), so that test will be a lower limit of the dependence on the format.

## A10. Sensitivity: share of candidates (log 22, track E, `sensitivity.py --factor share`)
**Validation days only** (09-06 to 09-09), 3 seeds, no default is changed. Largest allowed share, PR-AUC of Cascade `day`:

| | 0.2% | 0.5% | 1% | 2% (default) | 5% | 10% | Best - default | By the rule |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LI | 0.188 | 0.190 | 0.190 | 0.191 | 0.191 | 0.191 | +0.0006 | not sensitive |
| HI | 0.490 | 0.510 | 0.515 | 0.516 | 0.521 | 0.522 | +0.0060 | not sensitive |

- A larger limit contains the smaller shares, so its mean can never be lower here. Levels are too optimistic (early stopping and
  choices on the same day); only differences matter.
- Recall@5000, cascade - Stage 1, on HI: -0.004 [-0.007, -0.001] with up to 2%, +0.015 [0.010, 0.021] with 5%, +0.018 [0.013, 0.025]
  with 10%. This fits the cause found in A6 (2% is too narrow for 5,000 alerts) but does not prove it. LI: no clear effect.
- Open: graph window (1, 3, 7 days) and sequence length (8, 16, 32) need model training.

## B. Random split 80/10/10 (old, optimistic)
Test: 692,405 transactions, 356 laundering. Zone-aware ensemble, log 04.

| Features | ROC-AUC | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| With label history | 0.9718 | 0.2020 | 0.1742 | 0.1870 |
| Without label history | 0.9711 | 0.1027 | 0.1938 | 0.1342 |

Synthetic data quality (lower is better): SMOTE vs zone-aware: nearer to legitimate 25.6% vs 19.4%,
invalid categories 97.8% vs 0%, multi-cluster distance 0.1477 vs 0.1489 (no improvement).

## C. Literature, LI-Small, time split 60/20/20, minority-class F1 (%)
| Model | F1 | Source |
| --- | --- | --- |
| GIN | 7.90 +/- 2.78 | Altman et al. |
| PNA | 16.45 +/- 1.46 | Altman et al. |
| GIN + edge updates | 20.62 +/- 2.41 | Altman et al. |
| GFP + XGBoost | 27.30 +/- 0.33 | Altman et al. |
| Multi-GIN + EU | 26.88 +/- 6.63 | Egressy et al. |
| Multi-PNA | 30.65 +/- 2.00 | Egressy et al. |
| Multi-PNA + EU | 33.07 +/- 2.63 | Egressy et al. |

### Our models on the 60/20/20 split (log 12, 10 seeds, 47 min on 4 CPU cores)
Test: 1,384,810 transactions, 925 laundering. Single-seed mean +/- std. F1 uses the threshold with the best F1 on validation.

| Model | F1 (%) | PR-AUC, all rows | PR-AUC, rows to 09-10 |
| --- | --- | --- | --- |
| A | 20.6 +/- 0.9 | 0.144 +/- 0.012 | 0.097 +/- 0.011 |
| B | 23.8 +/- 3.3 | 0.160 +/- 0.029 | 0.087 +/- 0.018 |
| H | 26.0 +/- 1.8 | 0.197 +/- 0.020 | 0.116 +/- 0.014 |
| G alone | 29.3 +/- 1.5 | 0.206 +/- 0.014 | 0.116 +/- 0.012 |
| **System chosen on validation: A+B+H** | **24.2 +/- 1.3** | 0.210 +/- 0.012 | 0.144 +/- 0.009 |
| Cascade | same as above | same | same |

- **Validation chose graph weight 0**, so here the cascade is only stage 1. Hypothesis 2 is **not** supported on this split.
- The number to quote is 24.2 (18 on rows to 09-10): above PNA and GIN + edge updates, below GFP + XGBoost (27.3) and the
  Multi-PNA models. G alone reaches 29.3, but choosing it now would be choosing on the test set.
- The comparison is still approximate: our split is by row count, the split and threshold rule of the papers were
  not checked in their code, and it is not known here whether their test sets hold the sparse last days.
- Unlike `protocol.py`, this run trains G on one long graph window, not on 3-day windows with a daily review. That may be why
  the graph helps there and not here; this is a guess and has not been tested.
