# Recorded results (LI-Small)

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
  Hypothesis 2 is therefore **not confirmed yet**. Three seeds and one split are too few for a test.
- Only 50.6% of test laundering is inside the 5,000 candidates; the cascade cannot recover the rest.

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

Our 21.6 +/- 0.7 uses another split and another threshold rule, so it is **not** directly comparable.
The best published values are higher; the 60/20/20 run in `NEXT_STEPS.md` is what makes a fair comparison possible.
