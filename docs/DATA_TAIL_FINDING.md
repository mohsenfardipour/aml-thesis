# Finding: the last days of LI-Small inflate the test scores

Checked on the real CSV (6,924,049 rows, 3,565 laundering, 705,907 accounts: matches the thesis).

Normal activity stops after 2022-09-10. From 09-11 to 09-17 there are only **223 transactions, 134 of them
laundering (60%)**; on normal days the rate is 0.02-0.11%. All 223 rows are in the test set, for both the 70/15/15 and the
60/20/20 split. They are 0.02% of the 70/15/15 test rows but 18% of its laundering (134 of 751).

70/15/15 split, same trained models, pandas 3.1.2, `analysis/tail_check.py`:

| Model | PR-AUC, full test | PR-AUC, without tail | Recall@1000, full | Recall@1000, without tail |
| --- | --- | --- | --- | --- |
| A, mean of 5 seeds | 0.183 | 0.122 | 0.254 | 0.208 |
| B, seed 42 | 0.203 | 0.105 | 0.264 | 0.173 |
| B, seed 100 | 0.176 | 0.092 | 0.260 | 0.191 |
| A+B, seed 42 | 0.256 | 0.172 | 0.294 | 0.235 |
| A+B, seed 100 | 0.233 | 0.159 | 0.293 | 0.233 |

- The recorded baseline is reproduced (A 0.187, A+B 0.2355 on record), so the old numbers are correct as computed.
- A+B still beats A and B alone without the tail.
- About a third of the A+B PR-AUC comes from the tail.
- Daily Recall@K breaks on tail days: each has fewer than 80 rows, so any K >= 77 gives recall 1.0.

Proposed, not yet decided by the owner: main results on days up to 2022-09-10, and the full test set reported
next to them for comparison with the literature.
