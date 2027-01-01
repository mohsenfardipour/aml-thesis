# Plan for the HI-Small test (written before any HI-Small result was seen)

Data: `HI-Small_Trans.csv`, 5,078,345 transactions, 5,177 laundering. Normal activity also ends on 2022-09-10.
Every setting stays as it was for LI-Small: features, network sizes, training sample, 10 seeds, test days 09-07 to 09-10.
Models are trained again on HI-Small; the choices the protocol makes on validation days (stage-1 set, N, w) are made again.

Main question: does the end-of-day review improve on stage 1?
1. Main candidate: `Cascade stats` (full-day statistics of the two accounts), against `Stage 1`, PR-AUC.
2. `Cascade day` (all graph features) against `Stage 1`, and `Cascade day` against `Cascade stats`.
3. A+B against A and against B (hypothesis 1).
4. The same with earlier transactions only (`past`) and without a graph (`none`).

Also reported: Recall@1000 per day and precision at recall 1, 5, 10 and 50%.
A gain counts as confirmed if the 95% interval over days is above 0. With 4 days this is still a rough test.
LI-Small and HI-Small come from the same simulator, so this tests another laundering rate, not another bank.

Results: `RESULTS.md` A6. The plan above was not changed after the run.
Later decision of the owner (2027-01-01): with 4 days the word "confirmed" is not used; results say on how many days an effect was seen.
