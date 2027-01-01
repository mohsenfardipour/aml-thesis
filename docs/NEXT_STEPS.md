# Next steps, in order

1. **Verify the setup.** `python tests/run_checks.py`; check the pandas version and the old feature cache
   (see the end of `DEVELOPMENT_HISTORY.md`).
2. (done) **Make the cache safe.** Put a hash of all model-affecting settings into the artifact folder name.
   Everything below changes such settings, so do this first.
3. (done, see `RESULTS.md`) **Run v3 as it is** on LI-Small. Save the full log in `results_history/`. Questions: does H help A+B?
   Which N and w are chosen on validation? Does the cascade beat stage 1 on test? If w = 0 wins, report that.
4. **Close the gaps between code and proposal** (table below).
5. (rolling origin done, `RESULTS.md` A2) **Final protocol runs**, then ablations and one-factor sensitivity analysis on
   validation. The earlier-only graph is done (`RESULTS.md` A3): the gain needs the later
   transactions of the day. The structure ablation is done too (`RESULTS.md` A4): account
   statistics alone are about as good as the full graph. Also extend the candidate grid above 2%, since validation always chose the edge.
6. (done, `RESULTS.md` A6) **HI-Small** for external validity: the review gain was seen on 4 of 4 days, and the earlier-only graph
   also helps there.
7. **Second part of the thesis:** port zone-aware generation to the v3 features and the time split, then
   measure its effect by ablation.

## Gaps between the proposal and `aml_v3`
| Proposal | Code today |
| --- | --- |
| 60/20/20 split for comparison with the literature | done (`RESULTS.md` C); the papers' exact split and threshold rule still to check |
| Rolling origin, 10 seeds, daily Recall@K, statistics, N as a share | done in `protocol.py` |
| Graph window of 1, 3 or 7 days, daily review | done for 3 days in `protocol.py`; 1 and 7 not compared yet |
| Graph features computed for candidates only | done in `candidate_graph.py`; saves only 4-7 s per day (`RESULTS.md` A8) |
| Graph variant that sees only earlier transactions (ablation) | done in `graph_ablation.py` |
| Incoming sequence of the destination account (ablation) | missing |
| Validation and test like normal days | main results on rows to 09-10 proposed, owner has not decided |
| Automatic leakage test | added in `tests/run_checks.py` |

## Open question for the owner
**Waiting (track A, `RESULTS.md` A7):** on HI-Small a single XGBoost with end-of-day statistics is at the level of the cascade.
Go on with the cascade as the main model and these rivals beside it, or change the plan? Training for tracks C and E waits.

The proposal text names HI-Small **and** LI-Medium for external validity; the defense slides dropped LI-Medium.
Ask which one holds before planning step 6.
