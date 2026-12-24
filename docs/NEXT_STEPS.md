# Next steps, in order

1. **Verify the setup.** `python tests/run_checks.py`; check the pandas version and the old feature cache
   (see the end of `DEVELOPMENT_HISTORY.md`).
2. (done) **Make the cache safe.** Put a hash of all model-affecting settings into the artifact folder name.
   Everything below changes such settings, so do this first.
3. (done, see `RESULTS.md`) **Run v3 as it is** on LI-Small. Save the full log in `results_history/`. Questions: does H help A+B?
   Which N and w are chosen on validation? Does the cascade beat stage 1 on test? If w = 0 wins, report that.
4. **Close the gaps between code and proposal** (table below).
5. **Final protocol runs**, then ablations and one-factor sensitivity analysis on validation.
6. **HI-Small** for external validity.
7. **Second part of the thesis:** port zone-aware generation to the v3 features and the time split, then
   measure its effect by ablation.

## Gaps between the proposal and `aml_v3`
| Proposal | Code today |
| --- | --- |
| 60/20/20 split for comparison with the literature | 70/15/15 only |
| Rolling origin, 4 windows | single split |
| 10 seeds | 3 seeds in `SEEDS` |
| Recall@K per day, averaged over days | whole test period only |
| Day-level bootstrap, Wilcoxon, +/-0.02 equivalence margin | missing |
| N = 0.2, 0.5, 1, 2% of the period | absolute 2,000-20,000; about the same only for this split |
| Graph window of 1, 3 or 7 days, daily review | one window as long as the training period |
| Graph features computed for candidates only | computed for all rows, so the cost saving is not measured yet |
| Graph variant that sees only earlier transactions (ablation) | missing |
| Incoming sequence of the destination account (ablation) | missing |
| Validation and test like normal days | main results on rows to 09-10 proposed, owner has not decided |
| Automatic leakage test | added in `tests/run_checks.py` |

## Open question for the owner
The proposal text names HI-Small **and** LI-Medium for external validity; the defense slides dropped LI-Medium.
Ask which one holds before planning step 6.
