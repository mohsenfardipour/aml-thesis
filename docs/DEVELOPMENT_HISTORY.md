# Development history

Phases 1-5 used a random 80/10/10 split; phases 6-8 a time split 70/15/15.
**Numbers of the two groups are not comparable.** Scripts are in `legacy/scripts/` unless stated.
The order of the scripts inside a phase is reconstructed from their content.

| # | Code | Idea | Result | Lesson |
| --- | --- | --- | --- | --- |
| 1 | `00_baseline_notebook_AMLCodes.txt` | MLP trained in sequence on balanced chunks | ROC-AUC 0.897, F1 0.007 at threshold 0.5 | Threshold must be set on the true distribution; one model on sequential chunks forgets earlier ones |
| 2 | `aml_training_with_threshold_calibration.py`, `aml_balanced_bagging_ensemble.py`, `aml_ensemble_with_convergence_plot.py` | Calibrated threshold, balanced bagging | F1 about 0.02 | Two training schemes, same result: the features were the limit |
| 3 | `aml_graph_features_ensemble.py`, `correlation_heatmap_engineered_features.py` | Account behaviour features from the past | F1 0.173 | Biggest single jump of the project |
| 4 | `aml_synthetic_data_benchmark_framework.py`, `aml_synthetic_augmented_ensemble.py`, `aml_hybrid_sequential_ensemble.py`, `aml_synthetic_multicluster_validation.py`, `aml_multicluster_synthetic_ensemble.py` | SMOTE variants, multi-cluster validation, neural generator with MMD | F1 0.186-0.192 | Three generators hit the same ceiling |
| 5 | `aml_fraud_structure_diagnostics.py`, `aml_step0_...`, `aml_step1_...`, `aml_steps2to5_...` | Study the minority class; zone-aware oversampling | F1 0.187, but 0.134 without label-history features | Half of the precision came from past labels |
| 6 | `legacy/aml_framework/` | Heavy multi-view: VGAE, autoencoder, One-Class SVM, HDBSCAN, stacking, NSGA-II | PR-AUC 0.230, about 95 min | The sequence branch alone gave 0.220; the heavy parts were not worth their cost |
| 7 | `legacy/aml_light/`, `legacy/aml_light_v2/` | Only A (XGBoost) + B (CNN-LSTM), rank average | PR-AUC 0.2355 +/- 0.0090 over 5 seeds | Same accuracy, about 15x cheaper |
| 8 | `aml_v3/` | Add H (hybrid network), G (graph review) and the two-stage cascade | PR-AUC 0.2727 +/- 0.0094 (0.1736 without the sparse last days), 3 seeds | Cascade gain is small on normal days; H adds nothing to A+B |
| 9 | `aml_v3/protocol.py` | Same models, final protocol: 4 one-day tests, 10 seeds, daily graph review | PR-AUC: stage 1 0.151, cascade 0.181 (better on 4/4 days) | Graph review improves the top of the list; Recall@1000 gain not certain |
| 10 | `aml_v3/graph_ablation.py` | Graph with earlier transactions only, and no graph | Cascade gain +0.030 falls to -0.001 and 0 | The graph helps only as an end-of-day review |
| 11 | `graph_ablation.py --structure` | End-of-day review with account statistics, cycles, neighbours | G alone 0.170 with statistics only, 0.166 with everything | Our graph structure features add nothing clear |
| 12 | Same scripts on HI-Small, plan fixed beforehand | Does the result hold at another laundering rate? | PR-AUC: stage 1 0.464, cascade `stats` 0.503, `day` 0.511, `past` 0.482 | Review gain confirmed on 4/4 days; earlier-only graph also helps here |

## Decisions and why
- **Label-history features removed.** They need confirmed investigations that do not exist at scoring time,
  and they alone created the apparent sub-clusters of the fraud class.
- **`in_out_ratio` replaced by a log flow ratio.** The old `x/(x+eps)` form was almost a binary flag.
- **Fixed 150 trees in XGBoost.** Early stopping on the noisy validation PR-AUC once stopped a seed after
  7 trees (PR-AUC 0.108 instead of about 0.19) and pulled down the whole ensemble.
- **Early stopping of B on the full validation set**, because a subset made results noisier.
- **Rank averaging instead of stacking.** No extra training, and stacking was the weakest model of phase 6.
- **Decoupled graph branch instead of GIN/PNA.** Message passing on 7M edges needs a GPU.
- **w = 0 is in the cascade grid**, so on validation the cascade cannot be worse than stage 1.
- **Class overlap depends on the reference.** About 90% of fraud is nearer to a legitimate point against the
  full legitimate pool, 6.9% (the "overlap" zone, 196 of 2,852) against a balanced one.

## Defects found in the old code during this handoff
They affect phases 1-5 only, not the time-split results.
- The filter `'id' in c.lower()` dropped `Amount Paid` in every legacy script that builds features.
- `from_acct_txn_count_1h` was assigned in the wrong row order, so it was close to noise.

Consequence: treat the F1 values of phases 3-5 as approximate. If they go into the thesis as evidence, rerun them.

pandas-3 time bug: the traceback of an early error matches pandas 2.2.x line for line, and there the old and new
code give identical features. The recorded results are therefore most likely sound. To be certain, load the old
feature cache and check that `df['ts'].min()` is about 1.66e9, not 1.66e6.
