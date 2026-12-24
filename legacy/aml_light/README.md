# Lightweight Dual-View AML Pipeline

Branch A (tabular features + rules, XGBoost) and Branch B (1D-CNN-LSTM over each
account's last 16 transactions, Focal Loss), combined by rank averaging.
Time-based split: train on the earliest 70%, validate on the next 15%, test on the last 15%.

## Run (Jupyter)

```python
import run_light
run_light.main()
```

Set `CSV_PATH` in `config.py` first. Every stage is cached in `artifacts/`;
a second run loads finished stages instead of recomputing them.

## Files

| File | Role |
| --- | --- |
| `config.py` | All settings |
| `data_features.py` | Tabular features + rules, feature cache, time split |
| `sequence_models.py` | Branch B: 1D-CNN-LSTM with Focal Loss |
| `tabular_models.py` | Branch A: XGBoost (or RF + AdaBoost) |
| `evaluation.py` | Rank averaging, metrics, plots |
| `run_light.py` | Runs the whole pipeline |

## Outputs

- `results_light/test_summary_light.csv`: A, B and the ensemble on the test set
- `results_light/curves_light.png`: precision-recall curves and recall vs. number of alerts
- `results_light/run_info_light.json`: features, latency, stage timings
- `models_light/`: trained Branch A and Branch B models for deployment

## Removed from the full framework

Graph VGAE, sequence autoencoder, HDBSCAN, One-Class SVM, mutual-information
selection, Tier 2 stacking and NSGA-II.
