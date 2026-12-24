# Multi-View AML Detection Framework

End-to-end pipeline for the IBM AML (LI-Small) dataset: three feature views,
a hybrid tree / CNN-LSTM backbone, a two-tier inference engine, behavioral
clustering, and NSGA-II Pareto-optimal alert thresholds.

## Run

```bash
pip install -r requirements.txt
# edit CSV_PATH in config.py, then:
python run_pipeline.py
```

Every stage saves its output under `artifacts/<data fingerprint>/`. If the run
stops, start it again and finished stages are loaded instead of recomputed.
To recompute one stage, add its name to `FORCE_RERUN_STAGES` in `config.py`
(later stages are recomputed automatically). Delete `artifacts/` to start over.

## Files

| File | Role |
| --- | --- |
| `config.py` | All settings |
| `data_features.py` | View (a): tabular metadata + heuristic rules, feature cache, time split |
| `sequence_models.py` | View (b) 1D-CNN-LSTM autoencoder embeddings; Branch B focal-loss classifier |
| `graph_models.py` | View (c) account graph + Variational Graph Autoencoder (GCN encoder) |
| `representation_tools.py` | mRMR mutual-information selection, One-Class SVM novelty, HDBSCAN |
| `tabular_models.py` | Branch A XGBoost, Tier 1 real-time AdaBoost + RF, Tier 2 stacking |
| `pareto_eval.py` | Metrics and NSGA-II (DEAP) multi-objective thresholds |
| `run_pipeline.py` | Orchestrates all stages and writes `results/` |

## Outputs (`results/`)

- `test_summary.csv`: every model and both NSGA-II operating points on the test set
  (ROC-AUC, PR-AUC, recall/precision@K, recall/precision/FPR at the FPR budget)
- `pareto_front_validation.csv` and `pareto_front.png`: the Pareto front
  (fusion weights and per-cluster thresholds of every solution)
- `behavior_cluster_profile.csv`: HDBSCAN clusters with training laundering rate
- `selected_features.json`: features kept by mRMR

## Leakage safeguards

- Time-based split (train = earliest 70%, validation = next 15%, test = last 15%).
- Every engineered feature uses only earlier transactions.
- The account graph and its node features use training-period transactions only.
- View (b) embeddings come from an unsupervised autoencoder trained on legit sequences.
- Branch B's supervised probability is only fused at the decision level, never used
  as a training feature.
- Label-history features (`*_fraud_rate_so_far`) are never used by Tier 1 and are
  off by default elsewhere (`USE_LABEL_HISTORY`).

## Design notes

- The IBM dataset has no account-balance fields, so Tier 1's real-time exclusion
  is applied to label-derived history fields (they require investigations that
  finish after the transaction).
- The GNN is written in pure PyTorch (sparse GCN), so DGL is not required.
- "AdaBoost-Random Forest" is a soft-voting ensemble of the two.
- Branch A is cost-sensitive (`scale_pos_weight`); Branch B uses Focal Loss.
- Single-transaction latency of scikit-learn tree ensembles is dominated by Python
  call overhead; for production latency, compile the Tier 1 model (e.g. ONNX).

## Rough resources (LI-Small, CPU only)

About 8 to 16 GB RAM. First run roughly one to two hours, mostly feature
building, sequence-model inference and Tier 2 stacking. Reduce
`LEGIT_TRAIN_SAMPLE`, epochs or `NSGA_GEN` in `config.py` for faster trial runs.
