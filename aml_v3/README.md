# AML v3: light real-time stage + graph review stage

```python
import run_v3
run_v3.main()
```

Stage 1 (real-time, ~1 ms per transaction per model)
- A: XGBoost on 28 tabular features + rules (150 trees, fixed)
- B: 1D-CNN-LSTM on the source account's last 16 transactions (up to 15 epochs)
- H: hybrid network = B's sequence encoder + a tabular sub-network, trained jointly
- Stage-1 score: rank average of {A, B} or {A, B, H}, whichever is better on validation

Stage 2 (batch review of the stage-1 candidates)
- G: decoupled (SIGN-style) GNN: PNA-style neighbourhood aggregators (mean, std, max,
  degree, distinct counterparties) over 1 and 2 hops, plus 2-cycle and 3-cycle counts,
  fed to a neural network
- Cascade: the top-N stage-1 transactions are re-scored with G; N and the weight of G
  are chosen on validation (weight 0 is in the grid, so the cascade is never worse than
  stage 1 on validation)

Every stage is cached in `artifacts/`; each seed is its own stage.
Set `RUN_HYBRID = False` or `RUN_GRAPH = False` in `config.py` to skip a branch.

Outputs in `results_v3/`: test_results_v3.csv, per_seed_results_v3.csv,
cascade_grid_validation.csv, curves_v3.png, run_info_v3.json.
