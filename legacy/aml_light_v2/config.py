"""
Configuration for the lightweight dual-view AML pipeline.

Branch A: tabular features + simple rules (real-time feature set)
Branch B: 1D-CNN-LSTM over each account's last 16 transactions
Ensemble: rank averaging of A and B
"""

# ---------------------------------------------------------------------------
# Paths and caching (same cache folders as the full framework, so finished
# work from earlier runs is reused automatically)
# ---------------------------------------------------------------------------
CSV_PATH = r"C:\Users\user\AML\aml\LI-Small_Trans.csv"   # full path to the IBM CSV

FEATURE_CACHE_DIR = "./feature_cache"
FEATURE_VERSION = "v3"                  # same feature version -> the existing cache is reused
FORCE_REBUILD_FEATURES = False

ARTIFACT_DIR = "./artifacts"
FORCE_RERUN_STAGES = []                 # e.g. ["seq_clf"] to retrain Branch B from scratch
CASCADE_RECOMPUTE = True

RESULTS_DIR = "./results_light_v2"
MODEL_DIR = "./models_light_v2"            # trained models saved here for deployment
SEED = 42                               # fixes the training subsample (same data for every seed)
SEEDS = [42, 100, 255, 7, 2024]        # model seeds: each is trained and cached separately
DEVICE = "cpu"

# ---------------------------------------------------------------------------
# Time-based split: train on the past, test on the future
# ---------------------------------------------------------------------------
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15                         # the last 0.15 is the test set
LEGIT_TRAIN_SAMPLE = 300_000            # all training fraud is always used

# ---------------------------------------------------------------------------
# Branch A: tabular features + rules
# ---------------------------------------------------------------------------
BRANCH_A_MODEL = "xgboost"              # "xgboost" (fast, recommended) or "rf_adaboost" (old Tier 1)
DROP_FEATURES = []                      # e.g. ["dayofweek", "hour"] to test time-feature effects

# ---------------------------------------------------------------------------
# Branch B: 1D-CNN-LSTM sequence model with Focal Loss
# ---------------------------------------------------------------------------
SEQ_LEN = 16
SEQ_EMB_DIM = 16
SEQ_CONV_CHANNELS = 32
SEQ_HIDDEN = 32
SEQ_BATCH = 512
SEQ_EPOCHS_CLF = 10
SEQ_CLF_SAMPLES_PER_EPOCH = 200_000
SEQ_POS_FRACTION = 0.2
SEQ_LR = 1e-3
FOCAL_ALPHA = 0.75
FOCAL_GAMMA = 2.0
EARLY_STOP_ON_FULL_VALIDATION = True    # select the best epoch on ALL validation rows (more reliable, ~15 s slower per epoch)
EARLY_STOP_VAL_LEGIT = 100_000          # only used when the line above is False
EARLY_STOP_PATIENCE = 3

# ---------------------------------------------------------------------------
# Ensemble and reporting
# ---------------------------------------------------------------------------
WEIGHT_B = 0.5                          # rank average: (1 - w) * rank_A + w * rank_B
FPR_BUDGET = 0.001                      # decision threshold chosen on validation
ALERT_BUDGETS = [500, 1000, 2000, 5000]
