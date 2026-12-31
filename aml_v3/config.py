"""
Configuration for the v3 AML pipeline.

Stage 1 (real-time, light):
    A : XGBoost on tabular features + rules
    B : 1D-CNN-LSTM on each source account's last 16 transactions
    H : hybrid network = the B sequence encoder + a tabular sub-network, trained jointly
    Stage-1 score = rank average of {A, B} or {A, B, H} (chosen on validation)
Stage 2 (batch review of the stage-1 candidates):
    G : graph branch - a decoupled (SIGN-style) GNN with PNA-style aggregators
        and short-cycle counts, re-scores the top-N stage-1 candidates
"""

# ---------------------------------------------------------------------------
# Paths and caching
# ---------------------------------------------------------------------------
import os

# The environment variable AML_CSV_PATH, if set, wins over the path written here.
CSV_PATH = os.environ.get("AML_CSV_PATH", r"C:\Users\user\AML\aml\LI-Small_Trans.csv")

FEATURE_CACHE_DIR = "./feature_cache"
FEATURE_VERSION = "v3"
FORCE_REBUILD_FEATURES = False

ARTIFACT_DIR = "./artifacts"
FORCE_RERUN_STAGES = []

RESULTS_DIR = "./results_v3"
MODEL_DIR = "./models_v3"
SEED = 42                               # fixes the training subsample
SEEDS = [42, 100, 255]                  # model seeds (each cached separately; add more later if you like)
DEVICE = "cpu"

# ---------------------------------------------------------------------------
# Time-based split
# ---------------------------------------------------------------------------
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
LEGIT_TRAIN_SAMPLE = 300_000

# ---------------------------------------------------------------------------
# Branch A: tabular + rules
# ---------------------------------------------------------------------------
BRANCH_A_MODEL = "xgboost"
XGB_N_TREES = 150
XGB_N_JOBS = -1                                  # CPU threads, -1 = all (protocol.py lowers it for its workers)
DROP_FEATURES = []

# ---------------------------------------------------------------------------
# Branch B (sequence) and Branch H (hybrid sequence + tabular)
# ---------------------------------------------------------------------------
SEQ_LEN = 16
SEQ_EMB_DIM = 16
SEQ_CONV_CHANNELS = 32
SEQ_HIDDEN = 32
SEQ_BATCH = 512
SEQ_EPOCHS_CLF = 15                     # was 10: most seeds were still improving at epoch 10
SEQ_CLF_SAMPLES_PER_EPOCH = 200_000
SEQ_POS_FRACTION = 0.2
SEQ_LR = 1e-3
FOCAL_ALPHA = 0.75
FOCAL_GAMMA = 2.0
EARLY_STOP_ON_FULL_VALIDATION = True
EARLY_STOP_VAL_LEGIT = 100_000
EARLY_STOP_PATIENCE = 3

RUN_HYBRID = True                       # train branch H
HYB_TAB_HIDDEN = 32

# ---------------------------------------------------------------------------
# Branch G: graph (stage 2)
# ---------------------------------------------------------------------------
RUN_GRAPH = True
G_CYCLE_DEGREE_CAP = 200                # neighbours kept per account when counting cycles (limits hub cost)
G_HIDDEN = (256, 64)
G_DROPOUT = 0.2
G_EPOCHS = 20
G_PATIENCE = 3
G_BATCH = 1024
G_LR = 1e-3
G_SAMPLES_PER_EPOCH = 300_000
G_POS_FRACTION = 0.2

# ---------------------------------------------------------------------------
# Ensembling, cascade and reporting
# ---------------------------------------------------------------------------
WEIGHT_B = 0.5
CASCADE_N_GRID = [2000, 5000, 10000, 20000]     # number of stage-1 candidates sent to stage 2
FUSION_W_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]      # weight of G when combining with stage 1
FPR_BUDGET = 0.001
ALERT_BUDGETS = [500, 1000, 2000, 5000]
RECALL_LEVELS = [0.01, 0.05, 0.10, 0.50]         # precision is reported at these recall levels (as in Johannessen & Jullum)
# Normal activity in LI-Small stops after this day; the few later rows are 60% laundering.
# Test scores are reported twice: on all rows, and on rows up to this day (None = only all rows).
REPORT_LAST_DAY = "2022-09-10"

# ---------------------------------------------------------------------------
# Final protocol (protocol.py): one-day test windows, training on all days before the validation day
# ---------------------------------------------------------------------------
PROTOCOL_TEST_DAYS = ["2022-09-07", "2022-09-08", "2022-09-09", "2022-09-10"]
PROTOCOL_SEEDS = [42, 100, 255, 7, 2024, 1, 2, 3, 4, 5]
PROTOCOL_WORKERS = 4                             # processes at the same time; use 2 if memory runs out
GRAPH_WINDOW_DAYS = 3                            # days of transactions the daily graph review looks at
CASCADE_FRAC_GRID = [0.002, 0.005, 0.01, 0.02]   # stage-2 candidates as a share of the day
GRAPH_BLOCK_MINUTES = 15                         # graph_ablation.py: the 'past' graph is rebuilt this often
EQUIVALENCE_MARGIN = 0.02                        # PR-AUC difference that counts as "the same"

# ---------------------------------------------------------------------------
# Settings that do NOT change a trained model or its scores. Everything else in this
# file goes into the artifact folder name, so changing it can never load an old result.
# ---------------------------------------------------------------------------
NOT_IN_CACHE_KEY = {
    'CSV_PATH', 'FEATURE_CACHE_DIR', 'FEATURE_VERSION', 'FORCE_REBUILD_FEATURES',   # data has its own fingerprint
    'ARTIFACT_DIR', 'FORCE_RERUN_STAGES', 'RESULTS_DIR', 'MODEL_DIR', 'DEVICE',
    'SEEDS', 'RUN_HYBRID', 'RUN_GRAPH',                                             # one stage per seed and branch
    'WEIGHT_B', 'CASCADE_N_GRID', 'FUSION_W_GRID', 'FPR_BUDGET', 'ALERT_BUDGETS', 'RECALL_LEVELS',   # used after the cached stages
    'XGB_N_JOBS', 'PROTOCOL_TEST_DAYS', 'PROTOCOL_SEEDS', 'PROTOCOL_WORKERS',                      # one job per day and seed
    'CASCADE_FRAC_GRID', 'EQUIVALENCE_MARGIN',
    'GRAPH_BLOCK_MINUTES',                                                          # written in the file names
    'REPORT_LAST_DAY', 'NOT_IN_CACHE_KEY',
}
