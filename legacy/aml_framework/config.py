"""
Central configuration for the multi-view AML framework.
Every module reads its settings from here, so this is the only file you
normally need to edit.
"""

# ---------------------------------------------------------------------------
# Paths and caching
# ---------------------------------------------------------------------------
CSV_PATH = r"C:\Users\user\Downloads\LI-Small_Trans.csv"

FEATURE_CACHE_DIR = "./feature_cache"   # engineered features are cached here
FEATURE_VERSION = "v3"                  # bump this whenever data_features.py changes
FORCE_REBUILD_FEATURES = False

ARTIFACT_DIR = "./artifacts"            # every pipeline stage saves its output here
FORCE_RERUN_STAGES = []                 # e.g. ["graph_vgae"] to recompute one stage
CASCADE_RECOMPUTE = True                # when a stage recomputes, recompute all later stages too

RESULTS_DIR = "./results"
SEED = 42
DEVICE = "cpu"                          # "cuda" if you have a GPU with CUDA PyTorch installed

# ---------------------------------------------------------------------------
# Time-based split (rows are sorted by time; no shuffling)
# ---------------------------------------------------------------------------
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15                         # the remaining 0.15 is the test set

LEGIT_TRAIN_SAMPLE = 300_000            # legit rows used to fit models (all train fraud is always used)

# Label-history features (*_fraud_rate_so_far) assume past labels are known
# immediately. Tier 1 NEVER uses them. Set True to allow them in Tier 2 / Branch A.
USE_LABEL_HISTORY = False

# ---------------------------------------------------------------------------
# View (b): 1D-CNN-LSTM sequence branch
# ---------------------------------------------------------------------------
SEQ_LEN = 16                            # last N outgoing transactions of the source account
SEQ_EMB_DIM = 16
SEQ_CONV_CHANNELS = 32
SEQ_HIDDEN = 32
SEQ_BATCH = 512
SEQ_AE_TRAIN_SAMPLES = 200_000          # legit-only sequences for the autoencoder
SEQ_EPOCHS_AE = 5
SEQ_EPOCHS_CLF = 8
SEQ_CLF_SAMPLES_PER_EPOCH = 200_000
SEQ_POS_FRACTION = 0.2                  # share of fraud in each classifier mini-batch
SEQ_LR = 1e-3
FOCAL_ALPHA = 0.75
FOCAL_GAMMA = 2.0
EARLY_STOP_VAL_LEGIT = 100_000          # legit rows in the early-stopping validation subset
EARLY_STOP_PATIENCE = 2

# ---------------------------------------------------------------------------
# View (c): GNN + VAE graph branch (Variational Graph Autoencoder)
# ---------------------------------------------------------------------------
GRAPH_HIDDEN = 32
GRAPH_EMB_DIM = 16
GRAPH_EPOCHS = 200
GRAPH_EDGE_BATCH = 50_000
GRAPH_LR = 0.01

# ---------------------------------------------------------------------------
# Behavioral clustering (HDBSCAN)
# ---------------------------------------------------------------------------
HDBSCAN_FIT_SAMPLE = 40_000
HDBSCAN_MIN_CLUSTER_SIZE = 200
HDBSCAN_MIN_SAMPLES = 20
NSGA_MAX_CLUSTER_GROUPS = 5             # largest clusters get their own threshold

# ---------------------------------------------------------------------------
# Mutual-information feature selection (mRMR)
# ---------------------------------------------------------------------------
MI_SAMPLE_LEGIT = 30_000
MI_TOP_K = 40

# ---------------------------------------------------------------------------
# Novelty detection (One-Class SVM trained on normal embeddings only)
# ---------------------------------------------------------------------------
OCSVM_TRAIN_SAMPLE = 20_000
OCSVM_NU = 0.01

# ---------------------------------------------------------------------------
# NSGA-II multi-objective threshold optimization
# ---------------------------------------------------------------------------
NSGA_POP = 60
NSGA_GEN = 40
RECALL_AT_K = 1000                      # K inside the optimization objective
FPR_BUDGET = 0.001                      # reported operating point: best recall with FPR <= this
ALERT_BUDGETS = [500, 1000, 2000, 5000] # reporting: recall / precision in the top-K alerts
