import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import cdist
from sklearn.metrics import (
    roc_auc_score,
    precision_recall_fscore_support,
    precision_recall_curve,
    confusion_matrix,
)

# ============================================================================
# HYBRID STRATEGY: SEQUENTIAL CHUNKING  +  ENSEMBLE BAGGING
# ----------------------------------------------------------------------------
# Idea 1 (original): don't throw away the millions of legit transactions --
#   walk through ALL of them, chunk by chunk, fine-tuning the model at each
#   stage while the fraud pool stays fixed. Problem found earlier: doing
#   this with a SINGLE model causes catastrophic forgetting (each new chunk
#   overwrites what earlier chunks taught it).
#
# Idea 2 (ensemble): train several INDEPENDENT models on random balanced
#   subsamples and average them. Problem: each single model only ever sees
#   one small random slice of the legit pool (no forgetting, but no full
#   legit coverage either).
#
# HYBRID: run several independent "PASSES" (ensemble members). Within each
#   pass, sequentially walk through (a shuffled random order of) chunks of
#   the FULL legit pool, fine-tuning that pass's model chunk-by-chunk (idea 1
#   applied WITHIN a pass -> full legit coverage per pass). Across passes,
#   each pass starts from a fresh random init and sees the legit pool in a
#   DIFFERENT random chunk order (idea 2 applied ACROSS passes -> ensemble
#   averaging smooths out any single pass's forgetting/order artifacts).
#   The fraud pool used at every stage of every pass is the AUGMENTED
#   (real + validated synthetic) fraud set from the previous step.
#
# Two ratios you can tune to explore the trade-off:
#   CHUNK_RATIO : legit-chunk-size = CHUNK_RATIO * num_fraud_augmented
#                 (mirrors idea 1's "1:ratio per batch" concept)
#   N_PASSES    : number of independent sequential passes (mirrors idea 2's
#                 N_MODELS)
# ============================================================================

# ============================================================================
# FEATURE CACHE
# ----------------------------------------------------------------------------
# All graph-based feature engineering (degree, fan-in/out, pass-through,
# fraud-rate encoding, etc.) is expensive (several O(n) Python loops over
# millions of rows) but its OUTPUT never changes unless the source CSV
# changes or you edit the feature engineering logic itself. So instead of
# recomputing it on every run, we cache the final `feature_df` to disk and
# reuse it as long as:
#   1) the source CSV's path, size, and modification time are unchanged, AND
#   2) FEATURE_ENGINEERING_VERSION below is unchanged (bump this manually
#      any time you edit the feature engineering code so the cache is
#      correctly invalidated and rebuilt).
# Set FORCE_REBUILD_FEATURE_CACHE = True to ignore the cache and rebuild
# from scratch regardless (e.g. after editing feature logic without
# remembering to bump the version string).
# ============================================================================
import hashlib
import json

FEATURE_CACHE_DIR = "./feature_cache"
FEATURE_ENGINEERING_VERSION = "v1"  # bump this manually whenever you change
                                     # the feature engineering code below
FORCE_REBUILD_FEATURE_CACHE = False

file_path = r"C:\Users\user\Downloads\LI-Small_Trans.csv"

os.makedirs(FEATURE_CACHE_DIR, exist_ok=True)

def _csv_fingerprint(path):
    """Cheap fingerprint of the source CSV: path + size + mtime.
    Avoids hashing the full (multi-GB) file contents on every run while
    still catching the common cases (file replaced/updated)."""
    stat = os.stat(path)
    raw = f"{os.path.abspath(path)}|{stat.st_size}|{stat.st_mtime}|{FEATURE_ENGINEERING_VERSION}"
    return hashlib.md5(raw.encode()).hexdigest()

fingerprint = _csv_fingerprint(file_path)
cache_data_path = os.path.join(FEATURE_CACHE_DIR, f"feature_df_{fingerprint}.pkl")
cache_meta_path = os.path.join(FEATURE_CACHE_DIR, f"feature_df_{fingerprint}.meta.json")

cache_hit = (
    not FORCE_REBUILD_FEATURE_CACHE
    and os.path.exists(cache_data_path)
    and os.path.exists(cache_meta_path)
)

if cache_hit:
    print(f"Feature cache HIT ({cache_data_path}) -> skipping CSV load + "
          f"graph feature engineering entirely.")
    feature_df = pd.read_pickle(cache_data_path)
    with open(cache_meta_path) as f:
        cache_meta = json.load(f)
    target_col = cache_meta["target_col"]
    print(f"Loaded cached feature_df: {feature_df.shape[0]:,} rows x "
          f"{feature_df.shape[1]} columns.")
else:
    if FORCE_REBUILD_FEATURE_CACHE:
        print("FORCE_REBUILD_FEATURE_CACHE=True -> rebuilding feature cache from scratch.")
    else:
        print("Feature cache MISS (no cache, or CSV/version changed) -> "
              "running full feature engineering pipeline.")

    # ============================================================
    # 1. Load Data
    # ============================================================
    print("Loading dataset...")
    df = pd.read_csv(file_path, low_memory=False)

    target_col = 'Is Laundering' if 'Is Laundering' in df.columns else 'isLaundering'

    def find_col(possible_names, columns):
        for name in possible_names:
            if name in columns:
                return name
        return None

    col_timestamp = find_col(['Timestamp', 'timestamp', 'Date'], df.columns)
    col_from_bank = find_col(['From Bank', 'FromBank'], df.columns)
    col_to_bank = find_col(['To Bank', 'ToBank'], df.columns)
    col_from_acct = find_col(['Account', 'From Account', 'Sender Account'], df.columns)
    col_to_acct = find_col(['Account.1', 'To Account', 'Receiver Account'], df.columns)
    col_amount_paid = find_col(['Amount Paid', 'AmountPaid'], df.columns)
    col_amount_received = find_col(['Amount Received', 'AmountReceived'], df.columns)

    if col_timestamp is not None:
        df[col_timestamp] = pd.to_datetime(df[col_timestamp], errors='coerce')
        df = df.sort_values(col_timestamp).reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    # ============================================================
    # 2. Graph-based feature engineering (same as previous scripts)
    # ============================================================
    print("Engineering graph-based account features...")

    df['from_acct_out_degree'] = df.groupby(col_from_acct).cumcount()
    df['to_acct_in_degree'] = df.groupby(col_to_acct).cumcount()

    df['from_acct_cum_amount_sent'] = (
        df.groupby(col_from_acct)[col_amount_paid].cumsum() - df[col_amount_paid]
    )
    df['to_acct_cum_amount_received'] = (
        df.groupby(col_to_acct)[col_amount_received].cumsum() - df[col_amount_received]
    )

    eps = 1e-6
    df['from_acct_in_out_ratio'] = (
        df['from_acct_cum_amount_sent'] / (df['from_acct_cum_amount_sent'] + eps)
    )
    df['to_acct_in_out_ratio'] = (
        df['to_acct_cum_amount_received'] / (df['to_acct_cum_amount_received'] + eps)
    )
    df['txn_amount_ratio'] = df[col_amount_received] / (df[col_amount_paid] + eps)

    df['from_acct_fraud_rate_so_far'] = (
        df.groupby(col_from_acct)[target_col]
        .apply(lambda s: s.shift().expanding().mean())
        .reset_index(level=0, drop=True)
        .fillna(0.0)
    )
    df['to_acct_fraud_rate_so_far'] = (
        df.groupby(col_to_acct)[target_col]
        .apply(lambda s: s.shift().expanding().mean())
        .reset_index(level=0, drop=True)
        .fillna(0.0)
    )

    if col_from_bank is not None and col_to_bank is not None:
        df['is_cross_bank'] = (df[col_from_bank] != df[col_to_bank]).astype(int)
    else:
        df['is_cross_bank'] = 0

    if col_timestamp is not None:
        df['_row_id'] = np.arange(len(df))
        tmp = df.set_index(col_timestamp, drop=False)
        rolling_counts = (
            tmp.groupby(col_from_acct)[col_amount_paid]
            .rolling('1h', closed='left')
            .count()
        )
        rolling_counts = rolling_counts.reset_index(level=0, drop=True)
        df['from_acct_txn_count_1h'] = rolling_counts.to_numpy()
        df['from_acct_txn_count_1h'] = df['from_acct_txn_count_1h'].fillna(0)
        df = df.drop(columns=['_row_id'])
    else:
        df['from_acct_txn_count_1h'] = 0

    def expanding_nunique_prior(df, group_col, other_col):
        seen = {}
        result = np.empty(len(df), dtype=np.int64)
        group_vals = df[group_col].to_numpy()
        other_vals = df[other_col].to_numpy()
        for i in range(len(df)):
            g = group_vals[i]
            o = other_vals[i]
            s = seen.get(g)
            if s is None:
                s = set()
                seen[g] = s
            result[i] = len(s)
            s.add(o)
        return result

    print("Engineering fan-in/fan-out features...")
    df['from_acct_fan_out'] = expanding_nunique_prior(df, col_from_acct, col_to_acct)
    df['to_acct_fan_in'] = expanding_nunique_prior(df, col_to_acct, col_from_acct)

    print("Engineering pass-through / layering features...")
    if col_timestamp is not None:
        last_in_time = {}
        pass_through_gap_hours = np.full(len(df), np.nan)
        ts_vals = df[col_timestamp].to_numpy()
        from_vals = df[col_from_acct].to_numpy()
        to_vals = df[col_to_acct].to_numpy()
        for i in range(len(df)):
            frm = from_vals[i]
            to = to_vals[i]
            t = ts_vals[i]
            prev_in = last_in_time.get(frm)
            if prev_in is not None:
                gap_hours = (t - prev_in) / np.timedelta64(1, 'h')
                pass_through_gap_hours[i] = gap_hours
            last_in_time[to] = t
        df['from_acct_pass_through_gap_hours'] = pass_through_gap_hours
        finite_vals = pass_through_gap_hours[np.isfinite(pass_through_gap_hours)]
        max_gap_fill = finite_vals.max() if len(finite_vals) > 0 else 1e6
        df['from_acct_pass_through_gap_hours'] = df['from_acct_pass_through_gap_hours'].fillna(max_gap_fill + 1)
        df['is_fast_pass_through'] = (df['from_acct_pass_through_gap_hours'] <= 1.0).astype(int)
    else:
        df['from_acct_pass_through_gap_hours'] = 1e6
        df['is_fast_pass_through'] = 0

    engineered_cols = [
        'from_acct_out_degree', 'to_acct_in_degree',
        'from_acct_cum_amount_sent', 'to_acct_cum_amount_received',
        'from_acct_in_out_ratio', 'to_acct_in_out_ratio', 'txn_amount_ratio',
        'from_acct_fraud_rate_so_far', 'to_acct_fraud_rate_so_far',
        'is_cross_bank', 'from_acct_txn_count_1h',
        'from_acct_fan_out', 'to_acct_fan_in',
        'from_acct_pass_through_gap_hours', 'is_fast_pass_through',
    ]

    # ============================================================
    # 3. Final Feature Assembly
    # ============================================================
    drop_cols = [c for c in df.columns if
                 ('account' in c.lower() or 'name' in c.lower() or 'id' in c.lower())
                 and c not in engineered_cols]
    if col_timestamp is not None and col_timestamp in df.columns:
        drop_cols.append(col_timestamp)

    feature_df = df.drop(columns=drop_cols, errors='ignore').copy()

    for col in feature_df.select_dtypes(include=['object']).columns:
        if col != target_col:
            feature_df[col] = LabelEncoder().fit_transform(feature_df[col].astype(str))

    feature_df = feature_df.replace([np.inf, -np.inf], 0).fillna(0)

    # --- Save to cache for next run ---
    feature_df.to_pickle(cache_data_path)
    with open(cache_meta_path, "w") as f:
        json.dump({"target_col": target_col, "version": FEATURE_ENGINEERING_VERSION}, f)
    print(f"Feature engineering complete. Cached to {cache_data_path} for future runs.")

X = feature_df.drop(columns=[target_col]).values
y = feature_df[target_col].values.astype(np.float32)

print(f"\nFinal feature count: {X.shape[1]}")

# ============================================================
# 4. Global Train/Val/Test Split
# ============================================================
X_train_raw, X_temp, y_train_raw, y_temp = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
X_val_raw, X_test_raw, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_raw)
X_val_scaled = scaler.transform(X_val_raw)
X_test_scaled = scaler.transform(X_test_raw)

print(f"Data Prepared!")
print(f"  Training Pool:   {len(X_train_scaled):,} samples")
print(f"  Validation Set:  {len(X_val_scaled):,} samples")
print(f"  Test Set:        {len(X_test_scaled):,} samples")

legit_mask = (y_train_raw == 0)
fraud_mask = (y_train_raw == 1)
X_legit = X_train_scaled[legit_mask]
X_fraud_real = X_train_scaled[fraud_mask]
num_fraud_real = len(X_fraud_real)
num_legit = len(X_legit)

print(f"\nReal fraud samples in training pool: {num_fraud_real:,}")
print(f"Legit samples in training pool:      {num_legit:,}")

# ============================================================================
# 5. SYNTHETIC DATA GENERATION & BENCHMARK VALIDATION (same as before)
# ============================================================================
print("\n" + "=" * 60)
print("SYNTHETIC DATA GENERATION & BENCHMARK VALIDATION")
print("=" * 60)

rng = np.random.RandomState(42)
shuffled_idx = rng.permutation(num_fraud_real)
half = num_fraud_real // 2
source_idx = shuffled_idx[:half]
benchmark_idx = shuffled_idx[half:half * 2]
X_source = X_fraud_real[source_idx]
X_benchmark = X_fraud_real[benchmark_idx]

def generate_synthetic_cluster(X_source, n_samples, k_neighbors, factor, random_state=0):
    rng_local = np.random.RandomState(random_state)
    n_source = len(X_source)
    k_neighbors = min(k_neighbors, n_source - 1)
    nn_model = NearestNeighbors(n_neighbors=k_neighbors + 1).fit(X_source)
    _, neighbor_indices = nn_model.kneighbors(X_source)
    neighbor_indices = neighbor_indices[:, 1:]
    synthetic_points = np.empty((n_samples, X_source.shape[1]), dtype=np.float64)
    for i in range(n_samples):
        a_idx = rng_local.randint(0, n_source)
        b_idx = neighbor_indices[a_idx, rng_local.randint(0, k_neighbors)]
        A = X_source[a_idx]
        B = X_source[b_idx]
        synthetic_points[i] = A + factor * (B - A)
    return synthetic_points

def cluster_distance_score(X_simulated, X_benchmark):
    centroid_sim = X_simulated.mean(axis=0)
    centroid_bench = X_benchmark.mean(axis=0)
    centroid_dist = np.linalg.norm(centroid_sim - centroid_bench)
    dists = cdist(X_simulated, X_benchmark, metric='euclidean')
    mean_nn_dist = dists.min(axis=1).mean()
    return centroid_dist + mean_nn_dist, centroid_dist, mean_nn_dist

factor_grid = [0.3, 0.5, 0.7, 1.0, 1.2, 1.5]
k_grid = [3, 5, 8]
results = []
for k in k_grid:
    for factor in factor_grid:
        X_sim = generate_synthetic_cluster(
            X_source, n_samples=len(X_benchmark), k_neighbors=k, factor=factor, random_state=42
        )
        score, cd, nnd = cluster_distance_score(X_sim, X_benchmark)
        results.append({'k_neighbors': k, 'factor': factor, 'combined_score': score})

results_df = pd.DataFrame(results).sort_values('combined_score').reset_index(drop=True)
best_k = int(results_df.iloc[0]['k_neighbors'])
best_factor = float(results_df.iloc[0]['factor'])
print(f"Selected config: k_neighbors={best_k}, factor={best_factor:.2f} "
      f"(combined_score={results_df.iloc[0]['combined_score']:.4f})")

N_SYNTHETIC_TARGET = 20000
X_synthetic_final = generate_synthetic_cluster(
    X_fraud_real, n_samples=N_SYNTHETIC_TARGET, k_neighbors=best_k, factor=best_factor, random_state=123
)
print(f"Generated {N_SYNTHETIC_TARGET:,} synthetic fraud samples.")

X_fraud_augmented = np.vstack([X_fraud_real, X_synthetic_final])
num_fraud_augmented = len(X_fraud_augmented)
print(f"Augmented fraud pool: {num_fraud_real:,} real + {N_SYNTHETIC_TARGET:,} synthetic "
      f"= {num_fraud_augmented:,} total")

# ============================================================
# 6. Model Definition + Focal Loss
# ============================================================
class AMLDetectionModel(nn.Module):
    def __init__(self, input_dim):
        super(AMLDetectionModel, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using compute device: {device}")

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.5, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.bce = nn.BCEWithLogitsLoss(reduction='none')

    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1 - probs) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal_term = alpha_t * (1 - p_t).pow(self.gamma)
        return (focal_term * bce_loss).mean()

X_val_tensor = torch.tensor(X_val_scaled, dtype=torch.float32).to(device)
y_val_tensor = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1).to(device)
input_dim = X_train_scaled.shape[1]

# ============================================================================
# 7. HYBRID TRAINING: N_PASSES independent SEQUENTIAL-CHUNKING runs,
#    then ensemble-average the passes.
# ============================================================================
CHUNK_RATIO = 1            # legit:fraud ratio PER STAGE (try 1, 2, or 5)
N_PASSES = 4               # number of independent sequential passes (ensemble size)
EPOCHS_PER_CHUNK = 2        # epochs per chunk WITHIN a pass
BATCH_SIZE = 256
PATIENCE_STAGES = 8         # early-stop a pass if val AUC hasn't improved in this many stages
MAX_STAGES_PER_PASS = 40    # safety cap on stages per pass

chunk_size = num_fraud_augmented * CHUNK_RATIO
num_chunks_full = int(np.ceil(num_legit / chunk_size))
print(f"\nHYBRID SETUP: chunk_size={chunk_size:,} legit per stage "
      f"({num_chunks_full:,} chunks to cover full legit pool), "
      f"capped at {MAX_STAGES_PER_PASS} stages/pass, {N_PASSES} passes.")

os.makedirs("./hybrid_checkpoints", exist_ok=True)

criterion = FocalLoss(alpha=0.5, gamma=2.0)

ensemble_val_probs = np.zeros(len(y_val), dtype=np.float64)
pass_val_aucs = []

print("=" * 50)
print("STARTING HYBRID TRAINING (SEQUENTIAL CHUNKING x ENSEMBLE PASSES)")
print("=" * 50)

for pass_idx in range(N_PASSES):
    print(f"\n--- Pass {pass_idx + 1}/{N_PASSES} ---")

    rng_pass = np.random.RandomState(2000 + pass_idx)
    shuffle_idx_pass = rng_pass.permutation(num_legit)
    X_legit_shuffled = X_legit[shuffle_idx_pass]

    model = AMLDetectionModel(input_dim).to(device)
    best_pass_val_auc = 0.0
    patience_counter = 0
    best_state = None

    n_stages_this_pass = min(num_chunks_full, MAX_STAGES_PER_PASS)

    for stage_idx in range(n_stages_this_pass):
        start_i = stage_idx * chunk_size
        end_i = min((stage_idx + 1) * chunk_size, num_legit)
        X_legit_chunk = X_legit_shuffled[start_i:end_i]
        y_legit_chunk = np.zeros(len(X_legit_chunk), dtype=np.float32)

        X_stage = np.vstack([X_fraud_augmented, X_legit_chunk])
        y_stage = np.hstack([np.ones(num_fraud_augmented, dtype=np.float32), y_legit_chunk])

        stage_dataset = TensorDataset(
            torch.tensor(X_stage, dtype=torch.float32),
            torch.tensor(y_stage, dtype=torch.float32).unsqueeze(1)
        )
        stage_loader = DataLoader(stage_dataset, batch_size=BATCH_SIZE, shuffle=True)

        lr = 0.001 if stage_idx == 0 else 0.0001
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

        model.train()
        for epoch in range(EPOCHS_PER_CHUNK):
            for X_batch, y_batch in stage_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                optimizer.zero_grad()
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                loss.backward()
                optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_tensor)
            val_probs_stage = torch.sigmoid(val_logits).cpu().numpy().ravel()
            val_auc_stage = roc_auc_score(y_val, val_probs_stage)

        if val_auc_stage > best_pass_val_auc:
            best_pass_val_auc = val_auc_stage
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if (stage_idx + 1) % 5 == 0 or stage_idx == n_stages_this_pass - 1:
            print(f"  Stage {stage_idx + 1:02d}/{n_stages_this_pass} "
                  f"| Chunk [{start_i:,}:{end_i:,}] | Val ROC-AUC: {val_auc_stage:.4f}")

        if patience_counter >= PATIENCE_STAGES:
            print(f"  Early stopping this pass at stage {stage_idx + 1} "
                  f"(no improvement in {PATIENCE_STAGES} stages).")
            break

    model.load_state_dict(best_state)
    torch.save(model.state_dict(), f"./hybrid_checkpoints/pass_{pass_idx:02d}.pth")

    model.eval()
    with torch.no_grad():
        val_logits = model(X_val_tensor)
        val_probs_pass = torch.sigmoid(val_logits).cpu().numpy().ravel()

    ensemble_val_probs += val_probs_pass
    pass_auc = roc_auc_score(y_val, val_probs_pass)
    pass_val_aucs.append(pass_auc)
    print(f"Pass {pass_idx + 1} finished. Best stage Val ROC-AUC: {best_pass_val_auc:.4f}")

ensemble_val_probs /= N_PASSES
ensemble_val_auc = roc_auc_score(y_val, ensemble_val_probs)

print(f"\nPer-pass AUCs -> mean: {np.mean(pass_val_aucs):.4f}, std: {np.std(pass_val_aucs):.4f}")
print(f"Hybrid Ensemble (averaged across passes) Validation ROC-AUC: {ensemble_val_auc:.4f}")

# ============================================================
# 8. THRESHOLD CALIBRATION ON VALIDATION SET
# ============================================================
print("=" * 50)
print("THRESHOLD CALIBRATION ON VALIDATION SET (HYBRID)")
print("=" * 50)

precisions, recalls, thresholds = precision_recall_curve(y_val, ensemble_val_probs)
eps = 1e-12
f1_scores = np.zeros_like(thresholds)
for i, (p, r) in enumerate(zip(precisions[:-1], recalls[:-1])):
    f1_scores[i] = 2 * p * r / (p + r + eps)
best_idx = np.argmax(f1_scores)
best_threshold = thresholds[best_idx]
print(f"Best threshold found: {best_threshold:.4f}")
print(f"  -> Validation Precision: {precisions[best_idx]:.4f}")
print(f"  -> Validation Recall:    {recalls[best_idx]:.4f}")
print(f"  -> Validation F1:        {f1_scores[best_idx]:.4f}")

beta = 2.0
f2_scores = np.zeros_like(thresholds)
for i, (p, r) in enumerate(zip(precisions[:-1], recalls[:-1])):
    f2_scores[i] = (1 + beta**2) * p * r / (beta**2 * p + r + eps)
best_f2_idx = np.argmax(f2_scores)
best_f2_threshold = thresholds[best_f2_idx]
print(f"\n(Alternative) Recall-favoring threshold (F2-optimal): {best_f2_threshold:.4f}")
print(f"  -> Validation Precision: {precisions[best_f2_idx]:.4f}")
print(f"  -> Validation Recall:    {recalls[best_f2_idx]:.4f}")
print(f"  -> Validation F2:        {f2_scores[best_f2_idx]:.4f}")

# ============================================================
# 9. FINAL TEST SET EVALUATION
# ============================================================
X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32).to(device)

ensemble_test_probs = np.zeros(len(y_test), dtype=np.float64)
for pass_idx in range(N_PASSES):
    model = AMLDetectionModel(input_dim).to(device)
    model.load_state_dict(torch.load(f"./hybrid_checkpoints/pass_{pass_idx:02d}.pth"))
    model.eval()
    with torch.no_grad():
        test_logits = model(X_test_tensor)
        test_probs_pass = torch.sigmoid(test_logits).cpu().numpy().ravel()
    ensemble_test_probs += test_probs_pass

ensemble_test_probs /= N_PASSES
test_auc = roc_auc_score(y_test, ensemble_test_probs)

test_preds_05 = (ensemble_test_probs >= 0.5).astype(int)
precision_05, recall_05, f1_05, _ = precision_recall_fscore_support(y_test, test_preds_05, average='binary')

test_preds_cal = (ensemble_test_probs >= best_threshold).astype(int)
precision_cal, recall_cal, f1_cal, _ = precision_recall_fscore_support(y_test, test_preds_cal, average='binary')

test_preds_f2 = (ensemble_test_probs >= best_f2_threshold).astype(int)
precision_f2, recall_f2, f1_f2, _ = precision_recall_fscore_support(y_test, test_preds_f2, average='binary')

print("\n" + "=" * 50)
print("FINAL TEST SET PERFORMANCE - HYBRID (SEQUENTIAL CHUNKING x ENSEMBLE)")
print("=" * 50)
print(f"ROC-AUC Score: {test_auc:.4f}  (threshold-independent)\n")

print(f"[Fixed threshold = 0.5]")
print(f"  Precision: {precision_05:.4f}")
print(f"  Recall:    {recall_05:.4f}")
print(f"  F1-Score:  {f1_05:.4f}\n")

print(f"[Calibrated threshold = {best_threshold:.4f} (F1-optimal on val)]")
print(f"  Precision: {precision_cal:.4f}")
print(f"  Recall:    {recall_cal:.4f}")
print(f"  F1-Score:  {f1_cal:.4f}\n")

print(f"[Calibrated threshold = {best_f2_threshold:.4f} (F2-optimal on val, recall-favoring)]")
print(f"  Precision: {precision_f2:.4f}")
print(f"  Recall:    {recall_f2:.4f}")
print(f"  F1-Score:  {f1_f2:.4f}\n")

cm = confusion_matrix(y_test, test_preds_cal)
print("Confusion Matrix (F1-optimal threshold):")
print(f"  TN: {cm[0,0]:,}   FP: {cm[0,1]:,}")
print(f"  FN: {cm[1,0]:,}   TP: {cm[1,1]:,}")
