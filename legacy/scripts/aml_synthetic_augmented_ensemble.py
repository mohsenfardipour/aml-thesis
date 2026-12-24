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

# ============================================================
# 1. Load Data
# ============================================================
file_path = r"C:\Users\user\Downloads\LI-Small_Trans.csv"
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
# 5. SYNTHETIC DATA GENERATION & BENCHMARK VALIDATION
# ----------------------------------------------------------------------------
# Reruns the Source/Benchmark validated generation from the previous script
# so this file is self-contained end-to-end. If you already have the saved
# ./synthetic_data/X_synthetic_fraud.npy from the earlier run, you can skip
# straight to loading it (see the commented-out shortcut below) instead of
# regenerating -- results will differ slightly due to random seeds if you
# rerun generation here, since IMPORTANT: X_train_scaled is re-split fresh
# each script run  unless you keep random_state=42 consistent (which we do).
# ============================================================================
print("\n" + "=" * 60)
print("SYNTHETIC DATA GENERATION & BENCHMARK VALIDATION")
print("=" * 60)

# --- Shortcut option: reuse previously saved synthetic data instead of
# regenerating (uncomment if you already ran the standalone script) ---
# X_synthetic_final = np.load("./synthetic_data/X_synthetic_fraud.npy")
# y_synthetic_final = np.load("./synthetic_data/y_synthetic_fraud.npy")

rng = np.random.RandomState(42)
shuffled_idx = rng.permutation(num_fraud_real)
half = num_fraud_real // 2
source_idx = shuffled_idx[:half]
benchmark_idx = shuffled_idx[half:half * 2]

X_source = X_fraud_real[source_idx]
X_benchmark = X_fraud_real[benchmark_idx]

print(f"Source Cluster size:    {len(X_source):,}")
print(f"Benchmark Cluster size: {len(X_benchmark):,}")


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
    X_fraud_real,  # scale-up uses ALL real train fraud (Source + Benchmark)
    n_samples=N_SYNTHETIC_TARGET,
    k_neighbors=best_k,
    factor=best_factor,
    random_state=123,
)
y_synthetic_final = np.ones(N_SYNTHETIC_TARGET, dtype=np.float32)

os.makedirs("./synthetic_data", exist_ok=True)
np.save("./synthetic_data/X_synthetic_fraud.npy", X_synthetic_final)
np.save("./synthetic_data/y_synthetic_fraud.npy", y_synthetic_final)
print(f"Generated and saved {N_SYNTHETIC_TARGET:,} synthetic fraud samples.")

# ============================================================================
# 6. COMBINE REAL + SYNTHETIC FRAUD -> AUGMENTED FRAUD POOL
# ----------------------------------------------------------------------------
# From here on, the "fraud" pool used to build each balanced bag is the
# REAL fraud samples PLUS the validated synthetic ones. This is the ONLY
# change relative to the previous ensemble script -- everything downstream
# (bagging, Focal Loss, threshold calibration) is otherwise identical, so
# any change in results can be attributed specifically to the added
# synthetic volume.
# ============================================================================
X_fraud_augmented = np.vstack([X_fraud_real, X_synthetic_final])
y_fraud_augmented = np.ones(len(X_fraud_augmented), dtype=np.float32)
num_fraud_augmented = len(X_fraud_augmented)

print(f"\nAugmented fraud pool: {num_fraud_real:,} real + {N_SYNTHETIC_TARGET:,} synthetic "
      f"= {num_fraud_augmented:,} total")

# ============================================================
# 7. Model Definition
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

# ============================================================
# 8. BALANCED BAGGING ENSEMBLE TRAINING (using AUGMENTED fraud pool)
# ============================================================
print("=" * 50)
print("BALANCED BAGGING ENSEMBLE SETUP (REAL + SYNTHETIC FRAUD)")
print("=" * 50)
print(f"Fixed Minority Samples (Real+Synthetic Fraud): {num_fraud_augmented:,}")
print(f"Total Majority Samples (Legit):                {num_legit:,}")

N_MODELS = 15
EPOCHS_PER_MODEL = 20
BATCH_SIZE = 128
PATIENCE_PER_MODEL = 4

# NOTE: since the fraud pool is now much bigger (2,852 + 20,000 = 22,852),
# each balanced bag is correspondingly bigger too (22,852 legit + 22,852
# fraud per bag instead of 2,852 + 2,852). This means fewer bags are
# needed to see the full legit pool, but each epoch takes longer -- keep
# an eye on runtime and reduce N_MODELS/EPOCHS_PER_MODEL if needed.
print(f"-> Training {N_MODELS} independent models, {EPOCHS_PER_MODEL} epochs each, "
      f"each bag = {num_fraud_augmented:,} fraud (real+synthetic) + "
      f"{num_fraud_augmented:,} legit.\n")

X_val_tensor = torch.tensor(X_val_scaled, dtype=torch.float32).to(device)
y_val_tensor = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1).to(device)

input_dim = X_train_scaled.shape[1]
FOCAL_GAMMA = 2.0
FOCAL_ALPHA = 0.5
criterion = FocalLoss(alpha=FOCAL_ALPHA, gamma=FOCAL_GAMMA)

os.makedirs("./ensemble_checkpoints_synthetic", exist_ok=True)

ensemble_val_probs = np.zeros(len(y_val), dtype=np.float64)
model_val_aucs = []

print("=" * 50)
print("STARTING BALANCED BAGGING ENSEMBLE TRAINING (AUGMENTED)")
print("=" * 50)

for m_idx in range(N_MODELS):
    rng_bag = np.random.RandomState(1000 + m_idx)
    sampled_idx = rng_bag.choice(num_legit, size=num_fraud_augmented, replace=False)
    X_legit_sample = X_legit[sampled_idx]
    y_legit_sample = np.zeros(len(X_legit_sample), dtype=np.float32)

    X_combined = np.vstack([X_fraud_augmented, X_legit_sample])
    y_combined = np.hstack([y_fraud_augmented, y_legit_sample])

    dataset = TensorDataset(
        torch.tensor(X_combined, dtype=torch.float32),
        torch.tensor(y_combined, dtype=torch.float32).unsqueeze(1)
    )
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = AMLDetectionModel(input_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

    best_model_val_auc = 0.0
    patience_counter = 0
    best_state = None

    for epoch in range(EPOCHS_PER_MODEL):
        model.train()
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_tensor)
            val_probs_epoch = torch.sigmoid(val_logits).cpu().numpy().ravel()
            val_auc_epoch = roc_auc_score(y_val, val_probs_epoch)

        if val_auc_epoch > best_model_val_auc:
            best_model_val_auc = val_auc_epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= PATIENCE_PER_MODEL:
            break

    model.load_state_dict(best_state)
    torch.save(model.state_dict(), f"./ensemble_checkpoints_synthetic/model_{m_idx:02d}.pth")

    model.eval()
    with torch.no_grad():
        val_logits = model(X_val_tensor)
        val_probs_member = torch.sigmoid(val_logits).cpu().numpy().ravel()

    ensemble_val_probs += val_probs_member
    member_auc = roc_auc_score(y_val, val_probs_member)
    model_val_aucs.append(member_auc)

    print(f"Model {m_idx + 1:02d}/{N_MODELS} | Best epoch Val ROC-AUC: {best_model_val_auc:.4f} "
          f"| Trained epochs: {epoch + 1}")

ensemble_val_probs /= N_MODELS
ensemble_val_auc = roc_auc_score(y_val, ensemble_val_probs)

print(f"\nIndividual model AUCs -> mean: {np.mean(model_val_aucs):.4f}, "
      f"std: {np.std(model_val_aucs):.4f}")
print(f"Ensemble (averaged) Validation ROC-AUC: {ensemble_val_auc:.4f}")

# ============================================================
# 9. THRESHOLD CALIBRATION ON VALIDATION SET
# ============================================================
print("=" * 50)
print("THRESHOLD CALIBRATION ON VALIDATION SET (ENSEMBLE, AUGMENTED)")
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
# 10. FINAL TEST SET EVALUATION
# ============================================================
X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32).to(device)

ensemble_test_probs = np.zeros(len(y_test), dtype=np.float64)
for m_idx in range(N_MODELS):
    model = AMLDetectionModel(input_dim).to(device)
    model.load_state_dict(torch.load(f"./ensemble_checkpoints_synthetic/model_{m_idx:02d}.pth"))
    model.eval()
    with torch.no_grad():
        test_logits = model(X_test_tensor)
        test_probs_member = torch.sigmoid(test_logits).cpu().numpy().ravel()
    ensemble_test_probs += test_probs_member

ensemble_test_probs /= N_MODELS
test_auc = roc_auc_score(y_test, ensemble_test_probs)

test_preds_05 = (ensemble_test_probs >= 0.5).astype(int)
precision_05, recall_05, f1_05, _ = precision_recall_fscore_support(
    y_test, test_preds_05, average='binary'
)

test_preds_cal = (ensemble_test_probs >= best_threshold).astype(int)
precision_cal, recall_cal, f1_cal, _ = precision_recall_fscore_support(
    y_test, test_preds_cal, average='binary'
)

test_preds_f2 = (ensemble_test_probs >= best_f2_threshold).astype(int)
precision_f2, recall_f2, f1_f2, _ = precision_recall_fscore_support(
    y_test, test_preds_f2, average='binary'
)

print("\n" + "=" * 50)
print("FINAL TEST SET PERFORMANCE - REAL+SYNTHETIC FRAUD + ENSEMBLE + FOCAL LOSS")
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
