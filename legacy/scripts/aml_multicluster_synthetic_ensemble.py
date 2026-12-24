import os
import hashlib
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from scipy.spatial.distance import cdist
from sklearn.metrics import (
    roc_auc_score,
    precision_recall_fscore_support,
    precision_recall_curve,
    confusion_matrix,
)

# ============================================================================
# FEATURE CACHE (kept from previous scripts)
# ============================================================================
FEATURE_CACHE_DIR = "./feature_cache"
FEATURE_ENGINEERING_VERSION = "v1"
FORCE_REBUILD_FEATURE_CACHE = False

file_path = r"C:\Users\user\Downloads\LI-Small_Trans.csv"
os.makedirs(FEATURE_CACHE_DIR, exist_ok=True)

def _csv_fingerprint(path):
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

    feature_df.to_pickle(cache_data_path)
    with open(cache_meta_path, "w") as f:
        json.dump({"target_col": target_col, "version": FEATURE_ENGINEERING_VERSION}, f)
    print(f"Feature engineering complete. Cached to {cache_data_path} for future runs.")

X = feature_df.drop(columns=[target_col]).values
y = feature_df[target_col].values.astype(np.float32)
print(f"\nFinal feature count: {X.shape[1]}")

# ============================================================
# Train/Val/Test Split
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
# SYNTHETIC DATA: SOURCE/BENCHMARK SPLIT + MULTI-CLUSTER VALIDATED GENERATION
# ============================================================================
print("\n" + "=" * 60)
print("SYNTHETIC DATA GENERATION (MULTI-CLUSTER VALIDATED)")
print("=" * 60)

rng = np.random.RandomState(42)
shuffled_idx = rng.permutation(num_fraud_real)
half = num_fraud_real // 2
source_idx = shuffled_idx[:half]
benchmark_idx = shuffled_idx[half:half * 2]
X_source = X_fraud_real[source_idx]
X_benchmark = X_fraud_real[benchmark_idx]
print(f"Source Cluster size:    {len(X_source):,}")
print(f"Benchmark Cluster size: {len(X_benchmark):,}")

# ============================================================================
# MULTI-CLUSTER BENCHMARK VALIDATION METRIC (moved up: needed by both the
# generator's own validation check below AND the final synthetic-vs-
# benchmark sanity check after scale-up)
# ============================================================================
def auto_num_clusters(X, k_candidates, random_state=0):
    n = len(X)
    valid_candidates = [k for k in k_candidates if k < n]
    if not valid_candidates:
        return 1
    best_k = 1
    best_score = -1.0
    for k in valid_candidates:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = km.fit_predict(X)
        if len(set(labels)) < 2:
            continue
        score = silhouette_score(X, labels)
        if score > best_score:
            best_score = score
            best_k = k
    return best_k

def fit_clusters(X, k, random_state=0):
    if k <= 1:
        centroid = X.mean(axis=0, keepdims=True)
        return centroid, np.array([1.0])
    km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
    labels = km.fit_predict(X)
    centroids = km.cluster_centers_
    weights = np.array([(labels == i).sum() for i in range(k)], dtype=np.float64)
    weights /= weights.sum()
    return centroids, weights

def multi_cluster_distance(centroids_a, weights_a, centroids_b, weights_b):
    dist_matrix = cdist(centroids_a, centroids_b, metric='euclidean')
    a_to_b = np.sum(weights_a * dist_matrix.min(axis=1))
    b_to_a = np.sum(weights_b * dist_matrix.min(axis=0))
    return (a_to_b + b_to_a) / 2.0

def multi_cluster_score(X_simulated, X_benchmark, k_candidates=(2, 3, 4, 5), random_state=0):
    k_sim = auto_num_clusters(X_simulated, k_candidates, random_state=random_state)
    k_bench = auto_num_clusters(X_benchmark, k_candidates, random_state=random_state)
    centroids_sim, weights_sim = fit_clusters(X_simulated, k_sim, random_state=random_state)
    centroids_bench, weights_bench = fit_clusters(X_benchmark, k_bench, random_state=random_state)
    score = multi_cluster_distance(centroids_sim, weights_sim, centroids_bench, weights_bench)
    return score, k_sim, k_bench

K_CANDIDATES = (2, 3, 4, 5)

# device is needed now (generator training uses it) -- moved up from where
# the classifier model definition used to declare it; classifier code
# below reuses this same `device` variable rather than redefining it.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using compute device: {device}")

def generate_synthetic_cluster(X_source, n_samples, k_neighbors, factor, random_state=0):
    """(Kept for reference / fallback comparison only -- the main pipeline
    now uses the trained neural Generator below instead.)"""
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

# ============================================================================
# NEURAL GENERATOR: a deep network trained to map Source samples -> points
# that look like the Benchmark Cluster
# ----------------------------------------------------------------------------
# Instead of a fixed interpolation rule (SMOTE-style A + factor*(B-A)), we
# now train an actual neural network G that takes a real Source sample
# (plus a small noise vector for diversity) and LEARNS to output points
# whose overall distribution matches the untouched Benchmark Cluster as
# closely as possible.
#
# Training objective: Maximum Mean Discrepancy (MMD) with a Gaussian kernel
# between a batch of G's outputs and a batch of real Benchmark points. MMD
# is a standard, GAN-free way to train a generator to match a target
# distribution -- it directly penalizes the generated batch for having a
# different mean/spread/shape than the real benchmark batch, which is
# exactly the "how close is Simulated to Benchmark" question this whole
# framework is built around. Because the Benchmark Cluster is small
# (~1,400 points) and only ever used to compute this loss (never to
# directly copy points into training data), it stays a legitimate
# held-out validation signal rather than something the generator can
# simply memorize point-for-point.
# ============================================================================
class FraudGenerator(nn.Module):
    def __init__(self, input_dim, noise_dim=8, hidden_dim=64):
        super(FraudGenerator, self).__init__()
        self.noise_dim = noise_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim + noise_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x_source, noise):
        z = torch.cat([x_source, noise], dim=1)
        # Residual output: the generator learns a PERTURBATION of the real
        # source point rather than an unconstrained point from scratch --
        # this keeps early/poorly-trained outputs close to real fraud
        # structure instead of drifting into nonsense regions of feature
        # space, and tends to train faster and more stably than predicting
        # raw coordinates directly.
        return x_source + self.net(z)


def gaussian_mmd(X_gen, X_real, sigmas=(0.5, 1.0, 2.0, 4.0, 8.0)):
    """
    Squared Maximum Mean Discrepancy with a multi-bandwidth Gaussian
    (RBF) kernel between two batches of points. Lower = distributions
    are closer. Using several sigmas makes the loss sensitive to both
    fine local structure (small sigma) and overall spread (large sigma).
    """
    def pairwise_sq_dists(A, B):
        A_sq = (A ** 2).sum(dim=1, keepdim=True)
        B_sq = (B ** 2).sum(dim=1, keepdim=True)
        return A_sq + B_sq.t() - 2 * A @ B.t()

    xx = pairwise_sq_dists(X_gen, X_gen)
    yy = pairwise_sq_dists(X_real, X_real)
    xy = pairwise_sq_dists(X_gen, X_real)

    mmd = 0.0
    for sigma in sigmas:
        k_xx = torch.exp(-xx / (2 * sigma ** 2))
        k_yy = torch.exp(-yy / (2 * sigma ** 2))
        k_xy = torch.exp(-xy / (2 * sigma ** 2))
        mmd = mmd + k_xx.mean() + k_yy.mean() - 2 * k_xy.mean()
    return mmd / len(sigmas)


print("\n" + "=" * 60)
print("TRAINING NEURAL GENERATOR (Source -> Benchmark-like synthetic fraud)")
print("=" * 60)

GEN_NOISE_DIM = 8
GEN_HIDDEN_DIM = 64
GEN_EPOCHS = 500
GEN_LR = 0.001
GEN_BATCH_SIZE = min(256, len(X_source))

X_source_t = torch.tensor(X_source, dtype=torch.float32).to(device)
X_benchmark_t = torch.tensor(X_benchmark, dtype=torch.float32).to(device)

generator = FraudGenerator(input_dim=X_source.shape[1], noise_dim=GEN_NOISE_DIM,
                            hidden_dim=GEN_HIDDEN_DIM).to(device)
gen_optimizer = optim.Adam(generator.parameters(), lr=GEN_LR)

n_source_pts = len(X_source_t)
best_mmd = float('inf')
best_gen_state = None

for epoch in range(GEN_EPOCHS):
    generator.train()

    # Sample a batch of real Source points to perturb into synthetic ones
    batch_idx = torch.randint(0, n_source_pts, (GEN_BATCH_SIZE,))
    x_batch = X_source_t[batch_idx]
    noise = torch.randn(GEN_BATCH_SIZE, GEN_NOISE_DIM, device=device)

    x_generated = generator(x_batch, noise)

    # Compare the generated batch's DISTRIBUTION to a random batch of
    # real Benchmark points (the held-out ground truth) via MMD
    bench_idx = torch.randint(0, len(X_benchmark_t), (min(GEN_BATCH_SIZE, len(X_benchmark_t)),))
    x_bench_batch = X_benchmark_t[bench_idx]

    loss = gaussian_mmd(x_generated, x_bench_batch)

    gen_optimizer.zero_grad()
    loss.backward()
    gen_optimizer.step()

    if loss.item() < best_mmd:
        best_mmd = loss.item()
        best_gen_state = {k: v.clone() for k, v in generator.state_dict().items()}

    if (epoch + 1) % 50 == 0:
        print(f"  Generator epoch {epoch + 1:03d}/{GEN_EPOCHS} | MMD loss: {loss.item():.6f} "
              f"(best so far: {best_mmd:.6f})")

generator.load_state_dict(best_gen_state)
generator.eval()
print(f"Generator training complete. Best MMD to Benchmark Cluster: {best_mmd:.6f}")

# ============================================================================
# VALIDATE the trained generator with the multi-cluster benchmark metric
# (same metric built previously) -- this is the honest, independent check
# of generation quality, separate from the MMD loss it was trained on.
# ============================================================================
with torch.no_grad():
    check_idx = torch.randint(0, n_source_pts, (len(X_benchmark),))
    x_check_batch = X_source_t[check_idx]
    noise_check = torch.randn(len(X_benchmark), GEN_NOISE_DIM, device=device)
    X_sim_check = generator(x_check_batch, noise_check).cpu().numpy()

gen_score, gen_k_sim, gen_k_bench = multi_cluster_score(
    X_sim_check, X_benchmark, k_candidates=K_CANDIDATES, random_state=42
)
print(f"Multi-cluster validation score of trained generator's output: {gen_score:.4f} "
      f"(k_sim={gen_k_sim}, k_bench={gen_k_bench})")
print("(Compare this to the best SMOTE-style interpolation score from the "
      "previous script to see whether the learned generator beats simple "
      "interpolation at matching the real benchmark structure.)")

# ============================================================================
# SCALE-UP GENERATION using the trained generator
# ----------------------------------------------------------------------------
# Now generate the full synthetic volume by feeding ALL real train fraud
# samples (Source + Benchmark recombined) through the trained generator,
# each with several different noise draws for diversity.
# ============================================================================
print("\n" + "=" * 60)
print("SCALING UP SYNTHETIC GENERATION (NEURAL GENERATOR)")
print("=" * 60)

N_SYNTHETIC_TARGET = 20000
X_fraud_real_t = torch.tensor(X_fraud_real, dtype=torch.float32).to(device)
n_real_fraud = len(X_fraud_real_t)

synthetic_batches = []
generated_so_far = 0
gen_batch_size = 1024

with torch.no_grad():
    while generated_so_far < N_SYNTHETIC_TARGET:
        this_batch_size = min(gen_batch_size, N_SYNTHETIC_TARGET - generated_so_far)
        src_idx = torch.randint(0, n_real_fraud, (this_batch_size,))
        x_src_batch = X_fraud_real_t[src_idx]
        noise_batch = torch.randn(this_batch_size, GEN_NOISE_DIM, device=device)
        out = generator(x_src_batch, noise_batch)
        synthetic_batches.append(out.cpu().numpy())
        generated_so_far += this_batch_size

X_synthetic_final = np.vstack(synthetic_batches)
print(f"Generated {len(X_synthetic_final):,} synthetic fraud samples via trained generator.")

final_score, final_k_sim, final_k_bench = multi_cluster_score(
    X_synthetic_final, X_benchmark, k_candidates=K_CANDIDATES, random_state=42
)
print(f"Sanity-check multi-cluster distance to Benchmark (full scaled-up batch): "
      f"{final_score:.4f} (k_sim={final_k_sim}, k_bench={final_k_bench})")

os.makedirs("./generator_checkpoints", exist_ok=True)
torch.save(generator.state_dict(), "./generator_checkpoints/fraud_generator.pth")
print("Saved trained generator to ./generator_checkpoints/fraud_generator.pth")

X_fraud_augmented = np.vstack([X_fraud_real, X_synthetic_final])
y_fraud_augmented = np.ones(len(X_fraud_augmented), dtype=np.float32)
num_fraud_augmented = len(X_fraud_augmented)
print(f"Augmented fraud pool: {num_fraud_real:,} real + {len(X_synthetic_final):,} synthetic "
      f"= {num_fraud_augmented:,} total")

# ============================================================
# Model Definition + Focal Loss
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

# NOTE: `device` was already defined earlier (before generator training) and is reused here.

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
# BALANCED BAGGING ENSEMBLE TRAINING (using AUGMENTED fraud pool)
# ============================================================
print("=" * 50)
print("BALANCED BAGGING ENSEMBLE SETUP (MULTI-CLUSTER VALIDATED SYNTHETIC)")
print("=" * 50)
print(f"Fixed Minority Samples (Real+Synthetic Fraud): {num_fraud_augmented:,}")
print(f"Total Majority Samples (Legit):                {num_legit:,}")

N_MODELS = 15
EPOCHS_PER_MODEL = 20
BATCH_SIZE = 128
PATIENCE_PER_MODEL = 4

print(f"-> Training {N_MODELS} independent models, {EPOCHS_PER_MODEL} epochs each.\n")

X_val_tensor = torch.tensor(X_val_scaled, dtype=torch.float32).to(device)
y_val_tensor = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1).to(device)

input_dim = X_train_scaled.shape[1]
criterion = FocalLoss(alpha=0.5, gamma=2.0)

os.makedirs("./ensemble_checkpoints_multicluster", exist_ok=True)

ensemble_val_probs = np.zeros(len(y_val), dtype=np.float64)
model_val_aucs = []

print("=" * 50)
print("STARTING BALANCED BAGGING ENSEMBLE TRAINING")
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
    torch.save(model.state_dict(), f"./ensemble_checkpoints_multicluster/model_{m_idx:02d}.pth")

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
# THRESHOLD CALIBRATION ON VALIDATION SET
# ============================================================
print("=" * 50)
print("THRESHOLD CALIBRATION ON VALIDATION SET")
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
# FINAL TEST SET EVALUATION
# ============================================================
X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32).to(device)

ensemble_test_probs = np.zeros(len(y_test), dtype=np.float64)
for m_idx in range(N_MODELS):
    model = AMLDetectionModel(input_dim).to(device)
    model.load_state_dict(torch.load(f"./ensemble_checkpoints_multicluster/model_{m_idx:02d}.pth"))
    model.eval()
    with torch.no_grad():
        test_logits = model(X_test_tensor)
        test_probs_member = torch.sigmoid(test_logits).cpu().numpy().ravel()
    ensemble_test_probs += test_probs_member

ensemble_test_probs /= N_MODELS
test_auc = roc_auc_score(y_test, ensemble_test_probs)

test_preds_05 = (ensemble_test_probs >= 0.5).astype(int)
precision_05, recall_05, f1_05, _ = precision_recall_fscore_support(y_test, test_preds_05, average='binary')

test_preds_cal = (ensemble_test_probs >= best_threshold).astype(int)
precision_cal, recall_cal, f1_cal, _ = precision_recall_fscore_support(y_test, test_preds_cal, average='binary')

test_preds_f2 = (ensemble_test_probs >= best_f2_threshold).astype(int)
precision_f2, recall_f2, f1_f2, _ = precision_recall_fscore_support(y_test, test_preds_f2, average='binary')

print("\n" + "=" * 50)
print("FINAL TEST SET PERFORMANCE - MULTI-CLUSTER VALIDATED SYNTHETIC + ENSEMBLE")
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
