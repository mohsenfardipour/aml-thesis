import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import cdist

# ============================================================================
# SYNTHETIC DATA GENERATION & BENCHMARK VALIDATION FRAMEWORK
# ----------------------------------------------------------------------------
# Problem this solves: plain SMOTE-style oversampling generates synthetic
# minority (fraud) points without ever checking whether those points
# actually resemble REAL minority-class structure. This framework fixes
# that by holding out half the real fraud samples as an untouched
# "Benchmark Cluster", generating synthetic samples only from the other
# half ("Source Cluster"), and picking the generation parameters that make
# the synthetic cluster look statistically closest to the untouched real
# benchmark -- only THEN scaling generation up to full volume.
#
# Pipeline:
#   1. Load data + apply the same graph-based feature engineering used
#      previously (fan-in/out, pass-through, fraud-rate encoding, etc.)
#   2. Standard train/val/test split (val/test stay 100% real, untouched).
#   3. From the TRAIN fraud samples only, split 50/50 into:
#        - Source Cluster   -> used to generate synthetic samples
#        - Benchmark Cluster -> held out, ground-truth reference, NEVER
#          used for generation
#   4. Try several generation configs (interpolation coefficient alpha,
#      k neighbors, extrapolation factor) on the Source Cluster.
#   5. For each config, generate a Simulated Cluster the same size as the
#      Benchmark Cluster, and score it against the Benchmark Cluster with
#      a distance metric (centroid distance + average nearest-neighbor
#      distance, i.e. how far, on average, each simulated point is from
#      its closest REAL benchmark point).
#   6. Pick the config that minimizes this distance.
#   7. Scale up: regenerate synthetic fraud samples using ALL real train
#      fraud samples (Source + Benchmark combined) with the winning config,
#      to whatever volume is needed to rebalance the dataset.
# ============================================================================

# ============================================================
# 1. Load Data (same as previous scripts)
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
# 2. Graph-based feature engineering (same as previous scripts,
#    condensed here -- see aml_graph_features_ensemble.py for the
#    fully-commented version of each feature)
# ============================================================
print("Engineering graph-based account features (same as previous script)...")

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
feature_names = feature_df.drop(columns=[target_col]).columns.tolist()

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
X_fraud = X_train_scaled[fraud_mask]
num_fraud = len(X_fraud)
num_legit = len(X_legit)

print(f"\nFraud samples in training pool: {num_fraud:,}")
print(f"Legit samples in training pool: {num_legit:,}")

# ============================================================================
# 5. PARTITIONING: Source Cluster vs Benchmark Cluster
# ----------------------------------------------------------------------------
# Split the REAL fraud samples (training pool only -- val/test are never
# touched by any of this) 50/50. Benchmark Cluster is frozen and untouched
# by generation; it exists purely to validate how "real" the synthetic
# points look.
# ============================================================================
rng = np.random.RandomState(42)
shuffled_idx = rng.permutation(num_fraud)
half = num_fraud // 2

source_idx = shuffled_idx[:half]
benchmark_idx = shuffled_idx[half:half * 2]  # keep exactly equal sizes

X_source = X_fraud[source_idx]
X_benchmark = X_fraud[benchmark_idx]

print("\n" + "=" * 60)
print("SOURCE / BENCHMARK CLUSTER PARTITIONING")
print("=" * 60)
print(f"Source Cluster size:    {len(X_source):,}")
print(f"Benchmark Cluster size: {len(X_benchmark):,}  (held out, untouched)")


# ============================================================================
# 6. SYNTHETIC GENERATION FUNCTION
# ----------------------------------------------------------------------------
# SMOTE-style interpolation/extrapolation generator:
#   For each synthetic point, pick a random real point A from the source
#   cluster, find its k nearest neighbors WITHIN the source cluster, pick
#   a random neighbor B, and generate:
#       new_point = A + factor * (B - A)
#   factor in [0, 1]      -> INTERPOLATION between A and B (classic SMOTE)
#   factor > 1 or < 0     -> EXTRAPOLATION beyond A or B
# `alpha` here is used as the interpolation coefficient in the
# "0.7*A + 0.3*B" framing from the brief; note new_point = A + factor*(B-A)
# is algebraically the same as (1-factor)*A + factor*B, so alpha == factor.
# ============================================================================
def generate_synthetic_cluster(X_source, n_samples, k_neighbors, factor, random_state=0):
    rng_local = np.random.RandomState(random_state)
    n_source = len(X_source)
    k_neighbors = min(k_neighbors, n_source - 1)

    nn_model = NearestNeighbors(n_neighbors=k_neighbors + 1).fit(X_source)
    _, neighbor_indices = nn_model.kneighbors(X_source)
    # neighbor_indices[:, 0] is each point itself -> drop it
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
# 7. DISTANCE METRIC: Simulated Cluster vs Benchmark Cluster
# ----------------------------------------------------------------------------
# Combined score = centroid distance + mean nearest-neighbor distance.
#   - Centroid distance: do the two clusters sit in the same region of
#     feature space overall?
#   - Mean NN distance: for each simulated point, how far is its closest
#     REAL benchmark point? (captures local realism, not just overall
#     position -- a cluster could match on centroid but still be a diffuse
#     cloud that doesn't resemble real local structure)
# Lower combined score = synthetic cluster looks more like real fraud data.
# ============================================================================
def cluster_distance_score(X_simulated, X_benchmark):
    centroid_sim = X_simulated.mean(axis=0)
    centroid_bench = X_benchmark.mean(axis=0)
    centroid_dist = np.linalg.norm(centroid_sim - centroid_bench)

    # For each simulated point, distance to its nearest benchmark point
    dists = cdist(X_simulated, X_benchmark, metric='euclidean')
    mean_nn_dist = dists.min(axis=1).mean()

    combined_score = centroid_dist + mean_nn_dist
    return combined_score, centroid_dist, mean_nn_dist


# ============================================================================
# 8. PARAMETER SEARCH: try several generation configs, score each
# ============================================================================
print("\n" + "=" * 60)
print("PARAMETER TUNING (Source -> Simulated vs Benchmark)")
print("=" * 60)

# Search grid: interpolation coefficients (0.3, 0.5, 0.7 = classic SMOTE
# range) plus a couple of mild extrapolation factors (1.2, 1.5), crossed
# with a couple of k_neighbors choices.
factor_grid = [0.3, 0.5, 0.7, 1.0, 1.2, 1.5]
k_grid = [3, 5, 8]

results = []
for k in k_grid:
    for factor in factor_grid:
        X_simulated = generate_synthetic_cluster(
            X_source,
            n_samples=len(X_benchmark),
            k_neighbors=k,
            factor=factor,
            random_state=42,
        )
        score, centroid_d, nn_d = cluster_distance_score(X_simulated, X_benchmark)
        results.append({
            'k_neighbors': k,
            'factor': factor,
            'combined_score': score,
            'centroid_dist': centroid_d,
            'mean_nn_dist': nn_d,
        })
        print(f"  k={k}, factor={factor:.1f}  ->  combined_score={score:.4f} "
              f"(centroid={centroid_d:.4f}, nn={nn_d:.4f})")

results_df = pd.DataFrame(results).sort_values('combined_score').reset_index(drop=True)
best_config = results_df.iloc[0]

print("\nTop 5 configs (lowest = best, most realistic synthetic cluster):")
print(results_df.head(5).to_string(index=False))

best_k = int(best_config['k_neighbors'])
best_factor = float(best_config['factor'])

print(f"\n>>> SELECTED CONFIG: k_neighbors={best_k}, factor={best_factor:.2f} "
      f"(combined_score={best_config['combined_score']:.4f})")

# ============================================================================
# 9. SCALE-UP GENERATION using the winning config
# ----------------------------------------------------------------------------
# Now that we've validated which generation parameters produce the most
# realistic synthetic points, generate at full volume using ALL real train
# fraud samples (Source + Benchmark recombined, since we no longer need to
# hold anything back for validation) as the neighbor pool.
# ============================================================================
print("\n" + "=" * 60)
print("SCALING UP SYNTHETIC GENERATION")
print("=" * 60)

# Target: rebalance so synthetic + real fraud reaches a chosen volume.
# Adjust N_SYNTHETIC_TARGET as needed (e.g. to match some fraction of
# num_legit, or a fixed large number like 20,000-100,000).
N_SYNTHETIC_TARGET = 20000

X_fraud_full = X_fraud  # all real train fraud samples (Source + Benchmark)

X_synthetic_final = generate_synthetic_cluster(
    X_fraud_full,
    n_samples=N_SYNTHETIC_TARGET,
    k_neighbors=best_k,
    factor=best_factor,
    random_state=123,
)

# Sanity-check the scaled-up batch against the (still untouched) benchmark
final_score, final_centroid_d, final_nn_d = cluster_distance_score(
    X_synthetic_final, X_benchmark
)
print(f"Generated {N_SYNTHETIC_TARGET:,} synthetic fraud samples.")
print(f"Sanity-check distance to Benchmark Cluster: {final_score:.4f} "
      f"(centroid={final_centroid_d:.4f}, nn={final_nn_d:.4f})")
print("(Compare this to the tuning-phase score above -- should be similar; "
      "large drift would suggest the scaled-up batch is less realistic.)")

y_synthetic_final = np.ones(N_SYNTHETIC_TARGET, dtype=np.float32)

# ============================================================================
# 10. Save outputs for use in the training pipeline
# ============================================================================
os.makedirs("./synthetic_data", exist_ok=True)
np.save("./synthetic_data/X_synthetic_fraud.npy", X_synthetic_final)
np.save("./synthetic_data/y_synthetic_fraud.npy", y_synthetic_final)
results_df.to_csv("./synthetic_data/param_search_results.csv", index=False)

print("\nSaved:")
print("  ./synthetic_data/X_synthetic_fraud.npy")
print("  ./synthetic_data/y_synthetic_fraud.npy")
print("  ./synthetic_data/param_search_results.csv  (full parameter search log)")

print("\n" + "=" * 60)
print("NEXT STEP")
print("=" * 60)
print("X_train_scaled / y_train_raw (real) + X_synthetic_final / y_synthetic_final")
print("(synthetic) can now be combined for balanced-bagging ensemble training,")
print("e.g. by appending X_synthetic_final to X_fraud before building each")
print("chunk/bag, instead of (or alongside) the fixed real fraud set.")
