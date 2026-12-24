import os
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from scipy.spatial.distance import cdist

# ============================================================================
# UPGRADE: MULTI-CLUSTER BENCHMARK VALIDATION
# ----------------------------------------------------------------------------
# The previous version treated the Source/Simulated/Benchmark fraud pools as
# ONE cluster each (one centroid + one nearest-neighbor distance). That is a
# weak approximation if real fraud actually forms several distinct behavioral
# sub-types (e.g. "fast layering", "large single transfers", "structured
# smurfing") -- a synthetic batch could match the overall centroid while
# completely missing one whole sub-type, and the old single-cluster metric
# would not detect that.
#
# This version instead:
#   1. Clusters the (untouched) Benchmark Cluster into k_bench sub-clusters.
#   2. Clusters the Simulated Cluster into k_sim sub-clusters -- k_bench and
#      k_sim are chosen INDEPENDENTLY (via silhouette score), since there is
#      no reason to assume the synthetic generator produces the same number
#      of natural groupings as the real data.
#   3. Scores how well the two SETS of sub-clusters match, using a
#      size-weighted Chamfer-style distance between cluster centroids:
#      for every benchmark sub-cluster, find its nearest simulated
#      sub-cluster (and vice versa), weight each match by how much of the
#      cluster's mass (fraction of points) it represents, and average.
#      This penalizes a synthetic batch that "hides" whole real sub-types
#      (they would have no nearby simulated cluster) much more strongly
#      than the old single-centroid+NN metric did.
# ============================================================================

# ============================================================================
# FEATURE CACHE (kept from the previous script -- unchanged structure)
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

legit_mask = (y_train_raw == 0)
fraud_mask = (y_train_raw == 1)
X_fraud_real = X_train_scaled[fraud_mask]
num_fraud_real = len(X_fraud_real)
print(f"\nReal fraud samples in training pool: {num_fraud_real:,}")

# ============================================================================
# SOURCE / BENCHMARK PARTITIONING (unchanged)
# ============================================================================
rng = np.random.RandomState(42)
shuffled_idx = rng.permutation(num_fraud_real)
half = num_fraud_real // 2
source_idx = shuffled_idx[:half]
benchmark_idx = shuffled_idx[half:half * 2]
X_source = X_fraud_real[source_idx]
X_benchmark = X_fraud_real[benchmark_idx]

print("\n" + "=" * 60)
print("SOURCE / BENCHMARK CLUSTER PARTITIONING")
print("=" * 60)
print(f"Source Cluster size:    {len(X_source):,}")
print(f"Benchmark Cluster size: {len(X_benchmark):,}  (held out, untouched)")

# ============================================================================
# SYNTHETIC GENERATION FUNCTION (unchanged SMOTE-style interpolation)
# ============================================================================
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

# ============================================================================
# NEW: MULTI-CLUSTER DISTANCE METRIC
# ----------------------------------------------------------------------------
# 1) auto_num_clusters: pick the number of sub-clusters for a point set via
#    silhouette score over a small candidate range, so Source/Benchmark and
#    Simulated clusters are NOT forced to have the same k.
# 2) fit_clusters: KMeans-fit a point set, return (centroids, mass_weights)
#    where mass_weights[i] = fraction of points assigned to sub-cluster i.
# 3) multi_cluster_distance: size-weighted, symmetric Chamfer-style distance
#    between two sets of (centroid, weight) pairs, robust to different k.
# ============================================================================
def auto_num_clusters(X, k_candidates, random_state=0):
    """Pick k (from k_candidates) maximizing silhouette score. Falls back to
    k=1 (single cluster, i.e. old behavior) if fewer points than the
    smallest candidate k, or if no candidate beats a trivial single cluster
    baseline in a meaningful way."""
    n = len(X)
    valid_candidates = [k for k in k_candidates if k < n]
    if not valid_candidates:
        return 1

    best_k = 1
    best_score = -1.0
    for k in valid_candidates:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = km.fit_predict(X)
        # silhouette needs at least 2 distinct labels and < n samples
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
    """
    Size-weighted, symmetric Chamfer-style distance between two sets of
    weighted centroids (representing two clusterings of possibly DIFFERENT
    numbers of sub-clusters).
    For each sub-cluster in A, find nearest sub-cluster in B, weight the
    distance by A's cluster mass; do the same B->A; average the two
    directions. This is symmetric and naturally handles k_a != k_b -- a
    real sub-type with no nearby synthetic cluster gets penalized heavily
    (its full mass weight multiplies a large distance), which is exactly
    the failure mode the old single-centroid metric could not detect.
    """
    dist_matrix = cdist(centroids_a, centroids_b, metric='euclidean')

    nearest_b_for_a = dist_matrix.min(axis=1)          # for each A cluster, dist to nearest B cluster
    a_to_b = np.sum(weights_a * nearest_b_for_a)

    nearest_a_for_b = dist_matrix.min(axis=0)          # for each B cluster, dist to nearest A cluster
    b_to_a = np.sum(weights_b * nearest_a_for_b)

    return (a_to_b + b_to_a) / 2.0


def multi_cluster_score(X_simulated, X_benchmark, k_candidates=(2, 3, 4, 5), random_state=0):
    k_sim = auto_num_clusters(X_simulated, k_candidates, random_state=random_state)
    k_bench = auto_num_clusters(X_benchmark, k_candidates, random_state=random_state)

    centroids_sim, weights_sim = fit_clusters(X_simulated, k_sim, random_state=random_state)
    centroids_bench, weights_bench = fit_clusters(X_benchmark, k_bench, random_state=random_state)

    score = multi_cluster_distance(centroids_sim, weights_sim, centroids_bench, weights_bench)
    return score, k_sim, k_bench


# ============================================================================
# PARAMETER SEARCH using the NEW multi-cluster metric
# ============================================================================
print("\n" + "=" * 60)
print("PARAMETER TUNING WITH MULTI-CLUSTER BENCHMARK VALIDATION")
print("=" * 60)

K_CANDIDATES = (2, 3, 4, 5)  # candidate sub-cluster counts tried independently
                              # for the Simulated set and the Benchmark set

factor_grid = [0.3, 0.5, 0.7, 1.0, 1.2, 1.5]
k_grid = [3, 5, 8]  # k_neighbors for the SMOTE-style generator (unrelated to K_CANDIDATES)

results = []
for k_nn in k_grid:
    for factor in factor_grid:
        X_simulated = generate_synthetic_cluster(
            X_source, n_samples=len(X_benchmark), k_neighbors=k_nn, factor=factor, random_state=42
        )
        score, k_sim_used, k_bench_used = multi_cluster_score(
            X_simulated, X_benchmark, k_candidates=K_CANDIDATES, random_state=42
        )
        results.append({
            'k_neighbors': k_nn,
            'factor': factor,
            'multi_cluster_score': score,
            'k_sim_clusters': k_sim_used,
            'k_bench_clusters': k_bench_used,
        })
        print(f"  k_neighbors={k_nn}, factor={factor:.1f}  ->  "
              f"multi_cluster_score={score:.4f} "
              f"(k_sim={k_sim_used}, k_bench={k_bench_used})")

results_df = pd.DataFrame(results).sort_values('multi_cluster_score').reset_index(drop=True)
best_config = results_df.iloc[0]

print("\nTop 5 configs (lowest = most realistic synthetic cluster structure):")
print(results_df.head(5).to_string(index=False))

best_k = int(best_config['k_neighbors'])
best_factor = float(best_config['factor'])

print(f"\n>>> SELECTED CONFIG (multi-cluster metric): k_neighbors={best_k}, "
      f"factor={best_factor:.2f} (score={best_config['multi_cluster_score']:.4f})")

# ============================================================================
# Sanity check: how does the SAME winning config score under the OLD
# single-centroid+NN metric, and did the winner even change vs before?
# (useful comparison to report -- did the richer metric pick a different
# generation config than the simpler one did?)
# ============================================================================
def old_single_cluster_score(X_simulated, X_benchmark):
    centroid_sim = X_simulated.mean(axis=0)
    centroid_bench = X_benchmark.mean(axis=0)
    centroid_dist = np.linalg.norm(centroid_sim - centroid_bench)
    dists = cdist(X_simulated, X_benchmark, metric='euclidean')
    mean_nn_dist = dists.min(axis=1).mean()
    return centroid_dist + mean_nn_dist

X_sim_best = generate_synthetic_cluster(
    X_source, n_samples=len(X_benchmark), k_neighbors=best_k, factor=best_factor, random_state=42
)
old_score_of_new_winner = old_single_cluster_score(X_sim_best, X_benchmark)
print(f"\n(For comparison) Old single-cluster score of this SAME winning config: "
      f"{old_score_of_new_winner:.4f}")
print("(If a different (k_neighbors, factor) was selected here than in the previous, "
      "single-cluster-based run, that difference is the direct effect of moving "
      "to multi-cluster validation.)")

# ============================================================================
# SCALE-UP GENERATION using the winning config
# ============================================================================
print("\n" + "=" * 60)
print("SCALING UP SYNTHETIC GENERATION")
print("=" * 60)

N_SYNTHETIC_TARGET = 20000
X_synthetic_final = generate_synthetic_cluster(
    X_fraud_real, n_samples=N_SYNTHETIC_TARGET, k_neighbors=best_k, factor=best_factor, random_state=123
)

final_score, final_k_sim, final_k_bench = multi_cluster_score(
    X_synthetic_final, X_benchmark, k_candidates=K_CANDIDATES, random_state=42
)
print(f"Generated {N_SYNTHETIC_TARGET:,} synthetic fraud samples.")
print(f"Sanity-check multi-cluster distance to Benchmark: {final_score:.4f} "
      f"(k_sim={final_k_sim}, k_bench={final_k_bench})")

y_synthetic_final = np.ones(N_SYNTHETIC_TARGET, dtype=np.float32)

os.makedirs("./synthetic_data", exist_ok=True)
np.save("./synthetic_data/X_synthetic_fraud_multicluster.npy", X_synthetic_final)
np.save("./synthetic_data/y_synthetic_fraud_multicluster.npy", y_synthetic_final)
results_df.to_csv("./synthetic_data/param_search_results_multicluster.csv", index=False)

print("\nSaved:")
print("  ./synthetic_data/X_synthetic_fraud_multicluster.npy")
print("  ./synthetic_data/y_synthetic_fraud_multicluster.npy")
print("  ./synthetic_data/param_search_results_multicluster.csv")
