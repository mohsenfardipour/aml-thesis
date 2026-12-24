import os
import gc
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import NearestNeighbors, LocalOutlierFactor
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, roc_auc_score
from sklearn.decomposition import PCA

# ============================================================================
# STEP 0: FIX THE FEATURE SPACE, THEN RE-RUN THE DIAGNOSTICS (BEFORE vs AFTER)
# ----------------------------------------------------------------------------
# Changes relative to feature version "v1":
#   (a) log1p transform on heavy-tailed amount / count / duration features,
#       so a handful of extreme accounts no longer dominate every distance,
#       cluster, and PCA computation.
#   (b) The old `in_out_ratio` features were x / (x + eps), which is ~1 for
#       any x > 0 and 0 otherwise -> effectively a binary "has history" flag,
#       not a ratio. They are replaced by a real CROSS-ROLE flow feature:
#       for each account, total money it has RECEIVED so far (as a
#       destination) vs total money it has SENT so far (as a source):
#           log_flow_ratio = log1p(received_so_far) - log1p(sent_so_far)
#       ~0 for balanced pass-through accounts, positive for accounts that
#       mostly collect, negative for accounts that mostly distribute.
#
# The corrected features are cached as version "v2" (the existing "v1"
# cache is left untouched and is re-used here for the BEFORE comparison).
#
# Diagnostics are then run three times:
#   1) v1, all features       (before the fix)
#   2) v2, all features       (after the fix)
#   3) v2, numeric-only       (after the fix, EXCLUDING label-encoded
#                              categorical + binary columns, since distances
#                              on encoded category IDs are not meaningful)
# Comparing 1 vs 2 shows the effect of scaling; comparing 2 vs 3 shows how
# much the categorical columns were distorting the geometry.
# ============================================================================

file_path = r"C:\Users\user\Downloads\LI-Small_Trans.csv"

FEATURE_CACHE_DIR = "./feature_cache"
V1_VERSION = "v1"
V2_VERSION = "v2"
FORCE_REBUILD_V2_CACHE = False

# Nearest-legit-neighbor overlap check against the FULL legit pool
# (previous diagnostics used only a 20k legit sample, which UNDER-estimates
# overlap). Set False if it is too slow on your machine.
USE_FULL_LEGIT_FOR_OVERLAP = True
LEGIT_SAMPLE_SIZE = 20000  # still used for spread / PCA / per-feature AUC

# Columns that are label-encoded categories or binary flags (excluded in
# the "numeric-only" diagnostic run)
CATEGORICAL_AND_BINARY_COLS = [
    'Payment Format', 'Receiving Currency', 'Payment Currency',
    'From Bank', 'To Bank', 'is_cross_bank', 'is_fast_pass_through',
]

os.makedirs(FEATURE_CACHE_DIR, exist_ok=True)


# ============================================================================
# FEATURE CACHE HELPERS (same fingerprint scheme as previous scripts, so the
# existing v1 cache file is found automatically)
# ============================================================================
def csv_fingerprint(path, version):
    stat = os.stat(path)
    raw = f"{os.path.abspath(path)}|{stat.st_size}|{stat.st_mtime}|{version}"
    return hashlib.md5(raw.encode()).hexdigest()


def cache_paths(version):
    fp = csv_fingerprint(file_path, version)
    return (os.path.join(FEATURE_CACHE_DIR, f"feature_df_{fp}.pkl"),
            os.path.join(FEATURE_CACHE_DIR, f"feature_df_{fp}.meta.json"))


def find_col(possible_names, columns):
    for name in possible_names:
        if name in columns:
            return name
    return None


# ============================================================================
# V2 FEATURE ENGINEERING
# ============================================================================
def build_features_v2(path):
    print("Loading dataset...")
    df = pd.read_csv(path, low_memory=False)
    target_col = 'Is Laundering' if 'Is Laundering' in df.columns else 'isLaundering'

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

    n = len(df)
    eps = 1e-6

    # --- degree + cumulative amounts (unchanged logic from v1) ---
    print("Engineering graph-based account features...")
    df['from_acct_out_degree'] = df.groupby(col_from_acct).cumcount()
    df['to_acct_in_degree'] = df.groupby(col_to_acct).cumcount()
    df['from_acct_cum_amount_sent'] = (
        df.groupby(col_from_acct)[col_amount_paid].cumsum() - df[col_amount_paid]
    )
    df['to_acct_cum_amount_received'] = (
        df.groupby(col_to_acct)[col_amount_received].cumsum() - df[col_amount_received]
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
        df['_row_id'] = np.arange(n)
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

    from_vals = df[col_from_acct].to_numpy()
    to_vals = df[col_to_acct].to_numpy()

    # --- fan-in / fan-out (unchanged logic from v1) ---
    print("Engineering fan-in/fan-out features...")

    def expanding_nunique_prior(group_vals, other_vals):
        seen = {}
        result = np.empty(len(group_vals), dtype=np.int64)
        for i in range(len(group_vals)):
            s = seen.get(group_vals[i])
            if s is None:
                s = set()
                seen[group_vals[i]] = s
            result[i] = len(s)
            s.add(other_vals[i])
        return result

    df['from_acct_fan_out'] = expanding_nunique_prior(from_vals, to_vals)
    df['to_acct_fan_in'] = expanding_nunique_prior(to_vals, from_vals)

    # --- pass-through gap (unchanged logic from v1) ---
    print("Engineering pass-through / layering features...")
    if col_timestamp is not None:
        last_in_time = {}
        gap_hours = np.full(n, np.nan)
        ts_vals = df[col_timestamp].to_numpy()
        for i in range(n):
            prev_in = last_in_time.get(from_vals[i])
            if prev_in is not None:
                gap_hours[i] = (ts_vals[i] - prev_in) / np.timedelta64(1, 'h')
            last_in_time[to_vals[i]] = ts_vals[i]
        finite_vals = gap_hours[np.isfinite(gap_hours)]
        max_gap_fill = finite_vals.max() if len(finite_vals) > 0 else 1e6
        gap_hours = np.where(np.isfinite(gap_hours), gap_hours, max_gap_fill + 1)
        df['from_acct_pass_through_gap_hours'] = gap_hours
        df['is_fast_pass_through'] = (gap_hours <= 1.0).astype(int)
    else:
        df['from_acct_pass_through_gap_hours'] = 1e6
        df['is_fast_pass_through'] = 0

    # --- NEW (v2): corrected CROSS-ROLE flow balance per account ---
    # For both the source and the destination account of each row, look up
    # how much that account has RECEIVED so far (in any earlier row where it
    # was the destination) and SENT so far (in any earlier row where it was
    # the source). Prior rows only -> no leakage from the current row.
    print("Engineering corrected cross-role flow-balance features (v2)...")
    paid_vals = df[col_amount_paid].to_numpy(dtype=np.float64)
    recv_vals = df[col_amount_received].to_numpy(dtype=np.float64)

    received_total = {}
    sent_total = {}
    from_in = np.zeros(n)
    from_out = np.zeros(n)
    to_in = np.zeros(n)
    to_out = np.zeros(n)

    for i in range(n):
        f = from_vals[i]
        t = to_vals[i]
        from_in[i] = received_total.get(f, 0.0)
        from_out[i] = sent_total.get(f, 0.0)
        to_in[i] = received_total.get(t, 0.0)
        to_out[i] = sent_total.get(t, 0.0)
        sent_total[f] = from_out[i] + paid_vals[i]
        received_total[t] = received_total.get(t, 0.0) + recv_vals[i]

    df['from_acct_log_flow_ratio'] = np.log1p(from_in) - np.log1p(from_out)
    df['to_acct_log_flow_ratio'] = np.log1p(to_in) - np.log1p(to_out)

    # --- NEW (v2): log1p on heavy-tailed amount / count / duration columns ---
    log1p_cols = [c for c in [
        col_amount_received, col_amount_paid,
        'from_acct_out_degree', 'to_acct_in_degree',
        'from_acct_cum_amount_sent', 'to_acct_cum_amount_received',
        'from_acct_txn_count_1h', 'from_acct_fan_out', 'to_acct_fan_in',
        'from_acct_pass_through_gap_hours', 'txn_amount_ratio',
    ] if c is not None and c in df.columns]

    print(f"Applying log1p to {len(log1p_cols)} heavy-tailed columns: {log1p_cols}")
    for c in log1p_cols:
        df[c] = np.log1p(np.clip(df[c].astype(np.float64), 0, None))

    engineered_cols = [
        'from_acct_out_degree', 'to_acct_in_degree',
        'from_acct_cum_amount_sent', 'to_acct_cum_amount_received',
        'txn_amount_ratio',
        'from_acct_fraud_rate_so_far', 'to_acct_fraud_rate_so_far',
        'is_cross_bank', 'from_acct_txn_count_1h',
        'from_acct_fan_out', 'to_acct_fan_in',
        'from_acct_pass_through_gap_hours', 'is_fast_pass_through',
        'from_acct_log_flow_ratio', 'to_acct_log_flow_ratio',
    ]

    drop_cols = [c for c in df.columns if
                 ('account' in c.lower() or 'name' in c.lower() or 'id' in c.lower())
                 and c not in engineered_cols]
    if col_timestamp is not None and col_timestamp in df.columns:
        drop_cols.append(col_timestamp)

    feature_df = df.drop(columns=drop_cols, errors='ignore').copy()
    del df
    gc.collect()

    for col in feature_df.select_dtypes(include=['object']).columns:
        if col != target_col:
            feature_df[col] = LabelEncoder().fit_transform(feature_df[col].astype(str))

    feature_df = feature_df.replace([np.inf, -np.inf], 0).fillna(0)
    return feature_df, target_col, log1p_cols


# ============================================================================
# LOAD / BUILD CACHES
# ============================================================================
v2_data_path, v2_meta_path = cache_paths(V2_VERSION)
if (not FORCE_REBUILD_V2_CACHE) and os.path.exists(v2_data_path) and os.path.exists(v2_meta_path):
    print(f"V2 feature cache HIT ({v2_data_path}) -> skipping feature engineering.")
    v2_df = pd.read_pickle(v2_data_path)
    with open(v2_meta_path) as f:
        v2_target = json.load(f)["target_col"]
else:
    print("V2 feature cache MISS -> building corrected feature space (v2).")
    v2_df, v2_target, v2_log_cols = build_features_v2(file_path)
    v2_df.to_pickle(v2_data_path)
    with open(v2_meta_path, "w") as f:
        json.dump({"target_col": v2_target, "version": V2_VERSION,
                   "log1p_cols": v2_log_cols,
                   "categorical_and_binary_cols": CATEGORICAL_AND_BINARY_COLS}, f)
    print(f"V2 features cached to {v2_data_path}")

print(f"V2 feature_df: {v2_df.shape[0]:,} rows x {v2_df.shape[1]} columns")

v1_data_path, v1_meta_path = cache_paths(V1_VERSION)
v1_available = os.path.exists(v1_data_path) and os.path.exists(v1_meta_path)
if not v1_available:
    print("V1 cache not found -> the BEFORE (v1) diagnostic run will be skipped.")


# ============================================================================
# DIAGNOSTICS (same six checks as before + three additions:
#   * overlap measured against the FULL legit pool
#   * % of fraud with a (near-)identical legit feature vector
#   * sub-cluster SIZES and "variance share of the most extreme 1%")
# ============================================================================
def run_diagnostics(feature_df, target_col, label, exclude_cols=None,
                    print_feature_table=False):
    print("\n" + "#" * 70)
    print(f"# DIAGNOSTICS: {label}")
    print("#" * 70)

    cols = [c for c in feature_df.columns
            if c != target_col and not (exclude_cols and c in exclude_cols)]
    print(f"Features used ({len(cols)}): {cols}")

    X = feature_df[cols].to_numpy(dtype=np.float32)
    y = feature_df[target_col].to_numpy(dtype=np.float32)

    # same split as the modeling scripts -> diagnostics describe the same train pool
    X_train_raw, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    del X
    gc.collect()

    X_train = StandardScaler().fit_transform(X_train_raw).astype(np.float32)
    del X_train_raw
    gc.collect()

    X_fraud = X_train[y_train == 1]
    X_legit = X_train[y_train == 0]
    del X_train
    gc.collect()

    num_fraud = len(X_fraud)
    num_legit = len(X_legit)
    rng = np.random.RandomState(42)
    X_legit_sample = X_legit[rng.choice(num_legit, size=min(LEGIT_SAMPLE_SIZE, num_legit), replace=False)]

    d = {}

    # --- 1. spread ---
    fraud_spread = np.linalg.norm(X_fraud - X_fraud.mean(axis=0), axis=1)
    legit_spread = np.linalg.norm(X_legit_sample - X_legit_sample.mean(axis=0), axis=1)
    d['fraud_spread_mean'] = float(fraud_spread.mean())
    d['fraud_spread_median'] = float(np.median(fraud_spread))
    d['legit_spread_mean'] = float(legit_spread.mean())
    d['spread_ratio_mean'] = float(fraud_spread.mean() / legit_spread.mean())
    d['spread_ratio_median'] = float(np.median(fraud_spread) / np.median(legit_spread))

    sq = np.sort(fraud_spread ** 2)[::-1]
    top1 = max(1, int(0.01 * len(sq)))
    d['top1pct_fraud_variance_share'] = float(sq[:top1].sum() / sq.sum())

    print("\n[1] Spread")
    print(f"  fraud spread mean/median: {d['fraud_spread_mean']:.4f} / {d['fraud_spread_median']:.4f}")
    print(f"  legit spread mean:        {d['legit_spread_mean']:.4f}")
    print(f"  spread ratio (mean / median): {d['spread_ratio_mean']:.3f} / {d['spread_ratio_median']:.3f}")
    print(f"  share of total fraud variance from the most extreme 1% of fraud points: "
          f"{d['top1pct_fraud_variance_share'] * 100:.1f}%")

    # --- 2. overlap ---
    nn_f = NearestNeighbors(n_neighbors=2).fit(X_fraud)
    dist_ff, _ = nn_f.kneighbors(X_fraud)
    nearest_fraud = dist_ff[:, 1]

    legit_ref = X_legit if USE_FULL_LEGIT_FOR_OVERLAP else X_legit_sample
    print(f"\n[2] Overlap (nearest-neighbor search against "
          f"{len(legit_ref):,} legit points -- may take a while)...")
    nn_l = NearestNeighbors(n_neighbors=1, n_jobs=-1).fit(legit_ref)
    dist_fl, _ = nn_l.kneighbors(X_fraud)
    nearest_legit = dist_fl[:, 0]

    d['pct_fraud_closer_to_legit'] = float((nearest_legit < nearest_fraud).mean() * 100)
    d['nn_ratio_median'] = float(np.median(nearest_fraud / (nearest_legit + 1e-9)))
    d['pct_fraud_with_identical_legit'] = float((nearest_legit < 1e-3).mean() * 100)

    print(f"  nearest fraud-fraud distance median: {np.median(nearest_fraud):.4f}")
    print(f"  nearest fraud-legit distance median: {np.median(nearest_legit):.4f}")
    print(f"  >>> fraud points CLOSER to a legit point than to nearest fraud: "
          f"{d['pct_fraud_closer_to_legit']:.1f}%")
    print(f"  >>> fraud points with a (near-)IDENTICAL legit feature vector (dist < 1e-3): "
          f"{d['pct_fraud_with_identical_legit']:.1f}%")

    # --- 3. sub-cluster structure ---
    print("\n[3] Sub-cluster structure")
    sil = {}
    for k in [2, 3, 4, 5, 6, 8, 10]:
        if k >= num_fraud:
            continue
        labels_k = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X_fraud)
        sil[k] = silhouette_score(X_fraud, labels_k)
        print(f"  k={k:2d} -> silhouette {sil[k]:.4f}")
    best_k = max(sil, key=sil.get)
    sub_labels = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit_predict(X_fraud)
    sizes = sorted(np.bincount(sub_labels).tolist(), reverse=True)

    nn6 = NearestNeighbors(n_neighbors=6).fit(X_fraud)
    _, nidx = nn6.kneighbors(X_fraud)
    nidx = nidx[:, 1:]
    cross = float(np.mean(sub_labels[nidx] != sub_labels[:, None]))

    d['best_k'] = int(best_k)
    d['best_k_silhouette'] = float(sil[best_k])
    d['cluster_sizes'] = sizes
    d['largest_cluster_share'] = float(sizes[0] / num_fraud)
    d['cross_subtype_neighbor_fraction'] = cross

    print(f"  >>> best k = {best_k} (silhouette {sil[best_k]:.4f})")
    print(f"  >>> sub-cluster SIZES: {sizes}  (largest = {d['largest_cluster_share'] * 100:.1f}% of fraud)")
    print(f"  cross-subtype neighbor fraction: {cross:.4f}")

    # --- 4. LOF ---
    lof = LocalOutlierFactor(n_neighbors=min(20, num_fraud - 1))
    lof_labels = lof.fit_predict(X_fraud)
    lof_scores = -lof.negative_outlier_factor_
    d['pct_fraud_local_outliers'] = float((lof_labels == -1).mean() * 100)
    d['lof_max'] = float(lof_scores.max())
    print(f"\n[4] LOF: {d['pct_fraud_local_outliers']:.1f}% of fraud flagged as local outliers "
          f"(max LOF {d['lof_max']:.2f})")

    # --- 5. per-feature separability (rank-based -> NOT affected by log1p;
    #        only new/changed columns will differ from v1) ---
    X_legit_bal = X_legit[rng.choice(num_legit, size=num_fraud, replace=False)]
    y_diag = np.hstack([np.ones(num_fraud), np.zeros(num_fraud)])
    X_diag = np.vstack([X_fraud, X_legit_bal])
    feat = []
    for j, fname in enumerate(cols):
        try:
            auc = roc_auc_score(y_diag, X_diag[:, j])
        except ValueError:
            auc = 0.5
        feat.append((fname, auc, abs(auc - 0.5) * 2))
    feat.sort(key=lambda t: t[2], reverse=True)
    d['top5_separating_features'] = [f[0] for f in feat[:5]]

    print("\n[5] Per-feature separability")
    if print_feature_table:
        print(f"  {'Feature':<35} {'AUC':>8} {'Separability':>14}")
        for fname, auc, sep in feat:
            print(f"  {fname:<35} {auc:>8.4f} {sep:>14.4f}")
    else:
        print(f"  top 5: {d['top5_separating_features']}")

    # --- 6. PCA ---
    cv_f = np.cumsum(PCA().fit(X_fraud).explained_variance_ratio_)
    cv_l = np.cumsum(PCA().fit(X_legit_sample).explained_variance_ratio_)
    d['fraud_dims_90pct'] = int(np.searchsorted(cv_f, 0.90) + 1)
    d['legit_dims_90pct'] = int(np.searchsorted(cv_l, 0.90) + 1)
    d['n_features'] = len(cols)
    print(f"\n[6] PCA dims for 90% variance -> fraud: {d['fraud_dims_90pct']}, "
          f"legit: {d['legit_dims_90pct']} (of {len(cols)} features)")

    del X_fraud, X_legit, X_legit_sample, X_legit_bal, X_diag, legit_ref
    gc.collect()
    return d


# ============================================================================
# RUN ALL THREE DIAGNOSTIC PASSES
# ============================================================================
results = {}

if v1_available:
    v1_df = pd.read_pickle(v1_data_path)
    with open(v1_meta_path) as f:
        v1_target = json.load(f)["target_col"]
    results['v1_all'] = run_diagnostics(v1_df, v1_target, "V1 (BEFORE fix) - all features")
    del v1_df
    gc.collect()

results['v2_all'] = run_diagnostics(
    v2_df, v2_target, "V2 (AFTER fix) - all features", print_feature_table=True
)
results['v2_numeric_only'] = run_diagnostics(
    v2_df, v2_target, "V2 (AFTER fix) - numeric only (no categorical/binary)",
    exclude_cols=CATEGORICAL_AND_BINARY_COLS,
)

# ============================================================================
# SIDE-BY-SIDE COMPARISON
# ============================================================================
compare_keys = [
    'n_features',
    'spread_ratio_mean', 'spread_ratio_median', 'top1pct_fraud_variance_share',
    'pct_fraud_closer_to_legit', 'pct_fraud_with_identical_legit', 'nn_ratio_median',
    'best_k', 'best_k_silhouette', 'largest_cluster_share', 'cluster_sizes',
    'cross_subtype_neighbor_fraction',
    'pct_fraud_local_outliers', 'lof_max',
    'fraud_dims_90pct', 'legit_dims_90pct',
]

comparison = pd.DataFrame(
    {run: {k: results[run].get(k) for k in compare_keys} for run in results}
)

print("\n" + "=" * 70)
print("BEFORE vs AFTER COMPARISON (bring this table back)")
print("=" * 70)
with pd.option_context('display.max_colwidth', 60, 'display.width', 200):
    print(comparison.to_string())

os.makedirs("./diagnostics", exist_ok=True)
comparison.to_csv("./diagnostics/step0_before_after_comparison.csv")
with open("./diagnostics/step0_diagnostics_full.json", "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False, default=str)
print("\nSaved: ./diagnostics/step0_before_after_comparison.csv")
print("Saved: ./diagnostics/step0_diagnostics_full.json")
