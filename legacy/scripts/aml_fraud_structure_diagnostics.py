import os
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
from scipy.spatial.distance import pdist

# ============================================================================
# DIAGNOSTIC ANALYSIS: characterizing the fraud class's structure
# ----------------------------------------------------------------------------
# Goal: produce concrete, numeric evidence about WHY SMOTE-style
# interpolation/extrapolation struggles here, so the next imbalance-
# handling strategy is chosen based on the data's actual shape rather than
# by trial and error. Every metric below targets a specific SMOTE
# assumption/weakness:
#
#   1. Intra-class density & spread (fraud vs legit)     -> is fraud a
#      tight cluster (SMOTE-friendly) or diffuse/sparse (SMOTE-hostile)?
#   2. Nearest-neighbor distance ratio (fraud-to-fraud vs fraud-to-legit)
#      -> does interpolating between two fraud points risk landing closer
#      to legit territory than to real fraud? (SMOTE's core blind spot)
#   3. Sub-cluster structure of fraud (multi-modality)    -> is fraud one
#      population or several distinct behavioral types? SMOTE interpolates
#      blindly between ANY two neighbors, including across different
#      sub-types, which can generate points that belong to NEITHER type.
#   4. Local Outlier Factor of fraud points                -> how many real
#      fraud points are themselves near-outliers even within the fraud
#      class? Interpolating from/to an outlier produces unreliable synthetic
#      points.
#   5. Per-feature class separability (point-biserial / AUC per feature)
#      -> which features actually carry fraud signal vs noise; SMOTE
#      interpolates uniformly across ALL features including pure-noise
#      ones, diluting the useful signal in every synthetic point.
#   6. Global manifold dimensionality (PCA variance)       -> does fraud
#      occupy a lower-dimensional manifold within the feature space, which
#      linear interpolation could actually exploit well, or is it spread
#      across many dimensions with little structure?
# ============================================================================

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
    print(f"Feature cache HIT ({cache_data_path}) -> skipping CSV load + feature engineering.")
    feature_df = pd.read_pickle(cache_data_path)
    with open(cache_meta_path) as f:
        cache_meta = json.load(f)
    target_col = cache_meta["target_col"]
    print(f"Loaded cached feature_df: {feature_df.shape[0]:,} rows x {feature_df.shape[1]} columns.")
else:
    raise RuntimeError(
        "No feature cache found. Run one of the previous full pipeline scripts "
        "once first (e.g. aml_graph_features_ensemble.py) to build and cache "
        "feature_df, then re-run this diagnostic script."
    )

X = feature_df.drop(columns=[target_col]).values
y = feature_df[target_col].values.astype(np.float32)
feature_names = feature_df.drop(columns=[target_col]).columns.tolist()
print(f"\nFinal feature count: {X.shape[1]}")

# ============================================================
# Train split (diagnostics run on the TRAIN fraud/legit pools only,
# same split logic as the modeling scripts, so findings transfer directly)
# ============================================================
X_train_raw, X_temp, y_train_raw, y_temp = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_raw)

legit_mask = (y_train_raw == 0)
fraud_mask = (y_train_raw == 1)
X_legit = X_train_scaled[legit_mask]
X_fraud = X_train_scaled[fraud_mask]
num_legit = len(X_legit)
num_fraud = len(X_fraud)

print(f"Fraud samples: {num_fraud:,}")
print(f"Legit samples: {num_legit:,}")

# For speed, use a random legit subsample for any fraud-vs-legit distance
# computation (comparing against all 5.5M legit points is unnecessary and
# slow; a representative sample is statistically sufficient)
LEGIT_SAMPLE_SIZE = 20000
rng = np.random.RandomState(42)
legit_sample_idx = rng.choice(num_legit, size=min(LEGIT_SAMPLE_SIZE, num_legit), replace=False)
X_legit_sample = X_legit[legit_sample_idx]

diagnostics = {}

# ============================================================================
# 1. INTRA-CLASS DENSITY & SPREAD
# ============================================================================
print("\n" + "=" * 60)
print("1. INTRA-CLASS DENSITY & SPREAD")
print("=" * 60)

fraud_centroid = X_fraud.mean(axis=0)
fraud_spread = np.linalg.norm(X_fraud - fraud_centroid, axis=1)
legit_sample_centroid = X_legit_sample.mean(axis=0)
legit_spread = np.linalg.norm(X_legit_sample - legit_sample_centroid, axis=1)

print(f"Fraud spread from own centroid  -> mean: {fraud_spread.mean():.4f}, "
      f"std: {fraud_spread.std():.4f}, median: {np.median(fraud_spread):.4f}")
print(f"Legit spread from own centroid  -> mean: {legit_spread.mean():.4f}, "
      f"std: {legit_spread.std():.4f}, median: {np.median(legit_spread):.4f}")

spread_ratio = fraud_spread.mean() / legit_spread.mean()
print(f"Fraud-to-legit spread ratio: {spread_ratio:.3f} "
      f"({'fraud is MORE diffuse than legit' if spread_ratio > 1 else 'fraud is TIGHTER than legit'})")
diagnostics['fraud_spread_mean'] = float(fraud_spread.mean())
diagnostics['legit_spread_mean'] = float(legit_spread.mean())
diagnostics['spread_ratio_fraud_to_legit'] = float(spread_ratio)

# ============================================================================
# 2. NEAREST-NEIGHBOR DISTANCE RATIO (core SMOTE blind spot)
# ----------------------------------------------------------------------------
# For each fraud point: distance to its nearest FRAUD neighbor vs distance
# to its nearest LEGIT neighbor. If these are similar (ratio near 1), fraud
# points are about as close to legit territory as to each other -- meaning
# ANY interpolation between two fraud points has a real risk of landing in
# a region legit points also occupy, not a "safe" fraud-only zone.
# ============================================================================
print("\n" + "=" * 60)
print("2. NEAREST-NEIGHBOR DISTANCE RATIO (fraud-fraud vs fraud-legit)")
print("=" * 60)

nn_fraud = NearestNeighbors(n_neighbors=2).fit(X_fraud)  # k=2: self + nearest other fraud
dist_ff, _ = nn_fraud.kneighbors(X_fraud)
nearest_fraud_dist = dist_ff[:, 1]  # column 0 is the point itself (distance 0)

nn_legit = NearestNeighbors(n_neighbors=1).fit(X_legit_sample)
dist_fl, _ = nn_legit.kneighbors(X_fraud)
nearest_legit_dist = dist_fl[:, 0]

nn_ratio = nearest_fraud_dist / (nearest_legit_dist + 1e-9)
print(f"Nearest fraud-fraud distance  -> mean: {nearest_fraud_dist.mean():.4f}, "
      f"median: {np.median(nearest_fraud_dist):.4f}")
print(f"Nearest fraud-legit distance  -> mean: {nearest_legit_dist.mean():.4f}, "
      f"median: {np.median(nearest_legit_dist):.4f}")
print(f"Ratio (fraud-fraud / fraud-legit) -> mean: {nn_ratio.mean():.3f}, median: {np.median(nn_ratio):.3f}")
pct_closer_to_legit = (nearest_legit_dist < nearest_fraud_dist).mean() * 100
print(f">>> {pct_closer_to_legit:.1f}% of fraud points are CLOSER to a legit point "
      f"than to their nearest fraud neighbor.")
print("(High percentage here = strong warning sign against SMOTE-style "
      "interpolation: a synthetic point on the line between two fraud "
      "points can easily fall nearer to legit data than either endpoint.)")
diagnostics['pct_fraud_closer_to_legit_than_fraud'] = float(pct_closer_to_legit)
diagnostics['nn_ratio_mean'] = float(nn_ratio.mean())

# ============================================================================
# 3. SUB-CLUSTER STRUCTURE OF FRAUD (multi-modality check)
# ============================================================================
print("\n" + "=" * 60)
print("3. SUB-CLUSTER STRUCTURE OF FRAUD (multi-modality)")
print("=" * 60)

k_candidates = [2, 3, 4, 5, 6, 8, 10]
silhouette_by_k = {}
for k in k_candidates:
    if k >= num_fraud:
        continue
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = km.fit_predict(X_fraud)
    score = silhouette_score(X_fraud, labels)
    silhouette_by_k[k] = score
    print(f"  k={k:2d} sub-clusters -> silhouette score: {score:.4f}")

best_k = max(silhouette_by_k, key=silhouette_by_k.get)
print(f">>> Best-fitting number of fraud sub-clusters (by silhouette): {best_k} "
      f"(score={silhouette_by_k[best_k]:.4f})")
print("(A low silhouette score everywhere = fraud has NO clean sub-cluster "
      "structure at all -- points are scattered without clear grouping, "
      "which is a harder case for both SMOTE and cluster-based validation. "
      "A clear peak at some k > 1 = fraud is multi-modal: several distinct "
      "behavioral sub-types exist, and interpolating ACROSS sub-types is "
      "especially risky.)")

# Cross-sub-type interpolation risk: what fraction of each fraud point's
# nearest fraud neighbors are in a DIFFERENT sub-cluster?
km_best = KMeans(n_clusters=best_k, n_init=10, random_state=42)
sub_labels = km_best.fit_predict(X_fraud)
nn5 = NearestNeighbors(n_neighbors=6).fit(X_fraud)  # self + 5 neighbors
_, neighbor_idx = nn5.kneighbors(X_fraud)
neighbor_idx = neighbor_idx[:, 1:]  # drop self

cross_subtype_frac = np.mean([
    np.mean(sub_labels[neighbor_idx[i]] != sub_labels[i])
    for i in range(num_fraud)
])
print(f">>> Average fraction of a fraud point's 5 nearest fraud neighbors "
      f"that belong to a DIFFERENT sub-cluster: {cross_subtype_frac:.3f}")
print("(High value = SMOTE-style neighbor-interpolation frequently mixes "
      "across sub-types even when picking 'nearby' points, generating "
      "synthetic points that blend two different fraud behaviors into one "
      "that may represent neither realistically.)")
diagnostics['best_k_fraud_subclusters'] = int(best_k)
diagnostics['best_k_silhouette'] = float(silhouette_by_k[best_k])
diagnostics['cross_subtype_neighbor_fraction'] = float(cross_subtype_frac)

# ============================================================================
# 4. LOCAL OUTLIER FACTOR WITHIN THE FRAUD CLASS
# ============================================================================
print("\n" + "=" * 60)
print("4. LOCAL OUTLIER FACTOR (LOF) WITHIN FRAUD CLASS")
print("=" * 60)

lof = LocalOutlierFactor(n_neighbors=min(20, num_fraud - 1))
lof_labels = lof.fit_predict(X_fraud)  # -1 = outlier, 1 = inlier
lof_scores = -lof.negative_outlier_factor_  # higher = more outlier-like

pct_outliers = (lof_labels == -1).mean() * 100
print(f"Fraud points flagged as LOCAL OUTLIERS (within the fraud class itself): "
      f"{pct_outliers:.1f}%")
print(f"LOF score distribution -> mean: {lof_scores.mean():.3f}, "
      f"90th pct: {np.percentile(lof_scores, 90):.3f}, max: {lof_scores.max():.3f}")
print("(A high percentage means a large share of 'real fraud' points are "
      "themselves unusual even relative to OTHER fraud -- interpolating "
      "from/through these points produces synthetic samples anchored to "
      "unreliable, non-representative real data.)")
diagnostics['pct_fraud_local_outliers'] = float(pct_outliers)
diagnostics['lof_score_mean'] = float(lof_scores.mean())

# ============================================================================
# 5. PER-FEATURE CLASS SEPARABILITY (fraud vs legit)
# ============================================================================
print("\n" + "=" * 60)
print("5. PER-FEATURE CLASS SEPARABILITY (fraud vs legit, AUC per feature)")
print("=" * 60)

# Use a balanced random legit sample (same size as fraud) for a fair
# per-feature AUC computation
legit_bal_idx = rng.choice(num_legit, size=num_fraud, replace=False)
X_legit_bal = X_legit[legit_bal_idx]

y_diag = np.hstack([np.ones(num_fraud), np.zeros(num_fraud)])
X_diag = np.vstack([X_fraud, X_legit_bal])

feature_aucs = []
for j, fname in enumerate(feature_names):
    try:
        auc = roc_auc_score(y_diag, X_diag[:, j])
        # AUC below 0.5 just means the feature is informative in the
        # opposite direction -- report distance from 0.5 as "separability"
        separability = abs(auc - 0.5) * 2  # rescale to [0, 1]
    except ValueError:
        auc, separability = 0.5, 0.0
    feature_aucs.append((fname, auc, separability))

feature_aucs.sort(key=lambda t: t[2], reverse=True)
print(f"{'Feature':<35} {'AUC':>8} {'Separability':>14}")
for fname, auc, sep in feature_aucs:
    print(f"{fname:<35} {auc:>8.4f} {sep:>14.4f}")

top_features = [f[0] for f in feature_aucs[:5]]
noise_features = [f[0] for f in feature_aucs if f[2] < 0.05]
print(f"\n>>> Top 5 most separating features: {top_features}")
print(f">>> Features with near-zero separability (AUC~0.5, likely noise for "
      f"SMOTE's uniform interpolation): {noise_features if noise_features else '(none)'}")
diagnostics['top5_separating_features'] = top_features
diagnostics['low_signal_features'] = noise_features

# ============================================================================
# 6. GLOBAL MANIFOLD DIMENSIONALITY (PCA)
# ============================================================================
print("\n" + "=" * 60)
print("6. MANIFOLD DIMENSIONALITY (PCA on fraud vs legit)")
print("=" * 60)

pca_fraud = PCA().fit(X_fraud)
pca_legit = PCA().fit(X_legit_sample)

cum_var_fraud = np.cumsum(pca_fraud.explained_variance_ratio_)
cum_var_legit = np.cumsum(pca_legit.explained_variance_ratio_)

n_dims_90_fraud = np.searchsorted(cum_var_fraud, 0.90) + 1
n_dims_90_legit = np.searchsorted(cum_var_legit, 0.90) + 1

print(f"Fraud: {n_dims_90_fraud} principal components explain 90% of variance "
      f"(out of {X_fraud.shape[1]} total features)")
print(f"Legit: {n_dims_90_legit} principal components explain 90% of variance")
print("(Fewer components needed = the class lies on a lower-dimensional, "
      "more structured manifold, which interpolation-based methods can "
      "exploit more reliably. If fraud needs almost as many components as "
      "the full feature count, it has little linear structure to exploit.)")
diagnostics['fraud_dims_for_90pct_variance'] = int(n_dims_90_fraud)
diagnostics['legit_dims_for_90pct_variance'] = int(n_dims_90_legit)

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "=" * 60)
print("SUMMARY OF DIAGNOSTICS (bring this back for strategy selection)")
print("=" * 60)
for k, v in diagnostics.items():
    print(f"  {k}: {v}")

os.makedirs("./diagnostics", exist_ok=True)
with open("./diagnostics/fraud_structure_diagnostics.json", "w") as f:
    json.dump(diagnostics, f, indent=2, ensure_ascii=False)
print("\nSaved full diagnostics to ./diagnostics/fraud_structure_diagnostics.json")
