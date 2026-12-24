import os
import gc
import hashlib
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors, LocalOutlierFactor
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    roc_auc_score,
    precision_recall_fscore_support,
    precision_recall_curve,
    confusion_matrix,
)
from scipy.spatial.distance import cdist

# ============================================================================
# STEP 1: ZONE-AWARE, STRATIFIED, TYPE-PRESERVING OVERSAMPLING
# ----------------------------------------------------------------------------
# Every component answers one diagnostic finding from Step 0:
#
#  (1) DISTANCE SPACE: neighbor search / zoning / validation use ONLY numeric
#      behavioral features. Excluded from distances (but KEPT as model inputs):
#        - categorical + binary columns (distance on category codes is
#          meaningless)
#        - the two fraud_rate_so_far columns (z-scores of ~80-100 for the
#          ~8.5% of fraud with label history dominated every distance)
#        - txn_amount_ratio (constant for fraud -> no information)
#  (2) STRATIFICATION instead of distance for the excluded signals:
#      neighbors are chosen only inside the same (Payment Format, history
#      group) stratum, so SMOTE never mixes payment formats or mixes an
#      account with laundering history with one without.
#  (3) ZONING against a BALANCED reference (fraud + equal-size legit sample,
#      repeated and averaged), because raw nearest-neighbor comparisons
#      against 5.5M legit points are dominated by the 1:1942 class ratio.
#      Zones: safe / borderline / overlap.
#  (4) ZONE-SPECIFIC GENERATION:
#        safe       -> plain within-stratum interpolation
#        borderline -> interpolation + rejection filter (drop a synthetic
#                      point if it lies closer to legit than to real fraud)
#        overlap    -> no generation; these real points get a higher loss
#                      weight instead
#  (5) TYPE PRESERVATION: categorical, binary and fraud_rate columns are
#      COPIED from the anchor point, never interpolated.
#  (6) LOF outliers (computed in the clean distance space) are never used
#      as anchors or neighbors, but stay in training as real fraud.
#  (7) SOURCE / BENCHMARK validation (from the original framework) tunes
#      k_neighbors and the interpolation range, and compares the method
#      against vanilla SMOTE on the same held-out benchmark.
#  (8) ABLATION SWITCH: RUN_MODES can include "no_fraud_rate", which drops
#      both fraud_rate_so_far columns entirely (model + generation), to
#      measure how much of the results depend on label-history features.
# ============================================================================

# ============================================================================
# CONFIGURATION
# ============================================================================
file_path = r"C:\Users\user\Downloads\LI-Small_Trans.csv"

FEATURE_CACHE_DIR = "./feature_cache"
V2_VERSION = "v2"  # corrected feature space built by aml_step0_feature_fix_and_diagnostics.py

# Which experiments to run in this script. Each mode trains a full ensemble,
# so running both roughly doubles the runtime. Remove one to run it alone.
#   "full"          -> all v2 features
#   "no_fraud_rate" -> ablation: both fraud_rate_so_far columns removed
RUN_MODES = ["full", "no_fraud_rate"]

CATEGORICAL_BINARY_COLS = [
    'Payment Format', 'Receiving Currency', 'Payment Currency',
    'From Bank', 'To Bank', 'is_cross_bank', 'is_fast_pass_through',
]
FRAUD_RATE_COLS = ['from_acct_fraud_rate_so_far', 'to_acct_fraud_rate_so_far']
DISTANCE_EXTRA_EXCLUDE = ['txn_amount_ratio']

HISTORY_THRESHOLD = 0.1   # fraud_rate_so_far >= this -> "has laundering history"
MIN_STRATUM_SIZE = 3      # smaller strata fall back to the history-group-only pool

ZONE_K = 10               # neighbors used for zoning
ZONE_REPEATS = 5          # balanced legit samples averaged for zoning
SAFE_THRESHOLD = 0.7      # fraud share among neighbors >= this -> safe
OVERLAP_THRESHOLD = 0.3   # fraud share among neighbors <= this -> overlap

LOF_NEIGHBORS = 20
REJECT_ZONES = ("borderline",)   # zones where the rejection filter is enforced

K_GRID = [3, 5, 8]                 # k_neighbors candidates (tuned on Source/Benchmark)
LAMBDA_MAX_GRID = [0.3, 0.5, 1.0]  # interpolation gap ~ U(0, lambda_max)
K_CANDIDATES = (2, 3, 4, 5)        # sub-cluster counts for the multi-cluster metric

N_SYNTHETIC_TARGET = 20000
OVERLAP_LOSS_WEIGHT = 2.0

N_MODELS = 15
EPOCHS_PER_MODEL = 20
BATCH_SIZE = 128
PATIENCE_PER_MODEL = 4
FOCAL_ALPHA = 0.5
FOCAL_GAMMA = 2.0

SEED = 42

# Best previous result, for the final comparison table (note: built on the
# v1 feature space with plain SMOTE-style synthetic data)
PREVIOUS_BEST = {
    'label': 'Previous best (v1 + SMOTE-style synthetic + ensemble)',
    'test_roc_auc': 0.9535, 'f1_precision': 0.3357,
    'f1_recall': 0.1348, 'f1_f1': 0.1924,
}

# ============================================================================
# LOAD V2 FEATURE CACHE
# ============================================================================
def csv_fingerprint(path, version):
    stat = os.stat(path)
    raw = f"{os.path.abspath(path)}|{stat.st_size}|{stat.st_mtime}|{version}"
    return hashlib.md5(raw.encode()).hexdigest()

_fp = csv_fingerprint(file_path, V2_VERSION)
v2_data_path = os.path.join(FEATURE_CACHE_DIR, f"feature_df_{_fp}.pkl")
v2_meta_path = os.path.join(FEATURE_CACHE_DIR, f"feature_df_{_fp}.meta.json")

if not (os.path.exists(v2_data_path) and os.path.exists(v2_meta_path)):
    raise RuntimeError(
        "V2 feature cache not found. Run aml_step0_feature_fix_and_diagnostics.py "
        "once to build it, then re-run this script."
    )

print(f"V2 feature cache HIT ({v2_data_path}) -> skipping feature engineering.")
feature_df = pd.read_pickle(v2_data_path)
with open(v2_meta_path) as f:
    target_col = json.load(f)["target_col"]
print(f"Loaded feature_df: {feature_df.shape[0]:,} rows x {feature_df.shape[1]} columns")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using compute device: {device}")


# ============================================================================
# HELPERS: standardization (float64 stats, precise inverse transform)
# ============================================================================
def column_stats(X):
    mu = np.empty(X.shape[1], dtype=np.float64)
    sd = np.empty(X.shape[1], dtype=np.float64)
    for j in range(X.shape[1]):
        col = X[:, j].astype(np.float64)
        mu[j] = col.mean()
        sd[j] = col.std()
    sd[sd == 0] = 1.0
    return mu, sd


def standardize32(X, mu, sd):
    return ((X - mu.astype(np.float32)) / sd.astype(np.float32)).astype(np.float32)


# ============================================================================
# HELPERS: multi-cluster benchmark metric (same as previous framework)
# ============================================================================
def auto_num_clusters(X, k_candidates, random_state=0):
    valid = [k for k in k_candidates if k < len(X)]
    best_k, best_score = 1, -1.0
    for k in valid:
        labels = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit_predict(X)
        if len(set(labels)) < 2:
            continue
        s = silhouette_score(X, labels)
        if s > best_score:
            best_k, best_score = k, s
    return best_k


def fit_clusters(X, k, random_state=0):
    if k <= 1:
        return X.mean(axis=0, keepdims=True), np.array([1.0])
    km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
    labels = km.fit_predict(X)
    w = np.bincount(labels, minlength=k).astype(np.float64)
    return km.cluster_centers_, w / w.sum()


def multi_cluster_score(X_sim, X_bench, random_state=0):
    k_s = auto_num_clusters(X_sim, K_CANDIDATES, random_state)
    k_b = auto_num_clusters(X_bench, K_CANDIDATES, random_state)
    c_s, w_s = fit_clusters(X_sim, k_s, random_state)
    c_b, w_b = fit_clusters(X_bench, k_b, random_state)
    dm = cdist(c_s, c_b)
    return (np.sum(w_s * dm.min(axis=1)) + np.sum(w_b * dm.min(axis=0))) / 2.0


# ============================================================================
# HELPERS: zoning, strata, neighbor tables, generation
# ============================================================================
def compute_zones(Xd_fraud, X_legit_s, dist_idx, rng):
    """Fraud share among ZONE_K nearest neighbors in a BALANCED reference
    (all fraud + equal-size legit sample), averaged over ZONE_REPEATS."""
    n = len(Xd_fraud)
    is_fraud_ref = np.r_[np.ones(n, dtype=bool), np.zeros(n, dtype=bool)]
    frac = np.zeros(n)
    for _ in range(ZONE_REPEATS):
        leg_idx = rng.choice(len(X_legit_s), size=n, replace=False)
        ref = np.vstack([Xd_fraud, X_legit_s[leg_idx][:, dist_idx].astype(np.float64)])
        nn_ = NearestNeighbors(n_neighbors=ZONE_K + 1).fit(ref)
        _, ind = nn_.kneighbors(Xd_fraud)
        frac += is_fraud_ref[ind[:, 1:]].mean(axis=1)  # column 0 = the point itself
    frac /= ZONE_REPEATS
    zones = np.where(frac >= SAFE_THRESHOLD, 'safe',
                     np.where(frac <= OVERLAP_THRESHOLD, 'overlap', 'borderline'))
    return zones, frac


def effective_strata(strata_full, hist, pool_idx):
    """Strata smaller than MIN_STRATUM_SIZE (within the pool) fall back to a
    history-group-only stratum."""
    eff = strata_full.copy()
    keys, counts = np.unique(strata_full[pool_idx], return_counts=True)
    small = set(keys[counts < MIN_STRATUM_SIZE])
    for i in pool_idx:
        if strata_full[i] in small:
            eff[i] = f"any|{hist[i]}"
    return eff


def build_neighbor_table(Xd_fraud, pool_idx, strata, k):
    """For each pool point: indices of its k nearest pool neighbors in the
    SAME stratum, found in the clean distance space."""
    table = {}
    pool_idx = np.asarray(pool_idx)
    keys = strata[pool_idx]
    for key in np.unique(keys):
        members = pool_idx[keys == key]
        if len(members) < 2:
            continue
        kk = min(k, len(members) - 1)
        _, ind = NearestNeighbors(n_neighbors=kk + 1).fit(Xd_fraud[members]).kneighbors(Xd_fraud[members])
        for row, a in enumerate(members):
            nb = members[ind[row]]
            table[a] = nb[nb != a][:kk]
    return table


def generate_zone_aware(Xs_fraud, dist_idx, copy_mask, neighbor_table, zones,
                        n_samples, lam_max, fraud_ref_d, legit_ref_d, rng, max_rounds=50):
    anchors = np.array([a for a, nb in neighbor_table.items() if len(nb) > 0])
    if len(anchors) == 0:
        raise RuntimeError("No valid anchors with neighbors -- check strata / zone thresholds.")

    nn_f = NearestNeighbors(n_neighbors=1).fit(fraud_ref_d)
    nn_l = NearestNeighbors(n_neighbors=1).fit(legit_ref_d)

    kept, n_kept = [], 0
    stats = {'candidates': 0, 'rejected': 0, 'by_zone': {}}
    for _ in range(max_rounds):
        need = n_samples - n_kept
        if need <= 0:
            break
        batch = max(2 * need, 1000)
        a = rng.choice(anchors, size=batch)
        b = np.array([neighbor_table[x][rng.randint(len(neighbor_table[x]))] for x in a])
        lam = rng.uniform(0.0, lam_max, size=(batch, 1))

        cand = Xs_fraud[a] + lam * (Xs_fraud[b] - Xs_fraud[a])
        cand[:, copy_mask] = Xs_fraud[a][:, copy_mask]   # type preservation

        cd = cand[:, dist_idx]
        closer_legit = nn_l.kneighbors(cd)[0][:, 0] < nn_f.kneighbors(cd)[0][:, 0]
        anchor_zone = zones[a]
        reject = closer_legit & np.isin(anchor_zone, REJECT_ZONES)

        for z in np.unique(anchor_zone):
            m = anchor_zone == z
            s = stats['by_zone'].setdefault(z, {'candidates': 0, 'closer_to_legit': 0})
            s['candidates'] += int(m.sum())
            s['closer_to_legit'] += int(closer_legit[m].sum())

        stats['candidates'] += batch
        stats['rejected'] += int(reject.sum())
        kept.append(cand[~reject])
        n_kept += int((~reject).sum())

    out = np.vstack(kept)[:n_samples]
    stats['rejection_rate'] = stats['rejected'] / max(stats['candidates'], 1)
    return out, stats


def generate_vanilla_smote(Xs_src, n_samples, k, rng):
    """Plain SMOTE baseline: all features interpolated, no strata, no zones,
    no rejection -- used only for the quality comparison."""
    kk = min(k, len(Xs_src) - 1)
    _, ind = NearestNeighbors(n_neighbors=kk + 1).fit(Xs_src).kneighbors(Xs_src)
    ind = ind[:, 1:]
    a = rng.randint(0, len(Xs_src), size=n_samples)
    b = ind[a, rng.randint(0, kk, size=n_samples)]
    lam = rng.uniform(0.0, 1.0, size=(n_samples, 1))
    return Xs_src[a] + lam * (Xs_src[b] - Xs_src[a])


def evaluate_synthetic(sim_s, bench_s, legit_ref_s, dist_idx, cat_idx, mu, sd):
    """Quality of a synthetic batch against the untouched Benchmark Cluster:
      - multi-cluster distance (lower = better)
      - % synthetic points closer to a balanced legit sample than to real
        benchmark fraud (lower = better)
      - % synthetic points with an invalid (non-integer) categorical/binary
        value (lower = better; vanilla SMOTE creates these)"""
    sim_d, bench_d, legit_d = sim_s[:, dist_idx], bench_s[:, dist_idx], legit_ref_s[:, dist_idx]
    mc = multi_cluster_score(sim_d, bench_d, random_state=SEED)
    d_b = NearestNeighbors(n_neighbors=1).fit(bench_d).kneighbors(sim_d)[0][:, 0]
    d_l = NearestNeighbors(n_neighbors=1).fit(legit_d).kneighbors(sim_d)[0][:, 0]
    pct_legit = float((d_l < d_b).mean() * 100)
    if cat_idx:
        raw = sim_s * sd + mu
        cat_vals = raw[:, cat_idx]
        invalid = float((np.abs(cat_vals - np.round(cat_vals)) > 0.05).any(axis=1).mean() * 100)
    else:
        invalid = 0.0
    return {'multi_cluster_score': float(mc), 'pct_closer_to_legit': pct_legit,
            'pct_invalid_category': invalid}


# ============================================================================
# MODEL + WEIGHTED FOCAL LOSS
# ============================================================================
class AMLDetectionModel(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.network(x)


class WeightedFocalLoss(nn.Module):
    def __init__(self, alpha=0.5, gamma=2.0):
        super().__init__()
        self.alpha, self.gamma = alpha, gamma
        self.bce = nn.BCEWithLogitsLoss(reduction='none')

    def forward(self, logits, targets, weights):
        bce = self.bce(logits, targets)
        p = torch.sigmoid(logits)
        p_t = p * targets + (1 - p) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        return (alpha_t * (1 - p_t).pow(self.gamma) * bce * weights).mean()


def predict_probs(model, X_s, chunk=200000):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X_s), chunk):
            xb = torch.tensor(X_s[i:i + chunk], dtype=torch.float32, device=device)
            out.append(torch.sigmoid(model(xb)).cpu().numpy().ravel())
    return np.concatenate(out)


# ============================================================================
# ONE FULL EXPERIMENT
# ============================================================================
def run_mode(mode):
    print("\n" + "#" * 72)
    print(f"# MODE: {mode}")
    print("#" * 72)
    rng = np.random.RandomState(SEED)
    torch.manual_seed(SEED)

    drop = FRAUD_RATE_COLS if mode == "no_fraud_rate" else []
    cols = [c for c in feature_df.columns if c != target_col and c not in drop]
    print(f"Model features ({len(cols)}): {cols}")

    X = feature_df[cols].to_numpy(dtype=np.float32)
    y = feature_df[target_col].to_numpy(dtype=np.float32)
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    del X
    gc.collect()
    X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, random_state=42, stratify=y_tmp)
    del X_tmp
    gc.collect()

    mu, sd = column_stats(X_tr)
    X_val_s = standardize32(X_val, mu, sd)
    X_te_s = standardize32(X_te, mu, sd)
    del X_val, X_te

    fmask = y_tr == 1
    X_fraud_raw = X_tr[fmask].astype(np.float64)
    X_legit_s = standardize32(X_tr[~fmask], mu, sd)
    del X_tr
    gc.collect()
    Xs_fraud = (X_fraud_raw - mu) / sd
    n_fraud, n_legit = len(Xs_fraud), len(X_legit_s)
    print(f"Train fraud: {n_fraud:,} | train legit: {n_legit:,}")

    # --- column groups ---
    cat_idx = [cols.index(c) for c in CATEGORICAL_BINARY_COLS if c in cols]
    fr_idx = [cols.index(c) for c in FRAUD_RATE_COLS if c in cols]
    excluded = set(CATEGORICAL_BINARY_COLS) | set(FRAUD_RATE_COLS) | set(DISTANCE_EXTRA_EXCLUDE)
    dist_idx = [i for i, c in enumerate(cols) if c not in excluded]
    copy_mask = np.zeros(len(cols), dtype=bool)
    copy_mask[cat_idx + fr_idx] = True
    print(f"Distance-space features ({len(dist_idx)}): {[cols[i] for i in dist_idx]}")
    print(f"Copied (not interpolated) features ({int(copy_mask.sum())}): "
          f"{[cols[i] for i in np.where(copy_mask)[0]]}")

    Xd_fraud = Xs_fraud[:, dist_idx]

    # --- strata: Payment Format x history group ---
    if 'Payment Format' in cols:
        pf = np.round(X_fraud_raw[:, cols.index('Payment Format')]).astype(int).astype(str)
    else:
        pf = np.array(['all'] * n_fraud)
    if fr_idx:
        src_rate = X_fraud_raw[:, cols.index(FRAUD_RATE_COLS[0])]
        dst_rate = X_fraud_raw[:, cols.index(FRAUD_RATE_COLS[1])]
        hist = np.where(src_rate >= HISTORY_THRESHOLD, 'src_hist',
                        np.where(dst_rate >= HISTORY_THRESHOLD, 'dst_hist', 'no_hist'))
    else:
        hist = np.array(['n/a'] * n_fraud)  # ablation: no label-history information used
    strata_full = np.char.add(np.char.add(pf, '|'), hist)

    print("\nHistory groups:", dict(zip(*np.unique(hist, return_counts=True))))
    print("Payment Format codes among fraud:", dict(zip(*np.unique(pf, return_counts=True))))

    # --- zoning (balanced reference) ---
    zones, fraud_frac = compute_zones(Xd_fraud, X_legit_s, dist_idx, rng)
    zone_counts = {z: int((zones == z).sum()) for z in ['safe', 'borderline', 'overlap']}
    print(f"\nZones (balanced reference, k={ZONE_K}, {ZONE_REPEATS} repeats): {zone_counts}")
    print(f"Fraud share among neighbors -> mean {fraud_frac.mean():.3f}, median {np.median(fraud_frac):.3f}")

    # --- LOF outliers in clean distance space ---
    lof = LocalOutlierFactor(n_neighbors=min(LOF_NEIGHBORS, n_fraud - 1))
    outlier = lof.fit_predict(Xd_fraud) == -1
    eligible = (zones != 'overlap') & (~outlier)
    print(f"LOF outliers: {int(outlier.sum())} | generation-eligible fraud points: {int(eligible.sum()):,}")

    # --- Source / Benchmark split ---
    perm = rng.permutation(n_fraud)
    half = n_fraud // 2
    src_idx, bench_idx = perm[:half], perm[half:2 * half]
    bench_s = Xs_fraud[bench_idx]

    legit_tune_ref = X_legit_s[rng.choice(n_legit, size=len(src_idx), replace=False)].astype(np.float64)
    legit_eval_ref = X_legit_s[rng.choice(n_legit, size=len(bench_idx), replace=False)].astype(np.float64)

    src_pool = src_idx[eligible[src_idx]]
    src_strata = effective_strata(strata_full, hist, src_pool)

    print("\n" + "=" * 60)
    print("TUNING ON SOURCE -> VALIDATED AGAINST UNTOUCHED BENCHMARK")
    print("=" * 60)

    tuning_rows = []
    for k in K_GRID:
        table = build_neighbor_table(Xd_fraud, src_pool, src_strata, k)
        for lam_max in LAMBDA_MAX_GRID:
            sim, st = generate_zone_aware(
                Xs_fraud, dist_idx, copy_mask, table, zones, len(bench_idx), lam_max,
                fraud_ref_d=Xd_fraud[src_idx], legit_ref_d=legit_tune_ref[:, dist_idx], rng=rng,
            )
            q = evaluate_synthetic(sim, bench_s, legit_eval_ref, dist_idx, cat_idx, mu, sd)
            q.update({'k_neighbors': k, 'lambda_max': lam_max, 'rejection_rate': st['rejection_rate']})
            tuning_rows.append(q)
            print(f"  k={k}, lambda_max={lam_max:.1f} -> multi_cluster={q['multi_cluster_score']:.4f}, "
                  f"closer_to_legit={q['pct_closer_to_legit']:.1f}%, "
                  f"invalid_category={q['pct_invalid_category']:.1f}%, "
                  f"rejected={st['rejection_rate'] * 100:.1f}%")

    tuning_df = pd.DataFrame(tuning_rows).sort_values('multi_cluster_score').reset_index(drop=True)
    best_k = int(tuning_df.iloc[0]['k_neighbors'])
    best_lam = float(tuning_df.iloc[0]['lambda_max'])
    print(f"\n>>> Selected: k_neighbors={best_k}, lambda_max={best_lam}")

    vanilla = generate_vanilla_smote(Xs_fraud[src_idx], len(bench_idx), 5, rng)
    q_van = evaluate_synthetic(vanilla, bench_s, legit_eval_ref, dist_idx, cat_idx, mu, sd)
    q_best = tuning_df.iloc[0].to_dict()
    print("\nSynthetic quality vs Benchmark (lower is better for all three):")
    print(f"  {'':<28}{'multi_cluster':>15}{'closer_to_legit':>18}{'invalid_category':>18}")
    print(f"  {'Vanilla SMOTE (k=5)':<28}{q_van['multi_cluster_score']:>15.4f}"
          f"{q_van['pct_closer_to_legit']:>17.1f}%{q_van['pct_invalid_category']:>17.1f}%")
    print(f"  {'Zone-aware (selected)':<28}{q_best['multi_cluster_score']:>15.4f}"
          f"{q_best['pct_closer_to_legit']:>17.1f}%{q_best['pct_invalid_category']:>17.1f}%")

    # --- scale-up with the selected config (full eligible pool) ---
    print("\n" + "=" * 60)
    print("SCALE-UP GENERATION")
    print("=" * 60)
    full_pool = np.where(eligible)[0]
    full_strata = effective_strata(strata_full, hist, full_pool)
    full_table = build_neighbor_table(Xd_fraud, full_pool, full_strata, best_k)
    legit_gen_ref = X_legit_s[rng.choice(n_legit, size=n_fraud, replace=False)].astype(np.float64)
    synth, st_full = generate_zone_aware(
        Xs_fraud, dist_idx, copy_mask, full_table, zones, N_SYNTHETIC_TARGET, best_lam,
        fraud_ref_d=Xd_fraud, legit_ref_d=legit_gen_ref[:, dist_idx], rng=rng,
    )
    print(f"Generated {len(synth):,} synthetic fraud samples "
          f"(overall rejection rate {st_full['rejection_rate'] * 100:.1f}%)")
    for z, s in st_full['by_zone'].items():
        print(f"  anchor zone {z:<10}: {s['candidates']:,} candidates, "
              f"{100 * s['closer_to_legit'] / max(s['candidates'], 1):.1f}% landed closer to legit")

    # --- training set: real fraud (overlap zone up-weighted) + synthetic ---
    X_fraud_aug = np.vstack([Xs_fraud, synth]).astype(np.float32)
    w_fraud_aug = np.r_[np.where(zones == 'overlap', OVERLAP_LOSS_WEIGHT, 1.0),
                        np.ones(len(synth))].astype(np.float32)
    n_aug = len(X_fraud_aug)
    print(f"\nAugmented fraud pool: {n_fraud:,} real + {len(synth):,} synthetic = {n_aug:,}")
    print(f"Real overlap-zone fraud up-weighted x{OVERLAP_LOSS_WEIGHT}: {zone_counts['overlap']:,} points")

    # --- balanced bagging ensemble ---
    print("\n" + "=" * 60)
    print(f"BALANCED BAGGING ENSEMBLE ({N_MODELS} models, weighted focal loss)")
    print("=" * 60)
    criterion = WeightedFocalLoss(FOCAL_ALPHA, FOCAL_GAMMA)
    ckpt_dir = f"./step1_checkpoints_{mode}"
    os.makedirs(ckpt_dir, exist_ok=True)
    X_val_t = torch.tensor(X_val_s, dtype=torch.float32, device=device)

    val_probs_sum = np.zeros(len(y_val))
    member_aucs = []
    for m in range(N_MODELS):
        rb = np.random.RandomState(1000 + m)
        leg = X_legit_s[rb.choice(n_legit, size=n_aug, replace=False)]
        Xb = np.vstack([X_fraud_aug, leg])
        yb = np.r_[np.ones(n_aug), np.zeros(n_aug)].astype(np.float32)
        wb = np.r_[w_fraud_aug, np.ones(n_aug, dtype=np.float32)]
        loader = DataLoader(TensorDataset(torch.tensor(Xb), torch.tensor(yb).unsqueeze(1),
                                          torch.tensor(wb).unsqueeze(1)),
                            batch_size=BATCH_SIZE, shuffle=True)

        model = AMLDetectionModel(len(cols)).to(device)
        opt = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
        best_auc, best_state, patience = 0.0, None, 0
        for epoch in range(EPOCHS_PER_MODEL):
            model.train()
            for xb, ybt, wbt in loader:
                xb, ybt, wbt = xb.to(device), ybt.to(device), wbt.to(device)
                opt.zero_grad()
                loss = criterion(model(xb), ybt, wbt)
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                auc = roc_auc_score(y_val, torch.sigmoid(model(X_val_t)).cpu().numpy().ravel())
            if auc > best_auc:
                best_auc, patience = auc, 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                patience += 1
                if patience >= PATIENCE_PER_MODEL:
                    break
        model.load_state_dict(best_state)
        torch.save(best_state, f"{ckpt_dir}/model_{m:02d}.pth")
        val_probs_sum += predict_probs(model, X_val_s)
        member_aucs.append(best_auc)
        print(f"Model {m + 1:02d}/{N_MODELS} | best val ROC-AUC {best_auc:.4f} | epochs {epoch + 1}")

    val_probs = val_probs_sum / N_MODELS
    print(f"\nMember AUCs mean {np.mean(member_aucs):.4f} (std {np.std(member_aucs):.4f}) | "
          f"ensemble val ROC-AUC {roc_auc_score(y_val, val_probs):.4f}")

    # --- threshold calibration on validation ---
    prec, rec, thr = precision_recall_curve(y_val, val_probs)
    f1s = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    f2s = 5 * prec[:-1] * rec[:-1] / (4 * prec[:-1] + rec[:-1] + 1e-12)
    thr_f1, thr_f2 = thr[np.argmax(f1s)], thr[np.argmax(f2s)]

    # --- test evaluation ---
    test_probs = np.zeros(len(y_te))
    for m in range(N_MODELS):
        model = AMLDetectionModel(len(cols)).to(device)
        model.load_state_dict(torch.load(f"{ckpt_dir}/model_{m:02d}.pth"))
        test_probs += predict_probs(model, X_te_s)
    test_probs /= N_MODELS

    res = {'mode': mode, 'test_roc_auc': float(roc_auc_score(y_te, test_probs)),
           'thr_f1': float(thr_f1), 'thr_f2': float(thr_f2)}
    for name, t in [('f1', thr_f1), ('f2', thr_f2)]:
        p, r, f, _ = precision_recall_fscore_support(y_te, (test_probs >= t).astype(int),
                                                     average='binary', zero_division=0)
        res[f'{name}_precision'], res[f'{name}_recall'], res[f'{name}_f1'] = float(p), float(r), float(f)
    cm = confusion_matrix(y_te, (test_probs >= thr_f1).astype(int))
    res.update({'TN': int(cm[0, 0]), 'FP': int(cm[0, 1]), 'FN': int(cm[1, 0]), 'TP': int(cm[1, 1])})
    res['zones'] = zone_counts
    res['selected_k'], res['selected_lambda_max'] = best_k, best_lam
    res['quality_vanilla'], res['quality_zone_aware'] = q_van, {
        k: q_best[k] for k in ['multi_cluster_score', 'pct_closer_to_legit', 'pct_invalid_category']}

    print("\n" + "=" * 60)
    print(f"FINAL TEST PERFORMANCE - MODE: {mode}")
    print("=" * 60)
    print(f"ROC-AUC: {res['test_roc_auc']:.4f}")
    print(f"[F1-optimal thr={thr_f1:.4f}] P={res['f1_precision']:.4f} R={res['f1_recall']:.4f} F1={res['f1_f1']:.4f}")
    print(f"[F2-optimal thr={thr_f2:.4f}] P={res['f2_precision']:.4f} R={res['f2_recall']:.4f} F1={res['f2_f1']:.4f}")
    print(f"Confusion (F1 thr): TN={res['TN']:,} FP={res['FP']:,} FN={res['FN']:,} TP={res['TP']:,}")

    tuning_df.to_csv(f"./diagnostics/step1_tuning_{mode}.csv", index=False)
    del X_legit_s, X_val_s, X_te_s, X_val_t
    gc.collect()
    return res


# ============================================================================
# RUN
# ============================================================================
os.makedirs("./diagnostics", exist_ok=True)
all_results = [run_mode(m) for m in RUN_MODES]

print("\n" + "=" * 72)
print("SUMMARY (test set, F1-optimal threshold chosen on validation)")
print("=" * 72)
rows = [PREVIOUS_BEST] + [{'label': r['mode'], **r} for r in all_results]
summary = pd.DataFrame(rows)[['label', 'test_roc_auc', 'f1_precision', 'f1_recall', 'f1_f1']]
print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

by_mode = {r['mode']: r for r in all_results}
if 'full' in by_mode and 'no_fraud_rate' in by_mode:
    a, b = by_mode['full'], by_mode['no_fraud_rate']
    print("\nABLATION: effect of removing both fraud_rate_so_far features")
    for key in ['test_roc_auc', 'f1_precision', 'f1_recall', 'f1_f1']:
        print(f"  {key:<14} full={a[key]:.4f}  no_fraud_rate={b[key]:.4f}  change={b[key] - a[key]:+.4f}")

print("\nSynthetic data quality vs Benchmark (per mode):")
for r in all_results:
    print(f"  [{r['mode']}] vanilla SMOTE: {r['quality_vanilla']}")
    print(f"  [{r['mode']}] zone-aware:    {r['quality_zone_aware']}")

summary.to_csv("./diagnostics/step1_summary.csv", index=False)
with open("./diagnostics/step1_results_full.json", "w") as f:
    json.dump(all_results, f, indent=2, default=str)
print("\nSaved: ./diagnostics/step1_summary.csv, ./diagnostics/step1_results_full.json")
