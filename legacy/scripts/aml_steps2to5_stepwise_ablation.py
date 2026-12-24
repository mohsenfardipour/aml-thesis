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
    average_precision_score,
    precision_recall_fscore_support,
    precision_recall_curve,
    confusion_matrix,
)
from scipy.spatial.distance import cdist

# ============================================================================
# STEPS 2-5: CUMULATIVE, STEP-BY-STEP ABLATION
# ----------------------------------------------------------------------------
# The previous run switched every step on at once, so it could not show which
# step caused which change. Here each step is added ONE AT A TIME on top of
# the previous variant, with everything else held fixed (same v2 features,
# same split, same ensemble, same number of synthetic samples):
#
#   V0  real data only (no synthetic)                    -> baseline
#   V1  + vanilla SMOTE                                  -> classic method
#   V2  + STEP 3: type preservation                      (numeric-only
#         interpolation in the clean distance space, categorical/binary
#         copied from the anchor, neighbors only within the same
#         Payment Format x history stratum)
#   V3  + STEP 4: outliers removed from the generation source
#         (LOF outliers never used as anchor/neighbor, kept in training)
#   V4  + STEP 2: zone-specific behavior
#         safe       -> plain interpolation
#         borderline -> interpolation + FIXED rejection filter
#         overlap    -> no generation, higher loss weight instead
#   V5  + STEP 5: k / lambda selected on Source/Benchmark
#
# STEP 5 metrics (multi-cluster distance + % synthetic closer to legit than
# to real fraud + % invalid categorical values) are reported for EVERY
# synthetic variant, on the same untouched Benchmark cluster.
#
# FIX of the step-2 rejection filter:
#   Before, "nearest real fraud" included the anchor itself; with a small
#   interpolation step the anchor was always the nearest fraud, so nothing
#   was ever rejected (0.0%). Now the anchor AND its interpolation partner
#   are excluded (leave-two-out): a candidate is rejected only if it is
#   closer to legit than to any OTHER real fraud point.
#
# New evaluation metrics (better suited to 1:1942 imbalance than ROC-AUC):
#   PR-AUC (average precision), and recall / precision at a fixed alert
#   budget (top-K highest-scored test transactions).
# ============================================================================

# ============================================================================
# CONFIGURATION
# ============================================================================
file_path = r"C:\Users\user\Downloads\LI-Small_Trans.csv"
FEATURE_CACHE_DIR = "./feature_cache"
V2_VERSION = "v2"

# Realistic setting by default (label-history features excluded, see the
# previous ablation). Set True to repeat the ladder with them included.
INCLUDE_FRAUD_RATE = False

VARIANTS = [
    {'name': 'V0_real_only',        'synthetic': False},
    {'name': 'V1_vanilla_smote',    'synthetic': True, 'type_preserve': False, 'drop_outliers': False, 'zone_aware': False, 'tune': False},
    {'name': 'V2_+type_preserve',   'synthetic': True, 'type_preserve': True,  'drop_outliers': False, 'zone_aware': False, 'tune': False},
    {'name': 'V3_+outlier_removal', 'synthetic': True, 'type_preserve': True,  'drop_outliers': True,  'zone_aware': False, 'tune': False},
    {'name': 'V4_+zone_aware',      'synthetic': True, 'type_preserve': True,  'drop_outliers': True,  'zone_aware': True,  'tune': False},
    {'name': 'V5_+benchmark_tuning', 'synthetic': True, 'type_preserve': True, 'drop_outliers': True,  'zone_aware': True,  'tune': True},
]

CATEGORICAL_BINARY_COLS = [
    'Payment Format', 'Receiving Currency', 'Payment Currency',
    'From Bank', 'To Bank', 'is_cross_bank', 'is_fast_pass_through',
]
FRAUD_RATE_COLS = ['from_acct_fraud_rate_so_far', 'to_acct_fraud_rate_so_far']
DISTANCE_EXTRA_EXCLUDE = ['txn_amount_ratio']

HISTORY_THRESHOLD = 0.1
MIN_STRATUM_SIZE = 3
ZONE_K = 10
ZONE_REPEATS = 5
SAFE_THRESHOLD = 0.7
OVERLAP_THRESHOLD = 0.3
LOF_NEIGHBORS = 20
OVERLAP_LOSS_WEIGHT = 2.0

DEFAULT_K = 5             # used by V1-V4 (classic SMOTE setting)
DEFAULT_LAMBDA_MAX = 1.0  # classic SMOTE: gap ~ U(0, 1)
K_GRID = [3, 5, 8]        # V5 tuning grid
LAMBDA_MAX_GRID = [0.3, 0.5, 1.0]
K_CANDIDATES = (2, 3, 4, 5)

N_SYNTHETIC_TARGET = 20000

N_MODELS = 5              # reduced from 15 to keep 6 variants affordable
EPOCHS_PER_MODEL = 20
BATCH_SIZE = 128
PATIENCE_PER_MODEL = 4
FOCAL_ALPHA = 0.5
FOCAL_GAMMA = 2.0
ALERT_BUDGETS = [500, 1000, 2000]

SEED = 42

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
    raise RuntimeError("V2 feature cache not found. Run aml_step0_feature_fix_and_diagnostics.py first.")

print(f"V2 feature cache HIT ({v2_data_path}) -> skipping feature engineering.")
feature_df = pd.read_pickle(v2_data_path)
with open(v2_meta_path) as f:
    target_col = json.load(f)["target_col"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using compute device: {device}")

# ============================================================================
# DATA PREPARATION (once, shared by all variants)
# ============================================================================
drop = [] if INCLUDE_FRAUD_RATE else FRAUD_RATE_COLS
cols = [c for c in feature_df.columns if c != target_col and c not in drop]
print(f"Model features ({len(cols)}): {cols}")

X = feature_df[cols].to_numpy(dtype=np.float32)
y = feature_df[target_col].to_numpy(dtype=np.float32)
del feature_df
gc.collect()

X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
del X
X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, random_state=42, stratify=y_tmp)
del X_tmp
gc.collect()

mu = np.empty(len(cols))
sd = np.empty(len(cols))
for j in range(len(cols)):
    c = X_tr[:, j].astype(np.float64)
    mu[j], sd[j] = c.mean(), c.std()
sd[sd == 0] = 1.0

def standardize32(A):
    return ((A - mu.astype(np.float32)) / sd.astype(np.float32)).astype(np.float32)

X_val_s, X_te_s = standardize32(X_val), standardize32(X_te)
del X_val, X_te
fmask = y_tr == 1
X_fraud_raw = X_tr[fmask].astype(np.float64)
X_legit_s = standardize32(X_tr[~fmask])
del X_tr
gc.collect()

Xs_fraud = (X_fraud_raw - mu) / sd
n_fraud, n_legit = len(Xs_fraud), len(X_legit_s)
print(f"Train fraud: {n_fraud:,} | train legit: {n_legit:,}")

cat_idx = [cols.index(c) for c in CATEGORICAL_BINARY_COLS if c in cols]
fr_idx = [cols.index(c) for c in FRAUD_RATE_COLS if c in cols]
excluded = set(CATEGORICAL_BINARY_COLS) | set(FRAUD_RATE_COLS) | set(DISTANCE_EXTRA_EXCLUDE)
dist_idx = [i for i, c in enumerate(cols) if c not in excluded]
copy_mask_tp = np.zeros(len(cols), dtype=bool)
copy_mask_tp[cat_idx + fr_idx] = True
no_copy_mask = np.zeros(len(cols), dtype=bool)
Xd_fraud = Xs_fraud[:, dist_idx]

pf = (np.round(X_fraud_raw[:, cols.index('Payment Format')]).astype(int).astype(str)
      if 'Payment Format' in cols else np.array(['all'] * n_fraud))
if fr_idx:
    src_rate = X_fraud_raw[:, cols.index(FRAUD_RATE_COLS[0])]
    dst_rate = X_fraud_raw[:, cols.index(FRAUD_RATE_COLS[1])]
    hist = np.where(src_rate >= HISTORY_THRESHOLD, 'src_hist',
                    np.where(dst_rate >= HISTORY_THRESHOLD, 'dst_hist', 'no_hist'))
else:
    hist = np.array(['n/a'] * n_fraud)
strata_full = np.char.add(np.char.add(pf, '|'), hist)

rng = np.random.RandomState(SEED)

# ============================================================================
# SHARED HELPERS
# ============================================================================
def auto_num_clusters(Xc):
    best_k, best_s = 1, -1.0
    for k in [k for k in K_CANDIDATES if k < len(Xc)]:
        lab = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(Xc)
        if len(set(lab)) < 2:
            continue
        s = silhouette_score(Xc, lab)
        if s > best_s:
            best_k, best_s = k, s
    return best_k

def fit_clusters(Xc, k):
    if k <= 1:
        return Xc.mean(axis=0, keepdims=True), np.array([1.0])
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED)
    lab = km.fit_predict(Xc)
    w = np.bincount(lab, minlength=k).astype(np.float64)
    return km.cluster_centers_, w / w.sum()

def multi_cluster_score(A, B):
    ca, wa = fit_clusters(A, auto_num_clusters(A))
    cb, wb = fit_clusters(B, auto_num_clusters(B))
    dm = cdist(ca, cb)
    return (np.sum(wa * dm.min(axis=1)) + np.sum(wb * dm.min(axis=0))) / 2.0

def effective_strata(pool):
    eff = strata_full.copy()
    keys, counts = np.unique(strata_full[pool], return_counts=True)
    small = set(keys[counts < MIN_STRATUM_SIZE])
    for i in pool:
        if strata_full[i] in small:
            eff[i] = f"any|{hist[i]}"
    return eff

def build_neighbor_table(space, pool, strata, k):
    table = {}
    keys = strata[pool]
    for key in np.unique(keys):
        members = pool[keys == key]
        if len(members) < 2:
            continue
        kk = min(k, len(members) - 1)
        _, ind = NearestNeighbors(n_neighbors=kk + 1).fit(space[members]).kneighbors(space[members])
        for row, a in enumerate(members):
            nb = members[ind[row]]
            table[a] = nb[nb != a][:kk]
    return table

# ============================================================================
# STEP 2 PREREQUISITES: zones (balanced reference) and LOF outliers
# ============================================================================
print("\nComputing zones against a balanced reference...")
is_f_ref = np.r_[np.ones(n_fraud, dtype=bool), np.zeros(n_fraud, dtype=bool)]
frac = np.zeros(n_fraud)
for _ in range(ZONE_REPEATS):
    leg = X_legit_s[rng.choice(n_legit, size=n_fraud, replace=False)][:, dist_idx].astype(np.float64)
    _, ind = NearestNeighbors(n_neighbors=ZONE_K + 1).fit(np.vstack([Xd_fraud, leg])).kneighbors(Xd_fraud)
    frac += is_f_ref[ind[:, 1:]].mean(axis=1)
frac /= ZONE_REPEATS
zones = np.where(frac >= SAFE_THRESHOLD, 'safe', np.where(frac <= OVERLAP_THRESHOLD, 'overlap', 'borderline'))
print("Zones:", {z: int((zones == z).sum()) for z in ['safe', 'borderline', 'overlap']})

outlier = LocalOutlierFactor(n_neighbors=min(LOF_NEIGHBORS, n_fraud - 1)).fit_predict(Xd_fraud) == -1
print(f"LOF outliers: {int(outlier.sum())}")

# Source / Benchmark split + independent legit reference samples
perm = rng.permutation(n_fraud)
half = n_fraud // 2
src_idx, bench_idx = perm[:half], perm[half:2 * half]
bench_s = Xs_fraud[bench_idx]
legit_tune_ref_d = X_legit_s[rng.choice(n_legit, size=len(src_idx), replace=False)][:, dist_idx].astype(np.float64)
legit_eval_ref_s = X_legit_s[rng.choice(n_legit, size=len(bench_idx), replace=False)].astype(np.float64)
legit_gen_ref_d = X_legit_s[rng.choice(n_legit, size=n_fraud, replace=False)][:, dist_idx].astype(np.float64)

# ============================================================================
# UNIFIED GENERATOR: each step is a switch in `cfg`
# ============================================================================
def generate(cfg, candidates, n_samples, k, lam_max, fraud_ref_idx, legit_ref_d, gen_rng, max_rounds=50):
    pool = np.asarray(candidates)
    if cfg['drop_outliers']:                       # STEP 4
        pool = pool[~outlier[pool]]
    if cfg['zone_aware']:                          # STEP 2 (overlap -> no generation)
        pool = pool[zones[pool] != 'overlap']

    if cfg['type_preserve']:                       # STEP 3
        space, strata, copy_mask = Xd_fraud, effective_strata(pool), copy_mask_tp
    else:                                          # vanilla SMOTE
        space, strata, copy_mask = Xs_fraud, np.array(['all'] * n_fraud), no_copy_mask

    table = build_neighbor_table(space, pool, strata, k)
    anchors = np.array([a for a, nb in table.items() if len(nb) > 0])
    if len(anchors) == 0:
        raise RuntimeError("No valid anchors -- check zone / stratum settings.")

    fraud_ref_idx = np.asarray(fraud_ref_idx)
    nn_f = NearestNeighbors(n_neighbors=min(3, len(fraud_ref_idx))).fit(Xd_fraud[fraud_ref_idx])
    nn_l = NearestNeighbors(n_neighbors=1).fit(legit_ref_d)

    kept, n_kept = [], 0
    stats = {'candidates': 0, 'rejected': 0, 'closer_to_legit': 0}
    for _ in range(max_rounds):
        need = n_samples - n_kept
        if need <= 0:
            break
        batch = max(2 * need, 1000)
        a = gen_rng.choice(anchors, size=batch)
        b = np.array([table[x][gen_rng.randint(len(table[x]))] for x in a])
        lam = gen_rng.uniform(0.0, lam_max, size=(batch, 1))
        cand = Xs_fraud[a] + lam * (Xs_fraud[b] - Xs_fraud[a])
        cand[:, copy_mask] = Xs_fraud[a][:, copy_mask]

        # FIXED rejection test: nearest real fraud EXCLUDING the anchor and
        # its interpolation partner (leave-two-out)
        cd = cand[:, dist_idx]
        d_all, i_all = nn_f.kneighbors(cd)
        g = fraud_ref_idx[i_all]
        valid = (g != a[:, None]) & (g != b[:, None])
        d_fraud = np.where(valid, d_all, np.inf).min(axis=1)
        closer_legit = nn_l.kneighbors(cd)[0][:, 0] < d_fraud

        reject = (closer_legit & (zones[a] == 'borderline')) if cfg['zone_aware'] else np.zeros(batch, bool)
        stats['candidates'] += batch
        stats['closer_to_legit'] += int(closer_legit.sum())
        stats['rejected'] += int(reject.sum())
        kept.append(cand[~reject])
        n_kept += int((~reject).sum())

    stats['rejection_rate'] = stats['rejected'] / max(stats['candidates'], 1)
    stats['closer_to_legit_rate'] = stats['closer_to_legit'] / max(stats['candidates'], 1)
    return np.vstack(kept)[:n_samples], stats

def evaluate_synthetic(sim_s):
    """STEP 5 metrics vs the untouched Benchmark cluster (lower = better)."""
    sim_d, bench_d, leg_d = sim_s[:, dist_idx], bench_s[:, dist_idx], legit_eval_ref_s[:, dist_idx]
    mc = multi_cluster_score(sim_d, bench_d)
    d_b = NearestNeighbors(n_neighbors=1).fit(bench_d).kneighbors(sim_d)[0][:, 0]
    d_l = NearestNeighbors(n_neighbors=1).fit(leg_d).kneighbors(sim_d)[0][:, 0]
    invalid = 0.0
    if cat_idx:
        raw = (sim_s * sd + mu)[:, cat_idx]
        invalid = float((np.abs(raw - np.round(raw)) > 0.05).any(axis=1).mean() * 100)
    return {'multi_cluster': float(mc), 'pct_closer_to_legit': float((d_l < d_b).mean() * 100),
            'pct_invalid_category': invalid}

# ============================================================================
# MODEL, LOSS, TRAINING + EVALUATION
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
    def __init__(self, alpha, gamma):
        super().__init__()
        self.alpha, self.gamma = alpha, gamma
        self.bce = nn.BCEWithLogitsLoss(reduction='none')

    def forward(self, logits, targets, weights):
        bce = self.bce(logits, targets)
        p = torch.sigmoid(logits)
        p_t = p * targets + (1 - p) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        return (alpha_t * (1 - p_t).pow(self.gamma) * bce * weights).mean()

def predict_probs(model, A, chunk=200000):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(A), chunk):
            out.append(torch.sigmoid(model(torch.tensor(A[i:i + chunk], device=device))).cpu().numpy().ravel())
    return np.concatenate(out)

def train_and_evaluate(name, X_fraud_aug, w_fraud_aug):
    torch.manual_seed(SEED)
    criterion = WeightedFocalLoss(FOCAL_ALPHA, FOCAL_GAMMA)
    n_aug = len(X_fraud_aug)
    val_sum, test_sum = np.zeros(len(y_val)), np.zeros(len(y_te))

    for m in range(N_MODELS):
        rb = np.random.RandomState(1000 + m)
        leg = X_legit_s[rb.choice(n_legit, size=n_aug, replace=False)]
        Xb = np.vstack([X_fraud_aug, leg])
        yb = np.r_[np.ones(n_aug), np.zeros(n_aug)].astype(np.float32)
        wb = np.r_[w_fraud_aug, np.ones(n_aug)].astype(np.float32)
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
                criterion(model(xb), ybt, wbt).backward()
                opt.step()
            auc = roc_auc_score(y_val, predict_probs(model, X_val_s))
            if auc > best_auc:
                best_auc, patience = auc, 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                patience += 1
                if patience >= PATIENCE_PER_MODEL:
                    break
        model.load_state_dict(best_state)
        val_sum += predict_probs(model, X_val_s)
        test_sum += predict_probs(model, X_te_s)
        print(f"  [{name}] model {m + 1}/{N_MODELS} | best val ROC-AUC {best_auc:.4f} | epochs {epoch + 1}")

    val_p, test_p = val_sum / N_MODELS, test_sum / N_MODELS
    prec, rec, thr = precision_recall_curve(y_val, val_p)
    f1s = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    t_f1 = thr[np.argmax(f1s)]
    p, r, f, _ = precision_recall_fscore_support(y_te, (test_p >= t_f1).astype(int), average='binary', zero_division=0)

    res = {'test_roc_auc': float(roc_auc_score(y_te, test_p)),
           'test_pr_auc': float(average_precision_score(y_te, test_p)),
           'f1_precision': float(p), 'f1_recall': float(r), 'f1_f1': float(f)}
    order = np.argsort(-test_p)
    total_pos = y_te.sum()
    for K in ALERT_BUDGETS:
        hits = y_te[order[:K]].sum()
        res[f'recall@{K}'] = float(hits / total_pos)
        res[f'precision@{K}'] = float(hits / K)
    return res

# ============================================================================
# RUN THE LADDER
# ============================================================================
os.makedirs("./diagnostics", exist_ok=True)
results = []
for cfg in VARIANTS:
    name = cfg['name']
    print("\n" + "#" * 72)
    print(f"# {name}")
    print("#" * 72)
    row = {'variant': name}
    gen_rng = np.random.RandomState(SEED)

    if not cfg['synthetic']:
        X_aug = Xs_fraud.astype(np.float32)
        w_aug = np.ones(n_fraud, dtype=np.float32)
        row.update({'n_synthetic': 0})
    else:
        k_use, lam_use = DEFAULT_K, DEFAULT_LAMBDA_MAX
        if cfg['tune']:                                # STEP 5 used for selection
            best = None
            for k in K_GRID:
                for lam in LAMBDA_MAX_GRID:
                    sim, _ = generate(cfg, src_idx, len(bench_idx), k, lam, src_idx, legit_tune_ref_d, gen_rng)
                    q = evaluate_synthetic(sim)
                    print(f"  tuning k={k}, lambda_max={lam}: {q}")
                    if best is None or q['multi_cluster'] < best[0]:
                        best = (q['multi_cluster'], k, lam)
            k_use, lam_use = best[1], best[2]
            print(f"  >>> selected k={k_use}, lambda_max={lam_use}")

        # STEP 5 quality: generate from Source only, compare to untouched Benchmark
        sim_src, st_src = generate(cfg, src_idx, len(bench_idx), k_use, lam_use, src_idx, legit_tune_ref_d, gen_rng)
        q = evaluate_synthetic(sim_src)
        print(f"  Synthetic quality vs Benchmark: {q} | rejection rate {st_src['rejection_rate'] * 100:.1f}%")

        # Scale-up from the full training fraud pool
        synth, st = generate(cfg, np.arange(n_fraud), N_SYNTHETIC_TARGET, k_use, lam_use,
                             np.arange(n_fraud), legit_gen_ref_d, gen_rng)
        print(f"  Generated {len(synth):,} | rejection rate {st['rejection_rate'] * 100:.1f}% | "
              f"candidates closer to legit (leave-two-out) {st['closer_to_legit_rate'] * 100:.1f}%")

        X_aug = np.vstack([Xs_fraud, synth]).astype(np.float32)
        w_real = np.where(zones == 'overlap', OVERLAP_LOSS_WEIGHT, 1.0) if cfg['zone_aware'] else np.ones(n_fraud)
        w_aug = np.r_[w_real, np.ones(len(synth))].astype(np.float32)
        row.update({'n_synthetic': len(synth), 'k': k_use, 'lambda_max': lam_use,
                    'rejection_rate': st['rejection_rate'], **q})

    row.update(train_and_evaluate(name, X_aug, w_aug))
    print(f"  RESULT: {row}")
    results.append(row)
    pd.DataFrame(results).to_csv("./diagnostics/steps2to5_ablation.csv", index=False)  # saved after each variant

# ============================================================================
# SUMMARY
# ============================================================================
df_res = pd.DataFrame(results)
print("\n" + "=" * 72)
print("STEP 5 - SYNTHETIC DATA QUALITY vs BENCHMARK (lower is better)")
print("=" * 72)
qcols = ['variant', 'multi_cluster', 'pct_closer_to_legit', 'pct_invalid_category', 'rejection_rate']
print(df_res[[c for c in qcols if c in df_res.columns]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

print("\n" + "=" * 72)
print("MODEL PERFORMANCE ON TEST SET (each row adds one step)")
print("=" * 72)
mcols = ['variant', 'test_roc_auc', 'test_pr_auc', 'f1_precision', 'f1_recall', 'f1_f1'] + \
        [f'recall@{K}' for K in ALERT_BUDGETS]
print(df_res[mcols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

print("\nStep-by-step change in PR-AUC and recall@1000:")
for i in range(1, len(df_res)):
    prev, cur = df_res.iloc[i - 1], df_res.iloc[i]
    print(f"  {prev['variant']:<22} -> {cur['variant']:<22} "
          f"PR-AUC {cur['test_pr_auc'] - prev['test_pr_auc']:+.4f} | "
          f"recall@1000 {cur['recall@1000'] - prev['recall@1000']:+.4f}")

os.makedirs("./diagnostics", exist_ok=True)
df_res.to_csv("./diagnostics/steps2to5_ablation.csv", index=False)
print("\nSaved: ./diagnostics/steps2to5_ablation.csv")
