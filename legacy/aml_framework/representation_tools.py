"""
Shared tools that operate on the multi-view representation:
  * mRMR feature selection with Mutual Information (relevance) and absolute
    correlation (redundancy) across all three views
  * One-Class SVM novelty detector trained ONLY on normal (legit) embeddings
  * HDBSCAN behavioral clustering of accounts in the graph-embedding space
"""
import numpy as np
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from sklearn.neighbors import KNeighborsClassifier

import config as C

try:
    from sklearn.cluster import HDBSCAN as _HDBSCAN          # scikit-learn >= 1.3
    _HDBSCAN_SOURCE = "sklearn"
except ImportError:                                         # fallback: pip install hdbscan
    from hdbscan import HDBSCAN as _HDBSCAN
    _HDBSCAN_SOURCE = "hdbscan"


# ---------------------------------------------------------------------------
# Mutual-information feature selection (mRMR)
# ---------------------------------------------------------------------------
def mrmr_select(X, y, names, k, rng):
    """Greedy mRMR: pick the feature with the highest MI with the label, then
    repeatedly add the feature maximizing  MI(f; y) - mean |corr(f, selected)|.
    Computed on all fraud + a random legit sample (MI is unstable at 1:2000)."""
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    neg = rng.choice(neg, size=min(C.MI_SAMPLE_LEGIT, len(neg)), replace=False)
    idx = np.r_[pos, neg]
    Xs, ys = X[idx], y[idx]

    relevance = mutual_info_classif(Xs, ys, random_state=C.SEED)
    std = Xs.std(axis=0)
    usable = np.flatnonzero((std > 1e-9) & (relevance > 1e-4))
    if len(usable) == 0:
        return list(range(min(k, X.shape[1]))), relevance

    corr = np.abs(np.nan_to_num(np.corrcoef(Xs[:, usable], rowvar=False)))
    corr = np.atleast_2d(corr)
    rel_u = relevance[usable]

    chosen = [int(np.argmax(rel_u))]
    while len(chosen) < min(k, len(usable)):
        redundancy = corr[:, chosen].mean(axis=1)
        score = rel_u - redundancy
        score[chosen] = -np.inf
        chosen.append(int(np.argmax(score)))
    selected = [int(usable[i]) for i in chosen]
    print(f"  mRMR kept {len(selected)} of {X.shape[1]} features")
    return selected, relevance


# ---------------------------------------------------------------------------
# One-Class SVM novelty detection (semi-supervised: fitted on normals only)
# ---------------------------------------------------------------------------
class NoveltyDetector:
    def fit(self, E_legit, rng):
        take = rng.choice(len(E_legit), size=min(C.OCSVM_TRAIN_SAMPLE, len(E_legit)), replace=False)
        self.scaler = StandardScaler().fit(E_legit[take])
        self.model = OneClassSVM(kernel='rbf', nu=C.OCSVM_NU, gamma='scale')
        self.model.fit(self.scaler.transform(E_legit[take]))
        print(f"  OCSVM fitted on {len(take):,} normal embeddings "
              f"({len(self.model.support_):,} support vectors)")
        return self

    def score(self, E, chunk=200_000):
        """Higher = further outside the normal boundary = more novel."""
        out = []
        for i in range(0, len(E), chunk):
            out.append(-self.model.decision_function(self.scaler.transform(E[i:i + chunk])))
        return np.concatenate(out).astype(np.float32)


# ---------------------------------------------------------------------------
# HDBSCAN behavioral clustering of accounts
# ---------------------------------------------------------------------------
def cluster_accounts(Z, seen, rng):
    """Fit HDBSCAN on a sample of account embeddings, then assign every
    other seen account by k-nearest neighbors. Labels: >=0 cluster id,
    -1 HDBSCAN noise, -2 account not present in the training graph."""
    seen_idx = np.flatnonzero(seen)
    fit_idx = rng.choice(seen_idx, size=min(C.HDBSCAN_FIT_SAMPLE, len(seen_idx)), replace=False)
    hdb = _HDBSCAN(min_cluster_size=C.HDBSCAN_MIN_CLUSTER_SIZE, min_samples=C.HDBSCAN_MIN_SAMPLES)
    fit_labels = hdb.fit_predict(Z[fit_idx])

    labels = np.full(Z.shape[0], -2, dtype=np.int64)
    if len(set(fit_labels)) <= 1:
        labels[seen_idx] = fit_labels[0] if len(fit_labels) else -1
    else:
        knn = KNeighborsClassifier(n_neighbors=15).fit(Z[fit_idx], fit_labels)
        for i in range(0, len(seen_idx), 200_000):
            part = seen_idx[i:i + 200_000]
            labels[part] = knn.predict(Z[part])
    n_clusters = len(set(fit_labels) - {-1})
    print(f"  HDBSCAN ({_HDBSCAN_SOURCE}): {n_clusters} clusters, "
          f"noise share in fit sample {np.mean(fit_labels == -1) * 100:.1f}%")
    return labels
