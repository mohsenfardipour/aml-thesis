"""Metrics, rank-average ensembling and plots."""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve

import config as C


def to_quantiles(score_ref, score):
    """Map scores to their rank (0..1) within the VALIDATION distribution, so
    both branches live on the same scale and test data never defines its own scale."""
    ref = np.sort(score_ref)
    return (np.searchsorted(ref, score, side='right') / len(ref)).astype(np.float32)


def rank_average(a_val, b_val, a_other, b_other, weight_b=C.WEIGHT_B):
    qa, qb = to_quantiles(a_val, a_other), to_quantiles(b_val, b_other)
    return (1 - weight_b) * qa + weight_b * qb


def precision_at_recall(y, score, levels=None):
    """Precision of the shortest alert list that finds at least this share of all laundering.
    Transactions with the same score enter the list together, so ties cannot flatter the result."""
    order = np.argsort(-score, kind='stable')
    s, hits = score[order], np.cumsum(y[order])
    end = np.flatnonzero(np.r_[s[1:] != s[:-1], True])                # last position of every group of equal scores
    out = {}
    for r in (C.RECALL_LEVELS if levels is None else levels):
        need = max(int(np.ceil(r * hits[-1] - 1e-9)), 1)
        k = end[np.searchsorted(hits[end], need)]
        out[f'precision@recall{r * 100:g}%'] = float(hits[k] / (k + 1))
    return out


def ranking_metrics(y, score):
    res = {'roc_auc': float(roc_auc_score(y, score)),
           'pr_auc': float(average_precision_score(y, score))}
    order = np.argsort(-score)
    P = max(int(y.sum()), 1)
    for K in sorted(set(C.ALERT_BUDGETS) | {1000}):   # 1000 is always reported (comparison key)
        hits = int(y[order[:K]].sum())
        res[f'recall@{K}'] = hits / P
        res[f'precision@{K}'] = hits / K
    res.update(precision_at_recall(y, score))
    return res


def threshold_for_fpr(y_val, s_val, fpr_budget=C.FPR_BUDGET):
    neg = np.sort(s_val[y_val == 0])
    k = int(np.floor(fpr_budget * len(neg)))
    if k <= 0:
        return np.nextafter(neg[-1], np.inf)
    return neg[-k]


def threshold_for_best_f1(y_val, s_val):
    """Threshold with the highest F1 on VALIDATION (the usual choice in papers that report F1)."""
    p, r, thr = precision_recall_curve(y_val, s_val)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return thr[np.argmax(f1)]


def decision_metrics(y, alert):
    P = max(int(y.sum()), 1)
    N = max(len(y) - int(y.sum()), 1)
    tp = int((alert & (y == 1)).sum())
    fp = int((alert & (y == 0)).sum())
    rec, prec = tp / P, tp / max(tp + fp, 1)
    return {'recall': rec, 'precision': prec, 'fpr': fp / N,
            'f1': 2 * prec * rec / max(prec + rec, 1e-12), 'alerts': int(alert.sum()), 'tp': tp}


def plot_curves(y, scores, path):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    P = max(int(y.sum()), 1)
    max_alerts = max(C.ALERT_BUDGETS) * 2
    for name, s in scores.items():
        p, r, _ = precision_recall_curve(y, s)
        axes[0].plot(r, p, label=f"{name} (PR-AUC {average_precision_score(y, s):.3f})")
        order = np.argsort(-s)[:max_alerts]
        axes[1].plot(np.arange(1, len(order) + 1), np.cumsum(y[order]) / P, label=name)
    axes[0].set_xlabel('Recall'); axes[0].set_ylabel('Precision')
    axes[0].set_title('Precision-recall curve (test)'); axes[0].legend(fontsize=8)
    axes[1].set_xlabel('Number of alerts (top-scored test transactions)'); axes[1].set_ylabel('Recall')
    axes[1].set_title('Recall vs. investigation budget (test)'); axes[1].legend(fontsize=8)
    for K in C.ALERT_BUDGETS:
        axes[1].axvline(K, ls=':', c='gray', lw=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Multi-branch combination, full fusion and the two-stage cascade
# ---------------------------------------------------------------------------
def rank_mean(val_list, other_list, weights=None):
    """Weighted mean of validation-referenced ranks of several score vectors."""
    weights = np.ones(len(val_list)) if weights is None else np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    return sum(w * to_quantiles(v, o) for w, v, o in zip(weights, val_list, other_list)).astype(np.float32)


def fuse(q1, qg, w):
    """Full fusion: every transaction gets (1 - w) * stage-1 rank + w * graph rank."""
    return ((1 - w) * q1 + w * qg).astype(np.float32)


def cascade(q1, qg, n_candidates, w):
    """Two-stage cascade: the top-N stage-1 transactions are re-scored by
    (1 - w) * stage-1 rank + w * graph rank and kept above everything else;
    all other transactions keep their stage-1 rank."""
    n = min(n_candidates, len(q1))
    cand = np.argpartition(-q1, n - 1)[:n]
    out = q1.astype(np.float32).copy()
    out[cand] = 1.0 + (1 - w) * q1[cand] + w * qg[cand]
    return out, cand


def select_on_validation(y_val, q1_val, qg_val):
    """Grid search on VALIDATION only: best fusion weight, and best (N, w) cascade."""
    fusion = max(((w, average_precision_score(y_val, fuse(q1_val, qg_val, w))) for w in C.FUSION_W_GRID),
                 key=lambda t: t[1])
    rows = []
    for n in C.CASCADE_N_GRID:
        for w in C.FUSION_W_GRID:
            s, _ = cascade(q1_val, qg_val, n, w)
            rows.append({'n_candidates': n, 'w_graph': w, 'val_pr_auc': average_precision_score(y_val, s)})
    grid = pd.DataFrame(rows).sort_values('val_pr_auc', ascending=False).reset_index(drop=True)
    return fusion, grid
