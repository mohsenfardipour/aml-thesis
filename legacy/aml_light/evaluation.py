"""Metrics, rank-average ensembling and plots."""
import os
import numpy as np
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


def ranking_metrics(y, score):
    res = {'roc_auc': float(roc_auc_score(y, score)),
           'pr_auc': float(average_precision_score(y, score))}
    order = np.argsort(-score)
    P = max(int(y.sum()), 1)
    for K in sorted(set(C.ALERT_BUDGETS) | {1000}):   # 1000 is always reported (comparison key)
        hits = int(y[order[:K]].sum())
        res[f'recall@{K}'] = hits / P
        res[f'precision@{K}'] = hits / K
    return res


def threshold_for_fpr(y_val, s_val, fpr_budget=C.FPR_BUDGET):
    neg = np.sort(s_val[y_val == 0])
    k = int(np.floor(fpr_budget * len(neg)))
    if k <= 0:
        return np.nextafter(neg[-1], np.inf)
    return neg[-k]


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
