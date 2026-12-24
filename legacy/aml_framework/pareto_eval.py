"""
Evaluation metrics + NSGA-II multi-objective decision-threshold optimization.

NSGA-II searches, on the VALIDATION set:
  genome = [fusion weight per model score] + [decision threshold per behavioral
           cluster group (from HDBSCAN)]
  objectives = maximize Recall (at the thresholds)
               minimize False-Positive Rate (investigation workload)
               maximize Recall@K of the fused ranking (network detection in a
               fixed alert budget)
The resulting Pareto front is then evaluated on the untouched TEST set.
"""
import random
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from deap import base, creator, tools, algorithms

import config as C


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def ranking_metrics(y, score):
    res = {'roc_auc': float(roc_auc_score(y, score)),
           'pr_auc': float(average_precision_score(y, score))}
    order = np.argsort(-score)
    P = max(int(y.sum()), 1)
    for K in C.ALERT_BUDGETS:
        hits = int(y[order[:K]].sum())
        res[f'recall@{K}'] = hits / P
        res[f'precision@{K}'] = hits / K
    return res


def decision_metrics(y, alert):
    P = max(int(y.sum()), 1)
    N = max(len(y) - int(y.sum()), 1)
    tp = int((alert & (y == 1)).sum())
    fp = int((alert & (y == 0)).sum())
    rec = tp / P
    prec = tp / max(tp + fp, 1)
    return {'recall': rec, 'precision': prec, 'fpr': fp / N,
            'f1': 2 * prec * rec / max(prec + rec, 1e-12), 'alerts': int(alert.sum()), 'tp': tp}


def threshold_for_fpr(y_val, s_val, fpr_budget):
    """Lowest threshold on validation whose FPR stays within the budget."""
    neg = np.sort(s_val[y_val == 0])
    k = int(np.floor(fpr_budget * len(neg)))       # number of false alarms allowed
    if k <= 0:
        return np.nextafter(neg[-1], np.inf)
    return neg[-k]


# ---------------------------------------------------------------------------
# Score normalization + cluster groups
# ---------------------------------------------------------------------------
def to_quantiles(score_ref, score):
    ref = np.sort(score_ref)
    return (np.searchsorted(ref, score, side='right') / len(ref)).astype(np.float32)


def cluster_groups(cluster_val, cluster_other, max_groups):
    """Largest clusters (by validation count) get their own group; the rest share
    'other'; HDBSCAN noise (-1) and unseen accounts (-2) get one group each."""
    ids, counts = np.unique(cluster_val[cluster_val >= 0], return_counts=True)
    top = ids[np.argsort(-counts)][:max_groups]
    mapping = {int(c): i for i, c in enumerate(top)}
    other, noise, unseen = len(top), len(top) + 1, len(top) + 2

    def assign(c):
        g = np.full(len(c), other, dtype=np.int64)
        for cid, gi in mapping.items():
            g[c == cid] = gi
        g[c == -1] = noise
        g[c == -2] = unseen
        return g

    names = [f'cluster_{c}' for c in top] + ['other_clusters', 'noise', 'unseen_account']
    return assign(cluster_val), assign(cluster_other), names


# ---------------------------------------------------------------------------
# NSGA-II
# ---------------------------------------------------------------------------
def run_nsga2(S_val, y_val, g_val, n_groups):
    M = S_val.shape[1]
    P = max(int(y_val.sum()), 1)
    N = max(len(y_val) - int(y_val.sum()), 1)
    ypos = y_val == 1
    K = min(C.RECALL_AT_K, len(y_val) - 1)
    lo = [0.0] * M + [0.80] * n_groups
    hi = [1.0] * M + [1.00] * n_groups

    if not hasattr(creator, "FitnessAML"):
        creator.create("FitnessAML", base.Fitness, weights=(1.0, -1.0, 1.0))
        creator.create("IndividualAML", list, fitness=creator.FitnessAML)

    random.seed(C.SEED)
    tb = base.Toolbox()
    tb.register("individual", lambda: creator.IndividualAML(
        [random.uniform(l, h) for l, h in zip(lo, hi)]))
    tb.register("population", tools.initRepeat, list, tb.individual)

    def evaluate(ind):
        w = np.asarray(ind[:M])
        t = np.asarray(ind[M:])
        fused = S_val @ w / (w.sum() + 1e-12)
        alert = fused >= t[g_val]
        recall = (alert & ypos).sum() / P
        fpr = (alert & ~ypos).sum() / N
        top = np.argpartition(-fused, K)[:K]
        return float(recall), float(fpr), float(ypos[top].sum() / P)

    tb.register("evaluate", evaluate)
    tb.register("mate", tools.cxSimulatedBinaryBounded, low=lo, up=hi, eta=15.0)
    tb.register("mutate", tools.mutPolynomialBounded, low=lo, up=hi, eta=20.0, indpb=1.0 / len(lo))
    tb.register("select", tools.selNSGA2)

    pop = tb.population(n=C.NSGA_POP)
    front = tools.ParetoFront()
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("max_recall", lambda v: max(x[0] for x in v))
    stats.register("min_fpr", lambda v: min(x[1] for x in v))
    algorithms.eaMuPlusLambda(pop, tb, mu=C.NSGA_POP, lambda_=C.NSGA_POP, cxpb=0.7, mutpb=0.3,
                              ngen=C.NSGA_GEN, stats=stats, halloffame=front, verbose=True)
    return list(front), M


def apply_solution(ind, M, S, g):
    w = np.asarray(ind[:M])
    t = np.asarray(ind[M:])
    fused = S @ w / (w.sum() + 1e-12)
    return fused, fused >= t[g]


def pick_operating_points(front):
    vals = np.array([ind.fitness.values for ind in front])  # recall, fpr, recall@K
    within = np.flatnonzero(vals[:, 1] <= C.FPR_BUDGET)
    budget_idx = int(within[np.argmax(vals[within, 0])]) if len(within) else int(np.argmin(vals[:, 1]))
    fpr_norm = vals[:, 1] / max(vals[:, 1].max(), 1e-12)
    knee_idx = int(np.argmin(np.sqrt((1 - vals[:, 0]) ** 2 + fpr_norm ** 2)))
    return {'fpr_budget_point': budget_idx, 'knee_point': knee_idx}


def front_table(front, M, model_names, group_names):
    rows = []
    for ind in front:
        r = dict(zip(['val_recall', 'val_fpr', 'val_recall_at_k'], ind.fitness.values))
        w = np.asarray(ind[:M]); w = w / (w.sum() + 1e-12)
        r.update({f'w_{n}': float(x) for n, x in zip(model_names, w)})
        r.update({f'thr_{n}': float(x) for n, x in zip(group_names, ind[M:])})
        rows.append(r)
    return pd.DataFrame(rows).sort_values('val_fpr').reset_index(drop=True)
