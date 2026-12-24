"""
Branch G features: a decoupled (SIGN-style) graph neural network.

Full message-passing GNNs (GIN, PNA) on ~7M edges need a GPU. Decoupled GNNs
(e.g. SIGN, Frasca et al. 2020) instead PRE-COMPUTE neighbourhood aggregation
once and train a neural network on the result, which scales on a CPU.

For each account (node), from the edges of a time window:
  hop 1 : PNA-style aggregators over its outgoing and incoming transactions
          (mean, std, max of edge attributes) + log degree + distinct counterparties
  hop 2 : the average hop-1 vector of its out-neighbours and of its in-neighbours
For each transaction (edge u -> v):
  * the 28 branch-A tabular features (standardized)
  * short cycles: does v also pay u (2-cycle)? how many w with v -> w -> u (3-cycle)?
  * the node vectors of u and v

Windows: training rows use the training window; validation and test rows use
windows of the SAME length ending at the end of their period, so degree-type
counts have the same scale in all three. A window contains its whole period,
as in the benchmark protocol of the dataset authors (batch review setting).
"""
import numpy as np
import scipy.sparse as sp

import config as C

EDGE_ATTR_COLS = ['amount_paid_log', 'amount_received_log', 'is_cross_bank',
                  'rule_cross_currency', 'rule_round_amount']


def edge_attributes(df):
    pf = df['payment_format'].to_numpy().astype(np.int64)
    base = df[EDGE_ATTR_COLS].to_numpy(np.float32)
    hour = (df['hour'].to_numpy(np.float32) / 23.0)[:, None]
    onehot = np.eye(int(pf.max()) + 1, dtype=np.float32)[pf]
    return np.hstack([base, hour, onehot]).astype(np.float32)


def _group_stats(g, R, n_nodes):
    """Per-node count, mean, std and max of R over the rows grouped by g."""
    order = np.argsort(g, kind='stable')
    Rs = R[order]
    cnt = np.bincount(g, minlength=n_nodes)
    nodes = np.flatnonzero(cnt)
    starts = np.r_[0, np.cumsum(cnt[nodes])[:-1]].astype(np.int64)
    sums = np.add.reduceat(Rs, starts, axis=0)
    sq = np.add.reduceat(Rs * Rs, starts, axis=0)
    mx = np.maximum.reduceat(Rs, starts, axis=0)
    d = R.shape[1]
    mean = np.zeros((n_nodes, d), np.float32)
    std = np.zeros((n_nodes, d), np.float32)
    mxo = np.zeros((n_nodes, d), np.float32)
    c = cnt[nodes][:, None].astype(np.float32)
    m = sums / c
    mean[nodes] = m
    std[nodes] = np.sqrt(np.clip(sq / c - m * m, 0, None))
    mxo[nodes] = mx
    return cnt, mean, std, mxo


def _capped(us, vs, n, cap):
    """Adjacency (rows = node, cols = out-neighbours) and its transpose, keeping
    at most `cap` neighbours per node so hub accounts cannot explode the cost."""
    cnt = np.bincount(us, minlength=n)
    start = np.r_[0, np.cumsum(cnt)[:-1]]
    keep = (np.arange(len(us)) - start[us]) < cap                  # us is sorted
    A = sp.csr_matrix((np.ones(int(keep.sum()), np.float32), (us[keep], vs[keep])), shape=(n, n))
    order = np.lexsort((us, vs))
    us2, vs2 = us[order], vs[order]
    cnt2 = np.bincount(vs2, minlength=n)
    start2 = np.r_[0, np.cumsum(cnt2)[:-1]]
    keep2 = (np.arange(len(vs2)) - start2[vs2]) < cap
    AT = sp.csr_matrix((np.ones(int(keep2.sum()), np.float32), (vs2[keep2], us2[keep2])), shape=(n, n))
    return A, AT


def build_view(src_all, dst_all, R_all, window_rows, n_nodes):
    """Node vectors + adjacency structures for the edges in one time window."""
    src = src_all[window_rows]
    dst = dst_all[window_rows]
    R = R_all[window_rows]

    cnt_o, mean_o, std_o, max_o = _group_stats(src, R, n_nodes)
    cnt_i, mean_i, std_i, max_i = _group_stats(dst, R, n_nodes)
    del R

    keys = np.unique(src.astype(np.int64) * n_nodes + dst)
    us, vs = keys // n_nodes, keys % n_nodes
    dist_o = np.bincount(us, minlength=n_nodes)
    dist_i = np.bincount(vs, minlength=n_nodes)

    H1 = np.hstack([np.log1p(cnt_o)[:, None], np.log1p(cnt_i)[:, None],
                    np.log1p(dist_o)[:, None], np.log1p(dist_i)[:, None],
                    mean_o, std_o, max_o, mean_i, std_i, max_i]).astype(np.float32)

    A = sp.csr_matrix((np.ones(len(us), np.float32), (us, vs)), shape=(n_nodes, n_nodes))
    deg_o = np.maximum(np.asarray(A.sum(axis=1)).ravel(), 1)
    AT = A.T.tocsr()
    deg_i = np.maximum(np.asarray(AT.sum(axis=1)).ravel(), 1)
    H2_out = sp.diags(1.0 / deg_o).dot(A).dot(H1)                  # mean of out-neighbours' hop-1
    H2_in = sp.diags(1.0 / deg_i).dot(AT).dot(H1)                  # mean of in-neighbours' hop-1
    H = np.hstack([H1, H2_out, H2_in]).astype(np.float32)

    A_cap, AT_cap = _capped(us, vs, n_nodes, C.G_CYCLE_DEGREE_CAP)
    active = (cnt_o + cnt_i) > 0
    return {'H': H, 'keys': keys, 'A_cap': A_cap, 'AT_cap': AT_cap, 'n': n_nodes, 'active': active}


def cycle_features(view, u, v, batch=50_000):
    n, keys = view['n'], view['keys']
    q = v.astype(np.int64) * n + u
    pos = np.minimum(np.searchsorted(keys, q), len(keys) - 1)
    two_cycle = (keys[pos] == q).astype(np.float32)               # v also pays u
    three = np.empty(len(u), np.float32)
    for i in range(0, len(u), batch):
        a = view['A_cap'][v[i:i + batch]]                          # out-neighbours of v
        b = view['AT_cap'][u[i:i + batch]]                         # in-neighbours of u
        three[i:i + batch] = np.asarray(a.multiply(b).sum(axis=1)).ravel()
    return np.c_[two_cycle, np.log1p(three)]


def node_stats(view):
    H = view['H'][view['active']]
    return H.mean(axis=0), H.std(axis=0) + 1e-6


def edge_features(view, rows, src_all, dst_all, tab_std, h_mu, h_sd, chunk=100_000, dtype=np.float32):
    """Feature matrix for the given transaction rows (tab_std: standardized
    tabular features aligned with `rows`)."""
    n_feat = tab_std.shape[1] + 2 + 2 * view['H'].shape[1]
    out = np.empty((len(rows), n_feat), dtype=dtype)
    for i in range(0, len(rows), chunk):
        r = rows[i:i + chunk]
        u, v = src_all[r], dst_all[r]
        Hs = (view['H'][u] - h_mu) / h_sd
        Hd = (view['H'][v] - h_mu) / h_sd
        out[i:i + chunk] = np.hstack([tab_std[i:i + chunk], cycle_features(view, u, v), Hs, Hd]).astype(dtype)
    return out
