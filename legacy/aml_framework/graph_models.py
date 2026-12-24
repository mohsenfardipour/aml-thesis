"""
View (c): graph topology embeddings via GNN + VAE  (Variational Graph Autoencoder,
Kipf & Welling 2016), implemented in pure PyTorch with sparse matrices.

Nodes = accounts, edges = transactions. The graph and node features are built
from TRAINING-PERIOD transactions only, so validation/test rows only see the past.
Training is unsupervised (edge reconstruction), so no labels are used.

Why not DGL: DGL is optional here because its Windows wheels have been
inconsistent across releases; this module needs only torch. A DGL GraphConv
layer can replace `sparse_gcn` one-to-one if you prefer.
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C

torch.set_num_threads(max(1, os.cpu_count() or 1))


def build_node_features(df, edge_rows, n_nodes):
    src = df['src_id'].to_numpy()[edge_rows]
    dst = df['dst_id'].to_numpy()[edge_rows]
    amt = np.expm1(df['amount_paid_log'].to_numpy()[edge_rows].astype(np.float64))
    cross = df['is_cross_bank'].to_numpy()[edge_rows]
    hour = df['hour'].to_numpy()[edge_rows]
    fmt = df['payment_format'].to_numpy()[edge_rows].astype(np.int64)

    out_cnt = np.bincount(src, minlength=n_nodes).astype(np.float64)
    in_cnt = np.bincount(dst, minlength=n_nodes).astype(np.float64)
    out_amt = np.bincount(src, weights=amt, minlength=n_nodes)
    in_amt = np.bincount(dst, weights=amt, minlength=n_nodes)

    pair_key = np.unique(src * n_nodes + dst)
    out_partners = np.bincount(pair_key // n_nodes, minlength=n_nodes)
    in_partners = np.bincount(pair_key % n_nodes, minlength=n_nodes)

    safe_out = np.maximum(out_cnt, 1)
    feats = [
        np.log1p(out_cnt), np.log1p(in_cnt), np.log1p(out_amt), np.log1p(in_amt),
        np.log1p(out_partners), np.log1p(in_partners),
        np.bincount(src, weights=cross, minlength=n_nodes) / safe_out,
        np.bincount(src, weights=hour, minlength=n_nodes) / safe_out / 23.0,
        np.log1p(in_amt) - np.log1p(out_amt),
    ]
    for f in range(int(fmt.max()) + 1 if len(fmt) else 0):
        feats.append(np.bincount(src[fmt == f], minlength=n_nodes) / safe_out)

    X = np.vstack(feats).T
    seen = (out_cnt + in_cnt) > 0
    mu = X[seen].mean(axis=0)
    sd = X[seen].std(axis=0) + 1e-6
    X = np.where(seen[:, None], (X - mu) / sd, 0.0)
    X = np.hstack([X, seen[:, None].astype(np.float64)])
    return X.astype(np.float32), seen


def build_adjacency(df, edge_rows, n_nodes):
    src = df['src_id'].to_numpy()[edge_rows]
    dst = df['dst_id'].to_numpy()[edge_rows]
    keep = src != dst
    a = np.minimum(src[keep], dst[keep])
    b = np.maximum(src[keep], dst[keep])
    key = np.unique(a * n_nodes + b)
    a, b = key // n_nodes, key % n_nodes
    deg = 1.0 + np.bincount(a, minlength=n_nodes) + np.bincount(b, minlength=n_nodes)
    loops = np.arange(n_nodes)
    rows = np.concatenate([a, b, loops])
    cols = np.concatenate([b, a, loops])
    vals = 1.0 / np.sqrt(deg[rows] * deg[cols])
    A = torch.sparse_coo_tensor(torch.from_numpy(np.vstack([rows, cols]).astype(np.int64)),
                                torch.from_numpy(vals.astype(np.float32)),
                                (n_nodes, n_nodes)).coalesce()
    edges = np.vstack([a, b]).T
    return A, edges


def sparse_gcn(A, H):
    return torch.sparse.mm(A, H)


class VGAE(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.lin0 = nn.Linear(in_dim, C.GRAPH_HIDDEN)
        self.lin_mu = nn.Linear(C.GRAPH_HIDDEN, C.GRAPH_EMB_DIM)
        self.lin_logstd = nn.Linear(C.GRAPH_HIDDEN, C.GRAPH_EMB_DIM)

    def encode(self, X, A):
        h = F.relu(sparse_gcn(A, self.lin0(X)))
        mu = sparse_gcn(A, self.lin_mu(h))
        logstd = sparse_gcn(A, self.lin_logstd(h)).clamp(max=10)
        return mu, logstd


def train_vgae(X, A, edges, seen, rng):
    device = torch.device(C.DEVICE)
    Xt = torch.from_numpy(X).to(device)
    A = A.to(device)
    model = VGAE(X.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=C.GRAPH_LR)
    seen_nodes = np.flatnonzero(seen)
    n = X.shape[0]

    for epoch in range(C.GRAPH_EPOCHS):
        model.train()
        mu, logstd = model.encode(Xt, A)
        z = mu + torch.randn_like(mu) * torch.exp(logstd)

        k = min(C.GRAPH_EDGE_BATCH, len(edges))
        pos = edges[rng.choice(len(edges), size=k, replace=False)]
        neg = np.vstack([rng.choice(seen_nodes, size=k), rng.choice(seen_nodes, size=k)]).T
        pairs = torch.from_numpy(np.vstack([pos, neg])).long().to(device)
        target = torch.cat([torch.ones(k), torch.zeros(k)]).to(device)
        logits = (z[pairs[:, 0]] * z[pairs[:, 1]]).sum(-1)

        recon = F.binary_cross_entropy_with_logits(logits, target)
        kl = -0.5 / n * torch.mean(torch.sum(1 + 2 * logstd - mu ** 2 - torch.exp(logstd) ** 2, dim=1))
        loss = recon + kl
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (epoch + 1) % 25 == 0:
            print(f"  [VGAE] epoch {epoch + 1}/{C.GRAPH_EPOCHS} | recon {recon.item():.4f} | KL {kl.item():.5f}")

    model.eval()
    with torch.no_grad():
        mu, _ = model.encode(Xt, A)
    return mu.cpu().numpy().astype(np.float32)


def transaction_graph_features(df, rows, Z, seen):
    """Per transaction: source and destination embeddings, their cosine
    similarity, and whether each account existed in the training graph."""
    s = df['src_id'].to_numpy()[rows]
    d = df['dst_id'].to_numpy()[rows]
    zs, zd = Z[s], Z[d]
    cos = (zs * zd).sum(1) / (np.linalg.norm(zs, axis=1) * np.linalg.norm(zd, axis=1) + 1e-9)
    names = ([f'g_src_{i}' for i in range(Z.shape[1])] + [f'g_dst_{i}' for i in range(Z.shape[1])]
             + ['g_cos_src_dst', 'g_src_seen', 'g_dst_seen'])
    feats = np.hstack([zs, zd, cos[:, None], seen[s][:, None], seen[d][:, None]]).astype(np.float32)
    return feats, names
