"""
Branch B : 1D-CNN-LSTM over each source account's last SEQ_LEN outgoing transactions.
Branch H : hybrid network - the same sequence encoder, plus a small tabular
           sub-network on the 28 branch-A features, concatenated and trained
           jointly (end to end) with Focal Loss. This is the "hybrid of A and B"
           inside one model, in contrast to the rank-average ensemble of A and B.

Both are trained by the same generic loop (`train`), which receives an
`inputs_fn(rows) -> tuple of tensors` describing what the model consumes.
"""
import os
import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score

import config as C

torch.set_num_threads(max(1, os.cpu_count() or 1))


class SequenceIndex:
    """Gathers fixed-length per-account sequences on the fly (memory-light)."""

    def __init__(self, src_id, step_matrix):
        n = len(src_id)
        order = np.lexsort((np.arange(n), src_id))
        self.pos = np.empty(n, dtype=np.int64)
        self.pos[order] = np.arange(n)
        sorted_src = src_id[order]
        starts = np.r_[0, np.flatnonzero(np.diff(sorted_src)) + 1]
        lengths = np.diff(np.r_[starts, n])
        start_sorted = np.repeat(starts, lengths)
        self.start = np.empty(n, dtype=np.int64)
        self.start[order] = start_sorted
        self.X = step_matrix[order].astype(np.float32)
        self.n_feat = step_matrix.shape[1]

    def batch(self, rows, L=C.SEQ_LEN):
        p = self.pos[rows]
        s = self.start[rows]
        P = p[:, None] - np.arange(L - 1, -1, -1)[None, :]
        mask = P >= s[:, None]
        P = np.where(mask, P, 0)
        Xb = self.X[P] * mask[..., None]
        return torch.from_numpy(Xb.astype(np.float32)), torch.from_numpy(mask.astype(np.float32))


class TabMatrix:
    """Standardized tabular features for a set of rows, looked up by row id."""

    def __init__(self, rows, X):
        order = np.argsort(rows)
        self.rows = np.asarray(rows)[order]
        self.X = np.asarray(X, dtype=np.float32)[order]
        self.n_feat = self.X.shape[1]

    def get(self, rows):
        return torch.from_numpy(self.X[np.searchsorted(self.rows, rows)])


class CNNLSTMEncoder(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        ch = C.SEQ_CONV_CHANNELS
        self.conv = nn.Sequential(
            nn.Conv1d(in_dim, ch, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv1d(ch, ch, kernel_size=3, padding=1), nn.ReLU(),
        )
        self.lstm = nn.LSTM(ch, C.SEQ_HIDDEN, batch_first=True)
        self.proj = nn.Linear(C.SEQ_HIDDEN, C.SEQ_EMB_DIM)

    def forward(self, x, mask):
        h = self.conv(x.transpose(1, 2)).transpose(1, 2) * mask.unsqueeze(-1)
        _, (hn, _) = self.lstm(h)
        return self.proj(hn[-1])


class SeqClassifier(nn.Module):
    """Branch B."""

    def __init__(self, seq_dim):
        super().__init__()
        self.encoder = CNNLSTMEncoder(seq_dim)
        self.head = nn.Sequential(nn.ReLU(), nn.Linear(C.SEQ_EMB_DIM, 1))

    def forward(self, x, mask):
        return self.head(self.encoder(x, mask)).squeeze(-1)


class HybridClassifier(nn.Module):
    """Branch H: sequence encoder + tabular sub-network, fused before the output."""

    def __init__(self, seq_dim, tab_dim):
        super().__init__()
        h = C.HYB_TAB_HIDDEN
        self.encoder = CNNLSTMEncoder(seq_dim)
        self.tab = nn.Sequential(nn.Linear(tab_dim, h), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(h, h), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(C.SEQ_EMB_DIM + h, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x, mask, tab):
        z = torch.cat([torch.relu(self.encoder(x, mask)), self.tab(tab)], dim=1)
        return self.head(z).squeeze(-1)


def focal_loss(logits, y, alpha=C.FOCAL_ALPHA, gamma=C.FOCAL_GAMMA):
    bce = nn.functional.binary_cross_entropy_with_logits(logits, y, reduction='none')
    p = torch.sigmoid(logits)
    p_t = p * y + (1 - p) * (1 - y)
    alpha_t = alpha * y + (1 - alpha) * (1 - y)
    return (alpha_t * (1 - p_t).pow(gamma) * bce).mean()


@torch.no_grad()
def predict(model, inputs_fn, rows, batch=4 * C.SEQ_BATCH):
    device = torch.device(C.DEVICE)
    model.eval()
    rows = np.asarray(rows)
    out = []
    for i in range(0, len(rows), batch):
        inp = inputs_fn(rows[i:i + batch])
        out.append(torch.sigmoid(model(*[t.to(device) for t in inp])).cpu().numpy())
    return np.concatenate(out)


def train(model, inputs_fn, train_rows, y_train, es_rows, y_es, rng, tag):
    """Focal-loss training; batches drawn so ~SEQ_POS_FRACTION are fraud;
    best epoch chosen by PR-AUC on es_rows."""
    device = torch.device(C.DEVICE)
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=C.SEQ_LR)
    n_pos = max(int(y_train.sum()), 1)
    n_neg = max(len(y_train) - n_pos, 1)
    w = np.where(y_train == 1, C.SEQ_POS_FRACTION / n_pos, (1 - C.SEQ_POS_FRACTION) / n_neg)
    w = w / w.sum()

    best_ap, best_state, bad = -1.0, None, 0
    for epoch in range(C.SEQ_EPOCHS_CLF):
        model.train()
        draw = rng.choice(len(train_rows), size=min(C.SEQ_CLF_SAMPLES_PER_EPOCH, len(train_rows) * 4), p=w)
        total, nb = 0.0, 0
        for i in range(0, len(draw), C.SEQ_BATCH):
            idx = draw[i:i + C.SEQ_BATCH]
            inp = [t.to(device) for t in inputs_fn(train_rows[idx])]
            yb = torch.from_numpy(y_train[idx].astype(np.float32)).to(device)
            loss = focal_loss(model(*inp), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item(); nb += 1
        ap = average_precision_score(y_es, predict(model, inputs_fn, es_rows))
        print(f"  [{tag}] epoch {epoch + 1}/{C.SEQ_EPOCHS_CLF} | focal loss {total / max(nb, 1):.4f} | "
              f"early-stop PR-AUC {ap:.4f}")
        if ap > best_ap:
            best_ap, bad = ap, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= C.EARLY_STOP_PATIENCE:
                break
    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def measure_latency(model, inputs_fn, rows, n_single=200):
    device = torch.device(C.DEVICE)
    model.eval()
    rows = np.asarray(rows)
    t0 = time.perf_counter()
    for r in rows[:n_single]:
        model(*[t.to(device) for t in inputs_fn(np.array([r]))])
    single_ms = (time.perf_counter() - t0) / max(min(n_single, len(rows)), 1) * 1000
    batch = rows[:100_000]
    t0 = time.perf_counter()
    predict(model, inputs_fn, batch)
    throughput = len(batch) / max(time.perf_counter() - t0, 1e-9)
    return {'single_txn_latency_ms': round(single_ms, 3), 'batch_txn_per_second': round(throughput)}
