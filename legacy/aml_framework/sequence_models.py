"""
View (b) + Branch B: 1D-CNN-LSTM over each source account's recent transactions.

For a transaction, its sequence = the last SEQ_LEN outgoing transactions of the
same source account, ending with the current one (time order, left-padded).
Labels are never part of the sequence.

Two models share the same encoder design:
  * SeqAutoencoder  (unsupervised, trained on LEGIT sequences only)
      -> latent embeddings used as feature view (b) and as OCSVM input.
         Unsupervised, so these features carry no label leakage.
  * SeqClassifier   (supervised, Focal Loss) -> Branch B fraud probability.
"""
import os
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
        order = np.lexsort((np.arange(n), src_id))      # group by account, keep time order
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


class SeqAutoencoder(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.encoder = CNNLSTMEncoder(in_dim)
        self.decoder = nn.LSTM(C.SEQ_EMB_DIM, C.SEQ_HIDDEN, batch_first=True)
        self.out = nn.Linear(C.SEQ_HIDDEN, in_dim)

    def forward(self, x, mask):
        z = self.encoder(x, mask)
        rep = z.unsqueeze(1).repeat(1, x.shape[1], 1)
        dec, _ = self.decoder(rep)
        return self.out(dec), z


class SeqClassifier(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.encoder = CNNLSTMEncoder(in_dim)
        self.head = nn.Sequential(nn.ReLU(), nn.Linear(C.SEQ_EMB_DIM, 1))

    def forward(self, x, mask):
        return self.head(self.encoder(x, mask)).squeeze(-1)


def focal_loss(logits, y, alpha=C.FOCAL_ALPHA, gamma=C.FOCAL_GAMMA):
    bce = nn.functional.binary_cross_entropy_with_logits(logits, y, reduction='none')
    p = torch.sigmoid(logits)
    p_t = p * y + (1 - p) * (1 - y)
    alpha_t = alpha * y + (1 - alpha) * (1 - y)
    return (alpha_t * (1 - p_t).pow(gamma) * bce).mean()


def _batches(rows, size, rng=None):
    rows = np.asarray(rows)
    if rng is not None:
        rows = rng.permutation(rows)
    for i in range(0, len(rows), size):
        yield rows[i:i + size]


def train_autoencoder(seq_index, legit_rows, rng):
    device = torch.device(C.DEVICE)
    model = SeqAutoencoder(seq_index.n_feat).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=C.SEQ_LR)
    for epoch in range(C.SEQ_EPOCHS_AE):
        model.train()
        total, nb = 0.0, 0
        for b in _batches(legit_rows, C.SEQ_BATCH, rng):
            x, m = seq_index.batch(b)
            x, m = x.to(device), m.to(device)
            recon, _ = model(x, m)
            loss = (((recon - x) ** 2).mean(-1) * m).sum() / m.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item(); nb += 1
        print(f"  [seq AE] epoch {epoch + 1}/{C.SEQ_EPOCHS_AE} | reconstruction loss {total / max(nb, 1):.4f}")
    return model


@torch.no_grad()
def encode(model, seq_index, rows):
    device = torch.device(C.DEVICE)
    enc = model.encoder if hasattr(model, 'encoder') else model
    enc.eval()
    out = []
    for b in _batches(rows, 4 * C.SEQ_BATCH):
        x, m = seq_index.batch(b)
        out.append(enc(x.to(device), m.to(device)).cpu().numpy())
    return np.vstack(out).astype(np.float32)


@torch.no_grad()
def predict_proba(model, seq_index, rows):
    device = torch.device(C.DEVICE)
    model.eval()
    out = []
    for b in _batches(rows, 4 * C.SEQ_BATCH):
        x, m = seq_index.batch(b)
        out.append(torch.sigmoid(model(x.to(device), m.to(device))).cpu().numpy())
    return np.concatenate(out)


def train_classifier(seq_index, train_rows, y_train, es_rows, y_es, rng):
    """Focal-loss classifier; batches drawn so ~SEQ_POS_FRACTION of each are fraud."""
    device = torch.device(C.DEVICE)
    model = SeqClassifier(seq_index.n_feat).to(device)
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
            x, m = seq_index.batch(train_rows[idx])
            yb = torch.from_numpy(y_train[idx].astype(np.float32))
            loss = focal_loss(model(x.to(device), m.to(device)), yb.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item(); nb += 1
        ap = average_precision_score(y_es, predict_proba(model, seq_index, es_rows))
        print(f"  [seq clf] epoch {epoch + 1}/{C.SEQ_EPOCHS_CLF} | focal loss {total / max(nb, 1):.4f} | "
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
