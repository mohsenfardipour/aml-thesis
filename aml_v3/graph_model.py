"""Branch G network: an MLP on the precomputed (SIGN-style) graph features,
trained with Focal Loss and fraud-enriched batches, best epoch chosen on validation."""
import os
import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score

import config as C
from sequence_models import focal_loss

torch.set_num_threads(max(1, os.cpu_count() or 1))


class EdgeMLP(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        layers, d = [], in_dim
        for h in C.G_HIDDEN:
            layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(C.G_DROPOUT)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


@torch.no_grad()
def predict(model, X, batch=65_536):
    device = torch.device(C.DEVICE)
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(np.asarray(X[i:i + batch], dtype=np.float32)).to(device)
        out.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(out)


def train(X_tr, y_tr, X_es, y_es, seed):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    device = torch.device(C.DEVICE)
    model = EdgeMLP(X_tr.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=C.G_LR, weight_decay=1e-5)
    n_pos = max(int(y_tr.sum()), 1)
    n_neg = max(len(y_tr) - n_pos, 1)
    w = np.where(y_tr == 1, C.G_POS_FRACTION / n_pos, (1 - C.G_POS_FRACTION) / n_neg)
    w = w / w.sum()

    best_ap, best_state, bad = -1.0, None, 0
    for epoch in range(C.G_EPOCHS):
        model.train()
        draw = rng.choice(len(y_tr), size=C.G_SAMPLES_PER_EPOCH, p=w)
        total, nb = 0.0, 0
        for i in range(0, len(draw), C.G_BATCH):
            idx = draw[i:i + C.G_BATCH]
            xb = torch.from_numpy(np.asarray(X_tr[idx], dtype=np.float32)).to(device)
            yb = torch.from_numpy(y_tr[idx].astype(np.float32)).to(device)
            loss = focal_loss(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item(); nb += 1
        ap = average_precision_score(y_es, predict(model, X_es))
        print(f"  [graph G] epoch {epoch + 1}/{C.G_EPOCHS} | focal loss {total / max(nb, 1):.4f} | "
              f"early-stop PR-AUC {ap:.4f}")
        if ap > best_ap:
            best_ap, bad = ap, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= C.G_PATIENCE:
                break
    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def measure_latency(model, X, n_single=200):
    """Scoring latency of one candidate, given its (pre-computed) graph features."""
    model.eval()
    t0 = time.perf_counter()
    for i in range(min(n_single, len(X))):
        model(torch.from_numpy(np.asarray(X[i:i + 1], dtype=np.float32)))
    return {'single_candidate_latency_ms': round((time.perf_counter() - t0) / max(min(n_single, len(X)), 1) * 1000, 3)}
