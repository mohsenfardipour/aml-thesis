import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    roc_auc_score,
    precision_recall_fscore_support,
    precision_recall_curve,
    confusion_matrix,
)

# ============================================================
# 1. Load Data
# ============================================================
file_path = r"C:\Users\user\Downloads\LI-Small_Trans.csv"
print("Loading dataset...")
df = pd.read_csv(file_path, low_memory=False)

target_col = 'Is Laundering' if 'Is Laundering' in df.columns else 'isLaundering'

# ============================================================
# 2. Basic Feature Engineering & Cleaning
# ============================================================
drop_cols = [c for c in df.columns if 'account' in c.lower() or 'name' in c.lower() or 'id' in c.lower()]
feature_df = df.drop(columns=drop_cols, errors='ignore').copy()

for col in feature_df.select_dtypes(include=['object']).columns:
    if col != target_col:
        feature_df[col] = LabelEncoder().fit_transform(feature_df[col].astype(str))

feature_df = feature_df.fillna(0)

X = feature_df.drop(columns=[target_col]).values
y = feature_df[target_col].values.astype(np.float32)

# ============================================================
# 3. Global Train/Val/Test Split (80% Train, 10% Val, 10% Test)
# ============================================================
X_train_raw, X_temp, y_train_raw, y_temp = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
X_val_raw, X_test_raw, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_raw)
X_val_scaled = scaler.transform(X_val_raw)
X_test_scaled = scaler.transform(X_test_raw)

print(f"Data Prepared!")
print(f"  Training Pool:   {len(X_train_scaled):,} samples")
print(f"  Validation Set:  {len(X_val_scaled):,} samples")
print(f"  Test Set:        {len(X_test_scaled):,} samples")

# ============================================================
# 4. Model Definition
# ============================================================
class AMLDetectionModel(nn.Module):
    def __init__(self, input_dim):
        super(AMLDetectionModel, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(32, 1)  # Output raw logits
        )

    def forward(self, x):
        return self.network(x)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using compute device: {device}")

# ============================================================
# 5. BALANCED BAGGING ENSEMBLE TRAINING
#    + PER-EPOCH METRIC TRACKING (Precision / Recall / F1)
# ------------------------------------------------------------
# For the convergence plot, we track, at the END OF EVERY EPOCH,
# the validation Precision / Recall / F1 of the ensemble-so-far
# (i.e. averaging the epoch-matched snapshot of every model
# trained up to that point) at a FIXED reference threshold of 0.5.
# This shows how the ensemble's raw predictive quality evolves
# as training progresses, independent of later threshold tuning.
# ============================================================
legit_mask = (y_train_raw == 0)
fraud_mask = (y_train_raw == 1)

X_legit = X_train_scaled[legit_mask]
y_legit = y_train_raw[legit_mask]

X_fraud = X_train_scaled[fraud_mask]
y_fraud = y_train_raw[fraud_mask]

num_fraud = len(X_fraud)
num_legit = len(X_legit)

print("=" * 50)
print("BALANCED BAGGING ENSEMBLE SETUP")
print("=" * 50)
print(f"Fixed Minority Samples (Fraud):  {num_fraud:,}")
print(f"Total Majority Samples (Legit):   {num_legit:,}")

N_MODELS = 15
EPOCHS_PER_MODEL = 20
BATCH_SIZE = 128
PATIENCE_PER_MODEL = 4

print(f"-> Training {N_MODELS} independent models, {EPOCHS_PER_MODEL} epochs each.\n")

X_val_tensor = torch.tensor(X_val_scaled, dtype=torch.float32).to(device)
y_val_tensor = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1).to(device)

input_dim = X_train_scaled.shape[1]
criterion = nn.BCEWithLogitsLoss()

os.makedirs("./ensemble_checkpoints", exist_ok=True)

# epoch_val_probs_sum[e] = running sum of val probs from all models
# that have reached epoch e (aligned by epoch index, 0-based)
epoch_val_probs_sum = [np.zeros(len(y_val), dtype=np.float64) for _ in range(EPOCHS_PER_MODEL)]
epoch_model_count = [0] * EPOCHS_PER_MODEL  # how many models contributed to each epoch index

# Storage for the final convergence curves (per epoch, ensemble-so-far @ threshold 0.5)
history_precision = []
history_recall = []
history_f1 = []

ensemble_val_probs = np.zeros(len(y_val), dtype=np.float64)
model_val_aucs = []

print("=" * 50)
print("STARTING BALANCED BAGGING ENSEMBLE TRAINING")
print("=" * 50)

for m_idx in range(N_MODELS):
    rng = np.random.RandomState(1000 + m_idx)
    sampled_idx = rng.choice(num_legit, size=num_fraud, replace=False)
    X_legit_sample = X_legit[sampled_idx]
    y_legit_sample = y_legit[sampled_idx]

    X_combined = np.vstack([X_fraud, X_legit_sample])
    y_combined = np.hstack([y_fraud, y_legit_sample])

    dataset = TensorDataset(
        torch.tensor(X_combined, dtype=torch.float32),
        torch.tensor(y_combined, dtype=torch.float32).unsqueeze(1)
    )
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = AMLDetectionModel(input_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

    best_model_val_auc = 0.0
    patience_counter = 0
    best_state = None

    for epoch in range(EPOCHS_PER_MODEL):
        model.train()
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_tensor)
            val_probs_epoch = torch.sigmoid(val_logits).cpu().numpy().ravel()
            val_auc_epoch = roc_auc_score(y_val, val_probs_epoch)

        # Accumulate this epoch's snapshot into the ensemble-so-far bucket
        epoch_val_probs_sum[epoch] += val_probs_epoch
        epoch_model_count[epoch] += 1

        if val_auc_epoch > best_model_val_auc:
            best_model_val_auc = val_auc_epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= PATIENCE_PER_MODEL:
            break

    model.load_state_dict(best_state)
    torch.save(model.state_dict(), f"./ensemble_checkpoints/model_{m_idx:02d}.pth")

    model.eval()
    with torch.no_grad():
        val_logits = model(X_val_tensor)
        val_probs_member = torch.sigmoid(val_logits).cpu().numpy().ravel()

    ensemble_val_probs += val_probs_member
    member_auc = roc_auc_score(y_val, val_probs_member)
    model_val_aucs.append(member_auc)

    print(f"Model {m_idx + 1:02d}/{N_MODELS} | Best epoch Val ROC-AUC: {best_model_val_auc:.4f} "
          f"| Trained epochs: {epoch + 1}")

ensemble_val_probs /= N_MODELS
ensemble_val_auc = roc_auc_score(y_val, ensemble_val_probs)

print(f"\nIndividual model AUCs -> mean: {np.mean(model_val_aucs):.4f}, "
      f"std: {np.std(model_val_aucs):.4f}")
print(f"Ensemble (averaged) Validation ROC-AUC: {ensemble_val_auc:.4f}")

# ============================================================
# 5b. BUILD CONVERGENCE CURVES ACROSS EPOCHS
# ------------------------------------------------------------
# For each epoch index e, average the probs of all models that
# reached at least epoch e+1, then compute Precision/Recall/F1
# at a fixed reference threshold of 0.5. This shows how the
# ensemble's quality trends as more training epochs accumulate.
# ============================================================
valid_epochs = [e for e in range(EPOCHS_PER_MODEL) if epoch_model_count[e] > 0]

for e in valid_epochs:
    avg_probs_e = epoch_val_probs_sum[e] / epoch_model_count[e]
    preds_e = (avg_probs_e >= 0.5).astype(int)
    p_e, r_e, f1_e, _ = precision_recall_fscore_support(
        y_val, preds_e, average='binary', zero_division=0
    )
    history_precision.append(p_e)
    history_recall.append(r_e)
    history_f1.append(f1_e)

# ============================================================
# 6. THRESHOLD CALIBRATION ON VALIDATION SET (ENSEMBLE OUTPUT)
# ============================================================
print("=" * 50)
print("THRESHOLD CALIBRATION ON VALIDATION SET (ENSEMBLE)")
print("=" * 50)

precisions, recalls, thresholds = precision_recall_curve(y_val, ensemble_val_probs)

eps = 1e-12
f1_scores = np.zeros_like(thresholds)
for i, (p, r) in enumerate(zip(precisions[:-1], recalls[:-1])):
    f1_scores[i] = 2 * p * r / (p + r + eps)

best_idx = np.argmax(f1_scores)
best_threshold = thresholds[best_idx]

print(f"Best threshold found: {best_threshold:.4f}")
print(f"  -> Validation Precision: {precisions[best_idx]:.4f}")
print(f"  -> Validation Recall:    {recalls[best_idx]:.4f}")
print(f"  -> Validation F1:        {f1_scores[best_idx]:.4f}")

# ============================================================
# 7. FINAL TEST SET EVALUATION (ENSEMBLE, CALIBRATED THRESHOLD)
# ============================================================
X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32).to(device)

ensemble_test_probs = np.zeros(len(y_test), dtype=np.float64)
for m_idx in range(N_MODELS):
    model = AMLDetectionModel(input_dim).to(device)
    model.load_state_dict(torch.load(f"./ensemble_checkpoints/model_{m_idx:02d}.pth"))
    model.eval()
    with torch.no_grad():
        test_logits = model(X_test_tensor)
        test_probs_member = torch.sigmoid(test_logits).cpu().numpy().ravel()
    ensemble_test_probs += test_probs_member

ensemble_test_probs /= N_MODELS
test_auc = roc_auc_score(y_test, ensemble_test_probs)

test_preds_cal = (ensemble_test_probs >= best_threshold).astype(int)
precision_cal, recall_cal, f1_cal, _ = precision_recall_fscore_support(
    y_test, test_preds_cal, average='binary'
)

print("\n" + "=" * 50)
print("FINAL TEST SET PERFORMANCE - BALANCED BAGGING ENSEMBLE")
print("=" * 50)
print(f"ROC-AUC Score: {test_auc:.4f}")
print(f"[Calibrated threshold = {best_threshold:.4f}]")
print(f"  Precision: {precision_cal:.4f}")
print(f"  Recall:    {recall_cal:.4f}")
print(f"  F1-Score:  {f1_cal:.4f}")

cm = confusion_matrix(y_test, test_preds_cal)
print("\nConfusion Matrix (F1-optimal threshold):")
print(f"  TN: {cm[0,0]:,}   FP: {cm[0,1]:,}")
print(f"  FN: {cm[1,0]:,}   TP: {cm[1,1]:,}")

# ============================================================
# 8. PLOT: CONVERGENCE OF PRECISION / RECALL / F1 ACROSS EPOCHS
# ============================================================
epochs_x = [e + 1 for e in valid_epochs]  # 1-based epoch numbers for the x-axis

plt.figure(figsize=(10, 6))
plt.plot(epochs_x, history_precision, marker='o', label='Precision', linewidth=2)
plt.plot(epochs_x, history_recall, marker='s', label='Recall', linewidth=2)
plt.plot(epochs_x, history_f1, marker='^', label='F1-Score', linewidth=2)

plt.title('Convergence of Precision / Recall / F1 across Epochs\n(Ensemble-so-far, Validation Set, threshold=0.5)')
plt.xlabel('Epoch')
plt.ylabel('Score')
plt.ylim(0, 1)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plot_path = "./convergence_precision_recall_f1.png"
plt.savefig(plot_path, dpi=150)
print(f"\nConvergence plot saved to: {plot_path}")
plt.show()
