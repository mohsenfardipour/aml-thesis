import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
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
# 5. BALANCED BAGGING ENSEMBLE TRAINING (NEW APPROACH)
# ------------------------------------------------------------
# Instead of sequentially overwriting ONE model's weights across
# ~1942 chunks (which caused catastrophic forgetting), we now:
#   1. Train N_MODELS *independent* models, each from a fresh
#      random init.
#   2. Each model sees the FULL fixed minority (fraud) set + a
#      DIFFERENT random undersample of the majority (legit) set,
#      at a 1:1 ratio (classic Balanced Bagging / EasyEnsemble).
#   3. Each model is trained for more epochs since it only gets
#      ONE balanced dataset (no forgetting risk from overwriting).
#   4. At inference, we average the sigmoid probabilities of all
#      N_MODELS models -> final ensemble probability.
# This gives every model a full, uninterrupted look at a balanced
# problem, and the ensemble average smooths out the idiosyncrasies
# of any single random legit subsample.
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

N_MODELS = 15          # number of independent balanced models in the ensemble
EPOCHS_PER_MODEL = 20  # each model gets a full, proper training run
BATCH_SIZE = 128
PATIENCE_PER_MODEL = 4  # early stopping patience (per-model, epoch-level)

print(f"-> Training {N_MODELS} independent models, each on a fresh 1:1 "
      f"fraud/legit resample of size {num_fraud:,} each, for up to "
      f"{EPOCHS_PER_MODEL} epochs.\n")

X_val_tensor = torch.tensor(X_val_scaled, dtype=torch.float32).to(device)
y_val_tensor = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1).to(device)

input_dim = X_train_scaled.shape[1]
criterion = nn.BCEWithLogitsLoss()

os.makedirs("./ensemble_checkpoints", exist_ok=True)

ensemble_val_probs = np.zeros(len(y_val), dtype=np.float64)
model_val_aucs = []

print("=" * 50)
print("STARTING BALANCED BAGGING ENSEMBLE TRAINING")
print("=" * 50)

for m_idx in range(N_MODELS):
    # Fresh random undersample of legit for this ensemble member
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

    # Fresh model, fresh optimizer -> no weight transfer, no forgetting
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

        # Per-epoch validation check (early stopping within this model)
        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_tensor)
            val_probs_epoch = torch.sigmoid(val_logits).cpu().numpy()
            val_auc_epoch = roc_auc_score(y_val, val_probs_epoch)

        if val_auc_epoch > best_model_val_auc:
            best_model_val_auc = val_auc_epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= PATIENCE_PER_MODEL:
            break

    # Restore best epoch's weights for this ensemble member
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
print(f"  -> Validation Precision at this threshold: {precisions[best_idx]:.4f}")
print(f"  -> Validation Recall at this threshold:    {recalls[best_idx]:.4f}")
print(f"  -> Validation F1 at this threshold:         {f1_scores[best_idx]:.4f}")

beta = 2.0
f2_scores = np.zeros_like(thresholds)
for i, (p, r) in enumerate(zip(precisions[:-1], recalls[:-1])):
    f2_scores[i] = (1 + beta**2) * p * r / (beta**2 * p + r + eps)
best_f2_idx = np.argmax(f2_scores)
best_f2_threshold = thresholds[best_f2_idx]

print(f"\n(Alternative) Recall-favoring threshold (F2-optimal): {best_f2_threshold:.4f}")
print(f"  -> Validation Precision: {precisions[best_f2_idx]:.4f}")
print(f"  -> Validation Recall:    {recalls[best_f2_idx]:.4f}")
print(f"  -> Validation F2:        {f2_scores[best_f2_idx]:.4f}")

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

test_preds_05 = (ensemble_test_probs >= 0.5).astype(int)
precision_05, recall_05, f1_05, _ = precision_recall_fscore_support(
    y_test, test_preds_05, average='binary'
)

test_preds_cal = (ensemble_test_probs >= best_threshold).astype(int)
precision_cal, recall_cal, f1_cal, _ = precision_recall_fscore_support(
    y_test, test_preds_cal, average='binary'
)

test_preds_f2 = (ensemble_test_probs >= best_f2_threshold).astype(int)
precision_f2, recall_f2, f1_f2, _ = precision_recall_fscore_support(
    y_test, test_preds_f2, average='binary'
)

print("\n" + "=" * 50)
print("FINAL TEST SET PERFORMANCE - BALANCED BAGGING ENSEMBLE")
print("=" * 50)
print(f"ROC-AUC Score: {test_auc:.4f}  (threshold-independent)\n")

print(f"[Fixed threshold = 0.5]")
print(f"  Precision: {precision_05:.4f}")
print(f"  Recall:    {recall_05:.4f}")
print(f"  F1-Score:  {f1_05:.4f}\n")

print(f"[Calibrated threshold = {best_threshold:.4f} (F1-optimal on val)]")
print(f"  Precision: {precision_cal:.4f}")
print(f"  Recall:    {recall_cal:.4f}")
print(f"  F1-Score:  {f1_cal:.4f}\n")

print(f"[Calibrated threshold = {best_f2_threshold:.4f} (F2-optimal on val, recall-favoring)]")
print(f"  Precision: {precision_f2:.4f}")
print(f"  Recall:    {recall_f2:.4f}")
print(f"  F1-Score:  {f1_f2:.4f}\n")

cm = confusion_matrix(y_test, test_preds_cal)
print("Confusion Matrix (F1-optimal threshold):")
print(f"  TN: {cm[0,0]:,}   FP: {cm[0,1]:,}")
print(f"  FN: {cm[1,0]:,}   TP: {cm[1,1]:,}")
