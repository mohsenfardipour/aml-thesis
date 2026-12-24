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

# Identify target column dynamically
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
print(f"  Validation Set:  {len(X_val_scaled):,} samples (Used for Early Stopping + Threshold Calibration)")
print(f"  Test Set:        {len(X_test_scaled):,} samples (Unbalanced evaluation)")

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
# 5. Sequential Balanced Chunk Training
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
print("BALANCED CHUNK GENERATION")
print("=" * 50)
print(f"Fixed Minority Samples (Fraud):  {num_fraud:,}")
print(f"Total Majority Samples (Legit):   {num_legit:,}")

chunk_size = num_fraud
num_chunks = int(np.ceil(num_legit / chunk_size))

print(f"-> Splitting majority class into {num_chunks} sequential chunks of {chunk_size:,} samples each.\n")

X_val_tensor = torch.tensor(X_val_scaled, dtype=torch.float32).to(device)
y_val_tensor = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1).to(device)

input_dim = X_train_scaled.shape[1]
model = AMLDetectionModel(input_dim).to(device)
criterion = nn.BCEWithLogitsLoss()

os.makedirs("./model_checkpoints", exist_ok=True)
best_val_auc = 0.0
patience = 5
patience_counter = 0

shuffle_idx = np.random.permutation(num_legit)
X_legit_shuffled = X_legit[shuffle_idx]

print("=" * 50)
print("STARTING SEQUENTIAL BALANCED FINE-TUNING")
print("=" * 50)

for chunk_idx in range(num_chunks):
    start_i = chunk_idx * chunk_size
    end_i = min((chunk_idx + 1) * chunk_size, num_legit)

    X_legit_chunk = X_legit_shuffled[start_i:end_i]
    y_legit_chunk = y_legit[start_i:end_i]

    X_chunk_combined = np.vstack([X_fraud, X_legit_chunk])
    y_chunk_combined = np.hstack([y_fraud, y_legit_chunk])

    chunk_dataset = TensorDataset(
        torch.tensor(X_chunk_combined, dtype=torch.float32),
        torch.tensor(y_chunk_combined, dtype=torch.float32).unsqueeze(1)
    )
    chunk_loader = DataLoader(chunk_dataset, batch_size=256, shuffle=True)

    if chunk_idx > 0:
        model.load_state_dict(torch.load("./model_checkpoints/last_stage_model.pth"))
        optimizer = optim.Adam(model.parameters(), lr=0.0001, weight_decay=1e-4)
    else:
        optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

    model.train()
    chunk_epochs = 3
    for epoch in range(chunk_epochs):
        for X_batch, y_batch in chunk_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

    torch.save(model.state_dict(), "./model_checkpoints/last_stage_model.pth")

    model.eval()
    with torch.no_grad():
        val_logits = model(X_val_tensor)
        val_probs = torch.sigmoid(val_logits).cpu().numpy()
        val_auc = roc_auc_score(y_val, val_probs)

    print(f"Stage {chunk_idx + 1:02d}/{num_chunks:02d} | Chunk Range: [{start_i:,}:{end_i:,}] | Val ROC-AUC: {val_auc:.4f}")

    if val_auc > best_val_auc:
        best_val_auc = val_auc
        torch.save(model.state_dict(), "./model_checkpoints/best_sequential_model.pth")
        patience_counter = 0
    else:
        patience_counter += 1

    if patience_counter >= patience:
        print(f"\nEarly stopping triggered at Stage {chunk_idx + 1}: Global ROC-AUC has stopped improving.")
        break

print(f"\nSequential Training Complete! Best Validation ROC-AUC: {best_val_auc:.4f}")

# ============================================================
# 6. Load Best Model
# ============================================================
model.load_state_dict(torch.load("./model_checkpoints/best_sequential_model.pth"))
model.eval()

# ============================================================
# 7. THRESHOLD CALIBRATION (NEW STEP)
# ------------------------------------------------------------
# The model was trained on artificially balanced (1:1) chunks,
# so its raw 0.5 decision threshold is miscalibrated for the
# real-world imbalanced distribution. Instead of using 0.5,
# we scan the Precision-Recall curve on the VALIDATION set
# (never on test) and pick the threshold that maximizes F1
# (you can swap to F-beta with beta>1 to weight recall higher
# if catching launderers matters more than false alarms).
# ============================================================
print("=" * 50)
print("THRESHOLD CALIBRATION ON VALIDATION SET")
print("=" * 50)

with torch.no_grad():
    val_logits = model(X_val_tensor)
    val_probs = torch.sigmoid(val_logits).cpu().numpy().ravel()

precisions, recalls, thresholds = precision_recall_curve(y_val, val_probs)

# precision_recall_curve returns len(thresholds) = len(precisions) - 1
# align them by dropping the last precision/recall point (no threshold there)
f1_scores = np.zeros_like(thresholds)
eps = 1e-12
for i, (p, r) in enumerate(zip(precisions[:-1], recalls[:-1])):
    f1_scores[i] = 2 * p * r / (p + r + eps)

best_idx = np.argmax(f1_scores)
best_threshold = thresholds[best_idx]

print(f"Best threshold found: {best_threshold:.4f}")
print(f"  -> Validation Precision at this threshold: {precisions[best_idx]:.4f}")
print(f"  -> Validation Recall at this threshold:    {recalls[best_idx]:.4f}")
print(f"  -> Validation F1 at this threshold:         {f1_scores[best_idx]:.4f}")

# Optional: also report a recall-favoring threshold (F2-score),
# useful in AML since missing launderers is usually costlier
# than a false alarm that a human analyst then reviews.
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
# 8. Final Test Set Evaluation (Calibrated Threshold)
# ============================================================
X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32).to(device)

with torch.no_grad():
    test_logits = model(X_test_tensor)
    test_probs = torch.sigmoid(test_logits).cpu().numpy().ravel()

test_auc = roc_auc_score(y_test, test_probs)

# --- Old behavior: fixed 0.5 threshold (for comparison) ---
test_preds_05 = (test_probs >= 0.5).astype(int)
precision_05, recall_05, f1_05, _ = precision_recall_fscore_support(
    y_test, test_preds_05, average='binary'
)

# --- New behavior: calibrated threshold from validation ---
test_preds_cal = (test_probs >= best_threshold).astype(int)
precision_cal, recall_cal, f1_cal, _ = precision_recall_fscore_support(
    y_test, test_preds_cal, average='binary'
)

# --- Also show the F2-optimal (recall-favoring) variant ---
test_preds_f2 = (test_probs >= best_f2_threshold).astype(int)
precision_f2, recall_f2, f1_f2, _ = precision_recall_fscore_support(
    y_test, test_preds_f2, average='binary'
)

print("\n" + "=" * 50)
print("FINAL TEST SET PERFORMANCE (FULL UNBALANCED DATA)")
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
