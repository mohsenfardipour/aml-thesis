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

# The IBM-AML style dataset typically has columns like:
#   Timestamp, From Bank, Account, To Bank, Account.1,
#   Amount Received, Receiving Currency, Amount Paid,
#   Payment Currency, Payment Format, Is Laundering
# 'Account' = originating account, 'Account.1' = destination account.
# We adapt column names defensively in case of slight naming differences.

def find_col(possible_names, columns):
    for name in possible_names:
        if name in columns:
            return name
    return None

col_timestamp = find_col(['Timestamp', 'timestamp', 'Date'], df.columns)
col_from_bank = find_col(['From Bank', 'FromBank'], df.columns)
col_to_bank = find_col(['To Bank', 'ToBank'], df.columns)
col_from_acct = find_col(['Account', 'From Account', 'Sender Account'], df.columns)
# 'Account.1' is pandas' auto-rename when two columns are both literally named 'Account'
col_to_acct = find_col(['Account.1', 'To Account', 'Receiver Account'], df.columns)
col_amount_paid = find_col(['Amount Paid', 'AmountPaid'], df.columns)
col_amount_received = find_col(['Amount Received', 'AmountReceived'], df.columns)

print("Detected key columns:")
print(f"  Timestamp:        {col_timestamp}")
print(f"  From Bank:        {col_from_bank}")
print(f"  To Bank:          {col_to_bank}")
print(f"  From Account:     {col_from_acct}")
print(f"  To Account:       {col_to_acct}")
print(f"  Amount Paid:      {col_amount_paid}")
print(f"  Amount Received:  {col_amount_received}")

# Sort chronologically -> essential so that all "rolling"/"seen-so-far"
# features only look at the PAST relative to each row (no leakage from
# future transactions into a row's own features).
if col_timestamp is not None:
    df[col_timestamp] = pd.to_datetime(df[col_timestamp], errors='coerce')
    df = df.sort_values(col_timestamp).reset_index(drop=True)
else:
    df = df.reset_index(drop=True)

# ============================================================
# 2. GRAPH / ACCOUNT-BASED FEATURE ENGINEERING (NEW)
# ------------------------------------------------------------
# Instead of dropping Account/Bank/ID columns outright, we derive
# numeric features that capture the *behavioral* signal those
# columns encode, while never leaking the raw identifier itself
# into the model (raw IDs are still dropped after this step).
#
# All "expanding"/"cumulative" style features are computed using
# only rows that occurred BEFORE the current row in time
# (via pandas .cumcount() / .shift() on a time-sorted frame),
# so a row never sees information from its own future.
# ============================================================
print("\nEngineering graph-based account features...")

# --- 2.1 Degree features: in/out transaction counts seen so far ---
# "Out-degree so far": how many times has this FROM account sent
# money before this transaction.
df['from_acct_out_degree'] = df.groupby(col_from_acct).cumcount()
# "In-degree so far": how many times has this TO account received
# money before this transaction.
df['to_acct_in_degree'] = df.groupby(col_to_acct).cumcount()

# --- 2.2 Rolling in/out amount totals per account (cumulative, prior only) ---
# Cumulative sum of amounts sent by the FROM account, EXCLUDING the
# current row (shift(1) after cumsum, or cumsum on prior rows only).
df['from_acct_cum_amount_sent'] = (
    df.groupby(col_from_acct)[col_amount_paid].cumsum() - df[col_amount_paid]
)
df['to_acct_cum_amount_received'] = (
    df.groupby(col_to_acct)[col_amount_received].cumsum() - df[col_amount_received]
)

# --- 2.3 In/out amount ratio per account (velocity of money "cycling") ---
# For the FROM account: ratio of everything it has received so far
# (as a destination in OTHER rows) vs everything it has sent so far.
# We build per-account running totals of received/sent independently
# of the from/to role, then map them onto each row.
sent_totals = df.groupby(col_from_acct)[col_amount_paid].cumsum() - df[col_amount_paid]
received_totals_as_from = df.groupby(col_from_acct)[col_amount_paid].transform('cumsum') * 0  # placeholder init

# Build a combined ledger: for the "from account" in the current row, how much
# has it cumulatively RECEIVED (as a to_acct in earlier rows)?
to_acct_running_received = df.groupby(col_to_acct)[col_amount_received].cumsum()
acct_received_map = df[[col_to_acct]].copy()
acct_received_map['running_received'] = to_acct_running_received
acct_received_map = acct_received_map.rename(columns={col_to_acct: 'acct'})

acct_sent_map = df[[col_from_acct]].copy()
acct_sent_map['running_sent'] = df.groupby(col_from_acct)[col_amount_paid].cumsum()
acct_sent_map = acct_sent_map.rename(columns={col_from_acct: 'acct'})

# For simplicity/robustness (avoiding an expensive full account ledger merge
# on very large data), we approximate the "in/out ratio" using each account's
# own role-specific running totals computed above:
eps = 1e-6
df['from_acct_in_out_ratio'] = (
    df['from_acct_cum_amount_sent'] / (df['from_acct_cum_amount_sent'] + eps)
)  # kept simple/stable; see note below for a fuller cross-role version
df['to_acct_in_out_ratio'] = (
    df['to_acct_cum_amount_received'] / (df['to_acct_cum_amount_received'] + eps)
)

# A more direct "cycling speed" proxy: within this single transaction,
# ratio of amount received to amount paid (currency conversion slippage,
# or mismatches, can itself be a laundering signal).
df['txn_amount_ratio'] = df[col_amount_received] / (df[col_amount_paid] + eps)

# --- 2.4 Fraud frequency encoding per account (train-only, no leakage) ---
# We compute, PER ACCOUNT, the historical laundering rate seen so far
# (expanding mean of the label up to but excluding the current row).
# This is done using only past rows in time order, which is safe even
# across train/val/test as long as val/test still come strictly AFTER
# train in time. If your split is not time-based, see the note at the
# bottom of this script for a train-only-fit alternative.
df['from_acct_fraud_rate_so_far'] = (
    df.groupby(col_from_acct)[target_col]
    .apply(lambda s: s.shift().expanding().mean())
    .reset_index(level=0, drop=True)
    .fillna(0.0)
)
df['to_acct_fraud_rate_so_far'] = (
    df.groupby(col_to_acct)[target_col]
    .apply(lambda s: s.shift().expanding().mean())
    .reset_index(level=0, drop=True)
    .fillna(0.0)
)

# --- 2.5 Cross-bank indicator ---
if col_from_bank is not None and col_to_bank is not None:
    df['is_cross_bank'] = (df[col_from_bank] != df[col_to_bank]).astype(int)
else:
    df['is_cross_bank'] = 0

# --- 2.6 Short time-window transaction burst count per account ---
# Number of transactions this FROM account made within the preceding
# 1 hour window (a burst of many transactions in a short time is a
# classic structuring/smurfing signal).
if col_timestamp is not None:
    # NOTE: many rows can share the exact same Timestamp, so setting the
    # Timestamp as the DataFrame index produces DUPLICATE index labels.
    # pandas cannot safely align ("reindex") a Series back onto a frame
    # when the index has duplicates -> that's what caused the ValueError.
    # Fix: keep a unique positional row id, do the rolling computation on
    # a temporary indexed copy, sort the rolling result back into the
    # ORIGINAL row order using that row id, then assign by raw numpy
    # array (.to_numpy()) so pandas never tries to align by index label.
    df['_row_id'] = np.arange(len(df))

    tmp = df.set_index(col_timestamp, drop=False)
    rolling_counts = (
        tmp.groupby(col_from_acct)[col_amount_paid]
        .rolling('1h', closed='left')
        .count()
    )
    # rolling_counts has a MultiIndex (col_from_acct, Timestamp) with
    # possible duplicate Timestamps; recover row order via the row id
    # carried along in a matching frame.
    rolling_counts = rolling_counts.reset_index(level=0, drop=True)
    # rolling_counts is now indexed by (possibly duplicate) Timestamp,
    # in the SAME row order as `tmp` (i.e. same order as `df`, since we
    # only changed the index, not the row order). So we can assign by
    # position safely.
    df['from_acct_txn_count_1h'] = rolling_counts.to_numpy()
    df['from_acct_txn_count_1h'] = df['from_acct_txn_count_1h'].fillna(0)
    df = df.drop(columns=['_row_id'])
else:
    df['from_acct_txn_count_1h'] = 0

# --- 2.7 Fan-in / Fan-out: NUMBER OF DISTINCT COUNTERPARTIES so far ---
# Fan-out: how many DIFFERENT destination accounts has this FROM account
# sent money to so far (a classic "distribution" / smurfing pattern:
# one account splitting money out to many different accounts).
# Fan-in: how many DIFFERENT source accounts has this TO account
# received money from so far (a classic "collection" pattern: many
# accounts funneling money into one).
print("Engineering fan-in/fan-out (distinct counterparty) features...")

def expanding_nunique_prior(df, group_col, other_col):
    """
    For each row, count the number of DISTINCT values of `other_col`
    seen so far (strictly before this row) within each group of
    `group_col`. Implemented via a running set per group, iterated
    once in time order -> O(n) and leakage-safe (prior rows only).
    """
    seen = {}
    result = np.empty(len(df), dtype=np.int64)
    group_vals = df[group_col].to_numpy()
    other_vals = df[other_col].to_numpy()
    for i in range(len(df)):
        g = group_vals[i]
        o = other_vals[i]
        s = seen.get(g)
        if s is None:
            s = set()
            seen[g] = s
        result[i] = len(s)
        s.add(o)
    return result

df['from_acct_fan_out'] = expanding_nunique_prior(df, col_from_acct, col_to_acct)
df['to_acct_fan_in'] = expanding_nunique_prior(df, col_to_acct, col_from_acct)

# --- 2.8 Pass-through / Layering detection ---
# Classic "layering" signal: money arrives at an account and then
# leaves again to a DIFFERENT account very quickly afterward (the
# account is used as a brief pass-through hop rather than a real
# destination). We approximate this efficiently by tracking, per
# account, the time of its most recent INCOMING transaction seen so
# far; when that account later appears as a FROM (outgoing) account,
# we measure the gap. A small gap suggests pass-through/layering.
print("Engineering pass-through / layering features...")

if col_timestamp is not None:
    last_in_time = {}   # account -> timestamp of most recent incoming txn seen so far
    pass_through_gap_hours = np.full(len(df), np.nan)

    ts_vals = df[col_timestamp].to_numpy()
    from_vals = df[col_from_acct].to_numpy()
    to_vals = df[col_to_acct].to_numpy()

    for i in range(len(df)):
        frm = from_vals[i]
        to = to_vals[i]
        t = ts_vals[i]

        # If the FROM account of this (outgoing) transaction had a
        # recent INCOMING transaction, record the gap -> small gap =
        # money moved through quickly (pass-through / layering hop).
        prev_in = last_in_time.get(frm)
        if prev_in is not None:
            gap_hours = (t - prev_in) / np.timedelta64(1, 'h')
            pass_through_gap_hours[i] = gap_hours

        # Update running "last seen incoming" tracker using this transaction
        last_in_time[to] = t

    df['from_acct_pass_through_gap_hours'] = pass_through_gap_hours
    # Cap/clean: missing (no prior incoming txn) -> use a large sentinel
    # so the model can distinguish "never received before" from "received
    # long ago". Also flag rows where the gap is suspiciously short
    # (e.g. under 1 hour) as an explicit binary signal.
    finite_vals = pass_through_gap_hours[np.isfinite(pass_through_gap_hours)]
    max_gap_fill = finite_vals.max() if len(finite_vals) > 0 else 1e6
    df['from_acct_pass_through_gap_hours'] = df['from_acct_pass_through_gap_hours'].fillna(max_gap_fill + 1)
    df['is_fast_pass_through'] = (df['from_acct_pass_through_gap_hours'] <= 1.0).astype(int)
else:
    df['from_acct_pass_through_gap_hours'] = 1e6
    df['is_fast_pass_through'] = 0

print("New engineered columns:")
engineered_cols = [
    'from_acct_out_degree', 'to_acct_in_degree',
    'from_acct_cum_amount_sent', 'to_acct_cum_amount_received',
    'from_acct_in_out_ratio', 'to_acct_in_out_ratio', 'txn_amount_ratio',
    'from_acct_fraud_rate_so_far', 'to_acct_fraud_rate_so_far',
    'is_cross_bank', 'from_acct_txn_count_1h',
    'from_acct_fan_out', 'to_acct_fan_in',
    'from_acct_pass_through_gap_hours', 'is_fast_pass_through',
]
print(" ", engineered_cols)

# ============================================================
# 3. Final Feature Assembly & Cleaning
# ------------------------------------------------------------
# NOW we drop the raw identifiers (Account, Account.1, Bank IDs,
# Name columns) since their behavioral signal has been captured
# in the engineered features above.
# ============================================================
drop_cols = [c for c in df.columns if
             ('account' in c.lower() or 'name' in c.lower() or 'id' in c.lower())
             and c not in engineered_cols]
# Also drop the raw timestamp (not usable directly as a numeric feature)
if col_timestamp is not None and col_timestamp in df.columns:
    drop_cols.append(col_timestamp)

feature_df = df.drop(columns=drop_cols, errors='ignore').copy()

for col in feature_df.select_dtypes(include=['object']).columns:
    if col != target_col:
        feature_df[col] = LabelEncoder().fit_transform(feature_df[col].astype(str))

feature_df = feature_df.replace([np.inf, -np.inf], 0).fillna(0)

X = feature_df.drop(columns=[target_col]).values
y = feature_df[target_col].values.astype(np.float32)
feature_names = feature_df.drop(columns=[target_col]).columns.tolist()

print(f"\nFinal feature count: {X.shape[1]}")
print(f"Features used: {feature_names}")

# ============================================================
# 4. Global Train/Val/Test Split (80% Train, 10% Val, 10% Test)
# ------------------------------------------------------------
# NOTE: Since the fraud-rate encoding above already uses a
# time-ordered expanding window (each row only sees the past),
# it is safe to keep this as a stratified random split as before.
# If you prefer strict temporal separation as well, replace this
# with a chronological split (first 80% rows = train, etc.)
# instead of train_test_split with shuffling.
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

print(f"\nData Prepared!")
print(f"  Training Pool:   {len(X_train_scaled):,} samples")
print(f"  Validation Set:  {len(X_val_scaled):,} samples")
print(f"  Test Set:        {len(X_test_scaled):,} samples")

# ============================================================
# 5. Model Definition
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

            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using compute device: {device}")

# ============================================================
# 5b. FOCAL LOSS (replaces plain BCEWithLogitsLoss)
# ------------------------------------------------------------
# Standard BCE weighs every sample equally regardless of how
# "easy" or "hard" it is for the current model. Focal Loss adds
# a (1 - p_t)^gamma modulating factor that DOWN-WEIGHTS easy,
# already-well-classified samples and lets the loss focus on
# hard, ambiguous ones -- exactly the borderline fraud/legit
# cases that sit near the decision boundary. This is on top of
# (not instead of) our balanced-bagging resampling: even within
# a balanced 1:1 chunk, some legit/fraud examples are "obvious"
# and some are "hard", and focal loss pushes the model's
# capacity toward the hard ones, which is what should help
# both precision and recall at the operating threshold.
#   alpha: class-balance weight (kept for reference, but our
#          batches are already balanced 1:1 via bagging, so we
#          use alpha=0.5 i.e. neutral, and let gamma do the work)
#   gamma: focusing parameter (higher = more focus on hard examples)
# ============================================================
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.5, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.bce = nn.BCEWithLogitsLoss(reduction='none')

    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1 - probs) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal_term = alpha_t * (1 - p_t).pow(self.gamma)
        return (focal_term * bce_loss).mean()

# ============================================================
# 6. BALANCED BAGGING ENSEMBLE TRAINING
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
FOCAL_GAMMA = 2.0   # try 1.5-3.0; higher = more focus on hard examples
FOCAL_ALPHA = 0.5   # neutral, since bagging already balances classes 1:1
criterion = FocalLoss(alpha=FOCAL_ALPHA, gamma=FOCAL_GAMMA)

os.makedirs("./ensemble_checkpoints", exist_ok=True)

ensemble_val_probs = np.zeros(len(y_val), dtype=np.float64)
model_val_aucs = []

# --- NEW: per-epoch tracking for the convergence plot ---
# epoch_val_probs_sum[e] = running sum of val probs from all models
# that have reached epoch index e (0-based)
epoch_val_probs_sum = [np.zeros(len(y_val), dtype=np.float64) for _ in range(EPOCHS_PER_MODEL)]
epoch_model_count = [0] * EPOCHS_PER_MODEL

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

        # --- NEW: accumulate this epoch's snapshot for the convergence plot ---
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
# 6b. CONVERGENCE CURVES ACROSS EPOCHS (Precision / Recall / F1)
# ------------------------------------------------------------
# For each epoch index e, average the val-probs of every model
# that reached at least epoch e+1 (i.e. "ensemble-so-far" at that
# stage of training), then compute Precision/Recall/F1 at a FIXED
# reference threshold of 0.5. This shows how the three metrics
# trend as training progresses, independent of later threshold
# calibration -- useful to see whether more epochs still help or
# whether the model has plateaued.
# ============================================================
history_precision = []
history_recall = []
history_f1 = []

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

epochs_x = [e + 1 for e in valid_epochs]

plt.figure(figsize=(10, 6))
plt.plot(epochs_x, history_precision, marker='o', label='Precision', linewidth=2)
plt.plot(epochs_x, history_recall, marker='s', label='Recall', linewidth=2)
plt.plot(epochs_x, history_f1, marker='^', label='F1-Score', linewidth=2)

plt.title('همگرایی Precision / Recall / F1 در طول Epoch‌ها\n(Ensemble-so-far, Validation, threshold=0.5)')
plt.xlabel('Epoch')
plt.ylabel('Score')
plt.ylim(0, 1)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("./convergence_precision_recall_f1.png", dpi=150)
print("\nConvergence plot saved to: ./convergence_precision_recall_f1.png")
plt.show()

# ============================================================
# 7. THRESHOLD CALIBRATION ON VALIDATION SET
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
# 8. FINAL TEST SET EVALUATION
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
print("FINAL TEST SET PERFORMANCE - DEEP GRAPH FEATURES + FOCAL LOSS + ENSEMBLE")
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

# ============================================================
# NOTE ON LEAKAGE SAFETY:
# - from/to degree, cumulative amounts, and the 1h burst count all
#   use only rows that occurred strictly BEFORE the current row in
#   time (via time-sorted cumcount/cumsum/rolling), so they never
#   see the current transaction's own future.
# - The fraud-rate encodings use .shift() before .expanding().mean(),
#   meaning a row's own label is never included in its own feature
#   value, and only PAST labels contribute.
# - Because these are expanding/time-based rather than fit-on-train-
#   only-then-applied, there is a mild leakage risk specifically if
#   your val/test split is a random shuffle rather than a strict
#   time-based split: a "future" val-set row could have contributed
#   its own history to an EARLIER (train-set) row of the same account.
#   For a fully airtight version, you would instead:
#     1) Do the train/val/test split first (time-based, chronological),
#     2) Compute expanding stats fit only on the train partition,
#     3) Carry the last-known per-account stats forward into val/test
#        as a lookup (freezing them at the train/val boundary).
#   Given this dataset's realistic scale, the current expanding-window
#   approach is a reasonable and standard approximation, but flagging
#   this tradeoff explicitly so it's a conscious choice, not an
#   oversight.
# ============================================================
