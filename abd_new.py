# adb_interactive_rl.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from datetime import datetime

# -----------------------------
# CONFIG
# -----------------------------
CSV_FILE = "adb_anomalous.csv"   # input CSV
FEATURE_COLS = ["Amount", "Value (USD)", "Txn Fee"]
AE_EPOCHS = 100
POLICY_LR = 5e-4
POLICY_UPDATE_BATCH = 1         # update immediately on each feedback (online)
ANOMALY_PERCENTILE = 95         # threshold for AE rec_err
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# Utilities
# -----------------------------
def safe_to_numeric(series):
    return pd.to_numeric(series.astype(str).str.replace(" ETH", "", regex=False)
                         .str.replace("$", "", regex=False)
                         .str.replace(",", "", regex=False), errors="coerce")

# -----------------------------
# 1) Load CSV and prepare features
# -----------------------------
print(f"📂 Loading {CSV_FILE} ...")
df = pd.read_csv(CSV_FILE)
df.columns = [c.strip() for c in df.columns]

# parse timestamp
if "DateTime (UTC)" in df.columns:
    df["timestamp"] = pd.to_datetime(df["DateTime (UTC)"], errors="coerce")
else:
    df["timestamp"] = pd.date_range("2025-01-01", periods=len(df), freq="H")
df = df.sort_values("timestamp").reset_index(drop=True)

# clean numeric columns
for col in FEATURE_COLS:
    if col in df.columns:
        df[col] = safe_to_numeric(df[col]).fillna(0.0)
    else:
        # if any column missing, add zeros
        df[col] = 0.0

# optional: make sure there's an is_anomaly column if present (for evaluation)
if "is_anomaly" not in df.columns:
    df["is_anomaly"] = False

# compute derived gas_price_gwei if needed (not required here)
if "Txn Fee" in df.columns:
    df["Txn Fee"] = df["Txn Fee"].fillna(0.0)

print("✅ Loaded data. Rows:", len(df))
print(df[["timestamp"] + FEATURE_COLS].head())

# -----------------------------
# 2) Train a small AE
# -----------------------------
class AE(nn.Module):
    def __init__(self, dim=3, hidden=16, latent=4):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, latent), nn.ReLU())
        self.decoder = nn.Sequential(nn.Linear(latent, hidden), nn.ReLU(), nn.Linear(hidden, dim))

    def forward(self, x):
        z = self.encoder(x)
        xrec = self.decoder(z)
        return xrec, z

# build data matrix
data_mat = df[FEATURE_COLS].values.astype(np.float32)
mean = data_mat.mean(axis=0)
std = data_mat.std(axis=0) + 1e-8
norm_data = (data_mat - mean) / std

device = DEVICE
ae = AE(dim=len(FEATURE_COLS)).to(device)
opt_ae = optim.Adam(ae.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

X = torch.tensor(norm_data, dtype=torch.float32).to(device)

print("\n🚀 Training AE (unsupervised)...")
for epoch in range(AE_EPOCHS):
    ae.train()
    opt_ae.zero_grad()
    rec, _ = ae(X)
    loss = loss_fn(rec, X)
    loss.backward()
    opt_ae.step()
    if (epoch + 1) % 20 == 0:
        print(f"[AE] Epoch {epoch+1}/{AE_EPOCHS} - Loss: {loss.item():.6f}")
ae.eval()

# compute rec_errs
with torch.no_grad():
    rec, _ = ae(X)
    rec_errs = torch.mean((rec - X) ** 2, dim=1).cpu().numpy()

df["rec_err"] = rec_errs
threshold = np.percentile(rec_errs, ANOMALY_PERCENTILE)
print(f"\n🔎 AE-based anomaly threshold (percentile {ANOMALY_PERCENTILE}) = {threshold:.6f}")

# -----------------------------
# 3) Policy network definition (REINFORCE)
# -----------------------------
class Policy(nn.Module):
    def __init__(self, obs_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2)
        )
    def forward(self, x):
        return self.net(x)

# obs: features + rec_err + latent_norm (latent_norm we approximate with L2 of normalized features)
obs_dim = len(FEATURE_COLS) + 2
policy = Policy(obs_dim).to(device)
opt_policy = optim.Adam(policy.parameters(), lr=POLICY_LR)

# helper: compute observation tensor
def build_obs(feat_row, rec_err_val):
    latent_norm = np.linalg.norm((feat_row - mean) / std)  # cheap proxy (no AE encoder call)
    obs = np.concatenate([feat_row, [rec_err_val, latent_norm]]).astype(np.float32)
    return torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)

# -----------------------------
# 4) Prepare interactive plotting
# -----------------------------
plt.ion()
fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
ax_err, ax_action, ax_metrics = axes

# initial plots
times = df["timestamp"]
ax_err.plot(times, df["rec_err"], marker="o", label="rec_err")
ax_err.axhline(threshold, color="red", linestyle="--", label=f"{ANOMALY_PERCENTILE}th pct threshold")
err_scatter = ax_err.scatter([], [], c='red', label='flagged (policy/human)')
ax_err.set_ylabel("Reconstruction Error")
ax_err.legend()

ax_action.bar(range(len(df)), [0]*len(df))
ax_action.set_ylabel("Policy action (0=pass,1=flag)")

# metrics panel (text)
metrics_text = ax_metrics.text(0.01, 0.5, "", transform=ax_metrics.transAxes, fontsize=12, va='center')
ax_metrics.axis('off')

plt.tight_layout()
plt.show()

# runtime tracking
flagged_indices = []
true_positive = 0
false_positive = 0
false_negative = 0
total_feedback = 0

# -----------------------------
# 5) Interactive loop over transactions
# -----------------------------
print("\n▶️ Starting interactive loop over transactions.")
print("Instructions: when prompted, type 'y' (anomaly) or 'n' (normal) or 's' to skip (no feedback).")
print("You can also type 'q' to quit the loop.\n")

for idx, row in df.iterrows():
    feat = row[FEATURE_COLS].values.astype(np.float32)
    rec_err_val = float(row["rec_err"])
    obs = build_obs(feat, rec_err_val)
    with torch.no_grad():
        logits = policy(obs)
        probs = torch.softmax(logits, dim=-1).cpu().numpy().squeeze()
        action = int(np.argmax(probs))

    # Decision rule: request feedback if rec_err > threshold or policy flags (action==1)
    request_feedback = (rec_err_val > threshold) or (action == 1)

    # show current transaction summary to user
    print("-" * 80)
    print(f"TX idx {idx} | time {row['timestamp']} | Amount={row['Amount']}, ValueUSD={row.get('Value (USD)',np.nan)}, TxnFee={row['Txn Fee']}")
    print(f"AE rec_err={rec_err_val:.6f} | threshold={threshold:.6f}")
    print(f"Policy probs: pass={probs[0]:.3f}, flag={probs[1]:.3f} | action={action} {'(flag)' if action==1 else '(pass)'}")

    user_label = None
    if request_feedback:
        prompt = "Label this tx as anomaly? (y = anomaly, n = normal, s = skip, q = quit) → "
        choice = input(prompt).strip().lower()
        if choice == 'q':
            print("Quitting interactive loop.")
            break
        elif choice == 's' or choice == '':
            user_label = None
            print("Skipped (no feedback).")
        elif choice in ('y', '1', 'yes'):
            user_label = 1
            print("User labeled as ANOMALY.")
        elif choice in ('n', '0', 'no'):
            user_label = 0
            print("User labeled as NORMAL.")
        else:
            user_label = None
            print("Unrecognized input — skipping.")
    else:
        print("No feedback requested for this tx (below threshold and policy passed).")

    # If user provided label, compute reward and update policy immediately (online RL)
    if user_label is not None:
        total_feedback += 1
        # reward design:
        # +1 for correctly flagging anomaly (action==1 & label==1)
        # -0.2 for false positive (action==1 & label==0)
        # -0.5 for false negative (action==0 & label==1)
        #  0 for correct pass (action==0 & label==0)
        if action == 1 and user_label == 1:
            reward = 1.0
            true_positive += 1
        elif action == 1 and user_label == 0:
            reward = -0.2
            false_positive += 1
        elif action == 0 and user_label == 1:
            reward = -0.5
            false_negative += 1
        else:
            reward = 0.0

        # Perform a single-sample REINFORCE update
        policy.train()
        logits = policy(obs)
        probs_t = torch.softmax(logits, dim=-1)
        m = torch.distributions.Categorical(probs_t)
        logp = m.log_prob(torch.tensor(action, device=device))
        # Use immediate reward as return (no baseline)
        loss = -logp * torch.tensor(reward, dtype=torch.float32, device=device)
        opt_policy.zero_grad()
        loss.backward()
        opt_policy.step()
        policy.eval()

        # bookkeeping: mark flagged index for plotting
        if action == 1 or user_label == 1:
            flagged_indices.append(idx)

        # print short feedback summary
        print(f"Applied online policy update | reward={reward:.3f} | loss={loss.item():.6f}")

    # Update plots in real-time
    # update rec_err scatter to highlight flagged indices
    ax_err.clear()
    ax_err.plot(times, df["rec_err"], marker="o", label="rec_err")
    ax_err.axhline(threshold, color="red", linestyle="--", label=f"{ANOMALY_PERCENTILE}th pct threshold")
    if flagged_indices:
        ax_err.scatter(df.loc[flagged_indices, "timestamp"], df.loc[flagged_indices, "rec_err"], c='red', s=80, label='flagged')
    ax_err.set_ylabel("Reconstruction Error")
    ax_err.legend()

    # update actions bar: recompute current policy on full dataset for visualization
    # update actions bar: recompute current policy on full dataset for visualization
    action_bars = []
    with torch.no_grad():
        for i, r in df.iterrows():
            feat_i = r[FEATURE_COLS].values.astype(np.float32)
            obs_i = build_obs(feat_i, float(r["rec_err"]))
            logits_i = policy(obs_i)
            p_i = torch.softmax(logits_i, dim=-1).cpu().numpy().squeeze()
            action_bars.append(int(np.argmax(p_i)))
    ax_action.clear()
    ax_action.bar(range(len(df)), action_bars, color=['green' if a==0 else 'red' for a in action_bars])
    ax_action.set_ylabel("Policy action (0=pass,1=flag)")


    # update metrics panel
    precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) > 0 else np.nan
    recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) > 0 else np.nan
    metrics_str = (
        f"Total feedback: {total_feedback}\n"
        f"True pos: {true_positive}\n"
        f"False pos: {false_positive}\n"
        f"False neg: {false_negative}\n"
        f"Precision: {precision:.3f}\n"
        f"Recall: {recall:.3f}\n"
        "\nGraph explanations:\n"
        "- Top: AE reconstruction error per tx. Red dashed line = anomaly threshold.\n"
        "- Middle: Current policy action (green=pass, red=flag) across dataset indices.\n"
        "- Bottom: This panel shows feedback-derived metrics (precision / recall) updated live.\n"
    )
    ax_metrics.clear()
    ax_metrics.axis('off')
    ax_metrics.text(0.01, 0.02, metrics_str, fontsize=10, va='bottom')

    plt.pause(0.5)  # small pause to refresh plots

print("\n✔️ Interactive session ended.")
print("Final feedback metrics:")
precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) > 0 else np.nan
recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) > 0 else np.nan
print(f"Total feedback: {total_feedback}, True pos: {true_positive}, False pos: {false_positive}, False neg: {false_negative}")
print(f"Precision: {precision:.3f}, Recall: {recall:.3f}")

# final explanation of graphs
print("""
FINAL EXPLANATION:
- Top plot (reconstruction error): higher values indicate transactions that don't match the AE's learned normal patterns.
  The red dashed line is the threshold we used to ask for human verification (95th percentile). Red markers are transactions that were either flagged by the policy or verified by you as anomalous.
- Middle plot (policy actions): shows the agent's current decisions (green = pass, red = flag). As you provide feedback and the policy updates, this chart will change to reflect the learned preferences.
- Bottom panel (metrics): shows simple online evaluation metrics computed from your feedback (precision, recall). Use these to see how well the agent's decisions match your labels.
""")
