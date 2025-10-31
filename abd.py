# adb_analysis.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from datetime import datetime

# -------------------------------
# 1️⃣ Load and clean CSV
# -------------------------------
CSV_FILE = "adb_anomalous.csv"

print(f"📂 Loading data from {CSV_FILE} ...")
df = pd.read_csv(CSV_FILE)

# Clean column names
df.columns = [c.strip() for c in df.columns]

# Parse timestamp
if "DateTime (UTC)" in df.columns:
    df["timestamp"] = pd.to_datetime(df["DateTime (UTC)"], errors="coerce")
else:
    print("⚠️ No DateTime column found — creating synthetic timestamps")
    df["timestamp"] = pd.date_range("2025-01-01", periods=len(df), freq="H")

# Clean numeric columns
for col in ["Amount", "Value (USD)", "Txn Fee"]:
    if col in df.columns:
        df[col] = (
            df[col].astype(str)
            .str.replace(" ETH", "", regex=False)
            .str.replace("$", "", regex=False)
            .str.replace(",", "", regex=False)
        )
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Estimate gas price in Gwei (Txn Fee ≈ GasUsed * GasPrice)
if "Txn Fee" in df.columns:
    df["gas_price_gwei"] = (df["Txn Fee"] / 21000) * 1e9
else:
    df["gas_price_gwei"] = np.nan

print("✅ CSV loaded and cleaned!")
print(df.head())

# -------------------------------
# 2️⃣ Simple descriptive analysis
# -------------------------------
print("\n📊 Basic Summary:")
print(df[["Amount", "Value (USD)", "Txn Fee", "gas_price_gwei"]].describe())

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(df["timestamp"], df["Value (USD)"], marker="o", linestyle="-", alpha=0.7)
plt.title("Transaction Value Over Time (USD)")
plt.xlabel("Timestamp")
plt.ylabel("Value (USD)")

plt.subplot(1, 2, 2)
plt.hist(df["gas_price_gwei"].dropna(), bins=30, alpha=0.7)
plt.title("Estimated Gas Price Distribution (Gwei)")
plt.xlabel("Gas Price (Gwei)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# -------------------------------
# 3️⃣ Simple Autoencoder Anomaly Detector
# -------------------------------
class AE(nn.Module):
    def __init__(self, dim=3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(dim, 8), nn.ReLU(), nn.Linear(8, 3), nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(3, 8), nn.ReLU(), nn.Linear(8, dim)
        )

    def forward(self, x):
        z = self.encoder(x)
        xrec = self.decoder(z)
        return xrec, z

# Select features for anomaly detection
features = ["Amount", "Value (USD)", "Txn Fee"]
data = df[features].fillna(0).values.astype(np.float32)

# Normalize
mean, std = data.mean(axis=0), data.std(axis=0) + 1e-8
norm_data = (data - mean) / std

# Train AE
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ae = AE(dim=3).to(device)
opt = optim.Adam(ae.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

print("\n🚀 Training Autoencoder...")
X = torch.tensor(norm_data, dtype=torch.float32).to(device)
for epoch in range(100):
    opt.zero_grad()
    rec, _ = ae(X)
    loss = loss_fn(rec, X)
    loss.backward()
    opt.step()
    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch+1}/100 - Loss: {loss.item():.6f}")

# Compute reconstruction errors
ae.eval()
with torch.no_grad():
    rec, _ = ae(X)
    errors = torch.mean((rec - X) ** 2, dim=1).cpu().numpy()

df["reconstruction_error"] = errors

# -------------------------------
# 4️⃣ Visualize Anomalies
# -------------------------------
plt.figure(figsize=(12, 5))
plt.plot(df["timestamp"], df["reconstruction_error"], label="Reconstruction Error", color="purple")
plt.title("Anomaly Detection using Autoencoder Reconstruction Error")
plt.xlabel("Timestamp")
plt.ylabel("Error")
plt.legend()
plt.tight_layout()
plt.show()

# Threshold for anomalies
threshold = np.percentile(errors, 95)
anomalies = df[df["reconstruction_error"] > threshold]

print(f"\n🚨 Detected {len(anomalies)} potential anomalies (Top 5 shown):")
print(anomalies[["timestamp", "Amount", "Value (USD)", "Txn Fee", "reconstruction_error"]].head())

plt.figure(figsize=(8, 4))
plt.hist(errors, bins=40, alpha=0.7, label="All Transactions")
plt.axvline(threshold, color="red", linestyle="--", label="Anomaly Threshold")
plt.title("Reconstruction Error Distribution")
plt.xlabel("Error")
plt.ylabel("Count")
plt.legend()
plt.tight_layout()
plt.show()

print("\n✅ Analysis complete! Visualizations displayed successfully.")
