# models.py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, Any
from datetime import datetime

# ----------------------------
# Config
# ----------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)
np.random.seed(42)

# ----------------------------
# Autoencoder (AE)
# ----------------------------
class AE(nn.Module):
    def __init__(self, dim: int = 3, hidden: int = 32, latent: int = 3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, latent),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent, hidden),
            nn.ReLU(),
            nn.Linear(hidden, dim)
        )

    def forward(self, x):
        z = self.encoder(x)
        xrec = self.decoder(z)
        return xrec, z

# ----------------------------
# Policy Network (RL)
# ----------------------------
class TinyPolicy(nn.Module):
    def __init__(self, obs_dim: int):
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

# ----------------------------
# Load CSV and preprocess
# ----------------------------
def load_csv_data(path: str):
    print(f"📂 Loading CSV: {path}")
    df = pd.read_csv(path)

    # Clean columns
    df.columns = [c.strip() for c in df.columns]

    # Parse timestamp
    if "DateTime (UTC)" in df.columns:
        df["timestamp"] = pd.to_datetime(df["DateTime (UTC)"], errors="coerce")
    else:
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

    # Estimate gas price
    df["gas_price_gwei"] = (df["Txn Fee"].fillna(0) / 21000) * 1e9

    # Fill missing
    df = df.fillna(0)

    print(f"✅ Loaded {len(df)} transactions.")
    return df

# ----------------------------
# Train AE on CSV
# ----------------------------
def train_ae_from_csv(df):
    features = ["Amount", "Value (USD)", "Txn Fee"]
    data = df[features].values.astype(np.float32)
    data = (data - data.mean(axis=0)) / (data.std(axis=0) + 1e-8)

    ae = AE(dim=data.shape[1]).to(DEVICE)
    opt = optim.Adam(ae.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    print("\n🚀 Training Autoencoder...")
    X = torch.tensor(data, dtype=torch.float32).to(DEVICE)
    losses = []
    for epoch in range(50):
        opt.zero_grad()
        rec, _ = ae(X)
        loss = loss_fn(rec, X)
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if (epoch + 1) % 10 == 0:
            print(f"[AE] Epoch {epoch+1}/50 - Loss: {loss.item():.6f}")

    # Plot AE loss
    plt.figure(figsize=(8, 4))
    plt.plot(losses, color="blue")
    plt.title("Autoencoder Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.tight_layout()
    plt.show()

    # Compute reconstruction error
    with torch.no_grad():
        rec, _ = ae(X)
        errors = torch.mean((rec - X) ** 2, dim=1).cpu().numpy()
    df["reconstruction_error"] = errors

    plt.figure(figsize=(10, 4))
    plt.plot(df["timestamp"], df["reconstruction_error"], color="purple")
    plt.title("Reconstruction Error Over Time")
    plt.xlabel("Timestamp")
    plt.ylabel("Error")
    plt.tight_layout()
    plt.show()

    return ae, df

# ----------------------------
# Reinforcement Learning: Anomaly Flagging
# ----------------------------
def train_policy_with_csv(policy: TinyPolicy, ae: AE, df):
    print("\n🤖 Training RL Policy based on Autoencoder Errors...")
    policy.to(DEVICE)
    ae.to(DEVICE)
    opt = optim.Adam(policy.parameters(), lr=1e-3)

    features = ["Amount", "Value (USD)", "Txn Fee"]
    data = df[features].values.astype(np.float32)
    data = (data - data.mean(axis=0)) / (data.std(axis=0) + 1e-8)

    X = torch.tensor(data, dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        rec, z = ae(X)
        rec_err = torch.mean((rec - X) ** 2, dim=1)
        latent_norm = torch.norm(z, dim=1)
    obs = torch.cat([X, rec_err.unsqueeze(1), latent_norm.unsqueeze(1)], dim=1)

    loss_fn = nn.CrossEntropyLoss()
    losses = []
    rewards = []

    for epoch in range(100):
        logits = policy(obs)
        probs = torch.softmax(logits, dim=-1)
        actions = torch.argmax(probs, dim=1)

        # Simulated reward
        reward = (rec_err - rec_err.mean()) / (rec_err.std() + 1e-8)
        reward = reward.cpu().numpy()
        rewards.append(reward.mean())

        # pseudo-label: high error -> anomaly (1)
        labels = (rec_err > rec_err.mean() + 2 * rec_err.std()).long()
        loss = loss_fn(logits, labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())

        if (epoch + 1) % 20 == 0:
            print(f"[RL] Epoch {epoch+1}/100 - Loss: {loss.item():.6f} - Avg Reward: {np.mean(reward):.4f}")

    # Plot RL training progress
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(losses, color="red")
    plt.title("Policy Loss over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.subplot(1, 2, 2)
    plt.plot(rewards, color="green")
    plt.title("Average Reward over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Reward")
    plt.tight_layout()
    plt.show()

    return policy

# ----------------------------
# Main entry point
# ----------------------------
if __name__ == "__main__":
    CSV_PATH = "adb_anomalous.csv"  # change your filename here
    df = load_csv_data(CSV_PATH)
    ae, df = train_ae_from_csv(df)
    policy = TinyPolicy(obs_dim=5)
    policy = train_policy_with_csv(policy, ae, df)
    print("\n✅ Completed CSV training and visualization.")
