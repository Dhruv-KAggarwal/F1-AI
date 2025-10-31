# models.py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from typing import Dict, Any
from IPython.display import clear_output

# ----------------------------
# Global Config
# ----------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)
np.random.seed(42)


# ----------------------------
# Autoencoder (AE)
# ----------------------------
class AE(nn.Module):
    def __init__(self, dim: int = 8, hidden: int = 64, latent: int = 4):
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
# Policy Network
# ----------------------------
class TinyPolicy(nn.Module):
    """Simple RL policy for anomaly flagging."""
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
# Synthetic Transaction Generator
# ----------------------------
def generate_transaction(n_features=8, anomaly_prob=0.1, verified_label=None):
    x = np.random.normal(0, 1, n_features).astype(np.float32)
    label = 0
    if np.random.rand() < anomaly_prob:
        idx = np.random.choice(n_features, n_features // 3, replace=False)
        x[idx] += np.random.uniform(3, 6)
        label = 1
    if verified_label is not None:
        label = verified_label
    return x, label


# ----------------------------
# Human Verification Placeholder
# ----------------------------
def human_verify(transaction: np.ndarray, model_pred: Dict[str, Any]):
    print(f"\n[Human Verification Needed]")
    print(f"Transaction: {np.round(transaction, 3)}")
    print(f"Model predicted action={model_pred['action']} with probs={model_pred['probs']}")
    choice = input("Is this transaction secure (0) or unsecure (1)? → ")
    try:
        label = int(choice)
    except ValueError:
        label = 0
    return label


# ----------------------------
# Train Autoencoder
# ----------------------------
def train_ae(ae: AE, normal_data: np.ndarray, epochs: int = 8, lr: float = 1e-3, batch_size: int = 64) -> AE:
    ae.to(DEVICE)
    ae.train()
    opt = optim.Adam(ae.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    data = torch.from_numpy(normal_data.astype(np.float32)).to(DEVICE)

    for epoch in range(epochs):
        perm = torch.randperm(data.size(0))
        losses = []
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            batch = data[idx]
            rec, _ = ae(batch)
            loss = loss_fn(rec, batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        print(f"[AE] Epoch {epoch+1}/{epochs} - Loss: {np.mean(losses):.6f}")
    ae.eval()
    return ae


# ----------------------------
# Train Policy with Feedback
# ----------------------------
def train_policy_with_feedback(policy: TinyPolicy, ae: AE, steps: int = 1000, lr: float = 1e-3,
                               gamma: float = 0.99, human_in_loop: bool = True) -> TinyPolicy:
    policy.to(DEVICE)
    ae.to(DEVICE)
    opt = optim.Adam(policy.parameters(), lr=lr)
    memory = []
    BATCH = 64

    # Logs
    rewards_log, flag_ratio_log, avg_loss_log = [], [], []

    plt.ion()
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))

    def plot_progress():
        clear_output(wait=True)
        ax[0].cla(); ax[1].cla(); ax[2].cla()
        ax[0].plot(rewards_log, label='Avg Reward', color='green'); ax[0].legend()
        ax[1].plot(flag_ratio_log, label='% Flagged', color='orange'); ax[1].legend()
        ax[2].plot(avg_loss_log, label='Loss', color='red'); ax[2].legend()
        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.1)

    for step in range(1, steps + 1):
        x, label = generate_transaction()

        with torch.no_grad():
            xt = torch.tensor(x, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            rec, z = ae(xt)
            rec_err = float(torch.mean((rec - xt) ** 2))
            latent_norm = float(torch.norm(z))

        obs = np.concatenate([x, [rec_err, latent_norm]]).astype(np.float32)
        obs_t = torch.tensor(obs, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        logits = policy(obs_t)
        probs = torch.softmax(logits, dim=-1)
        m = torch.distributions.Categorical(probs)
        action = m.sample()
        logp = m.log_prob(action)

        pred = {
            "rec_err": rec_err,
            "latent_norm": latent_norm,
            "action": action.item(),
            "probs": probs.detach().cpu().numpy().squeeze().tolist()
        }


        if human_in_loop and (step % 100 == 0 or np.random.rand() < 0.03):
            label = human_verify(x, pred)

        reward = 1.0 if (action.item() == 1 and label == 1) else -0.2 if action.item() == 1 else (-0.5 if label == 1 else 0.0)
        memory.append((logp, reward))

        if len(memory) >= BATCH:
            returns = []
            R = 0
            for _, r in reversed(memory):
                R = r + gamma * R
                returns.insert(0, R)
            returns = torch.tensor(returns, dtype=torch.float32, device=DEVICE)
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)

            loss = -sum(logp * R for (logp, _), R in zip(memory, returns))
            opt.zero_grad()
            loss.backward()
            opt.step()

            rewards_log.append(np.mean([r for _, r in memory]))
            flag_ratio_log.append(np.mean([1 if m[0].item() == 1 else 0 for m in memory]))
            avg_loss_log.append(loss.item())
            memory.clear()
            plot_progress()

    plt.ioff()
    return policy


# ----------------------------
# Inference Utility
# ----------------------------
def infer(ae: AE, policy: TinyPolicy, x: np.ndarray):
    ae.eval()
    policy.eval()
    ae.to(DEVICE)
    policy.to(DEVICE)

    with torch.no_grad():
        xt = torch.tensor(x, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        rec, z = ae(xt)
        rec_err = float(torch.mean((rec - xt) ** 2))
        latent_norm = float(torch.norm(z))

        obs = np.concatenate([x, [rec_err, latent_norm]]).astype(np.float32)
        obs_t = torch.tensor(obs, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        logits = policy(obs_t)
        probs = torch.softmax(logits, dim=-1).cpu().numpy().squeeze()
        action = int(np.argmax(probs))

    return {
        "rec_err": rec_err,
        "latent_norm": latent_norm,
        "action": action,
        "probs": probs.tolist()
    }
