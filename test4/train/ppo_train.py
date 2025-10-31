"""Compact PPO trainer for demo. Uses a synthetic env built from synth_gen.

Saves a small policy & value net to models/ppo.pt
"""
import argparse
import os
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Bernoulli

from data.synth_gen import build_dataset


class PolicyNet(nn.Module):
    def __init__(self, obs_dim, hidden=64):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x):
        return torch.sigmoid(self.fc(x)).squeeze(-1)


class ValueNet(nn.Module):
    def __init__(self, obs_dim, hidden=64):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.fc(x).squeeze(-1)


class SimpleEnv:
    """Batch-free simple env from synthetic dataset. An "inspect" action (1) costs budget but reveals label.

    Reward: +1 if inspection finds anomaly, -0.01 per inspection.
    """
    def __init__(self, X, y, budget=20):
        self.X = X
        self.y = y
        self.n = len(X)
        self.budget = budget

    def run_episode(self, policy, scaler=None):
        idxs = np.random.permutation(self.n)
        budget = self.budget
        total_reward = 0.0
        traj = []
        for i in idxs:
            obs = self.X[i]
            label = int(self.y[i])
            obs_t = torch.from_numpy(obs).float().unsqueeze(0)
            with torch.no_grad():
                p = policy(obs_t).item()
            action = 1 if np.random.rand() < p else 0
            reward = 0.0
            if action == 1:
                budget -= 1
                reward += (1.0 if label == 1 else 0.0)
                reward -= 0.01
            total_reward += reward
            traj.append((obs, action, reward))
            if budget <= 0:
                break
        return traj, total_reward


def train(args):
    X, y = build_dataset(n=args.n, n_features=args.n_features, anomaly_prob=args.anomaly_prob)
    # small feature normalization (mean/std)
    mu = X.mean(0)
    std = X.std(0) + 1e-6
    Xn = (X - mu) / std

    obs_dim = Xn.shape[1] + 2  # include rec_err & novelty placeholders in demo
    policy = PolicyNet(obs_dim).to('cpu')
    value = ValueNet(obs_dim).to('cpu')

    opt_p = torch.optim.Adam(policy.parameters(), lr=args.lr)
    opt_v = torch.optim.Adam(value.parameters(), lr=args.lr)

    env = SimpleEnv(Xn, y, budget=args.budget)

    # naive training loop: sample episodes and do PPO-like updates
    for ep in range(args.episodes):
        traj, tot = env.run_episode(policy)
        # build tensors
        obs_list = []
        acts = []
        rews = []
        for o, a, r in traj:
            # add placeholders for rec_err & novelty (both zero here)
            o_aug = np.concatenate([o, np.array([0.0, 0.0])])
            obs_list.append(o_aug)
            acts.append(a)
            rews.append(r)
        if len(obs_list) == 0:
            continue
        obs_t = torch.tensor(np.stack(obs_list), dtype=torch.float32)
        acts_t = torch.tensor(acts, dtype=torch.float32)
        rews_t = torch.tensor(rews, dtype=torch.float32)

        # compute returns and advantages (simple)
        returns = torch.flip(torch.cumsum(torch.flip(rews_t, dims=(0,)), dim=0), dims=(0,))
        vals = value(obs_t).detach()
        adv = returns - vals

        # policy loss (surrogate without clipping for brevity)
        probs = policy(obs_t)
        m = Bernoulli(probs)
        logp = m.log_prob(acts_t)
        p_loss = -(logp * adv.detach()).mean()

        v_loss = F.mse_loss(value(obs_t), returns)

        opt_p.zero_grad(); p_loss.backward(); opt_p.step()
        opt_v.zero_grad(); v_loss.backward(); opt_v.step()

        if (ep + 1) % max(1, args.episodes // 10) == 0:
            print(f"ep {ep+1}/{args.episodes} total_reward={tot:.3f} p_loss={p_loss.item():.4f} v_loss={v_loss.item():.4f}")

    os.makedirs(args.save_dir, exist_ok=True)
    torch.save({'policy_state': policy.state_dict(), 'value_state': value.state_dict(),
                'mu': mu, 'std': std}, os.path.join(args.save_dir, 'ppo.pt'))
    print('saved policy to', os.path.join(args.save_dir, 'ppo.pt'))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--n', type=int, default=2000)
    p.add_argument('--n_features', type=int, default=16)
    p.add_argument('--episodes', type=int, default=200)
    p.add_argument('--budget', type=int, default=25)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--save_dir', type=str, default='models')
    p.add_argument('--anomaly_prob', type=float, default=0.06)
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    train(args)
