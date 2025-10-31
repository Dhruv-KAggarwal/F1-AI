"""Train a small autoencoder on synthetic numeric transaction features.

Saves:
- models/ae.pt (torch state_dict)
- models/scaler.joblib (sklearn StandardScaler)

Usage:
  python train/ae_train.py --epochs 8 --save_dir models
"""
import argparse
import os
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from data.synth_gen import build_dataset


class AE(nn.Module):
    def __init__(self, n_features=16, hidden=32, latent=8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, latent),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_features),
        )

    def forward(self, x):
        z = self.encoder(x)
        xr = self.decoder(z)
        return xr, z


def train(args):
    n_features = args.n_features
    X, y = build_dataset(n=args.n_samples, n_features=n_features)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ae = AE(n_features=n_features, hidden=args.hidden, latent=args.latent).to(device)
    opt = torch.optim.Adam(ae.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    Xtorch = torch.from_numpy(Xs).float().to(device)

    best_loss = 1e9
    os.makedirs(args.save_dir, exist_ok=True)
    for ep in range(args.epochs):
        ae.train()
        opt.zero_grad()
        xr, z = ae(Xtorch)
        loss = loss_fn(xr, Xtorch)
        loss.backward()
        opt.step()
        val_loss = loss.item()
        print(f"ep {ep+1}/{args.epochs} loss={val_loss:.6f}")
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save({'state_dict': ae.state_dict(), 'n_features': n_features},
                       os.path.join(args.save_dir, 'ae.pt'))
            joblib.dump(scaler, os.path.join(args.save_dir, 'scaler.joblib'))

    print('done, best loss', best_loss)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--n_samples', type=int, default=2000)
    p.add_argument('--n_features', type=int, default=16)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--hidden', type=int, default=64)
    p.add_argument('--latent', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--save_dir', type=str, default='models')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    train(args)
