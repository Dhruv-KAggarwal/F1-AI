"""FastAPI server exposing AE + policy for inference and a WebSocket for live demo.

Endpoints:
- POST /infer  -> returns rec_err, novelty, action
- POST /inspect -> runs deep-inspect simulation
- WS  /ws -> broadcast incoming transactions + model outputs
"""
import asyncio
import json
import os
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]) 


class TxIn(BaseModel):
    tx_id: str
    features: list
    timestamp: float


MODEL_DIR = Path(os.getenv('MODEL_DIR', 'models'))


class SimpleAE:
    def __init__(self, model_path: Path):
        if not model_path.exists():
            raise FileNotFoundError(model_path)
        d = torch.load(str(model_path), map_location='cpu')
        # build architecture using saved n_features
        self.n_features = d.get('n_features', 16)
        from train.ae_train import AE
        self.net = AE(n_features=self.n_features)
        self.net.load_state_dict(d['state_dict'])

    def score(self, x):
        # x: 1D numpy
        self.net.eval()
        with torch.no_grad():
            xt = torch.tensor(x.astype(np.float32)).unsqueeze(0)
            xr, z = self.net(xt)
            rec_err = float(((xr - xt) ** 2).mean().item())
            emb = z.squeeze(0).numpy().tolist()
        return rec_err, emb


class BroadcastManager:
    def __init__(self):
        self.clients = []

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.clients.append(ws)

    def disconnect(self, ws: WebSocket):
        if ws in self.clients:
            self.clients.remove(ws)

    async def broadcast(self, msg: Dict):
        rem = []
        for c in list(self.clients):
            try:
                await c.send_json(msg)
            except Exception:
                rem.append(c)
        for r in rem:
            self.disconnect(r)


mgr = BroadcastManager()


@app.on_event('startup')
async def load_models():
    global ae, scaler
    MODEL_DIR.mkdir(exist_ok=True)
    ae_path = MODEL_DIR / 'ae.pt'
    scaler_path = MODEL_DIR / 'scaler.joblib'
    if ae_path.exists():
        ae = SimpleAE(ae_path)
    else:
        ae = None
    if scaler_path.exists():
        scaler = joblib.load(str(scaler_path))
    else:
        scaler = None


@app.post('/infer')
async def infer(tx: TxIn):
    data = np.array(tx.features, dtype=float)
    if 'scaler' in globals() and scaler is not None:
        try:
            data_s = scaler.transform([data])[0]
        except Exception:
            data_s = data
    else:
        data_s = data
    if 'ae' in globals() and ae is not None:
        rec_err, emb = ae.score(data_s)
    else:
        rec_err, emb = 0.0, [0.0] * 8

    # simple novelty: distance to zero embedding
    novelty = float(np.linalg.norm(np.array(emb)))

    # policy action placeholder: simple threshold on rec_err
    action = 1 if rec_err > 0.5 else 0

    out = {'tx_id': tx.tx_id, 'rec_err': rec_err, 'novelty': novelty, 'action': action, 'timestamp': tx.timestamp}
    # broadcast to WS clients
    asyncio.create_task(mgr.broadcast({'type': 'infer', 'data': out}))
    return out


@app.post('/inspect')
async def inspect(tx: Dict):
    # simulated deep inspection: reveals ground truth if provided otherwise random
    # Accepts JSON with tx_id and optionally label
    label = tx.get('label', None)
    evidence = {'tx_id': tx.get('tx_id'), 'evidence': 'simulated', 'label': label}
    asyncio.create_task(mgr.broadcast({'type': 'inspect', 'data': evidence}))
    return evidence


@app.websocket('/ws')
async def websocket_endpoint(ws: WebSocket):
    await mgr.connect(ws)
    try:
        while True:
            data = await ws.receive_text()
            # echo message to other clients
            await mgr.broadcast({'type': 'chat', 'data': data})
    except WebSocketDisconnect:
        mgr.disconnect(ws)
