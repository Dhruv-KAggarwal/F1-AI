# eth_monitor.py
import os
import time
import json
import threading
import requests
import math
from web3 import Web3
from web3.middleware import geth_poa_middleware
from tqdm import tqdm
import numpy as np

from models import AE, TinyPolicy, train_ae, train_policy, infer

# === Config from environment ===
ETH_WS = os.environ.get("ETH_WS_URL", None)   # wss://... (Alchemy/Infura) or local node wss://localhost:8546
DEV_WEBHOOK = os.environ.get("DEV_WEBHOOK", None)  # webhook to send alerts (Slack, Teams, internal)
WARMUP_TX = int(os.environ.get("WARMUP_TX", "2000"))  # number txs to collect before AE training
ALERT_REC_ERR_THRESH = float(os.environ.get("ALERT_REC_ERR_THRESH", "0.8"))  # threshold to alert
INSPECTION_BUDGET = int(os.environ.get("INSPECTION_BUDGET", "100"))  # per minute budget (demo)
RETRAIN_EVERY = int(os.environ.get("RETRAIN_EVERY", "2000"))  # retrain AE after this many labeled normals
# Safety check
if ETH_WS is None:
    raise SystemExit("Set ETH_WS_URL environment variable to your node WebSocket URL")

# Connect to web3 websocket provider
w3 = Web3(Web3.WebsocketProvider(ETH_WS, websocket_timeout=60))
# if using a PoA (e.g., some testnets), inject middleware:
try:
    w3.middleware_onion.inject(geth_poa_middleware, layer=0)
except Exception:
    pass

print("Connected to node:", w3.isConnected())

# Helper: extract numeric features from transaction object
def tx_to_features(tx) -> np.ndarray:
    # tx is a dict returned by w3.eth.getTransaction(txhash)
    # features: value (ether), gasPrice (Gwei), input length, to address entropy, from address tx count (nonce), to None
    value_eth = float(tx['value']) / (10**18) if tx and tx.get('value') is not None else 0.0
    gas_price_gwei = float(tx['gasPrice']) / (10**9) if tx and tx.get('gasPrice') is not None else 0.0
    input_len = len(tx['input']) if tx and tx.get('input') is not None else 0
    nonce = int(tx.get('nonce', 0)) if tx else 0
    # to address entropy-like: count unique hex chars
    toaddr = tx.get('to') or ''
    to_char_entropy = len(set(toaddr)) / max(1, len(toaddr))
    # boolean of contract call (input not empty)
    is_contract_call = 1.0 if input_len > 2 else 0.0
    # numeric bucketed features scaled
    f = np.array([
        math.log1p(value_eth),
        math.log1p(gas_price_gwei),
        math.log1p(input_len),
        float(nonce),
        to_char_entropy,
        is_contract_call,
        # pad to 8 dims (AE default)
        float((value_eth > 10.0)),
        float((gas_price_gwei > 200.0))
    ], dtype=np.float32)
    return f

# Instantiate models (AE dim 8)
ae = AE(dim=8)
policy = TinyPolicy(obs_dim=8+2)  # features + rec_err + latent_norm

# Rolling buffer to collect warmup transactions
warmup_buf = []
processed = 0
alerts_sent = 0
inspection_count = 0
inspection_budget = INSPECTION_BUDGET

# Lock for thread-safe counters
lock = threading.Lock()

# Send alert payload to webhook (sanitizing potentially sensitive fields)
def send_alert(tx_hash, tx_obj, rec_err, latent_norm, action, probs):
    global alerts_sent
    payload = {
        "tx_hash": tx_hash,
        "rec_err": rec_err,
        "latent_norm": latent_norm,
        "action": action,
        "probs": probs,
        "to": tx_obj.get('to'),
        "value": str(tx_obj.get('value')),
        "gasPrice": str(tx_obj.get('gasPrice'))
    }
    if DEV_WEBHOOK:
        try:
            requests.post(DEV_WEBHOOK, json=payload, timeout=5)
        except Exception as e:
            print("Alert send failed:", e)
    with lock:
        alerts_sent += 1
    print("Alerted:", tx_hash, "rec_err", rec_err, "action", action)


# Monitor pending txs (polling approach for broad compatibility)
def monitor_pending():
    global processed, warmup_buf, ae, policy, inspection_count, inspection_budget
    print("Starting pending tx monitor... collecting warmup:", WARMUP_TX)
    # We'll use eth_newPendingTransactionFilter polling loop
    pending_filter = w3.eth.filter('pending')
    last_retrain = 0
    while True:
        try:
            hashes = pending_filter.get_new_entries()
        except Exception as e:
            # fallback: sleep and continue
            print("Pending filter error:", e)
            time.sleep(1)
            continue

        for h in hashes:
            try:
                tx = w3.eth.get_transaction(h)
            except Exception:
                # tx may not be available if node doesn't have full mempool or race; skip
                continue
            feats = tx_to_features(tx)
            processed += 1

            # Warmup collection
            if len(warmup_buf) < WARMUP_TX:
                warmup_buf.append(feats)
                if len(warmup_buf) % 200 == 0:
                    print("Warmup collected", len(warmup_buf))
                if len(warmup_buf) >= WARMUP_TX:
                    print("Warmup complete: training AE on collected normals")
                    data = np.stack(warmup_buf)
                    ae = train_ae(ae, data, epochs=15, batch_size=256)
                    print("AE trained")
                    # optionally pretrain policy quickly
                    policy = train_policy(policy, ae, steps=1000)
                continue

            # Inference
            result = infer(ae, policy, feats)
            rec_err = result['rec_err']
            action = result['action']
            probs = result['probs']

            # Simple combined decision: if reconstruction error > threshold -> consider deep inspect.
            flagged = False
            if rec_err >= ALERT_REC_ERR_THRESH:
                flagged = True

            # RL inspection budget enforcement (simple token bucket)
            if action == 1 and inspection_count >= inspection_budget:
                # no budget this minute: treat as pass
                action = 0

            # If RL chose inspect or AE alone flagged
            if action == 1 or flagged:
                # optionally perform a heavier inspection (simulate)
                inspection_count += 1
                # send alert or enqueue to developers
                send_alert(h.hex() if hasattr(h,'hex') else str(h), tx, rec_err, result['latent_norm'], action, probs)

            # retrain AE periodically using rolling buffer (append if not flagged)
            if processed % RETRAIN_EVERY == 0:
                # append last normal-like features to buffer and retrain on last N normals (naive)
                # For demo: just retrain on the original warmup set to avoid drift to anomalies
                print("Periodic AE maintenance: retraining on warmup buffer (demo)")
                ae = train_ae(ae, np.stack(warmup_buf[-WARMUP_TX:]), epochs=6, batch_size=256)
                last_retrain = processed

        # Refill inspection budget per minute (weak token bucket)
        # This loop runs quickly; refill every 60 seconds
        time.sleep(0.2)
        # refill logic
        # We'll reset inspection_count every minute for demo
        # For production, implement proper token bucket
        # naive:
        if processed % 300 == 0:
            inspection_count = 0

if __name__ == "__main__":
    monitor_pending()
