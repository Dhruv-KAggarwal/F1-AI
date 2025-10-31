import os
import threading
import time
import json
import random
import numpy as np
from flask import Flask, render_template
from flask_socketio import SocketIO
from web3 import Web3
from hexbytes import HexBytes
from models import AE, TinyPolicy, train_ae, train_policy_with_feedback as train_policy, infer

# Flask setup
app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="eventlet")

# Ethereum connection
ETH_WS = os.environ.get("ETH_WS_URL", "wss://eth-mainnet.g.alchemy.com/v2/demo")

try:
    w3 = Web3(Web3.WebsocketProvider(ETH_WS))
    connected = w3.is_connected() if hasattr(w3, "is_connected") else w3.isConnected()
    print("Connected to Ethereum:", connected)
except Exception as e:
    print("⚠️ Web3 initialization failed:", e)
    w3 = None

# Models
ae = AE(dim=8)
policy = TinyPolicy(obs_dim=10)
WARMUP_TX = 200

state = {"processed": 0, "alerts": 0, "recent_flags": [], "warmup_done": False}

# Feature conversion
def tx_to_features(tx):
    try:
        val_raw = tx.get("value", 0)
        val_int = int(val_raw, 16) if isinstance(val_raw, str) and val_raw.startswith("0x") else int(val_raw)
        value_eth = float(val_int) / (10**18)

        gas_raw = tx.get("gasPrice", tx.get("maxFeePerGas", 0))
        gas_int = int(gas_raw, 16) if isinstance(gas_raw, str) and str(gas_raw).startswith("0x") else int(gas_raw)
        gas_price = float(gas_int) / (10**9)

        input_data = tx.get("input", "")
        input_len = len(input_data) if not isinstance(input_data, str) else (len(input_data) - 2) // 2 if input_data.startswith("0x") else len(input_data)

        nonce = float(tx.get("nonce", 0))
        to_entropy = len(set(str(tx.get("to", "")))) / 42.0
        is_contract = 1.0 if input_len > 2 else 0.0

        return np.array([
            np.log1p(value_eth),
            np.log1p(gas_price),
            np.log1p(input_len),
            nonce / 1000.0,
            to_entropy,
            is_contract,
            float(value_eth > 10.0),
            float(gas_price > 200.0)
        ], dtype=np.float32)
    except Exception as e:
        print("Feature conversion error:", e)
        return None


# Background monitor
def monitor_loop():
    global ae, policy
    buffer = []
    print("🚀 Monitoring Ethereum mempool...")

    filter_supported, pending_filter = False, None
    if w3:
        try:
            pending_filter = w3.eth.filter("pending")
            filter_supported = True
        except Exception as e:
            print("⚠️ Provider does not support pending filter. Using simulation mode. (", e, ")")
    else:
        print("⚠️ No Web3 connection; using simulation mode.")

    while True:
        tx_hashes = []

        if filter_supported and pending_filter is not None:
            try:
                tx_hashes = pending_filter.get_new_entries()
            except Exception as e:
                print("Filter error:", e)
                time.sleep(1)
                continue
        else:
            # Simulation mode
            for _ in range(5):
                fake_to = "0x" + os.urandom(20).hex()
                fake_input_bytes = os.urandom(np.random.randint(0, 40))
                fake_tx = {
                    "hash": "0x" + os.urandom(8).hex(),
                    "to": fake_to,
                    "value": random.randint(0, 10**20),
                    "gasPrice": random.randint(10**9, 1000 * 10**9),
                    "input": "0x" + fake_input_bytes.hex(),
                    "nonce": random.randint(0, 2000)
                }
                tx_hashes.append(fake_tx)

        for tx in tx_hashes:
            feats = tx_to_features(tx)
            if feats is None:
                continue
            state["processed"] += 1

            if not state["warmup_done"]:
                buffer.append(feats)
                if len(buffer) >= WARMUP_TX:
                    print("🔥 Training AE + Policy on warmup data...")
                    ae = train_ae(ae, np.stack(buffer))
                    policy = train_policy(policy, ae)
                    state["warmup_done"] = True
                    print("✅ Warmup complete")
                continue

            try:
                result = infer(ae, policy, feats)
                rec_err, action = float(result["rec_err"]), int(result["action"])
            except Exception as e:
                print("Inference error:", e)
                continue

            if rec_err > 0.8 or action == 1:
                state["alerts"] += 1
                tx_summary = {
                    "hash": tx["hash"],
                    "to": tx.get("to"),
                    "value": float(tx.get("value", 0)) / (10**18),
                    "rec_err": round(rec_err, 4),
                    "action": action
                }
                state["recent_flags"].append(tx_summary)
                state["recent_flags"] = state["recent_flags"][-10:]
                socketio.emit("new_alert", tx_summary)

            if state["processed"] % 10 == 0:
                socketio.emit("stats", {"processed": state["processed"], "alerts": state["alerts"]})

        time.sleep(0.5)


@app.route("/")
def index():
    return render_template("index.html")


@socketio.on("connect")
def handle_connect():
    print("🟢 Frontend connected")
    socketio.emit("stats", state)


def background_task():
    threading.Thread(target=monitor_loop, daemon=True).start()


if __name__ == "__main__":
    background_task()
    port = int(os.environ.get("PORT", 5050))
    socketio.run(app, host="0.0.0.0", port=port, debug=False)
