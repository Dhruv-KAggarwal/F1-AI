from web3 import Web3
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
import numpy as np
import time

# ------------------------------
# 1️⃣ Setup: RPC and address
# ------------------------------
# Get a free Sepolia RPC endpoint from https://alchemy.com OR https://infura.io
RPC_URL = "https://eth-sepolia.g.alchemy.com/v2/Iy27h5z7voZ3U1To01y4D"  # replace with your key if you have one
ADDRESS = "0x90f45f3aebae48328be84c9d724152b46f234840"

w3 = Web3(Web3.HTTPProvider(RPC_URL))
if not w3.is_connected():
    raise ConnectionError("❌ Failed to connect to Sepolia RPC.")
else:
    print("✅ Connected to Sepolia testnet")

address = w3.to_checksum_address(ADDRESS)

# ------------------------------
# 2️⃣ Fetch transactions
# ------------------------------
def fetch_transactions(address, blocks_back=2000):
    latest = w3.eth.block_number
    txs = []
    print(f"🔍 Fetching last {blocks_back} blocks (this may take ~1–2 min)…")

    for block_num in range(latest, latest - blocks_back, -1):
        try:
            block = w3.eth.get_block(block_num, full_transactions=True)
        except Exception as e:
            print(f"⚠️  Skipping block {block_num}: {e}")
            continue

        timestamp = datetime.utcfromtimestamp(block.timestamp)
        for tx in block.transactions:
            if tx["from"] == address or tx["to"] == address:
                txs.append({
                    "hash": tx["hash"].hex(),
                    "from": tx["from"],
                    "to": tx["to"],
                    "value_eth": float(w3.from_wei(tx["value"], "ether")),
                    "gas": tx["gas"],
                    "gas_price_gwei": float(w3.from_wei(tx["gasPrice"], "gwei")),
                    "nonce": tx["nonce"],
                    "blockNumber": block_num,
                    "timestamp": timestamp,
                    "direction": "out" if tx["from"] == address else "in"
                })
        time.sleep(0.05)  # be polite to RPC
    return pd.DataFrame(txs)

df = fetch_transactions(address, blocks_back=2000)
if df.empty:
    print("⚠️ No transactions found in the last 2000 blocks.")
else:
    print(f"✅ Found {len(df)} transactions")
    print(df.head())

# ------------------------------
# 3️⃣ Basic analysis
# ------------------------------
if not df.empty:
    df["date"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("date")

    avg_gas = df["gas_price_gwei"].mean()
    total_eth = df["value_eth"].sum()

    print(f"\n📊 Average gas price: {avg_gas:.2f} gwei")
    print(f"💰 Total ETH moved: {total_eth:.4f} ETH")

# ------------------------------
# 4️⃣ Visualization
# ------------------------------
if not df.empty:
    plt.figure(figsize=(12,6))
    plt.plot(df["date"], df["gas_price_gwei"], marker='o', label="Gas Price (Gwei)")
    plt.xlabel("Date")
    plt.ylabel("Gas Price (Gwei)")
    plt.title("⛽ Gas Price Trends for Address")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(12,6))
    plt.bar(df["date"], df["value_eth"], color="orange")
    plt.xlabel("Date")
    plt.ylabel("Value (ETH)")
    plt.title("💸 Transaction Value Over Time")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    counts = df.groupby("direction").size()
    plt.figure(figsize=(6,6))
    plt.pie(counts, labels=counts.index, autopct="%1.1f%%", colors=["#ff9999","#66b3ff"])
    plt.title("📈 Transaction Directions (In vs Out)")
    plt.show()

# ------------------------------
# 5️⃣ RL-like insight demo
# ------------------------------
if not df.empty:
    reward = np.where(df["direction"]=="in", df["value_eth"], -df["value_eth"])
    plt.figure(figsize=(10,5))
    plt.plot(df["date"], np.cumsum(reward), label="Cumulative Reward")
    plt.xlabel("Time")
    plt.ylabel("Reward (ETH)")
    plt.title("🧠 RL-style Cumulative Reward Curve (Inflow vs Outflow)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    print("\n🧩 Explanation:")
    print("Positive reward = incoming ETH transactions; negative = outgoing.")
    print("Cumulative reward shows the overall balance trend over time.")
