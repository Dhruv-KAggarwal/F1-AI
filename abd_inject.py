# inject_anomalies.py
import pandas as pd
import numpy as np
from datetime import timedelta
import random

# --------------------------
# CONFIG
# --------------------------
INPUT_CSV = "abd.csv"
OUTPUT_CSV = "adb_anomalous.csv"
ANOMALY_FRACTION = 0.1  # 10% of transactions will be made abnormal

print(f"📂 Loading data from {INPUT_CSV} ...")
df = pd.read_csv(INPUT_CSV)
df.columns = [c.strip() for c in df.columns]

# Convert numeric fields
for col in ["Amount", "Value (USD)", "Txn Fee"]:
    if col in df.columns:
        df[col] = (
            df[col].astype(str)
            .str.replace(" ETH", "", regex=False)
            .str.replace("$", "", regex=False)
            .str.replace(",", "", regex=False)
        )
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Parse timestamps
if "DateTime (UTC)" in df.columns:
    df["DateTime (UTC)"] = pd.to_datetime(df["DateTime (UTC)"], errors="coerce")
else:
    df["DateTime (UTC)"] = pd.date_range("2025-01-01", periods=len(df), freq="H")

# --------------------------
# Inject anomalies
# --------------------------
print("⚙️  Injecting anomalies...")

df["is_anomaly"] = False

# Step 1: Randomly choose some indices to modify
n_anomalies = int(len(df) * ANOMALY_FRACTION)
idx = np.random.choice(df.index, n_anomalies, replace=False)

for i in idx:
    # Randomly modify one or more fields
    multiplier_value = random.uniform(5, 50)
    multiplier_fee = random.uniform(3, 20)

    df.loc[i, "Amount"] = df.loc[i, "Amount"] * multiplier_value
    df.loc[i, "Value (USD)"] = df.loc[i, "Value (USD)"] * multiplier_value
    df.loc[i, "Txn Fee"] = df.loc[i, "Txn Fee"] * multiplier_fee
    df.loc[i, "is_anomaly"] = True

# Step 2: Optionally, add synthetic fake transactions
fake_txs = []
for _ in range(int(n_anomalies / 2)):
    fake_txs.append({
        "Transaction Hash": f"0xFAKE{np.random.randint(100000,999999)}",
        "Status": "Success",
        "Method": "transfer",
        "Blockno": df["Blockno"].max() + np.random.randint(1, 1000),
        "DateTime (UTC)": df["DateTime (UTC)"].max() + timedelta(hours=np.random.randint(1, 48)),
        "From": "0xF" + "".join(np.random.choice(list("0123456789ABCDEF"), 40)),
        "From_Nametag": "",
        "To": "0xF" + "".join(np.random.choice(list("0123456789ABCDEF"), 40)),
        "To_Nametag": "",
        "Amount": np.random.uniform(100, 1000),  # Big fake transfer
        "Value (USD)": np.random.uniform(100000, 500000),
        "Txn Fee": np.random.uniform(0.5, 3.0),
        "is_anomaly": True
    })

fake_df = pd.DataFrame(fake_txs)
df = pd.concat([df, fake_df], ignore_index=True)

# --------------------------
# Save augmented dataset
# --------------------------
df.to_csv(OUTPUT_CSV, index=False)
print(f"✅ Saved augmented dataset with anomalies to {OUTPUT_CSV}")
print(f"💥 {df['is_anomaly'].sum()} anomalies injected out of {len(df)} total transactions.")
print(df[df["is_anomaly"]].head())
