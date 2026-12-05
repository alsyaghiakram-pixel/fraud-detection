import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

def generate(n=50000, fraud_rate=0.02):
    n_fraud = int(n * fraud_rate)
    n_normal = n - n_fraud

    def make_rows(count, is_fraud, start_time):
        rows = []
        for i in range(count):
            amount = np.random.lognormal(mean=4.0, sigma=1.5)
            hour   = np.random.randint(0, 24)
            dist   = np.random.exponential(50)
            txn_1h = np.random.poisson(2)
            country = np.random.choice(["US","UK","DE","FR","NG","RU","CN"],
                                       p=[.35,.12,.12,.11,.10,.10,.10])
            device  = np.random.choice(["known","new","unknown"], p=[.85,.10,.05])

            if is_fraud:
                if np.random.rand() < 0.4: amount *= np.random.uniform(2, 6)
                if np.random.rand() < 0.5: hour = np.random.choice([0,1,2,3,4,23])
                if np.random.rand() < 0.4: dist *= np.random.uniform(3, 10)
                if np.random.rand() < 0.5: txn_1h = np.random.poisson(8)
                if np.random.rand() < 0.4: device = np.random.choice(["new","unknown"])

            ts = start_time + timedelta(seconds=int(i * 86400 * 30 / count))
            rows.append({
                "timestamp": ts, "amount": round(amount, 2),
                "hour": int(hour), "country": country, "device": device,
                "txn_last_1h": int(txn_1h),
                "distance_from_last_km": round(dist, 1),
                "is_fraud": int(is_fraud),
            })
        return rows

    start = datetime(2024, 1, 1)
    data = make_rows(n_normal, 0, start) + make_rows(n_fraud, 1, start)
    return pd.DataFrame(data).sort_values("timestamp").reset_index(drop=True)

if __name__ == "__main__":
    import os
       os.makedirs("data/raw", exist_ok=True)
    df = generate()
    df.to_csv("data/raw/transactions.csv", index=False)
    print(f"rows={len(df)}  fraud_rate={df['is_fraud'].mean():.4f}")
