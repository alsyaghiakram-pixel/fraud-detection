import json, pickle, numpy as np, pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Fraud Detection API", version="1.0")

# تحميل النموذج
model = pickle.load(open("artifacts/model_xgb.pkl", "rb"))
fcols = json.load(open("artifacts/features.json"))

class Txn(BaseModel):
    amount: float
    hour: int
    country: str
    device: str
    txn_last_1h: int
    distance_from_last_km: float

def build_one(t: Txn):
    df = pd.DataFrame([t.dict()])
    df = pd.get_dummies(df, columns=["country","device"])
    df["amount_log"] = np.log1p(df["amount"])
    df["dist_log"]   = np.log1p(df["distance_from_last_km"])
    df["night"]      = df["hour"].isin([0,1,2,3,4,5]).astype(int)
    df["txn_burst"]  = (df["txn_last_1h"] > 5).astype(int)
    for c in fcols:
        if c not in df.columns: df[c] = 0
    return df[fcols].values

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(t: Txn):
    X = build_one(t)
    prob = float(model.predict_proba(X)[0, 1])
    return {"fraud_probability": round(prob, 4),
            "is_fraud": prob > 0.5}
