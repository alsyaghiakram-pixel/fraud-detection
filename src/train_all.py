import pandas as pd, numpy as np, pickle, os, json
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve

df = pd.read_csv("data/raw/transactions.csv", parse_dates=["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)

n = len(df); i1 = int(n*0.70); i2 = int(n*0.85)
train, val, test = df.iloc[:i1], df.iloc[i1:i2], df.iloc[i2:]

def build_features(frame):
    out = frame.copy()
    out = pd.get_dummies(out, columns=["country","device"])
    out["amount_log"] = np.log1p(out["amount"])
    out["dist_log"]   = np.log1p(out["distance_from_last_km"])
    out["night"]      = out["hour"].isin([0,1,2,3,4,5]).astype(int)
    out["txn_burst"]  = (out["txn_last_1h"] > 5).astype(int)
    drop = ["timestamp","is_fraud","amount","distance_from_last_km","hour"]
    fcols = [c for c in out.columns if c not in drop]
    return out[fcols], out["is_fraud"], fcols

Xtr_df, ytr, fcols = build_features(train)
Xv_df, yv, _       = build_features(val)
Xt_df, yt, _       = build_features(test)
Xtr, Xv, Xt = Xtr_df.values, Xv_df.values, Xt_df.values

def recall_at_precision(y_true, y_scores, min_precision=0.9):
    p, r, _ = precision_recall_curve(y_true, y_scores)
    valid = p >= min_precision
    return float(r[valid].max()) if valid.any() else 0.0

def evaluate(name, model, Xv, yv, Xt, yt):
    sv = model.predict_proba(Xv)[:,1]
    st = model.predict_proba(Xt)[:,1]
    ap_v = average_precision_score(yv, sv)
    ap_t = average_precision_score(yt, st)
    r90 = recall_at_precision(yt, st, 0.9)
    print(f"{name:15s} val={ap_v:.4f}  test={ap_t:.4f}  R@P90={r90:.4f}")
    return {"model": name, "val": ap_v, "test": ap_t, "r90": r90}

os.makedirs("artifacts", exist_ok=True)
results = []

# 1) LR
scaler = StandardScaler()
Xtr_s = scaler.fit_transform(Xtr)
Xv_s  = scaler.transform(Xv)
Xt_s  = scaler.transform(Xt)
lr = LogisticRegression(max_iter=2000, class_weight="balanced", C=0.1)
lr.fit(Xtr_s, ytr)
results.append(evaluate("LogisticReg", lr, Xv_s, yv, Xt_s, yt))
pickle.dump(lr, open("artifacts/model_lr.pkl","wb"))
pickle.dump(scaler, open("artifacts/scaler.pkl","wb"))

# 2) RF
rf = RandomForestClassifier(n_estimators=300, max_depth=12,
                            min_samples_leaf=20,
                            class_weight="balanced_subsample",
                            n_jobs=-1, random_state=42)
rf.fit(Xtr, ytr)
results.append(evaluate("RandomForest", rf, Xv, yv, Xt, yt))
pickle.dump(rf, open("artifacts/model_rf.pkl","wb"))

# 3) XGBoost (بدون early stopping + تنظيم)
spw = (ytr == 0).sum() / (ytr == 1).sum()
xgb = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                    min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
                    scale_pos_weight=spw, eval_metric="aucpr",
                    random_state=42, n_jobs=-1)
xgb.fit(Xtr, ytr, verbose=False)
results.append(evaluate("XGBoost", xgb, Xv, yv, Xt, yt))
pickle.dump(xgb, open("artifacts/model_xgb.pkl","wb"))

json.dump(fcols, open("artifacts/features.json","w"))
json.dump(results, open("artifacts/metrics.json","w"), indent=2)

# تقييم موحّد val+test
Xvt = np.vstack([Xv, Xt]); yvt = np.concatenate([yv, yt])
print("\n=== تقييم موحّد (val+test) ===")
for name, m, needs_s in [("LogisticReg", lr, True), ("RandomForest", rf, False), ("XGBoost", xgb, False)]:
    X_eval = scaler.transform(Xvt) if needs_s else Xvt
    s = m.predict_proba(X_eval)[:,1]
    ap = average_precision_score(yvt, s)
    print(f"{name:15s} PR-AUC={ap:.4f}")

print("\n=== Top XGBoost ===")
imp = sorted(zip(fcols, xgb.feature_importances_), key=lambda x: x[1], reverse=True)
for k, v in imp[:8]:
    print(f"  {k:22s} {v:.4f}")
print("\n✅ done")
