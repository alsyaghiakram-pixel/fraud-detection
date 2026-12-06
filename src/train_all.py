
import pandas as pd, numpy as np, pickle, os, json
import mlflow
import mlflow.sklearn
import mlflow.xgboost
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

mlflow.set_experiment("Fraud_Detection_Experiment")

def train_and_log(model, name, Xtr, ytr, Xv, yv, Xt, yt):
    with mlflow.start_run(run_name=name):
        model.fit(Xtr, ytr)
        sv = model.predict_proba(Xv)[:,1]
        st = model.predict_proba(Xt)[:,1]
        ap_v = average_precision_score(yv, sv)
        ap_t = average_precision_score(yt, st)
        r90 = recall_at_precision(yt, st, 0.9)
        mlflow.log_metrics({"val_pr_auc": ap_v, "test_pr_auc": ap_t, "recall_p90": r90})
        if name == "XGBoost":
            mlflow.xgboost.log_model(model, name)
        else:
            mlflow.sklearn.log_model(model, name, skops_trusted_types=["sklearn.tree._tree.Tree"])
        print(f"{name:15s} val={ap_v:.4f}  test={ap_t:.4f}  R@P90={r90:.4f}")

scaler = StandardScaler()
Xtr_s = scaler.fit_transform(Xtr)
Xv_s  = scaler.transform(Xv)
Xt_s  = scaler.transform(Xt)
lr = LogisticRegression(max_iter=2000, class_weight="balanced", C=0.1)
train_and_log(lr, "LogisticReg", Xtr_s, ytr, Xv_s, yv, Xt_s, yt)
pickle.dump(lr, open("artifacts/model_lr.pkl","wb"))
pickle.dump(scaler, open("artifacts/scaler.pkl","wb"))

rf = RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=20, class_weight="balanced_subsample", n_jobs=-1, random_state=42)
train_and_log(rf, "RandomForest", Xtr, ytr, Xv, yv, Xt, yt)
pickle.dump(rf, open("artifacts/model_rf.pkl","wb"))

spw = (ytr == 0).sum() / (ytr == 1).sum()
xgb = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, min_child_weight=5, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw, eval_metric="aucpr", random_state=42, n_jobs=-1)
train_and_log(xgb, "XGBoost", Xtr, ytr, Xv, yv, Xt, yt)
pickle.dump(xgb, open("artifacts/model_xgb.pkl","wb"))

json.dump(fcols, open("artifacts/features.json","w"))
print("✅ Saved artifacts and MLflow runs")
