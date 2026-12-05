# Fraud Detection — End-to-End ML Pipeline

Production-grade fraud detection with temporal validation, PR-AUC evaluation, ONNX inference, and drift monitoring.

## Problem
Detect fraudulent transactions in highly imbalanced data.

## Approach
- **Temporal split** (70/15/15) — no leakage
- **Metric**: PR-AUC + Recall@P90 (not accuracy)
- **Models**: Logistic Regression → Random Forest → XGBoost
- **Imbalance**: `scale_pos_weight` / `class_weight`
- **Serving**: FastAPI + Docker
- **Optimization**: ONNX + INT8 quantization
- **Monitoring**: PSI drift detection

## Results (val+test unified)

| Model | PR-AUC | Recall@P90 |
|---|---|---|
| Logistic Regression | 0.4568 | 0.18 |
| Random Forest | 0.4762 | 0.37 |
| **XGBoost** | **0.5173** | **0.36** |

## Quick Start

```bash
docker build -t fraud-api .
docker run -p 8000:8000 fraud-api
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"amount": 5000, "hour": 3, "country": "NG", "device": "new", "txn_last_1h": 10, "distance_from_last_km": 500}'
