# Fraud Detection — End-to-End ML Pipeline

Production-grade fraud detection with temporal validation, PR-AUC evaluation, ONNX inference, and CI/CD.

## 📊 Results (Unified val+test)

| Model | PR-AUC | Recall@P90 |
|---|---|---|
| Logistic Regression | 0.4568 | 0.18 |
| Random Forest | 0.4762 | 0.37 |
| **XGBoost** | **0.5173** | **0.36** |

## ⚡ Inference Optimization (ONNX)

| Format | p50 Latency | p95 Latency | p99 Latency |
|---|---|---|---|
| XGBoost (Pickle) | ~2.1 ms | - | - |
| **ONNX Runtime** | **0.017 ms** | **0.022 ms** | **0.034 ms** |

*ONNX is ~120x faster than native XGBoost for single-row inference.*

## 🛠️ Tech Stack
- **Data**: Synthetic transaction generator (imbalanced 2% fraud)
- **Modeling**: Scikit-learn + XGBoost
- **Evaluation**: Temporal split, PR-AUC, Recall@P90
- **Serving**: FastAPI + Docker
- **Optimization**: ONNX Runtime
- **CI/CD**: GitHub Actions

## 📂 Project Structure
