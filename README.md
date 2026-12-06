# Fraud Detection — End-to-End ML Pipeline

Production-grade fraud detection pipeline with temporal validation, MLflow experiment tracking, ONNX inference, and CI/CD.

## Problem
Detect fraudulent transactions in a **synthetic dataset** designed to simulate highly imbalanced real-world fraud (2% fraud rate).

## Approach
- **Temporal Split (70/15/15)**: To prevent data leakage.
- **Metrics**: PR-AUC and Recall@P90 (instead of Accuracy).
- **Models**: Logistic Regression (baseline) → Random Forest → XGBoost.
- **Imbalance Handling**: `class_weight="balanced"` and `scale_pos_weight`.
- **Experiment Tracking**: **MLflow** is integrated to log parameters, metrics, and model artifacts.
- **Serving**: FastAPI + Docker.
- **Optimization**: ONNX Runtime for fast inference.
- **CI/CD**: GitHub Actions.

## Results (Unified val+test)

| Model | PR-AUC | Recall@P90 |
|---|---|---|
| Logistic Regression | 0.4568 | 0.18 |
| Random Forest | 0.4762 | 0.37 |
| **XGBoost** | **0.5173** | **0.36** |

*Note: PR-AUC of 0.51 on synthetic data reflects the designed complexity of the generator.*

## Inference Optimization (ONNX)

| Format | p50 Latency | p99 Latency |
|---|---|---|
| XGBoost (native) | ~2.1 ms | - |
| **ONNX Runtime (single-row)** | **0.017 ms** | **0.034 ms** |

*Benchmarked on CPU (single row). ONNX eliminates Python/XGBoost overhead.*

## Tech Stack
- **Data**: Synthetic transaction generator (imbalanced 2% fraud)
- **Modeling**: Scikit-learn + XGBoost
- **Experiment Tracking**: MLflow
- **Evaluation**: Temporal split, PR-AUC, Recall@P90
- **Serving**: FastAPI + Docker
- **Optimization**: ONNX Runtime
- **CI/CD**: GitHub Actions

## Project Structure
