# Lab 01 — Environment and First System Measurements

## 1. Goal
Train two baseline machine learning models and compare accuracy, training time, inference latency, model size, and peak memory.

## 2. Method
Dataset: Breast Cancer Wisconsin (Diagnostic).
Data split: 70% training, 30% testing, stratified, random_state=42.
Models: Logistic Regression (max_iter=1000, random_state=42), with StandardScaler preprocessing; Random Forest (100 estimators, random_state=42).
Training measurements: median of 5 runs after warm-up.
Inference measurements: median of 100 single-sample predictions after warm-up.
Memory measurements: peak process RSS, including Python and imported libraries.
Model files saved using joblib.

## 3. Results

| Model | Accuracy | Training (ms) | Inference (ms) | Size (KB) | Peak memory (MB) |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9883 | 4.6511 | 0.0524 | 2.2324 | 229.0938 |
| Random Forest | 0.9357 | 84.4318 | 1.5099 | 284.0713 | 230.0898 |

## 4. Resource Budget Comparison

| Deployment | Memory budget | Latency limit | Model size limit | Logistic Regression | Random Forest |
|---|---|---|---|---|---|
| Cloud | >= 1 GB available | 100 ms | 500 MB | Fits | Fits |
| Edge | 256-1024 MB available | 50 ms | 50 MB | Fits | Fits |
| Mobile | 64-256 MB available | 20 ms | 10 MB | Fits by measured budgets | Fits by measured budgets |
| TinyML | <= 256 KB | 10 ms | 100 KB | Does not fit | Does not fit |

Both models satisfy the Cloud, Edge, and Mobile numerical budgets based on the measurements. Neither fits the TinyML memory budget. The Random Forest also exceeds the TinyML model-size limit.

These are approximate feasibility comparisons. Process RSS includes interpreter and library overhead. Mobile deployment would additionally require a supported runtime or model conversion.

## 5. Conclusions

1. Logistic Regression achieved 98.83% accuracy, outperforming Random Forest at 93.57%.
2. Logistic Regression was faster for both training and prediction, and its saved model was much smaller than Random Forest.
3. Both models met the measured Cloud, Edge and Mobile resource budgets, but neither met the TinyML memory limit.

## 6. Reproducibility Notes

Python and dependency versions are recorded in results/versions.txt.
The manual specifies pyarrow 16.1.0, but mlflow 2.14.1 requires pyarrow below version 16. Version 15.0.2 was installed to resolve the conflict.
