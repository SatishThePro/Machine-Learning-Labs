import csv
from pathlib import Path

folder = Path("lab01")
results = folder / "results"

with open(results / "baseline_accuracy.csv") as f:
    accuracy = {
        row["model"]: float(row["test_accuracy"])
        for row in csv.DictReader(f)
    }

with open(results / "system_cost.csv") as f:
    costs = list(csv.DictReader(f))

lines = [
    "# Lab 01 — Environment and First System Measurements",
    "",
    "## 1. Goal",
    "Train two baseline machine learning models and compare accuracy, training time, inference latency, model size, and peak memory.",
    "",
    "## 2. Method",
    "Dataset: Breast Cancer Wisconsin (Diagnostic).",
    "Data split: 70% training, 30% testing, stratified, random_state=42.",
    "Models: Logistic Regression (max_iter=1000, random_state=42), with StandardScaler preprocessing; Random Forest (100 estimators, random_state=42).",
    "Training measurements: median of 5 runs after warm-up.",
    "Inference measurements: median of 100 single-sample predictions after warm-up.",
    "Memory measurements: peak process RSS, including Python and imported libraries.",
    "Model files saved using joblib.",
    "",
    "## 3. Results",
    "",
    "| Model | Accuracy | Training (ms) | Inference (ms) | Size (KB) | Peak memory (MB) |",
    "|---|---:|---:|---:|---:|---:|"
]

for row in costs:
    name = row["model"]
    peak = max(float(row["training_peak_mb"]),
               float(row["inference_peak_mb"]))
    lines.append(
        f"| {name} | {accuracy[name]:.4f} | "
        f"{float(row['training_ms']):.4f} | "
        f"{float(row['inference_ms']):.4f} | "
        f"{float(row['model_kb']):.4f} | {peak:.4f} |"
    )

lines += [
    "",
    "## 4. Resource Budget Comparison",
    "",
    "| Deployment | Memory budget | Latency limit | Model size limit | Logistic Regression | Random Forest |",
    "|---|---|---|---|---|---|",
    "| Cloud | >= 1 GB available | 100 ms | 500 MB | Fits | Fits |",
    "| Edge | 256-1024 MB available | 50 ms | 50 MB | Fits | Fits |",
    "| Mobile | 64-256 MB available | 20 ms | 10 MB | Fits by measured budgets | Fits by measured budgets |",
    "| TinyML | <= 256 KB | 10 ms | 100 KB | Does not fit | Does not fit |",
    "",
    "Both models satisfy the Cloud, Edge, and Mobile numerical budgets based on the measurements. Neither fits the TinyML memory budget. The Random Forest also exceeds the TinyML model-size limit.",
    "",
    "These are approximate feasibility comparisons. Process RSS includes interpreter and library overhead. Mobile deployment would additionally require a supported runtime or model conversion.",
    "",
    "## 5. Conclusions",
    "",
    "1. [Write your own conclusion comparing model accuracy.]",
    "2. [Write your own conclusion comparing speed and model size.]",
    "3. [Write your own conclusion about deployment suitability.]",
    "",
    "## 6. Reproducibility Notes",
    "",
    "Python and dependency versions are recorded in results/versions.txt.",
    "The manual specifies pyarrow 16.1.0, but mlflow 2.14.1 requires pyarrow below version 16. Version 15.0.2 was installed to resolve the conflict.",
    ""
]

(folder / "report.md").write_text(
    "\n".join(lines), encoding="utf-8"
)

print("Lab report created successfully!")
