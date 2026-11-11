import csv
import random
import time
import threading
from pathlib import Path

import joblib
import numpy as np
import psutil
import torch

from sklearn.base import clone
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

results = Path("lab01/results")
results.mkdir(exist_ok=True)

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=42)
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, random_state=42
    )
}

process = psutil.Process()

def measure_memory_and_time(function):
    stop = threading.Event()
    peak = [process.memory_info().rss]

    def monitor():
        while not stop.wait(0.002):
            peak[0] = max(peak[0], process.memory_info().rss)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    start = time.perf_counter()
    try:
        value = function()
    finally:
        elapsed = time.perf_counter() - start
        stop.set()
        thread.join()
        peak[0] = max(peak[0], process.memory_info().rss)

    return value, elapsed, peak[0]

rows = []

for name, estimator in models.items():
    print(f"\nBenchmarking {name}...")

    # Warm-up
    clone(estimator).fit(X_train, y_train)

    train_times = []
    train_memory = []

    for i in range(5):
        model = clone(estimator)
        _, elapsed, peak = measure_memory_and_time(
            lambda: model.fit(X_train, y_train)
        )
        train_times.append(elapsed * 1000)
        train_memory.append(peak)

    # Warm up inference
    sample = X_test[:1]
    model.predict(sample)

    prediction_times = []

    def run_inference():
        for _ in range(100):
            start = time.perf_counter_ns()
            model.predict(sample)
            prediction_times.append(
                (time.perf_counter_ns() - start) / 1_000_000
            )

    _, _, inference_peak = measure_memory_and_time(run_inference)

    filename = name.lower().replace(" ", "_") + ".joblib"
    path = results / filename
    joblib.dump(model, path)

    size_bytes = path.stat().st_size

    row = {
        "model": name,
        "training_ms": round(float(np.median(train_times)), 4),
        "inference_ms": round(float(np.median(prediction_times)), 4),
        "model_bytes": size_bytes,
        "model_kb": round(size_bytes / 1024, 4),
        "training_peak_mb": round(max(train_memory) / 1048576, 4),
        "inference_peak_mb": round(inference_peak / 1048576, 4)
    }

    rows.append(row)
    print(row)

with open(results / "system_cost.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("\nSystem measurements saved successfully!")
