"""Machine Learning Lab 02: two-hidden-layer NumPy network, from scratch.
Run: python lab02/src/run_lab02.py
Outputs are written to lab02/results/ and lab02/report.md.
"""
from __future__ import annotations

import os
# Small matrix multiplications run faster and more predictably with one BLAS thread.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import csv
import json
import platform
import random
import statistics
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

SEED = 42
EPOCHS = 50
BATCH_SIZE = 32
WIDTHS = (16, 64)
LEARNING_RATES = (0.001, 0.01, 0.1)
BASE_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)


def get_data():
    digits = load_digits()
    x = np.asarray(digits.data, dtype=np.float64) / 16.0
    labels = np.asarray(digits.target, dtype=np.int64)
    y = np.eye(10, dtype=np.float64)[labels]   # one-hot encoded
    x_train, x_test, y_train, y_test, labels_train, labels_test = train_test_split(
        x, y, labels, test_size=0.30, stratify=labels, random_state=42
    )
    return x_train, x_test, y_train, y_test, labels_train, labels_test


class NeuralNet:
    def __init__(self, width: int, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.width = width
        self.params = {
            "W1": rng.normal(0.0, 0.01, (64, width)),
            "b1": np.zeros(width, dtype=np.float64),
            "W2": rng.normal(0.0, 0.01, (width, width)),
            "b2": np.zeros(width, dtype=np.float64),
            "W3": rng.normal(0.0, 0.01, (width, 10)),
            "b3": np.zeros(10, dtype=np.float64),
        }

    def forward(self, x):
        p = self.params
        z1 = x @ p["W1"] + p["b1"]
        a1 = np.maximum(z1, 0.0)
        z2 = a1 @ p["W2"] + p["b2"]
        a2 = np.maximum(z2, 0.0)
        logits = a2 @ p["W3"] + p["b3"]
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exps = np.exp(shifted)
        probs = exps / np.sum(exps, axis=1, keepdims=True)
        cache = (x, z1, a1, z2, a2, probs)
        return probs, cache

    @staticmethod
    def cross_entropy(probs, y):
        return float(-np.mean(np.sum(y * np.log(np.clip(probs, 1e-15, 1.0)), axis=1)))

    def backward(self, cache, y):
        x, z1, a1, z2, a2, probs = cache
        p = self.params
        n = x.shape[0]
        dz3 = (probs - y) / n
        dW3 = a2.T @ dz3
        db3 = np.sum(dz3, axis=0)
        dz2 = (dz3 @ p["W3"].T) * (z2 > 0.0)
        dW2 = a1.T @ dz2
        db2 = np.sum(dz2, axis=0)
        dz1 = (dz2 @ p["W2"].T) * (z1 > 0.0)
        dW1 = x.T @ dz1
        db1 = np.sum(dz1, axis=0)
        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "W3": dW3, "b3": db3}

    def update(self, grads, learning_rate):
        for key in self.params:
            self.params[key] -= learning_rate * grads[key]

    def predict(self, x):
        return np.argmax(self.forward(x)[0], axis=1)


def train_model(width, lr, x_train, y_train, x_test, labels_test):
    model = NeuralNet(width=width, seed=SEED)
    shuffle_rng = np.random.default_rng(SEED)
    rows = []
    for epoch in range(1, EPOCHS + 1):
        perm = shuffle_rng.permutation(len(x_train))
        for start in range(0, len(perm), BATCH_SIZE):
            batch_ids = perm[start : start + BATCH_SIZE]
            probs, cache = model.forward(x_train[batch_ids])
            grads = model.backward(cache, y_train[batch_ids])
            model.update(grads, lr)
        train_loss = model.cross_entropy(model.forward(x_train)[0], y_train)
        test_accuracy = float(np.mean(model.predict(x_test) == labels_test))
        row = {"width": width, "learning_rate": lr, "epoch": epoch,
               "train_loss": train_loss, "test_accuracy": test_accuracy}
        rows.append(row)
        print(f"width={width:2d} lr={lr:5g} epoch={epoch:02d}/{EPOCHS} "
              f"loss={train_loss:.6f} test_accuracy={test_accuracy:.4f}", flush=True)
    return model, rows


def gradient_check(model, x, y, num_weights=10, epsilon=1e-5):
    probs, cache = model.forward(x)
    analytic = model.backward(cache, y)
    # Sample random, nontrivial weight gradients across the three weight matrices.
    # This avoids a trivial zero-vs-zero check of inactive ReLU paths.
    candidates = [(name, tuple(index), float(analytic[name][index]))
                  for name in ("W1", "W2", "W3")
                  for index in np.ndindex(model.params[name].shape)
                  if abs(analytic[name][index]) > 1e-4]
    rng = np.random.default_rng(SEED)
    if len(candidates) < num_weights:
        raise RuntimeError(f"Only {len(candidates)} nontrivial weight gradients; cannot check 10.")
    selected = rng.choice(len(candidates), size=num_weights, replace=False)
    checks = []
    for k in selected:
        name, index, slope = candidates[int(k)]
        weight = model.params[name]
        old = weight[index]
        try:
            weight[index] = old + epsilon
            loss_plus = model.cross_entropy(model.forward(x)[0], y)
            weight[index] = old - epsilon
            loss_minus = model.cross_entropy(model.forward(x)[0], y)
        finally:
            weight[index] = old
        numeric = (loss_plus - loss_minus) / (2.0 * epsilon)
        relative_error = abs(slope - numeric) / max(1e-8, abs(slope) + abs(numeric))
        checks.append({"layer": name, "index": str(index), "analytic": slope,
                       "numeric": numeric, "relative_error": relative_error,
                       "passed": relative_error < 1e-6})
    return checks


def timed_passes(model, x, y, repeats=100):
    x = x[:BATCH_SIZE]
    y = y[:BATCH_SIZE]
    model.forward(x)  # warm-up
    frozen_cache = model.forward(x)[1]
    model.backward(frozen_cache, y)  # warm-up
    forward_times, backward_times = [], []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        _, new_cache = model.forward(x)
        forward_times.append((time.perf_counter_ns() - start) / 1e6)
        start = time.perf_counter_ns()
        model.backward(new_cache, y)
        backward_times.append((time.perf_counter_ns() - start) / 1e6)
    return {"width": model.width, "batch_size": len(x), "repeats": repeats,
            "forward_median_ms": statistics.median(forward_times),
            "backward_median_ms": statistics.median(backward_times)}


def write_csv(path, data, fields):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(data)


def write_report(x_train, x_test, loss_initial, check_rows, rows, timings):
    finals = [row for row in rows if row["epoch"] == EPOCHS]
    check_passed = sum(check["passed"] for check in check_rows)
    table = "\n".join(f"| {r['width']} | {r['learning_rate']} | {r['train_loss']:.6f} | {r['test_accuracy']:.2%} |"
                      for r in finals)
    time_rows = "\n".join(f"| {r['width']} | {r['batch_size']} | {r['forward_median_ms']:.4f} | {r['backward_median_ms']:.4f} |"
                          for r in timings)
    timing_conclusions = []
    for t in timings:
        bigger = "Backward" if t["backward_median_ms"] > t["forward_median_ms"] else "Forward"
        timing_conclusions.append(f"W={t['width']}: {bigger.lower()} pass took longer on this machine ")
    best = max(finals, key=lambda row: row["test_accuracy"])
    text = f"""# Lab 02: A neural network from scratch (Chapter 3)

## Goal
Implement a two-hidden-layer neural network using NumPy, test its gradients,
compare learning rates and hidden widths, and measure forward/backward runtimes.

## Method
- Dataset: `sklearn.datasets.load_digits`, pixel values divided by 16, one-hot labels.
- Stratified train/test split: 70%/30%, `random_state=42` ({len(x_train)} training, {len(x_test)} testing).
- Network: 64 input → W ReLU → W ReLU → 10 softmax; W ∈ {{16, 64}}.
- W1, W2, W3 shapes: `(64, W)`, `(W, W)`, `(W, 10)`; biases: `(W,)`, `(W,)`, `(10,)`.
- Weights initialized with a Gaussian distribution `N(0, 0.01)` interpreted as mean 0, standard deviation 0.01; biases initialized to zero.
- Cross-entropy loss; analytic backpropagation and SGD updates; minibatch 32, 50 epochs, shuffle each epoch.
- Learning rates: 0.001, 0.01, 0.1. Random seed 42 for reproducibility.

## Forward/backward formulas
Let `A0 = X` and `Y` be the one-hot target labels. `N` is batch size.

- `Z1 = X @ W1 + b1`; `A1 = ReLU(Z1)`.
- `Z2 = A1 @ W2 + b2`; `A2 = ReLU(Z2)`.
- `Z3 = A2 @ W3 + b3`; `P = softmax(Z3)`.
- `L = -mean(sum(Y * log(P), axis=1))`.
- `dZ3 = (P - Y)/N`; `dW3 = A2.T @ dZ3`; `db3 = sum(dZ3)`.
- `dZ2 = (dZ3 @ W3.T) * (Z2 > 0)`; `dW2 = A1.T @ dZ2`; `db2 = sum(dZ2)`.
- `dZ1 = (dZ2 @ W2.T) * (Z1 > 0)`; `dW1 = X.T @ dZ1`; `db1 = sum(dZ1)`.

## Results
- Output shape check: (batch, 10); probability row-sum maximum deviation < 1e-6: PASS.
- Initial untrained loss: **{loss_initial:.6f}** (expected approximately ln(10) = 2.302585).
- Gradient check: **{check_passed}/10** randomly sampled nontrivial weight gradients have relative error < 1e-6.
- Gradient-check details: `results/gradient_check.csv`.

### Training results (final epoch)
| Hidden width | Learning rate | Train loss | Test accuracy |
|---:|---:|---:|---:|
{table}

![Loss curves](results/loss_curves.png)

### Timing (100 repeats after warm-up; median per pass)
| Hidden width | Batch size | Forward median (ms) | Backward median (ms) |
|---:|---:|---:|---:|
{time_rows}

Forward propagation involves matrix multiplications `X @ W1`, `A1 @ W2`, and `A2 @ W3`.
Backward propagation also multiplies by the transposed matrices and forms weight-gradient
products such as `A1.T @ dZ2`, so it typically requires more matrix operations.
Measured values depend on the machine and BLAS implementation; the table above is the
actual measurement on the machine used to execute the script.

## Three conclusions (rewrite in your own words before submission)
1. The best tested configuration by final test accuracy was W={best['width']} with learning rate {best['learning_rate']}; its accuracy was {best['test_accuracy']:.2%}.
2. The gradient check passed for {check_passed} of 10 randomly sampled nontrivial weights, supporting the correctness of the backpropagation derivatives.
3. Matrix multiplications account for most arithmetic in both passes; the measured timing table shows which pass took longer for each tested width.

## Evidence files
- `results/loss_curves.png`: six loss curves, one for each width/learning-rate combination.
- `results/training_log.csv`: loss and test accuracy logged after every epoch.
- `results/gradient_check.csv`: numeric versus analytic gradient slopes.
- `results/timing_breakdown.csv`: per-pass timing medians over 100 repeats.
- `results/versions.txt`: Python and library versions used for this run.
"""
    (BASE_DIR / "report.md").write_text(text, encoding="utf-8")


def main():
    print("Starting Lab 02 (NumPy from scratch; NO PyTorch used)")
    versions = (f"Python: {platform.python_version()}\n"
                f"numpy: {np.__version__}\n"
                f"scikit-learn: {sklearn.__version__}\n"
                f"matplotlib: {matplotlib.__version__}\n")
    print(versions)
    (RESULTS_DIR / "versions.txt").write_text(versions, encoding="utf-8")

    x_train, x_test, y_train, y_test, labels_train, labels_test = get_data()
    probe = NeuralNet(width=16, seed=SEED)
    probs, _ = probe.forward(x_train[:32])
    assert probs.shape == (32, 10), f"Wrong output shape {probs.shape}"
    assert np.allclose(probs.sum(axis=1), 1, atol=1e-6), "Softmax rows do not sum to 1"
    initial_loss = probe.cross_entropy(probe.forward(x_train)[0], y_train)
    print(f"Initial loss: {initial_loss:.6f} (should be near ln(10)=2.302585)")

    all_logs = []
    trained_models = {}
    for width in WIDTHS:
        for lr in LEARNING_RATES:
            model, logs = train_model(width, lr, x_train, y_train, x_test, labels_test)
            all_logs.extend(logs)
            trained_models[width, lr] = model

    checks = gradient_check(trained_models[64, 0.1], x_train[:32], y_train[:32])
    passed = sum(row["passed"] for row in checks)
    print(f"Gradient check: {passed}/10 passed (9 required)")
    for check in checks:
        print(f"  {check['layer']} {check['index']}: rel_err={check['relative_error']:.3g} {'PASS' if check['passed'] else 'FAIL'}")
    write_csv(RESULTS_DIR / "gradient_check.csv", checks,
              ["layer", "index", "analytic", "numeric", "relative_error", "passed"])
    if passed < 9:
        raise AssertionError("Gradient check did not pass at least 9 of 10 weights")

    write_csv(RESULTS_DIR / "training_log.csv", all_logs,
              ["width", "learning_rate", "epoch", "train_loss", "test_accuracy"])

    plt.figure(figsize=(11, 6))
    for width in WIDTHS:
        for lr in LEARNING_RATES:
            subset = [r for r in all_logs if r["width"] == width and r["learning_rate"] == lr]
            plt.plot([r["epoch"] for r in subset], [r["train_loss"] for r in subset],
                     label=f"W={width}, lr={lr}")
    plt.title("Training loss over 50 epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-entropy training loss")
    plt.grid(alpha=0.2)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "loss_curves.png", dpi=170)
    plt.close()

    timings = [timed_passes(trained_models[w, 0.1], x_train, y_train) for w in WIDTHS]
    write_csv(RESULTS_DIR / "timing_breakdown.csv", timings,
              ["width", "batch_size", "repeats", "forward_median_ms", "backward_median_ms"])
    write_report(x_train, x_test, initial_loss, checks, all_logs, timings)
    summary = {"initial_loss": initial_loss, "gradient_check_passed": passed,
               "final_results": [r for r in all_logs if r["epoch"] == EPOCHS],
               "timings": timings}
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSUCCESS. Generated report.md, loss_curves.png, gradient_check.csv, training_log.csv, timing_breakdown.csv, versions.txt")
    print(f"Find everything under: {BASE_DIR}")


if __name__ == "__main__":
    main()
