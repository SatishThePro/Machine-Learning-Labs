"""Run with the ML-Labs virtual environment from the repository root."""
import csv
import json
import platform
import random
import copy
import subprocess
import shutil
import statistics
import sys
import time
from pathlib import Path
from importlib.metadata import distributions

import torch
from torch import nn
from torch.ao.quantization import get_default_qconfig_mapping, quantize_dynamic
from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx
from torchvision.datasets import FashionMNIST
# Keep the existing CUDA PyTorch environment unchanged. Install only missing export tools.
try:
    import onnx
    import onnxruntime as ort
except ImportError:
    print("Installing ONNX tools for the existing Python environment...", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "numpy==1.26.4", "onnx==1.16.1", "onnxruntime==1.18.1"])
    import onnx
    import onnxruntime as ort
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path.cwd()
old = root / "lab07"
required = [old / "results" / (name + ".pt") for name in ("baseline", "pruned_structured50", "student_distilled")]
missing = [str(p) for p in required if not p.is_file()]
if missing:
    sys.exit("Run from the ML-Labs repository root. Missing Lab 07 checkpoints: " + ", ".join(missing))

class CNN(nn.Module):
    # Exact architecture and parameter names from Lab 07.
    def __init__(self, c1=32, c2=64, hidden=320):
        super().__init__()
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.fc1 = nn.Linear(c2 * 49, hidden)
        self.fc2 = nn.Linear(hidden, 10)
    def forward(self, x):
        x = nn.functional.max_pool2d(nn.functional.relu(self.conv1(x)), 2)
        x = nn.functional.max_pool2d(nn.functional.relu(self.conv2(x)), 2)
        return self.fc2(nn.functional.relu(self.fc1(x.flatten(1))))

def seed():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

@torch.no_grad()
def accuracy(model, x, y):
    correct = sum((model(a).argmax(1) == b).sum().item() for a,b in zip(x.split(128),y.split(128)))
    return 100 * correct / len(y)

lab = root / "lab08"
out = lab / "results"
out.mkdir(parents=True, exist_ok=True)
src = lab / "src/run_lab08.py"
src.parent.mkdir(exist_ok=True)
if Path(__file__).resolve() != src.resolve():
    shutil.copyfile(__file__, src)
seed()
torch.set_num_threads(1)
backend = "qnnpack" if platform.machine().lower() in ("arm64", "aarch64") else "fbgemm"
torch.backends.quantized.engine = backend
versions = sorted(d.metadata["Name"] + "==" + d.version for d in distributions() if d.metadata["Name"])
version_log = "\n".join([sys.version, platform.platform(), backend, *versions])
(out / "versions.txt").write_text(version_log, encoding="utf-8")
print(f"Python {platform.python_version()}, PyTorch {torch.__version__}, CPU backend {backend}", flush=True)

def load(name):
    ck = torch.load(old / "results" / (name + ".pt"), map_location="cpu", weights_only=True)
    model = CNN(*ck["architecture"])
    model.load_state_dict(ck["state_dict"])
    return model.eval()

def csvfile(name, rows):
    with (out / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def latency(fn):
    for _ in range(10):
        fn()
    samples = []
    for _ in range(100):
        start = time.perf_counter_ns()
        fn()
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return statistics.median(samples)

@torch.no_grad()
def run():
    print("Loading Lab 07 models and Fashion-MNIST...", flush=True)
    base, pruned, student = map(load, ["baseline", "pruned_structured50", "student_distilled"])
    FashionMNIST.mirrors = list(FashionMNIST.mirrors) + ["https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"]
    train = FashionMNIST(root / "data", train=True, download=True)
    test = FashionMNIST(root / "data", train=False, download=True)
    indices = torch.randperm(len(train), generator=torch.Generator().manual_seed(42))[:500]
    np.savetxt(out / "calibration_indices.txt", indices.numpy(), fmt="%d")
    calibration = train.data[indices].unsqueeze(1).float().div_(255)
    x = test.data.unsqueeze(1).float().div_(255)
    example = x[:1]
    errors = []
    w = base.conv2.weight.detach()
    for bits in (8, 4, 2):
        limit = 2 ** (bits - 1) - 1
        for mode in ("per-tensor", "per-channel"):
            peak = w.abs().max() if mode == "per-tensor" else w.abs().amax((1,2,3), keepdim=True)
            scale = torch.where(peak > 0, peak / limit, 1.)
            codes = (w / scale).round().clamp(-limit, limit).to(torch.int8)
            mse = (w - codes.float() * scale).square().mean().item()
            errors.append(dict(bits=bits, scaling=mode, mse=mse))
    csvfile("manual_quantization.csv", errors)

    def static(model):
        print("Calibrating static INT8 model (500 training images)...", flush=True)
        prepared = prepare_fx(copy.deepcopy(model), get_default_qconfig_mapping(backend), (example,))
        for batch in calibration.split(32):
            prepared(batch)
        return convert_fx(prepared).eval()

    rows = []
    models = {"baseline":base, "pruned":pruned, "distilled":student,
              "dynamic":quantize_dynamic(base, {nn.Linear}, dtype=torch.qint8),
              "static":static(base), "pruned+quant":static(pruned), "distilled+quant":static(student)}
    for name, model in models.items():
        print(f"Evaluating {name}...", flush=True)
        path = out / (name + ".pt")
        torch.save(model.state_dict(), path)
        row = dict(variant=name, accuracy_pct=accuracy(model,x,test.targets), cpu_ms=latency(lambda:model(example)), MB=path.stat().st_size/1e6)
        rows.append(row)
        print(row, flush=True)
    csvfile("comparison.csv", rows)
    (out / "metrics.json").write_text(json.dumps({"backend":backend,"manual_quantization":errors,"variants":rows},indent=2),encoding="utf-8")
    print("Exporting and validating ONNX...", flush=True)
    path = out / "baseline.onnx"
    torch.onnx.export(base, example, str(path), opset_version=17, input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image":{0:"batch"}, "logits":{0:"batch"}})
    onnx.checker.check_model(str(path))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    difference = 0.
    for batch in x.split(128):
        scores = session.run(None, {"image":batch.numpy()})[0]
        err = float(np.max(np.abs(scores - base(batch).numpy())))
        if not np.isfinite(err):
            difference = float("inf")
            break
        difference = max(difference, err)
    feed = {"image": example.numpy()}
    ms = latency(lambda: session.run(None, feed))
    passed = bool(np.isfinite(difference) and difference <= 1e-4)
    (out / "onnx_validation.json").write_text(json.dumps(dict(max_abs_error=difference, images=len(x), cpu_ms=ms, passed=passed),indent=2))
    print(f"ONNX validation: {'PASS' if passed else 'FAIL'}, max error {difference:.6g}", flush=True)
    fig, axes = plt.subplots(1,2,figsize=(11,4.8))
    for ax, key, label in zip(axes, ["cpu_ms","MB"], ["Median CPU latency (ms)", "Serialized weights (MB)"]):
        for i,r in enumerate(rows):
            ax.scatter(r[key],r["accuracy_pct"],label=r["variant"],marker=["o","v","s","D","^","P","X"][i])
        ax.set(xlabel=label,ylabel="Test accuracy (%)")
        ax.grid(alpha=.2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4)
    fig.tight_layout(rect=(0,.14,1,1))
    fig.savefig(out / "tradeoffs.png", dpi=150)
    smallest = min(rows,key=lambda r:r["MB"])
    best = max(rows,key=lambda r:r["accuracy_pct"])
    edge = min((r for r in rows if r["accuracy_pct"] >= best["accuracy_pct"]-1), key=lambda r:r["cpu_ms"])
    lines = ["# Lab 08 — Quantization and export","","## Goal","Evaluate compression and export of the Lab 07 Fashion-MNIST models.","","## Method",
             f"All seven variants used the same 10,000 test images scaled to [0,1]. CPU backend {backend}, one thread, batch one, ten warmups and median of 100 timed calls. Sizes are serialized state dictionaries in decimal MB.",
             "Dynamic INT8 covers linear layers. Static INT8 covers convolution and linear layers. Calibration used the same 500 random training images (seed 42) for each model. Their activation ranges determine scale and zero point. Unrepresentative images can cause clipping or waste available levels.",
             "Manual quantization used conv2 weights, symmetric signed codes, zero point zero and maximum absolute weight divided by 127, 7 or 1. Per-channel scales use the output channel. The symmetric 2-bit experiment uses three levels.","","## Results","","| Bits | Scaling | Reconstruction MSE |","|---:|---|---:|"]
    lines += [f"| {e['bits']} | {e['scaling']} | {e['mse']:.7g} |" for e in errors]
    lines += ["","| Variant | Accuracy (%) | Median CPU ms | Size (MB) |","|---|---:|---:|---:|"]
    lines += [f"| {r['variant']} | {r['accuracy_pct']:.2f} | {r['cpu_ms']:.4f} | {r['MB']:.4f} |" for r in rows]
    lines += ["","![Accuracy vs latency and size](results/tradeoffs.png)","",f"ONNX Runtime FP32 validation: {'PASS' if passed else 'FAIL'}. Maximum absolute logit difference was {difference:.3g} (limit 0.0001). Median latency was {ms:.4f} ms.",
              "","## Deployment choices",f"Cloud: {best['variant']} for highest observed accuracy. Edge: {edge['variant']} for lowest latency within one percentage point of the best. Mobile: benchmark {smallest['variant']} on-device first because it has the smallest weight file. TinyML: investigate that same variant only if converted weights, runtime and activation buffers fit the board. Desktop measurements do not establish MCU feasibility.",
              "","## Conclusions",f"1. Per-channel 4-bit MSE was {errors[3]['mse']:.5g}, compared with {errors[2]['mse']:.5g} for one scale.",
              f"2. Static INT8 changed baseline accuracy by {rows[4]['accuracy_pct']-rows[0]['accuracy_pct']:+.2f} percentage points and used {rows[4]['MB']/rows[0]['MB']:.1%} of the original weight storage.",
              f"3. The edge candidate measured {edge['cpu_ms']:.4f} ms at {edge['accuracy_pct']:.2f}% accuracy."]
    report = lab / "report.md"
    if report.exists():
        report = lab / "report.generated.md"
    report.write_text("\n".join(lines)+"\n", encoding="utf-8")
    plt.close(fig)
    if not passed:
        raise RuntimeError(f"ONNX validation failed: {difference}. Evidence and report saved; investigate before submission.")
    print("LAB 08 EXPERIMENTS COMPLETE. Report:", report)
    print("Review the conclusions. Project milestone: commit the individual project pipeline, trained baseline and metrics.json.")
if __name__ == "__main__":
    run()
