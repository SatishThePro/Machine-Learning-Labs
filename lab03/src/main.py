
import sys
import random
import time
import statistics
import csv
from pathlib import Path
from importlib.metadata import version

import numpy as np
import torch
import torch.nn as nn
import torchvision
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from torchinfo import summary
from thop import profile

# Configuration
SEED = 42
BATCH_SIZE = 128
EPOCHS = 5
LR = 0.001

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

torch.set_num_threads(4)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "lab03" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

# Print software versions
print("Python:", sys.version)

for package in [
    "torch", "torchvision", "numpy",
    "matplotlib", "torchinfo", "thop"
]:
    print(package, version(package))

print("Device:", DEVICE)

# Dataset
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,))
])

full_train = datasets.FashionMNIST(
    root=str(ROOT / "data"),
    train=True,
    download=True,
    transform=transform
)

test_data = datasets.FashionMNIST(
    root=str(ROOT / "data"),
    train=False,
    download=True,
    transform=transform
)

train_data, val_data = random_split(
    full_train,
    [55000, 5000],
    generator=torch.Generator().manual_seed(SEED)
)

train_loader = DataLoader(
    train_data, batch_size=BATCH_SIZE,
    shuffle=True, num_workers=0
)

val_loader = DataLoader(
    val_data, batch_size=BATCH_SIZE,
    shuffle=False, num_workers=0
)

test_loader = DataLoader(
    test_data, batch_size=BATCH_SIZE,
    shuffle=False, num_workers=0
)

# Model 1: MLP


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.net(x)


# Model 2: CNN
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 10)
        )

    def forward(self, x):
        return self.net(x)


# Model 3: Attention
class AttentionModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.projection = nn.Linear(49, 64)

        self.position = nn.Parameter(
            torch.zeros(1, 16, 64)
        )

        layer = nn.TransformerEncoderLayer(
            d_model=64,
            nhead=4,
            dim_feedforward=128,
            dropout=0.1,
            batch_first=True
        )

        self.encoder = nn.TransformerEncoder(
            layer, num_layers=2
        )

        self.classifier = nn.Linear(64, 10)

    def forward(self, x):
        b = x.shape[0]

        x = x.unfold(2, 7, 7).unfold(3, 7, 7)
        x = x.contiguous().reshape(b, 16, 49)

        x = self.projection(x)
        x = x + self.position
        x = self.encoder(x)
        x = x.mean(dim=1)

        return self.classifier(x)


# Accuracy evaluation
def accuracy(model, loader):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            predictions = model(x).argmax(dim=1)
            correct += (predictions == y).sum().item()
            total += y.size(0)

    return 100 * correct / total


# Training
def train(model, name):
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LR
    )

    criterion = nn.CrossEntropyLoss()
    history = []

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0
        total = 0

        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)

            optimizer.zero_grad()

            output = model(x)
            loss = criterion(output, y)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * y.size(0)
            total += y.size(0)

        val_acc = accuracy(model, val_loader)
        avg_loss = running_loss / total

        history.append([
            name, epoch + 1, avg_loss, val_acc
        ])

        print(
            f"{name} | Epoch {epoch + 1}/{EPOCHS} | "
            f"Loss: {avg_loss:.4f} | "
            f"Validation: {val_acc:.2f}%",
            flush=True
        )

    return history


# Inference latency
def synchronize():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


def latency(model, batch_size, runs):
    model.eval()

    x = torch.randn(
        batch_size, 1, 28, 28,
        device=DEVICE
    )

    times = []

    with torch.inference_mode():
        for _ in range(5):
            model(x)

        synchronize()

        for _ in range(runs):
            synchronize()
            start = time.perf_counter()
            model(x)
            synchronize()
            end = time.perf_counter()

            times.append((end - start) * 1000)

    return statistics.median(times)


# Hand-calculated FLOPs
hand_flops = {
    "MLP": 2 * 784 * 256,
    "CNN": 2 * 3 * 3 * 1 * 16 * 28 * 28,
    "Attention": 2 * 16 * 64 * 3 * 64
}

attention_scores = 2 * 16 * 16 * 64

print("\nRepresentative layer FLOPs:")

for name, flops in hand_flops.items():
    print(name, flops)

print("Attention score FLOPs:", attention_scores)

# Models
models = {
    "MLP": MLP(),
    "CNN": CNN(),
    "Attention": AttentionModel()
}

rows = []
all_history = []

# Main experiment
for name, model in models.items():

    print("\n" + "=" * 50)
    print("MODEL:", name)
    print("=" * 50)

    model = model.to(DEVICE)

    model_summary = summary(
        model,
        input_size=(1, 1, 28, 28),
        device=str(DEVICE),
        verbose=0
    )

    params = model_summary.total_params

    print(model_summary)
    print("Parameters:", params)

    with open(
        RESULTS / f"{name}_summary.txt",
        "w", encoding="utf-8"
    ) as f:
        f.write(str(model_summary))

    # Train
    history = train(model, name)
    all_history.extend(history)

    test_acc = accuracy(model, test_loader)

    # THOP profiling
    model.eval()

    dummy = torch.randn(
        1, 1, 28, 28, device=DEVICE
    )

    macs, _ = profile(
        model,
        inputs=(dummy,),
        verbose=False
    )

    estimated_flops = 2 * macs

    # Latency
    latency_1 = latency(model, 1, 100)
    latency_128 = latency(model, 128, 20)

    rows.append({
        "Model": name,
        "Parameters": params,
        "THOP_MACs": int(macs),
        "Estimated_FLOPs": int(estimated_flops),
        "Hand_Layer_FLOPs": hand_flops[name],
        "Test_Accuracy_Percent": round(test_acc, 3),
        "Latency_B1_ms": round(latency_1, 4),
        "Latency_B128_ms": round(latency_128, 4)
    })

    print("Test accuracy:", round(test_acc, 3))
    print("Latency batch 1:", latency_1, "ms")
    print("Latency batch 128:", latency_128, "ms")
    print("THOP MACs:", int(macs))

# Save final results
with open(
    RESULTS / "results.csv",
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(rows[0].keys())
    )
    writer.writeheader()
    writer.writerows(rows)

# Save training history
with open(
    RESULTS / "training_history.csv",
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.writer(f)
    writer.writerow([
        "Model", "Epoch", "Loss",
        "Validation_Accuracy"
    ])
    writer.writerows(all_history)

# Plot accuracy versus parameters
plt.figure(figsize=(8, 5))

for r in rows:
    plt.scatter(
        r["Parameters"],
        r["Test_Accuracy_Percent"],
        s=100,
        label=r["Model"]
    )

plt.xlabel("Number of parameters")
plt.ylabel("Test accuracy (%)")
plt.title("Accuracy vs Parameters")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(
    RESULTS / "accuracy_vs_parameters.png",
    dpi=150
)
plt.close()

# Plot accuracy versus latency
plt.figure(figsize=(8, 5))

for r in rows:
    plt.scatter(
        r["Latency_B1_ms"],
        r["Test_Accuracy_Percent"],
        s=100,
        label=r["Model"]
    )

plt.xlabel("Batch 1 inference latency (ms)")
plt.ylabel("Test accuracy (%)")
plt.title("Accuracy vs Inference Latency")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(
    RESULTS / "accuracy_vs_latency.png",
    dpi=150
)
plt.close()

# Save hand calculations
with open(
    RESULTS / "hand_flops.txt",
    "w", encoding="utf-8"
) as f:
    f.write(
        "MLP first linear layer:\n"
        "2 * 784 * 256 = 401408 FLOPs\n\n"
        "CNN first convolution:\n"
        "2 * 3 * 3 * 1 * 16 * 28 * 28 "
        "= 225792 FLOPs\n\n"
        "Attention QKV projections:\n"
        "2 * 16 * 64 * 3 * 64 "
        "= 393216 FLOPs\n\n"
        "Attention scores:\n"
        "2 * 16 * 16 * 64 = 32768 FLOPs\n\n"
        "THOP reports MACs. Multiplying by two "
        "provides an approximate FLOP count. "
        "Some transformer operations may not "
        "be counted by THOP.\n"
    )

# Save versions
with open(
    RESULTS / "versions.txt",
    "w", encoding="utf-8"
) as f:
    f.write(f"Python: {sys.version}\n")

    for package in [
        "torch", "torchvision", "numpy",
        "matplotlib", "torchinfo", "thop"
    ]:
        f.write(f"{package}: {version(package)}\n")

    f.write(f"Device: {DEVICE}\n")
    f.write(f"CPU threads: {torch.get_num_threads()}\n")

print("\nFINAL RESULTS")

for row in rows:
    print(row)

print("\nLAB 03 EXPERIMENT COMPLETED SUCCESSFULLY")
print("Results saved to:", RESULTS)
