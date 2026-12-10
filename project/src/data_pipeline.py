"""Fashion-MNIST data pipeline adapted from the Lab 04 quality workflow."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torchvision.datasets import FashionMNIST

SEED = 42
MEAN, STD = 0.2860, 0.3530
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

def preprocess(raw):
    return (raw.unsqueeze(1).float().div(255) - MEAN) / STD

def load_data(root, out):
    FashionMNIST.mirrors = list(FashionMNIST.mirrors) + ["https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"]
    train = FashionMNIST(str(root / "data"), train=True, download=True)
    test = FashionMNIST(str(root / "data"), train=False, download=True)
    validation = {}
    for name, ds, expected in [("official_train", train, 60000), ("official_test", test, 10000)]:
        x, y = ds.data, ds.targets
        checks = {"shape": list(x.shape), "dtype": str(x.dtype), "label_shape": list(y.shape),
                  "pixel_min": int(x.min()), "pixel_max": int(x.max()),
                  "class_counts": torch.bincount(y, minlength=10).tolist(),
                  "missing_or_nonfinite": int((~torch.isfinite(x)).sum() + (~torch.isfinite(y)).sum())}
        if x.shape != (expected,28,28) or x.dtype != torch.uint8 or y.shape != (expected,) or y.dtype != torch.int64 or int(y.min()) < 0 or int(y.max()) > 9 or checks["missing_or_nonfinite"]:
            raise ValueError(f"Invalid dataset: {name}: {checks}")
        validation[name] = checks
    ix = torch.randperm(60000, generator=torch.Generator().manual_seed(SEED))
    ti, vi = ix[:55000], ix[55000:]
    assert len(set(ti.tolist()) & set(vi.tolist())) == 0
    np.savez(out / "split_indices.npz", train=ti.numpy(), validation=vi.numpy())
    sets = {"train": (train.data[ti], train.targets[ti]), "validation": (train.data[vi], train.targets[vi]), "test": (test.data, test.targets)}
    h = hashlib.sha256()
    for name, (x, y) in sets.items():
        h.update(name.encode()); h.update(preprocess(x).numpy().astype("<f4",copy=False).tobytes()); h.update(y.numpy().astype("<i8",copy=False).tobytes())
        validation[name+"_split"] = {"count": len(y), "class_counts": torch.bincount(y, minlength=10).tolist()}
    validation["processed_sha256"] = h.hexdigest()
    validation["split_index_overlap"] = 0
    validation["notes"] = "Official test kept separate. No rows deleted; no label relabeling or cross-split duplicate-image audit performed. Fixed Lab 03 normalization, no fitting on test data."
    (out / "data_validation.json").write_text(json.dumps(validation,indent=2),encoding="utf-8")
    return sets, validation

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    out = root / "project" / "results"; out.mkdir(parents=True,exist_ok=True)
    _, report = load_data(root, out)
    print(json.dumps(report,indent=2))
