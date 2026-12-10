"""Run from E:\\ML-Labs with its existing Python environment. Baseline milestone only."""
import argparse
import csv
import hashlib
import json
import platform
import random
import shutil
import statistics
import sys
import time
from pathlib import Path

PIPELINE = '''"""Fashion-MNIST data pipeline adapted from the Lab 04 quality workflow."""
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
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--train', action='store_true', help='Train from scratch instead of reusing a compatible earlier checkpoint')
    args = parser.parse_args()
    root = args.root.resolve()
    if not (root/'lab06'/'project_proposal.md').is_file():
        raise SystemExit('Run from E:\\ML-Labs (repository root).')
    project = root/'project'; src = project/'src'; out = project/'results'
    src.mkdir(parents=True, exist_ok=True); out.mkdir(exist_ok=True)
    destination = src/'run_project.py'
    if Path(__file__).resolve() != destination.resolve(): shutil.copy2(__file__, destination)
    (src/'data_pipeline.py').write_text(PIPELINE, encoding='utf-8')
    sys.path.insert(0,str(src))
    from data_pipeline import load_data, preprocess, CLASSES, MEAN, STD, SEED
    import numpy as np
    import torch
    import torchvision
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
    class CNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Flatten(),nn.Linear(32*7*7,10))
        def forward(self,x): return self.net(x)
    print('Validating dataset and reproducing seed-42 split...',flush=True)
    sets, quality = load_data(root,out)
    model = CNN()
    # Match exact parameter shapes; accept either a direct state dict or a named checkpoint field.
    def extract(obj):
        if not isinstance(obj,dict): return None
        expected=model.state_dict()
        for candidate in [obj]+[obj.get(k) for k in ('model_state_dict','state_dict','model_state','model','weights')]:
            if not isinstance(candidate,dict): continue
            tensors={k.removeprefix('module.'):v for k,v in candidate.items() if isinstance(k,str) and isinstance(v,torch.Tensor)}
            if all(k in tensors and tensors[k].shape==v.shape for k,v in expected.items()): return {k:tensors[k] for k in expected}
            # Architecture has three unique weight shapes. Bias must share the same layer prefix.
            mapping={}
            for k,v in expected.items():
                if not k.endswith('.weight'): continue
                matches=[a for a,b in tensors.items() if a.endswith('.weight') and b.shape==v.shape]
                if len(matches)!=1: break
                a=matches[0]; oldbias=a[:-6]+'bias'; newbias=k[:-6]+'bias'
                if oldbias not in tensors or tensors[oldbias].shape!=expected[newbias].shape: break
                mapping[k]=tensors[a]; mapping[newbias]=tensors[oldbias]
            if set(mapping)==set(expected): return mapping
        return None
    provenance=None
    # Prefer the original Lab 03 checkpoint (fixed architecture/seed, not selected on test accuracy).
    candidates=[root/'lab03/results/cnn_checkpoint.pt',root/'lab06/results/runs/batch_128/checkpoint.pt']
    if not args.train:
        for p in candidates:
            if not p.is_file(): continue
            try:
                state=extract(torch.load(p,map_location='cpu',weights_only=True))
                if state is None: raise ValueError('No matching CNN state dictionary')
                model.load_state_dict(state,strict=True)
                provenance={'method':'reused_trained_checkpoint','source':p.relative_to(root).as_posix(),'source_sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
                print('Reusing',provenance['source'],flush=True); break
            except Exception as exc: print('Could not reuse',p.name,':',exc,flush=True)
    if provenance is None:
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print('Training fresh Lab 03 CNN on',device,flush=True)
        model=CNN().to(device); opt=torch.optim.Adam(model.parameters(),lr=0.001)
        x,y=sets['train']; loader=DataLoader(TensorDataset(x,y),batch_size=128,shuffle=True,generator=torch.Generator().manual_seed(SEED),num_workers=0)
        for epoch in range(5):
            model.train(); total=0.
            for raw, target in loader:
                opt.zero_grad(); loss=nn.functional.cross_entropy(model(preprocess(raw).to(device)),target.to(device)); loss.backward(); opt.step(); total+=loss.item()*len(target)
            print(f'Epoch {epoch+1}/5 loss={total/len(y):.4f}',flush=True)
        model=model.cpu(); provenance={'method':'fresh_training','device':str(device),'epochs':5,'batch_size':128,'optimizer':'Adam','lr':0.001}
    model.eval()
    checkpoint=out/'baseline.pt'; torch.save(model.state_dict(),checkpoint)
    @torch.inference_mode()
    def evaluate(split):
        x,y=sets[split]; predictions=[]; total=0.
        for xb,yb in zip(x.split(128),y.split(128)):
            logits=model(preprocess(xb)); total+=nn.functional.cross_entropy(logits,yb,reduction='sum').item(); predictions.append(logits.argmax(1))
        pred=torch.cat(predictions); return {'accuracy':float((pred==y).sum().item()/len(y)), 'loss':total/len(y), 'count':len(y)},pred
    val,_=evaluate('validation'); test,pred=evaluate('test')
    x,y=sets['test']; mistakes=torch.where(pred!=y)[0]
    with (out/'failure_cases.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['test_index','true_label','predicted_label']); w.writerows((int(i),CLASSES[int(y[i])],CLASSES[int(pred[i])]) for i in mistakes[:50])
    # End-to-end from one in-memory uint8 image: preprocessing, forward and decoded class.
    @torch.inference_mode()
    def predict(raw): return int(model(preprocess(raw)).argmax(1).item())
    predict(x[:1]); times=[]
    for i in range(100):
        raw=x[i:i+1]; start=time.perf_counter_ns(); predict(raw); times.append((time.perf_counter_ns()-start)/1e6)
    latency=statistics.median(times); size=checkpoint.stat().st_size
    env={'python':sys.version,'platform':platform.platform(),'cpu':platform.processor(),'torch':torch.__version__,'torchvision':torchvision.__version__,'numpy':np.__version__,'cpu_threads':torch.get_num_threads()}
    metrics={'model':'Lab 03 CNN FP32','parameters':sum(p.numel() for p in model.parameters()),'provenance':provenance,'seed':SEED,'validation':val,'test':test,'median_end_to_end_cpu_ms':latency,'serialized_model_bytes':size,'data_sha256':quality['processed_sha256'],'targets':{'accuracy_min':0.88,'latency_ms_max':50,'size_bytes_max':5000000},'checks':{'accuracy':test['accuracy']>=.88,'latency':latency<=50,'size':size<=5000000},'environment':env}
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8'); (out/'versions.txt').write_text('\n'.join(f'{k}: {v}' for k,v in env.items())+'\n',encoding='utf-8')
    (project/'config.yaml').write_text('seed: 42\ntrain_size: 55000\nvalidation_size: 5000\ntest_size: 10000\nnormalization_mean: 0.2860\nnormalization_std: 0.3530\nprocessed_sha256: '+quality['processed_sha256']+'\n',encoding='utf-8')
    def write(name,text):
        p=project/name
        if p.exists(): p=project/(p.stem+'.generated'+p.suffix)
        p.write_text(text,encoding='utf-8')
    write('README.md',f'''# Fashion image classification — individual project\n\nLab 08 baseline milestone, based on `lab06/project_proposal.md`. Instructor approval remains pending unless separately confirmed.\n\n## Reproduce\nFrom the repository root run `.venv/Scripts/python.exe project/src/run_project.py`. Add `--train` to train fresh weights. Run `project/src/data_pipeline.py` separately to reproduce the data validation and hash.\n\n## Baseline\n- Source: {provenance.get('source','fresh project training')}.\n- Test accuracy: {test['accuracy']:.2%}.\n- CPU median single-image latency: {latency:.4f} ms (in-memory preprocessing, forward and label decoding; excludes disk I/O).\n- Serialized FP32 state dictionary: {size:,} bytes.\n\nSee `results/metrics.json`, `results/data_validation.json` and `results/failure_cases.csv`. INT8 optimization and deployment selection remain future project work. The baseline was not selected using these test measurements.\n''')
    write('data_card.md','''# Data card — Fashion-MNIST\n\nSource: Zalando Research, https://github.com/zalandoresearch/fashion-mnist (MIT license). 70,000 labeled 28×28 grayscale images in ten clothing categories, official 60,000/10,000 split; 55,000/5,000 training/validation partition with seed 42. Inputs are scaled by 255 then normalized by mean 0.2860 and standard deviation 0.3530, matching Lab 03. No fitted transformations use test data.\n\nThe pipeline checks pixel format/range, labels, missing/nonfinite values, class counts and split-index disjointness. It does not claim to verify subjective label correctness or deduplicate identical images across splits. Processed data and split indices are reproducible; hash and counts are recorded in results/data_validation.json. Raw data stays in the root data directory.\n\nLimitations: curated grayscale product images do not represent real retail photos, lighting, backgrounds, people or all clothing styles. No personal identifiers are expected; do not extend to identifying customers.\n''')
    write('model_card.md',f'''# Model card — FP32 baseline\n\nLab 03 architecture: Conv(1,16), ReLU, pool, Conv(16,32), ReLU, pool, flatten, Linear(1568,10). 20,490 parameters. Intended for classifying curated Fashion-MNIST clothing images, not unrestricted real-world photos.\n\nTraining provenance: {json.dumps(provenance)}.\n\nValidation accuracy {val['accuracy']:.2%}; official test accuracy {test['accuracy']:.2%}. Single-image median CPU latency {latency:.4f} ms; serialized weights {size:,} bytes. Targets: accuracy >=88%, latency <=50 ms, size <=5 MB. Results: {metrics['checks']}.\n\nFailure cases: see results/failure_cases.csv (first 50 misclassifications, if available). Real-device performance and generalization to real retail photos are unverified. Quantization and model selection are not part of this baseline milestone.\n''')
    print(json.dumps(metrics,indent=2),flush=True)
    print('PROJECT BASELINE MILESTONE COMPLETE. Review project files and commit separately.',flush=True)

if __name__=='__main__': main()
