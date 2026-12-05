r"""Run from the existing ML repository root: .\.venv\Scripts\python.exe path\run_lab07.py"""
import argparse, copy, csv, json, os, platform, random, shutil, statistics, sys, tempfile, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import torchvision
from torchvision.datasets import FashionMNIST
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEED = 42
LEVELS = [0, .25, .5, .75, .9, .95]
STRUCTURED = [.10, .25, .50]

class CNN(nn.Module):
    def __init__(self, c1=32, c2=64, hidden=320):
        super().__init__()
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.fc1 = nn.Linear(c2 * 49, hidden)
        self.fc2 = nn.Linear(hidden, 10)
        self.shape = (c1,c2,hidden)
    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        return self.fc2(F.relu(self.fc1(x.flatten(1))))

def seed(n=SEED):
    random.seed(n); np.random.seed(n); torch.manual_seed(n)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(n)

def weights(model):
    return [(n,p) for n,p in model.named_parameters() if n.endswith('weight')]

def masks_for(model, fraction, global_mode):
    pairs = weights(model)
    def mask(flat):
        n = round(fraction * flat.numel())
        m = torch.ones_like(flat)
        if n: m[torch.argsort(flat.abs(), stable=True)[:n]] = 0
        return m
    if global_mode:
        m = mask(torch.cat([p.detach().flatten() for _,p in pairs]))
        return {name: part.reshape_as(p) for (name,p),part in zip(pairs,m.split([p.numel() for _,p in pairs]))}
    return {name:mask(p.detach().flatten()).reshape_as(p) for name,p in pairs}

@torch.no_grad()
def enforce(model, masks):
    for name,p in model.named_parameters():
        if name in masks: p.mul_(masks[name])

@torch.no_grad()
def structured_model(base, fraction):
    c1,c2,h = base.shape
    k1,k2 = max(1,round(c1*(1-fraction))),max(1,round(c2*(1-fraction)))
    i1 = base.conv1.weight.flatten(1).norm(dim=1).topk(k1).indices.sort().values
    i2 = base.conv2.weight.flatten(1).norm(dim=1).topk(k2).indices.sort().values
    small = CNN(k1,k2,h).to(base.conv1.weight.device)
    small.conv1.weight.copy_(base.conv1.weight[i1]); small.conv1.bias.copy_(base.conv1.bias[i1])
    small.conv2.weight.copy_(base.conv2.weight[i2][:,i1]); small.conv2.bias.copy_(base.conv2.bias[i2])
    indices = (i2[:,None]*49 + torch.arange(49,device=i2.device)).flatten()
    small.fc1.weight.copy_(base.fc1.weight[:,indices]); small.fc1.bias.copy_(base.fc1.bias)
    small.fc2.load_state_dict(base.fc2.state_dict())
    return small

def accuracy(model, x, y, batch=512):
    model.eval(); correct=0
    with torch.inference_mode():
        for a,b in zip(x.split(batch),y.split(batch)):
            correct += (model(a).argmax(1)==b).sum().item()
    return 100*correct/len(y)

def train(model, x, y, epochs, batch, lr, label, masks=None, teacher=None):
    seed(); model.train()
    if teacher is not None: teacher.eval()
    opt=torch.optim.Adam(model.parameters(),lr=lr)
    if masks is not None: enforce(model,masks)
    for epoch in range(epochs):
        model.train(); total=0.0
        order=torch.randperm(len(y),device=y.device)
        for ids in order.split(batch):
            a,b=x[ids],y[ids]
            opt.zero_grad(set_to_none=True)
            logits=model(a); loss=F.cross_entropy(logits,b)
            if teacher is not None:
                with torch.no_grad(): tlog=F.log_softmax(teacher(a)/4,dim=1)
                slog=F.log_softmax(logits/4,dim=1)
                # Manual specifies KL(student || teacher); use that direction explicitly.
                kl=(slog.exp()*(slog-tlog)).sum(dim=1).mean()
                loss=.5*loss+.5*16*kl
            loss.backward()
            if masks is not None:
                for name,p in model.named_parameters():
                    if name in masks: p.grad.mul_(masks[name])
            opt.step()
            if masks is not None: enforce(model,masks)
            total+=loss.detach().item()*len(ids)
        print(f'{label}: epoch {epoch+1}/{epochs}, loss={total/len(y):.4f}',flush=True)
    if masks is not None:
        for name,p in model.named_parameters():
            if name in masks: assert torch.count_nonzero(p.detach()*(1-masks[name])).item()==0
    return model

def serialized_bytes(obj):
    with tempfile.TemporaryFile() as f:
        torch.save(obj,f); f.flush(); return f.seek(0,os.SEEK_END)

def sparse_state(state):
    # Custom flattened COO representation with int32 indices, float32 values, and shapes.
    result={}
    for name,t in state.items():
        if name.endswith('weight'):
            f=t.flatten(); ix=f.nonzero().flatten()
            result[name]={'shape':tuple(t.shape),'indices':ix.to(torch.int32),'values':f[ix]}
        else: result[name]=t
    return result

def latency(model):
    x=torch.zeros(1,1,28,28); model.eval(); times=[]
    with torch.inference_mode():
        for _ in range(10): model(x)
        for _ in range(100):
            start=time.perf_counter_ns(); model(x); times.append((time.perf_counter_ns()-start)/1e6)
    return statistics.median(times)

def macs(model):
    a,b,h=model.shape
    return 28*28*a*9 + 14*14*a*b*9 + 49*b*h + h*10

def measure(model, name, family, target, base_weights, x,y):
    acc=accuracy(model,x,y)
    cpu=copy.deepcopy(model).cpu().eval(); state=cpu.state_dict()
    n=sum(p.numel() for p in cpu.parameters())
    nw=sum(p.numel() for _,p in weights(cpu)); nz=sum(torch.count_nonzero(p).item() for _,p in weights(cpu))
    row=dict(model=name,family=family,target=target,accuracy_pct=round(acc,4),parameters=n,
             weight_zeros_pct=round(100*(1-nz/nw),4),weight_reduction_pct=round(100*(1-nw/base_weights),4),
             dense_bytes=serialized_bytes(state),sparse_bytes=serialized_bytes(sparse_state(state)),
             cpu_latency_ms=round(latency(cpu),6),dense_macs=macs(cpu))
    print(json.dumps(row),flush=True)
    return row

def save_model(model,path):
    torch.save({'architecture':model.shape,'state_dict':copy.deepcopy(model).cpu().state_dict()},path)

def write_csv(path, rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def plots(rows,out):
    fig,ax=plt.subplots(figsize=(7,4.5))
    for family in ['global','layerwise','structured']:
        rs=[r for r in rows if r['family']==family]
        if family=='structured': rs=[rows[0]]+rs
        ax.plot([100*r['target'] for r in rs],[r['accuracy_pct'] for r in rs],marker='o',label=family)
    ax.set(xlabel='Target pruning (%) (weights or convolution filters)',ylabel='Test accuracy (%)');ax.grid(alpha=.3);ax.legend();fig.tight_layout();fig.savefig(out/'sparsity_accuracy.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4.5))
    for family in ['global','layerwise','structured','student','baseline']:
        rs=[r for r in rows if r['family']==family]
        ax.scatter([r['cpu_latency_ms'] for r in rs],[r['accuracy_pct'] for r in rs],label=family)
    ax.set(xlabel='Median single-image CPU latency (ms)',ylabel='Test accuracy (%)');ax.legend();ax.grid(alpha=.3);fig.tight_layout();fig.savefig(out/'accuracy_latency.png',dpi=150);plt.close(fig)
    rs=[rows[0]]+[r for r in rows if r['family']=='global']
    fig,ax=plt.subplots(figsize=(7,4.5)); pos=np.arange(len(rs));
    ax.bar(pos-.19,[r['dense_bytes']/1e6 for r in rs],.38,label='Dense');ax.bar(pos+.19,[r['sparse_bytes']/1e6 for r in rs],.38,label='Sparse COO')
    ax.set_xticks(pos,[r['model'] for r in rs],rotation=35,ha='right');ax.set_ylabel('Serialized size (MB)');ax.legend();fig.tight_layout();fig.savefig(out/'storage_comparison.png',dpi=150);plt.close(fig)

def report(rows,lab,device,args):
    b=rows[0]; plain=next(r for r in rows if r['model']=='student_plain'); kd=next(r for r in rows if r['model']=='student_distilled')
    best_struct=min((r for r in rows if r['family']=='structured'),key=lambda r:r['cpu_latency_ms'])
    g95=next(r for r in rows if r['model']=='global_95')
    lines=['# Lab 07: Compression: pruning and distillation','','## Goal','Compare unstructured magnitude pruning, physical filter pruning, and knowledge distillation on Fashion-MNIST.','','## Method',
           f'- Fashion-MNIST official 60,000 training / 10,000 test split; pixels scaled to [0,1]. Seed 42. Training device: {device}.',
           f'- Baseline CNN 32/64 convolution channels and 320 hidden units ({b["parameters"]:,} parameters); student CNN 16/32 channels and 64 hidden units ({plain["parameters"]:,} parameters). Adam, batch {args.batch}, baseline/student {args.epochs} epochs, pruning fine-tuning 3 epochs.',
           '- Each pruning experiment starts from the same trained baseline. Global and layer-wise magnitude masks cover Conv/Linear weights only; biases remain dense. Masks are enforced on gradients and parameters. Structured pruning physically removes Conv filters by L2 norm and transfers matching downstream weights; actual filter counts are rounded.',
           '- Both student models start with identical weights and batch order. Distillation uses T=4, alpha=0.5 and KL(student || teacher), following the written manual; teacher is frozen.',
           '- CPU latency: one thread, batch 1, 10 warmups and median of 100 timed forwards; no data transfer or preprocessing. Dense and custom sparse COO sizes measured using the same torch.save serialization (decimal MB). Dense MAC counts exclude biases, activations and pooling. No power meter used; energy is not measured.','','## Results','',
           '| Variant | Target % | Accuracy % | Parameters | Zero weights % | Weights removed % | Dense MB | Sparse MB | CPU ms | Dense MACs (M) |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f'| {r["model"]} | {100*r["target"]:.0f} | {r["accuracy_pct"]:.2f} | {r["parameters"]:,} | {r["weight_zeros_pct"]:.2f} | {r["weight_reduction_pct"]:.2f} | {r["dense_bytes"]/1e6:.3f} | {r["sparse_bytes"]/1e6:.3f} | {r["cpu_latency_ms"]:.4f} | {r["dense_macs"]/1e6:.3f} |')
    lines += ['','![Accuracy vs target sparsity](results/sparsity_accuracy.png)','','![Accuracy vs CPU latency](results/accuracy_latency.png)','','![Dense vs sparse storage](results/storage_comparison.png)','','### Chapter 9 efficiency pillars','','| Pillar | Evidence and implications |','|---|---|',
              '| Data | All variants use the same training/test split. Compression does not reduce dataset size; distillation adds teacher predictions during training. |',
              f'| Model | Baseline {b["parameters"]:,} parameters; student {kd["parameters"]:,}. Unstructured masks do not change tensor dimensions. Structured pruning physically removes channels. |',
              f'| Compute | Baseline {b["dense_macs"]/1e6:.3f} M dense MACs; distilled student {kd["dense_macs"]/1e6:.3f} M. CPU median baseline {b["cpu_latency_ms"]:.4f} ms vs student {kd["cpu_latency_ms"]:.4f} ms. |',
              '| Energy | Not directly measured. Reduced MACs and latency can suggest lower inference energy, but hardware power, memory traffic and training overhead matter. No measured joules are claimed. |',
              '', '### Latency and storage analysis',
              f'At 95% global pruning, dense storage is {g95["dense_bytes"]/1e6:.3f} MB and sparse storage is {g95["sparse_bytes"]/1e6:.3f} MB. Dense inference still performs the same shaped operations; ordinary CPU kernels do not skip arbitrary zero weights. Sparse index overhead can outweigh saved values at low sparsity. Physical filter removal changes tensor dimensions and dense MACs; measured speed also depends on kernel implementation and hardware.',
              '', '## Conclusions (rewrite these three observations in your own words before submission)',
              f'1. Global 95% pruning achieved {g95["accuracy_pct"]:.2f}% accuracy compared with {b["accuracy_pct"]:.2f}% for the baseline. Dense latency was {g95["cpu_latency_ms"]:.4f} vs {b["cpu_latency_ms"]:.4f} ms, despite the large number of zero weights.',
              f'2. The fastest measured structured variant was {best_struct["model"]} at {best_struct["cpu_latency_ms"]:.4f} ms and {best_struct["accuracy_pct"]:.2f}% accuracy; removing filters reduces actual dense operations, unlike masking.',
              f'3. Plain student accuracy was {plain["accuracy_pct"]:.2f}% and distilled student accuracy was {kd["accuracy_pct"]:.2f}% (difference {kd["accuracy_pct"]-plain["accuracy_pct"]:+.2f} percentage points). Their architecture and inference compute are identical; distillation adds training overhead.', '']
    (lab/'report.md').write_text('\n'.join(lines),encoding='utf-8')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=Path.cwd());parser.add_argument('--epochs',type=int,default=10);parser.add_argument('--batch',type=int,default=256);parser.add_argument('--device',choices=['auto','cuda','cpu'],default='auto');args=parser.parse_args()
    root=args.root.resolve();lab=root/'lab07';src=lab/'src';out=lab/'results';src.mkdir(parents=True,exist_ok=True);out.mkdir(parents=True,exist_ok=True)
    dest=src/'run_lab07.py'; original=Path(__file__).resolve()
    if original!=dest.resolve(): shutil.copy2(original,dest)
    seed();torch.set_num_threads(1)
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable in this Python environment. Use the GPU-enabled environment from Lab 06.')
    if device.type=='cpu': print('WARNING: CUDA unavailable or CPU requested; full training will be much slower.',flush=True)
    versions={'Python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'torch':torch.__version__,'torchvision':torchvision.__version__,'matplotlib':matplotlib.__version__,'training_device':str(device),'cuda_version':str(torch.version.cuda),'gpu':torch.cuda.get_device_name(0) if device.type=='cuda' else 'none','CPU_threads':torch.get_num_threads()}
    info='\n'.join(f'{k}: {v}' for k,v in versions.items());print(info,flush=True);(out/'versions.txt').write_text(info+'\n',encoding='utf-8')
    if sys.version_info[:3]!=(3,11,8):print('WARNING: Manual specifies Python 3.11.8; actual version is recorded.',flush=True)
    FashionMNIST.mirrors=list(FashionMNIST.mirrors)+['https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/']
    tr=FashionMNIST(root=str(root/'data'),train=True,download=True);te=FashionMNIST(root=str(root/'data'),train=False,download=True)
    x=tr.data.unsqueeze(1).to(device=device,dtype=torch.float32)/255;y=tr.targets.to(device)
    tx=te.data.unsqueeze(1).to(device=device,dtype=torch.float32)/255;ty=te.targets.to(device)
    rows=[]; base=CNN().to(device);nw=sum(p.numel() for _,p in weights(base));
    def add(model,name,family,target):
        rows.append(measure(model,name,family,target,nw,tx,ty));write_csv(out/'metrics.csv',rows)
    train(base,x,y,args.epochs,args.batch,.001,'baseline');add(base,'baseline','baseline',0);save_model(base,out/'baseline.pt')
    for family in ['global','layerwise']:
        for level in LEVELS:
            name=f'{family}_{round(level*100)}';model=copy.deepcopy(base);m=masks_for(model,level,family=='global')
            train(model,x,y,3,args.batch,.0003,name,masks=m);add(model,name,family,level)
            if family=='global' and level==.75:save_model(model,out/'pruned_global75.pt')
            if family=='global' and level==.95:
                state=copy.deepcopy(model).cpu().state_dict()
                with (out/'global95_sparse.pt').open('wb') as f:torch.save(sparse_state(state),f)
                with (out/'global95_dense.pt').open('wb') as f:torch.save(state,f)
            del model,m
    for level in STRUCTURED:
        name=f'structured_{round(level*100)}';model=structured_model(base,level);train(model,x,y,3,args.batch,.0003,name);add(model,name,'structured',level)
        if level==.5:save_model(model,out/'pruned_structured50.pt')
        del model
    seed();initial=CNN(16,32,64).to(device)
    for name,teacher in [('student_plain',None),('student_distilled',base)]:
        model=copy.deepcopy(initial);train(model,x,y,args.epochs,args.batch,.001,name,teacher=teacher);add(model,name,'student',0);save_model(model,out/(name+'.pt'));del model
    plots(rows,out);report(rows,lab,device,args)
    (out/'metrics.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    print(f'\nLAB 07 COMPLETE: {len(rows)} variants. Report: {lab / "report.md"}',flush=True)
    print('Review the report and rewrite conclusions before committing. No automatic git commit or push.',flush=True)

if __name__=='__main__':main()
