"""Lab 06 reproducible training pipeline. Run from the wrapper or with --config."""
import argparse
import copy
import csv
import importlib.metadata as md
import json
import os
import platform
import random
import threading
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
OUT = LAB / 'results'


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(1,16,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                 nn.Conv2d(16,32,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                 nn.Flatten(), nn.Linear(32*7*7,10))
    def forward(self, x): return self.net(x)


def sync(device):
    if device.type == 'cuda': torch.cuda.synchronize(device)


def loader(ds, batch, workers, seed, shuffle=True, persistent=False, pin=False):
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=workers,
                      generator=torch.Generator().manual_seed(seed),
                      persistent_workers=persistent and workers > 0, pin_memory=pin)


def csv_save(name, rows):
    path = OUT / name
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return path


class MemoryMeter:
    """Peak sampled aggregate RSS (main process + worker processes), MiB."""
    def __init__(self):
        import psutil
        self.process = psutil.Process(); self.peak = 0; self.stop = threading.Event()
    def sample(self):
        import psutil
        try:
            total = self.process.memory_info().rss
            for child in self.process.children(recursive=True):
                try: total += child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied): pass
            self.peak = max(self.peak, total / 2**20)
        except (psutil.NoSuchProcess, psutil.AccessDenied): pass
    def loop(self):
        while not self.stop.wait(.05): self.sample()
    def __enter__(self):
        self.sample(); self.thread = threading.Thread(target=self.loop, daemon=True); self.thread.start(); return self
    def __exit__(self, *exc):
        self.stop.set(); self.thread.join(); self.sample()


def build(cfg, device):
    model = CNN().to(device)
    if cfg['optimizer'] == 'SGD':
        opt = torch.optim.SGD(model.parameters(), lr=cfg['sgd_lr'], momentum=cfg['momentum'])
    else: opt = torch.optim.Adam(model.parameters(), lr=cfg['adam_lr'])
    sched = {'StepLR': lambda: torch.optim.lr_scheduler.StepLR(opt, step_size=cfg['step_size'], gamma=cfg['gamma']),
             'CosineAnnealingLR': lambda: torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg['epochs']),
             'ReduceLROnPlateau': lambda: torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=cfg['gamma'], patience=cfg['patience'])}
    return model, opt, sched[cfg['scheduler']]() if cfg['scheduler'] != 'none' else None


@torch.no_grad()
def evaluate(model, ds, device):
    model.eval(); correct = total = 0; loss = 0.
    for x,y in loader(ds, 256, 0, 42, False, pin=device.type=='cuda'):
        x,y = x.to(device),y.to(device); pred = model(x)
        loss += nn.functional.cross_entropy(pred,y,reduction='sum').item()
        correct += (pred.argmax(1)==y).sum().item(); total += len(y)
    return loss/total, correct/total


def epoch(model, opt, dl, device, accum=1, profile=False):
    from contextlib import nullcontext
    scope = torch.profiler.record_function if profile else lambda _: nullcontext()
    model.train(); opt.zero_grad(set_to_none=True)
    total = group_n = 0; loss_total = torch.zeros((),device=device)
    sync(device); start = time.perf_counter()
    with scope('lab06/data_loading'):
        it = iter(dl)
    for step in range(len(dl)):
        with scope('lab06/data_loading'):
            x,y = next(it); x,y = x.to(device),y.to(device)
            if profile: sync(device)
        with scope('lab06/forward'):
            pred = model(x); loss = nn.functional.cross_entropy(pred,y,reduction='sum')
            if profile: sync(device)
        with scope('lab06/backward'):
            loss.backward()
            if profile: sync(device)
        group_n += len(y); total += len(y); loss_total += loss.detach()
        if (step+1)%accum==0 or step+1==len(dl):
            with scope('lab06/optimizer'):
                for p in model.parameters():
                    if p.grad is not None: p.grad.div_(group_n)
                opt.step(); opt.zero_grad(set_to_none=True); group_n=0
                if profile: sync(device)
    sync(device); elapsed = time.perf_counter()-start
    return loss_total.item()/total, total/elapsed


def warmup(model, ds, cfg, device):
    # Separate model, so timing warm-up cannot change the measured initial weights.
    warm = copy.deepcopy(model); warm.train()
    x,y = next(iter(loader(ds,cfg['batch_size'],0,cfg['seed'])))
    nn.functional.cross_entropy(warm(x.to(device)),y.to(device)).backward(); sync(device)
    del warm,x,y


def save_ckpt(path, model,opt,sched,history,cfg):
    torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),
                'scheduler':sched.state_dict() if sched else None,'history':history,'config':cfg,
                'epoch':len(history),'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),
                'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},path)


def train(name,cfg,train_ds,val_ds,device,stop=None,resume=None,run_id=None):
    import mlflow
    import yaml
    print(f'\n=== {name} ===',flush=True)
    seed_all(cfg['seed']); model,opt,sched=build(cfg,device); history=[]
    folder=OUT/'runs'/name; folder.mkdir(parents=True,exist_ok=True)
    checkpoint=folder/'checkpoint.pt'
    if resume:
        # Only load locally generated trusted checkpoints.
        state=torch.load(resume,map_location='cpu',weights_only=False)
        assert state['config']==cfg, 'Checkpoint configuration mismatch'
        model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer'])
        if sched: sched.load_state_dict(state['scheduler'])
        history=state['history']; random.setstate(state['python_rng']); np.random.set_state(state['numpy_rng']); torch.set_rng_state(state['torch_rng'])
        if state['cuda_rng'] is not None and device.type=='cuda': torch.cuda.set_rng_state_all(state['cuda_rng'])
    else: warmup(model,train_ds,cfg,device)
    (folder/'config.yaml').write_text(yaml.safe_dump(cfg),encoding='utf-8')
    with mlflow.start_run(run_name=name if not run_id else None,run_id=run_id) as run:
        rid=run.info.run_id
        if not resume: mlflow.log_params({**cfg,'model':'Lab03 CNN','device':str(device),'train_samples':len(train_ds)})
        for e in range(len(history)+1,(stop or cfg['epochs'])+1):
            # The epoch-specific generator ensures identical sample order after restart.
            dl=loader(train_ds,cfg['batch_size'],cfg['num_workers'],cfg['seed']+e,pin=device.type=='cuda')
            if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
            with MemoryMeter() as mem:
                lr=opt.param_groups[0]['lr']
                loss,throughput=epoch(model,opt,dl,device,cfg['accumulation'])
            gpu=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else 0.
            vl,acc=evaluate(model,val_ds,device)
            if sched:
                if cfg['scheduler']=='ReduceLROnPlateau': sched.step(vl)
                else: sched.step()
            row=dict(epoch=e,train_loss=loss,val_loss=vl,val_accuracy=acc,learning_rate=lr,
                     samples_per_second=throughput,peak_rss_mib=mem.peak,peak_cuda_allocated_mib=gpu)
            history.append(row); mlflow.log_metrics({k:v for k,v in row.items() if k!='epoch'},step=e)
            save_ckpt(checkpoint,model,opt,sched,history,cfg)
            print(f'  epoch {e}: val_accuracy={acc:.4f}, loss={loss:.4f}, samples/s={throughput:.1f}',flush=True)
        p=folder/'history.csv'
        with p.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(history[0])); w.writeheader(); w.writerows(history)
        mlflow.log_artifacts(str(folder))
    return history,checkpoint,rid


def profiling(cfg,ds,device):
    import mlflow
    seed_all(cfg['seed']); model,opt,_=build(cfg,device); warmup(model,ds,cfg,device)
    dl=loader(ds,cfg['batch_size'],0,cfg['seed']+1,pin=device.type=='cuda')
    print('\n=== Profile one full training epoch ===',flush=True)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        epoch(model,opt,dl,device,profile=True)
    events={e.key:e.cpu_time_total/1000 for e in prof.key_averages() if e.key.startswith('lab06/')}
    names=['data_loading','forward','backward','optimizer']; total=sum(events['lab06/'+n] for n in names)
    rows=[dict(stage=n,time_ms=events['lab06/'+n],share_pct=100*events['lab06/'+n]/total) for n in names]
    path=csv_save('profile_breakdown.csv',rows)
    (OUT/'profiler_table.txt').write_text(prof.key_averages().table(sort_by='self_cpu_time_total',row_limit=30),encoding='utf-8')
    with mlflow.start_run(run_name='profile_one_epoch'):
        mlflow.log_params(cfg); mlflow.log_metrics({r['stage']+'_pct':r['share_pct'] for r in rows}); mlflow.log_artifact(str(path)); mlflow.log_artifact(str(OUT/'profiler_table.txt'))
    return rows


def worker_study(cfg,ds,device):
    import mlflow
    rows=[]
    for n in cfg['worker_values']:
        print(f'\n=== Worker benchmark: {n} ===',flush=True)
        seed_all(cfg['seed']); model,opt,_=build(cfg,device)
        dl=loader(ds,cfg['batch_size'],n,cfg['seed'],persistent=True,pin=device.type=='cuda')
        it=iter(dl); repeats=[]; wait=[]; comp=[]; raw=[]
        for repeat in range(6):
            data_time=compute_time=0.; count=0
            for _ in range(cfg['worker_batches_per_repeat']):
                sync(device); t=time.perf_counter(); x,y=next(it); x,y=x.to(device),y.to(device); sync(device)
                data_time+=time.perf_counter()-t; t=time.perf_counter()
                opt.zero_grad(set_to_none=True); nn.functional.cross_entropy(model(x),y).backward(); opt.step(); sync(device)
                compute_time+=time.perf_counter()-t; count+=len(y)
            if repeat:
                rate=count/(data_time+compute_time); share=100*data_time/(data_time+compute_time)
                repeats.append(rate); wait.append(share); comp.append(100-share)
                raw.append(dict(num_workers=n,repeat=repeat,samples_per_second=rate,data_share_pct=share,compute_share_pct=100-share))
        row=dict(num_workers=n,median_samples_per_second=float(np.median(repeats)),median_data_share_pct=float(np.median(wait)),median_compute_share_pct=float(np.median(comp)))
        rows.append(row); csv_save(f'workers_{n}_repeats.csv',raw)
        with mlflow.start_run(run_name=f'workers_{n}'):
            mlflow.log_params({**cfg,'num_workers':n}); mlflow.log_metrics({k:v for k,v in row.items() if k!='num_workers'}); mlflow.log_artifact(str(OUT/f'workers_{n}_repeats.csv'))
        del it,dl,model,opt
    csv_save('worker_study.csv',rows); return rows


def summary_row(history):
    return dict(median_samples_per_second=float(np.median([r['samples_per_second'] for r in history])),
                peak_rss_mib=max(r['peak_rss_mib'] for r in history),peak_cuda_allocated_mib=max(r['peak_cuda_allocated_mib'] for r in history),final_val_accuracy=history[-1]['val_accuracy'],final_val_loss=history[-1]['val_loss'])


def markdown_table(rows):
    keys=list(rows[0]); fmt=lambda v: f'{v:.5g}' if isinstance(v,float) else str(v)
    return '| '+' | '.join(keys)+' |\n| '+' | '.join(['---']*len(keys))+' |\n'+'\n'.join('| '+' | '.join(fmt(r[k]) for k in keys)+' |' for r in rows)


def plots(profile,workers,batches,schedulers,accum_curves,resume_curves):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def finish(name,xlabel,ylabel):
        plt.xlabel(xlabel); plt.ylabel(ylabel); plt.tight_layout(); plt.savefig(OUT/name,dpi=150); plt.close()
    plt.bar([r['stage'] for r in profile],[r['share_pct'] for r in profile]); finish('profile_breakdown.png','Stage','Share of scoped time (%)')
    plt.plot([r['num_workers'] for r in workers],[r['median_samples_per_second'] for r in workers],marker='o'); finish('worker_study.png','Workers','Median samples/s')
    for k,y in [('median_samples_per_second','Median samples/s'),('peak_rss_mib','Peak process-tree RSS (MiB)'),('peak_cuda_allocated_mib','Peak CUDA allocated (MiB)'),('final_val_accuracy','Final validation accuracy')]:
        plt.plot([r['batch_size'] for r in batches],[r[k] for r in batches],marker='o'); finish('batch_'+k+'.png','Batch size',y)
    for key,label in [('val_accuracy','Validation accuracy'),('learning_rate','Learning rate')]:
        for name,h in schedulers.items(): plt.plot([r['epoch'] for r in h],[r[key] for r in h],label=name)
        plt.legend(fontsize=8); finish('scheduler_'+key+'.png','Epoch',label)
    for name,curves in [('accumulation',accum_curves),('resume',resume_curves)]:
        for key in ['val_accuracy','train_loss']:
            for label,h in curves.items(): plt.plot([r['epoch'] for r in h],[r[key] for r in h],marker='o',label=label)
            if name=='resume': plt.axvline(3,ls='--',color='gray')
            plt.legend(); finish(name+'_'+key+'.png','Epoch',key.replace('_',' '))


def versions():
    names=['numpy','pandas','scikit-learn','scipy','matplotlib','seaborn','torch','torchvision','torchinfo','thop','onnx','onnxruntime','mlflow','memory-profiler','psutil','codecarbon','fastapi','uvicorn','pytest','httpx','locust','requests','pyarrow','joblib','tqdm','PyYAML']
    lines=['Python: '+platform.python_version(),'Required Python: 3.11.8','Platform: '+platform.platform()]
    if platform.python_version()!='3.11.8': lines.append('WARNING: Python version differs from manual.')
    pins={}
    if (ROOT/'requirements.txt').exists():
        for line in (ROOT/'requirements.txt').read_text(encoding='utf-8-sig').splitlines():
            if '==' in line:
                k,v=line.split('==',1); pins[k.strip().lower()]=v.strip().split()[0]
    for n in names:
        try: v=md.version(n)
        except md.PackageNotFoundError: v='NOT INSTALLED'
        expected=pins.get(n.lower()); lines.append(f'{n}: {v}'+(f' (required {expected})' if expected and v!=expected else ''))
    text='\n'.join(lines)+'\n'; print(text); (OUT/'versions.txt').write_text(text,encoding='utf-8')


def main():
    import mlflow
    import yaml
    p=argparse.ArgumentParser(); p.add_argument('--config',default=str(LAB/'config.yaml')); args=p.parse_args()
    cfg=yaml.safe_load(Path(args.config).read_text(encoding='utf-8-sig')); OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(cfg['cpu_threads']); torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
    device=torch.device('cuda' if cfg['device']=='auto' and torch.cuda.is_available() else ('cpu' if cfg['device']=='auto' else cfg['device']))
    print('Training device:',device,flush=True); versions(); seed_all(cfg['seed'])
    best=ROOT/'lab03'/'results'/'best_model.txt'
    if best.exists() and best.read_text(encoding='utf-8-sig').strip().upper()!='CNN': raise RuntimeError('Lab 03 best model is not CNN; update architecture before running.')
    transform=transforms.Compose([transforms.ToTensor(),transforms.Normalize((.2860,),(.3530,))])
    full=datasets.FashionMNIST(root=str(ROOT/'data'),train=True,download=True,transform=transform)
    train_ds,val_ds=random_split(full,[55000,5000],generator=torch.Generator().manual_seed(cfg['seed']))
    test_ds=datasets.FashionMNIST(root=str(ROOT/'data'),train=False,download=True,transform=transform)
    mlflow.set_tracking_uri((OUT/'mlruns').resolve().as_uri()); mlflow.set_experiment('Lab06_Training_Pipelines')
    base={k:v for k,v in cfg.items() if k not in ['worker_values','batch_values','schedulers','optimizers','student_name','student_id']}
    profile=profiling(base,train_ds,device); workers=worker_study({**base,'worker_values':cfg['worker_values']},train_ds,device)
    batches=[]; histories={}; ckpts={}
    for b in cfg['batch_values']:
        h,c,_=train(f'batch_{b}',{**base,'batch_size':b},train_ds,val_ds,device)
        histories[b]=h; ckpts[b]=c; batches.append(dict(batch_size=b,**summary_row(h)))
    csv_save('batch_study.csv',batches)
    sched_rows=[]; sched_curves={}
    for opt in cfg['optimizers']:
        for sched in cfg['schedulers']:
            name=f'{opt}_{sched}'; h,_,_=train(name,{**base,'optimizer':opt,'scheduler':sched,'epochs':10},train_ds,val_ds,device)
            sched_curves[name]=h; sched_rows.append(dict(optimizer=opt,scheduler=sched,**summary_row(h)))
    csv_save('optimizer_scheduler_study.csv',sched_rows)
    accumulated,acc_ckpt,_=train('accumulate_64x4',{**base,'batch_size':64,'accumulation':4},train_ds,val_ds,device)
    acc_rows=[dict(epoch=a['epoch'],direct_256_val_accuracy=d['val_accuracy'],accumulated_val_accuracy=a['val_accuracy'],direct_train_loss=d['train_loss'],accumulated_train_loss=a['train_loss'],absolute_accuracy_gap=abs(d['val_accuracy']-a['val_accuracy'])) for d,a in zip(histories[256],accumulated)]
    csv_save('gradient_accumulation.csv',acc_rows)
    # Simulate interruption by returning from training and reconstructing all state from disk.
    print('\n=== Interrupt at epoch 3 and resume from disk ===',flush=True)
    resume_cfg={**base,'batch_size':128}; h,interrupted,rid=train('resume_128',resume_cfg,train_ds,val_ds,device,stop=3)
    snapshot=interrupted.parent/'interrupted_epoch3.pt'; import shutil; shutil.copy2(interrupted,snapshot)
    resumed,resume_ckpt,_=train('resume_128',resume_cfg,train_ds,val_ds,device,resume=snapshot,run_id=rid)
    resume_rows=[dict(epoch=r['epoch'],continuous_accuracy=d['val_accuracy'],resumed_accuracy=r['val_accuracy'],continuous_train_loss=d['train_loss'],resumed_train_loss=r['train_loss'],absolute_accuracy_gap=abs(r['val_accuracy']-d['val_accuracy'])) for d,r in zip(histories[128],resumed)]
    csv_save('checkpoint_resume.csv',resume_rows)
    state_a=torch.load(ckpts[128],map_location='cpu',weights_only=False)['model']; state_b=torch.load(resume_ckpt,map_location='cpu',weights_only=False)['model']
    param_diff=max((state_a[k]-state_b[k]).abs().max().item() for k in state_a)
    model=CNN().to(device); model.load_state_dict(state_a); test_loss,test_acc=evaluate(model,test_ds,device)
    acc_gap=acc_rows[-1]['absolute_accuracy_gap']; resume_gap=max(r['absolute_accuracy_gap'] for r in resume_rows)
    resume_loss_gap=max(abs(r['continuous_train_loss']-r['resumed_train_loss']) for r in resume_rows)
    checks=dict(baseline_test_accuracy=test_acc,baseline_test_loss=test_loss,accumulation_final_accuracy_gap=acc_gap,resume_max_accuracy_gap=resume_gap,resume_max_training_loss_gap=resume_loss_gap,resume_max_parameter_difference=param_diff,resume_curves_match=bool(resume_gap<=1e-4 and resume_loss_gap<=1e-4),accumulation_similar=bool(acc_gap<=.02))
    (OUT/'verification.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    plots(profile,workers,batches,sched_curves,{'direct batch 256':histories[256],'batch 64 x4':accumulated},{'continuous':histories[128],'resumed':resumed})
    proposal=f'''# Individual project proposal — Fashion image classification

**Student:** {cfg['student_name']}  
**Student ID:** {cfg['student_id']}  
**Approval:** Pending instructor approval

## Problem and dataset
Build a compact classifier for ten categories of grayscale clothing images for a resource-constrained retail or edge application. Use Fashion-MNIST (60,000 official training and 10,000 test images, 28×28 pixels); split the training set into 55,000 training and 5,000 validation examples using seed 42. The dataset is distributed under the MIT license. It represents curated grayscale fashion images and does not fully represent real-world photos, backgrounds, or all garments.

## Success criteria and deployment constraints
Target at least 88% accuracy on the held-out test set, median single-image end-to-end inference latency no greater than 50 ms on a documented CPU, and serialized model size no greater than 5 MB. Report accuracy, latency (one warm-up, then 100 repetitions), size in bytes, environment, and failure cases. Keep test data separate from model selection.

## Planned approach and optimization
Start with the Lab 03 CNN, compare an FP32 baseline with post-training INT8 quantization and, if useful, structured pruning. Evaluate accuracy loss, CPU latency and file size using identical preprocessing and data splits. Select the variant that meets all limits with the best accuracy; if none qualifies, document trade-offs and revise the model. Deliver a reproducible training pipeline, checkpoint, metrics, and deployment model.
'''
    (LAB/'project_proposal.md').write_text(proposal,encoding='utf-8')
    fastest=max(workers,key=lambda r:r['median_samples_per_second']); largest=max(profile,key=lambda r:r['share_pct']); best_batch=max(batches,key=lambda r:r['median_samples_per_second']); best_sched=max(sched_rows,key=lambda r:r['final_val_accuracy'])
    report=f'''# Lab 06: Training pipelines and project proposal

## Goal
Restructure the Lab 03 CNN into a reproducible training pipeline, examine its execution costs, compare training configurations and verify gradient accumulation and checkpoint recovery.

## Method
Fashion-MNIST: Lab 03 CNN (20,490 parameters), same normalization and 55,000/5,000 seeded train/validation split; separate official test set. Train from fresh weights for fair comparisons, rather than continuing the already-trained Lab 03 checkpoint. YAML controls the seed, device, batches, workers, optimizer and scheduler settings. Device: {device}; CPU threads: {cfg['cpu_threads']}. Adam LR {cfg['adam_lr']}; SGD LR {cfg['sgd_lr']}, momentum {cfg['momentum']}. Each run logs configuration, per-epoch metrics, history and checkpoint in local MLflow. The batch-size study reports median training throughput across five epochs after a separate one-batch warm-up. CPU memory is peak sampled aggregate process-tree RSS (includes runtime overhead and possibly shared pages); CUDA memory is peak allocated tensor memory, zero on CPU. Peak memory is measured during training, not validation. Accuracy in study tables is validation accuracy; held-out baseline test accuracy is {test_acc:.4f}.

Profiling uses one full training epoch with named CPU profiler scopes and explicit device synchronization for GPU work; data scope includes transfers. Shares are normalized to the four scoped stages, excluding unscoped bookkeeping; they describe synchronized wall time, not unsynchronized GPU kernel utilization. Worker benchmark uses six successive equal windows of {cfg['worker_batches_per_repeat']} batches on one loader: one warm-up and five measured windows; worker startup is excluded from timed windows. Loading and compute are synchronized to estimate the visible wait bottleneck. All other experiments use {base['num_workers']} workers.

## Results
### 1. Profiling
{markdown_table(profile)}

![Profile](results/profile_breakdown.png)

### 2. Worker study
{markdown_table(workers)}

![Workers](results/worker_study.png)

### 3. Batch size (five epochs each)
{markdown_table(batches)}

![Throughput](results/batch_median_samples_per_second.png)
![Memory](results/batch_peak_rss_mib.png)
![Accuracy](results/batch_final_val_accuracy.png)

### 4. Optimizer and schedule (ten epochs each)
{markdown_table(sched_rows)}

![Accuracy](results/scheduler_val_accuracy.png)
![LR](results/scheduler_learning_rate.png)

### 5. Gradient accumulation
Effective batch 256 vs physical batch 64 accumulated four times. Sum gradients are normalized by the actual group size, including a partial final group. Same seed and data order.

{markdown_table(acc_rows)}

Final absolute validation accuracy gap: {acc_gap:.6f}; within two percentage points: {checks['accumulation_similar']}.

![Accumulation](results/accumulation_val_accuracy.png)
![Loss](results/accumulation_train_loss.png)

### 6. Checkpoint resume
Training stops after epoch 3; a new model, optimizer and scheduler are reconstructed from a saved checkpoint containing epoch, history and RNG states. Training then continues to epoch 5 in the same MLflow run. Compare with the uninterrupted batch-128 run.

{markdown_table(resume_rows)}

Maximum accuracy gap: {resume_gap:.8g}; maximum training-loss gap: {resume_loss_gap:.8g}; maximum parameter difference: {param_diff:.8g}. Curves match within 1e-4 tolerance: {checks['resume_curves_match']}.

![Resume](results/resume_val_accuracy.png)
![Loss](results/resume_train_loss.png)

### 7. Tracking and proposal
MLflow runs: `results/mlruns/`. Configurations, histories and checkpoints: `results/runs/`. The project proposal is in `project_proposal.md` and still requires instructor approval. Environment and package versions: `results/versions.txt`.

## Three suggested conclusions — review and rewrite in your own words before committing
1. The largest profiled stage was {largest['stage']} ({largest['share_pct']:.2f}%). The highest measured worker throughput was with {fastest['num_workers']} workers ({fastest['median_samples_per_second']:.1f} samples/s); its median loading share was {fastest['median_data_share_pct']:.1f}%. The preferable setting depends on visible loading wait, compute and worker overhead on this machine.
2. Batch {best_batch['batch_size']} produced the highest median throughput ({best_batch['median_samples_per_second']:.1f} samples/s), while {best_sched['optimizer']} with {best_sched['scheduler']} achieved the highest validation accuracy among the ten-epoch optimizer/scheduler combinations ({best_sched['final_val_accuracy']:.4f}). Throughput, memory and accuracy should be considered together.
3. Accumulation changed final validation accuracy by {acc_gap:.5f}; the resumed run differed by at most {resume_gap:.5g} in validation accuracy and {resume_loss_gap:.5g} in training loss. These measured differences determine whether accumulation and checkpoint recovery meet the stated tolerances; see verification.json.
'''
    (LAB/'report.md').write_text(report,encoding='utf-8')
    with mlflow.start_run(run_name='lab06_summary'):
        mlflow.log_metrics({k:float(v) for k,v in checks.items()}); mlflow.log_artifact(str(LAB/'report.md')); mlflow.log_artifact(str(LAB/'project_proposal.md'))
        for path in OUT.iterdir():
            if path.is_file(): mlflow.log_artifact(str(path))
    print('\n=== LAB 06 EXPERIMENTS COMPLETED ===\n'+json.dumps(checks,indent=2),flush=True)
    print('Review report conclusions and obtain proposal approval before committing.',flush=True)


if __name__=='__main__':
    main()
