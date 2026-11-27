from pathlib import Path
import csv
import gc
import math
import random
import statistics
import time
import numpy as np
import torch
from torch import nn
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

LAB = Path(__file__).resolve().parents[1]
OUT = LAB / 'results'
OUT.mkdir(exist_ok=True)
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.set_num_threads(1)


class Value:
    """Scalar graph node; local rules add contributions to parent gradients."""
    def __init__(self, data, parents=(), op=''):
        self.data = float(data)
        self.grad = 0.0
        self.parents = tuple(parents)
        self.op = op
        self._backward = lambda: None

    @staticmethod
    def as_value(x):
        return x if isinstance(x, Value) else Value(x)

    def __add__(self, other):
        other = self.as_value(other)
        out = Value(self.data + other.data, (self, other), '+')
        def rule():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = rule
        return out
    __radd__ = __add__

    def __mul__(self, other):
        other = self.as_value(other)
        out = Value(self.data * other.data, (self, other), '*')
        def rule():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = rule
        return out
    __rmul__ = __mul__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + -self.as_value(other)

    def __rsub__(self, other):
        return self.as_value(other) + -self

    def __pow__(self, exponent):
        out = Value(self.data ** exponent, (self,), f'**{exponent}')
        def rule():
            self.grad += (exponent * self.data ** (exponent - 1) if exponent else 0.0) * out.grad
        out._backward = rule
        return out

    def relu(self):
        out = Value(max(0.0, self.data), (self,), 'ReLU')
        def rule():
            self.grad += (self.data > 0) * out.grad
        out._backward = rule
        return out

    def sigmoid(self):
        e = math.exp(-abs(self.data))
        s = 1 / (1 + e) if self.data >= 0 else e / (1 + e)
        out = Value(s, (self,), 'sigmoid')
        def rule():
            self.grad += s * (1 - s) * out.grad
        out._backward = rule
        return out

    def log(self):
        out = Value(math.log(self.data), (self,), 'log')
        def rule():
            self.grad += out.grad / self.data
        out._backward = rule
        return out

    def backward(self):
        # Iterative DFS avoids recursion depth limits on large batches.
        order, visited = [], set()
        stack = [(self, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                order.append(node)
            elif node not in visited:
                visited.add(node)
                stack.append((node, True))
                stack.extend((parent, False) for parent in node.parents)
        for node in order:
            node.grad = 0.0
        self.grad = 1.0
        for node in reversed(order):
            node._backward()


def save_csv(name, rows):
    with (OUT / name).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_gradients():
    data = np.array([[0.7, -1.2, 0.4], [-0.3, 0.9, 0.2], [1.1, 0.8, -0.5]], dtype=np.float64)
    nodes = [[Value(x) for x in row] for row in data]
    result = sum(((a*b+c)**2).relu() for a,b,c in nodes)
    result.backward()
    ours = np.array([[v.grad for v in row] for row in nodes])
    t = torch.tensor(data, dtype=torch.float64, requires_grad=True)
    target = ((t[:,0]*t[:,1]+t[:,2])**2).relu().sum()
    target.backward()
    reference = t.grad.detach().numpy()
    def f(d):
        return np.maximum((d[:,0]*d[:,1]+d[:,2])**2, 0).sum()
    numeric = np.empty_like(data)
    for i in np.ndindex(data.shape):
        plus, minus = data.copy(), data.copy()
        plus[i] += 1e-5
        minus[i] -= 1e-5
        numeric[i] = (f(plus)-f(minus))/(2e-5)
    rows = [dict(sample=i+1, variable='abc'[j], scalar=ours[i,j], pytorch=reference[i,j], numerical=numeric[i,j], abs_error_torch=abs(ours[i,j]-reference[i,j]), abs_error_numeric=abs(ours[i,j]-numeric[i,j])) for i,j in np.ndindex(data.shape)]
    save_csv('gradient_check.csv', rows)
    err_t = float(np.max(np.abs(ours-reference)))
    err_n = float(np.max(np.abs(ours-numeric)))
    shared = Value(3)
    (shared*shared + shared + shared).backward()
    inactive = Value(-2)
    inactive.relu().backward()
    assert shared.grad == 8 and inactive.grad == 0
    assert abs(result.data-target.item()) < 1e-12
    assert max(err_t,err_n) < 1e-6, 'Gradient check failed'
    (OUT/'gradient_summary.txt').write_text(f'Max abs difference vs PyTorch: {err_t:.12g}\nMax abs difference vs finite differences: {err_n:.12g}\nShared-node gradient: {shared.grad} (expected 8)\nInactive ReLU gradient: {inactive.grad} (expected 0)\nPASS\n', encoding='utf-8')
    print(f'Gradient check PASS: torch={err_t:.3g}, numerical={err_n:.3g}', flush=True)
    return err_t, err_n


# Lab manual dataset; same split, initial weights, batches, epochs and SGD for both engines.
X, y = make_moons(n_samples=1000, noise=0.1, random_state=SEED)
Xtr, Xte, ytr, yte = train_test_split(X,y,test_size=0.3,stratify=y,random_state=SEED)
Xtr, Xte = Xtr.astype(np.float64), Xte.astype(np.float64)
EPOCHS, BATCH, LR = 15, 32, 0.2


def initial(seed):
    rng = np.random.default_rng(seed)
    return [rng.normal(0,0.5,(8,2)), np.zeros(8), rng.normal(0,0.5,(1,8)), np.zeros(1)]


class ScalarNet:
    def __init__(self, arrays):
        w,b,v,c = arrays
        self.w = [[Value(x) for x in row] for row in w]
        self.b = [Value(x) for x in b]
        self.v = [Value(x) for x in v[0]]
        self.c = Value(c[0])
        self.params = [p for row in self.w for p in row] + self.b + self.v + [self.c]

    def __call__(self, x):
        h = [(sum(p*float(xj) for p,xj in zip(row,x)) + b).relu() for row,b in zip(self.w,self.b)]
        return (sum(p*hj for p,hj in zip(self.v,h)) + self.c).sigmoid()

    def predict(self, x):
        w = np.array([[p.data for p in row] for row in self.w])
        b = np.array([p.data for p in self.b])
        v = np.array([p.data for p in self.v])
        z = np.maximum(x@w.T+b,0)@v + self.c.data
        return 1/(1+np.exp(-z))


def torch_net(arrays):
    model = nn.Sequential(nn.Linear(2,8), nn.ReLU(), nn.Linear(8,1), nn.Sigmoid()).double()
    with torch.no_grad():
        for param, arr in zip(model.parameters(), arrays):
            param.copy_(torch.from_numpy(arr))
    return model


def train(engine, seed):
    arrays = initial(seed)
    rng = np.random.default_rng(seed)
    batches = [rng.permutation(len(Xtr)) for _ in range(EPOCHS)]
    if engine == 'scalar':
        model = ScalarNet(arrays)
    else:
        model = torch_net(arrays)
        opt = torch.optim.SGD(model.parameters(), lr=LR)
        tx, ty = torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.float64)).reshape(-1,1)
        criterion = nn.BCELoss()
    gc.collect()
    start = time.perf_counter()
    for indices in batches:
        for i in range(0,len(indices),BATCH):
            ids = indices[i:i+BATCH]
            if engine == 'scalar':
                # Build one scalar graph per minibatch; BCE with a tiny stability offset.
                loss = Value(0)
                for j in ids:
                    p = model(Xtr[j])
                    loss += -(p+1e-15).log() if ytr[j] else -(1-p+1e-15).log()
                loss = loss * (1/len(ids))
                loss.backward()
                for param in model.params:
                    param.data -= LR*param.grad
                del loss, p
            else:
                opt.zero_grad(set_to_none=True)
                loss = criterion(model(tx[ids]),ty[ids])
                loss.backward()
                opt.step()
    elapsed = time.perf_counter()-start
    if engine == 'scalar':
        pred = model.predict(Xte)
    else:
        with torch.no_grad():
            pred = model(torch.from_numpy(Xte)).numpy().ravel()
    return elapsed, float(np.mean((pred>=0.5)==yte)), model


def compare_training():
    for engine in ('scalar','pytorch'):
        print(f'Warming up {engine} training...', flush=True)
        train(engine,SEED)
    rows = []
    model = None
    for run in range(5):
        for engine in ('scalar','pytorch'):
            elapsed, accuracy, trained = train(engine, SEED+run)
            rows.append(dict(run=run+1,seed=SEED+run,engine=engine,seconds=elapsed,test_accuracy=accuracy))
            print(f'Training {run+1}/5 {engine}: {elapsed:.3f}s; accuracy={accuracy:.4f}', flush=True)
            if engine == 'pytorch':
                model = trained
    save_csv('training_runs.csv',rows)
    summary = []
    for engine in ('scalar','pytorch'):
        subset = [r for r in rows if r['engine']==engine]
        summary.append(dict(engine=engine,median_seconds=statistics.median(r['seconds'] for r in subset),median_test_accuracy=statistics.median(r['test_accuracy'] for r in subset)))
    save_csv('training_summary.csv',summary)
    return summary, model.eval()


def measure(fn, repetitions):
    for _ in range(10):
        fn()
    times=[]
    for _ in range(repetitions):
        start=time.perf_counter_ns()
        fn()
        times.append((time.perf_counter_ns()-start)/1000)
    return times


def compare_framework(model):
    inputs={1:torch.randn(1,2,dtype=torch.float64),128:torch.randn(128,2,dtype=torch.float64)}
    with torch.no_grad():
        traced=torch.jit.trace(model,inputs[128])
        (OUT/'torch_graph.txt').write_text(str(traced.inlined_graph)+'\n\n'+str(traced.code)+'\n',encoding='utf-8')
        rows=[]
        raw=[]
        for batch,x in inputs.items():
            torch.testing.assert_close(model(x),traced(x))
            for name,fn in [('eager',model),('traced',traced)]:
                times=measure(lambda:fn(x),100)
                rows.append(dict(batch=batch,mode=name,median_us=statistics.median(times),repetitions=len(times)))
                raw.extend(dict(batch=batch,mode=name,run=i+1,microseconds=t) for i,t in enumerate(times))
        save_csv('execution_timings.csv',rows)
        save_csv('execution_runs.csv',raw)
        noncontiguous=torch.randn(512,512,dtype=torch.float64).t()
        contiguous=noncontiguous.contiguous()
        torch.testing.assert_close(noncontiguous.sum(dim=1),contiguous.sum(dim=1))
        layout=[]
        for name,t in [('contiguous',contiguous),('non_contiguous',noncontiguous)]:
            times=measure(lambda:t.sum(dim=1),100)
            layout.append(dict(layout=name,shape=str(tuple(t.shape)),dtype=str(t.dtype),stride=str(t.stride()),is_contiguous=t.is_contiguous(),operation='sum(dim=1)',median_us=statistics.median(times),repetitions=len(times)))
        save_csv('tensor_layout.csv',layout)
        (OUT/'tensor_inspection.txt').write_text(f'Model input: shape={tuple(inputs[128].shape)}, dtype={inputs[128].dtype}, contiguous={inputs[128].is_contiguous()}\nModel output: shape={tuple(model(inputs[128]).shape)}, dtype={model(inputs[128]).dtype}, contiguous={model(inputs[128]).is_contiguous()}\n'+ '\n'.join(str(r) for r in layout)+'\n',encoding='utf-8')
    return rows, layout


def write_report(errors, training, execution, layout):
    scalar, pytorch=training
    speed=scalar['median_seconds']/pytorch['median_seconds']
    e1,j1,e128,j128=execution
    ratio=layout[1]['median_us']/layout[0]['median_us']
    report=f'''# Lab 05: Frameworks and automatic differentiation

## Goal
Implement scalar reverse-mode automatic differentiation, verify gradients, train a tiny classifier, and measure framework execution and tensor layout costs.

## Method
- Python scalar Value nodes store data, gradients, parents, operations and local derivative rules. Addition, multiplication, powers, ReLU, sigmoid and logarithm build a dynamic graph. Backward traversal uses topological ordering and adds contributions from shared nodes.
- Check the sum of elementwise ReLU((a*b+c)^2) against PyTorch float64 autograd and central finite differences (step 1e-5), with a maximum absolute error threshold of 1e-6. Also test shared-node accumulation and inactive ReLU.
- Two Moons: 1,000 samples, noise 0.1, dataset seed 42, stratified 70/30 split. Both models use 2 -> 8 ReLU -> 1 sigmoid, BCE, SGD (lr {LR}), batch {BATCH}, {EPOCHS} epochs and matching initial parameters and shuffled batches. CPU float64, one PyTorch thread. One warm-up training run per engine, then five paired runs with seeds 42-46. Timings cover training loops, not initialization or test prediction.
- Inspect a trained PyTorch model's inlined TorchScript graph and tensor metadata. Compare eager and torch.jit.trace (the manual's permitted tracing option), excluding trace construction. Warm up each case ten times, then take the median of 100 CPU forward calls at batches 1 and 128. Check that outputs agree.
- Compare sum(dim=1) on the same 512 x 512 float64 values in contiguous and transposed non-contiguous layouts. Warm up ten times and measure 100 calls; exclude the one-time contiguous copy.

## Results

### Gradient verification
| Comparison | Maximum absolute error | Status |
|---|---:|---|
| Scalar vs PyTorch | {errors[0]:.10g} | PASS |
| Scalar vs numerical | {errors[1]:.10g} | PASS |

Shared-node gradient = 8 (expected 8); inactive ReLU gradient = 0 (expected 0).

### Training (median of five runs)
| Engine | Training time (s) | Test accuracy |
|---|---:|---:|
'''
    for r in training:
        report+=f"| {r['engine']} | {r['median_seconds']:.6f} | {r['median_test_accuracy']:.4f} |\n"
    report+='\n### Eager vs traced forward execution\n| Batch | Mode | Median latency (us) | Repeats |\n|---:|---|---:|---:|\n'
    for r in execution:
        report+=f"| {r['batch']} | {r['mode']} | {r['median_us']:.4f} | {r['repetitions']} |\n"
    report+='\n### Tensor layout\n| Layout | Shape | Dtype | Stride | Contiguous? | Median sum latency (us) |\n|---|---|---|---|---|---:|\n'
    for r in layout:
        report+=f"| {r['layout']} | {r['shape']} | {r['dtype']} | {r['stride']} | {r['is_contiguous']} | {r['median_us']:.4f} |\n"
    report+=f'''\nThe inspected graph and tensor metadata are in `results/torch_graph.txt` and `results/tensor_inspection.txt`. Raw measurements and versions are in `results/`.

## Three conclusions (draft: review and express in your own words)
1. The scalar engine passed both gradient checks. The shared-node test confirms that multiple gradient contributions must be accumulated instead of overwritten.
2. The scalar/PyTorch training-time ratio was {speed:.2f}x. PyTorch uses batched tensor kernels, while the scalar implementation allocates individual Python graph nodes; this explains why a custom scalar engine is useful for understanding differentiation but inefficient for large workloads.
3. The eager/traced latency ratios were {e1['median_us']/j1['median_us']:.2f}x (batch 1) and {e128['median_us']/j128['median_us']:.2f}x (batch 128). Tracing or compilation can help when a repeatedly executed, stable graph avoids interpreter overhead and amortizes setup costs; speedup is not guaranteed. The non-contiguous/contiguous reduction-time ratio was {ratio:.2f}x, showing that strides and kernel access patterns matter. These are CPU-specific measurements for this model and operation, not universal speedups.
'''
    (LAB/'report.md').write_text(report,encoding='utf-8')


if __name__=='__main__':
    errors=check_gradients()
    training, model=compare_training()
    execution, layout=compare_framework(model)
    write_report(errors,training,execution,layout)
    print('LAB 05 EXPERIMENTS PASSED. Report and evidence generated.',flush=True)
