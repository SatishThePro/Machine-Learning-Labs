# Lab 05: Frameworks and automatic differentiation

## Goal
Implement scalar reverse-mode automatic differentiation, verify gradients, train a tiny classifier, and measure framework execution and tensor layout costs.

## Method
- Python scalar Value nodes store data, gradients, parents, operations and local derivative rules. Addition, multiplication, powers, ReLU, sigmoid and logarithm build a dynamic graph. Backward traversal uses topological ordering and adds contributions from shared nodes.
- Check the sum of elementwise ReLU((a*b+c)^2) against PyTorch float64 autograd and central finite differences (step 1e-5), with a maximum absolute error threshold of 1e-6. Also test shared-node accumulation and inactive ReLU.
- Two Moons: 1,000 samples, noise 0.1, dataset seed 42, stratified 70/30 split. Both models use 2 -> 8 ReLU -> 1 sigmoid, BCE, SGD (lr 0.2), batch 32, 15 epochs and matching initial parameters and shuffled batches. CPU float64, one PyTorch thread. One warm-up training run per engine, then five paired runs with seeds 42-46. Timings cover training loops, not initialization or test prediction.
- Inspect a trained PyTorch model's inlined TorchScript graph and tensor metadata. Compare eager and torch.jit.trace (the manual's permitted tracing option), excluding trace construction. Warm up each case ten times, then take the median of 100 CPU forward calls at batches 1 and 128. Check that outputs agree.
- Compare sum(dim=1) on the same 512 x 512 float64 values in contiguous and transposed non-contiguous layouts. Warm up ten times and measure 100 calls; exclude the one-time contiguous copy.

## Results

### Gradient verification
| Comparison | Maximum absolute error | Status |
|---|---:|---|
| Scalar vs PyTorch | 0 | PASS |
| Scalar vs numerical | 6.271205777e-12 | PASS |

Shared-node gradient = 8 (expected 8); inactive ReLU gradient = 0 (expected 0).

### Training (median of five runs)
| Engine | Training time (s) | Test accuracy |
|---|---:|---:|
| scalar | 6.045848 | 0.9100 |
| pytorch | 0.097235 | 0.9100 |

### Eager vs traced forward execution
| Batch | Mode | Median latency (us) | Repeats |
|---:|---|---:|---:|
| 1 | eager | 15.8000 | 100 |
| 1 | traced | 11.4000 | 100 |
| 128 | eager | 21.0000 | 100 |
| 128 | traced | 16.9000 | 100 |

### Tensor layout
| Layout | Shape | Dtype | Stride | Contiguous? | Median sum latency (us) |
|---|---|---|---|---|---:|
| contiguous | (512, 512) | torch.float64 | (512, 1) | True | 368.6000 |
| non_contiguous | (512, 512) | torch.float64 | (1, 512) | False | 349.7500 |

The inspected graph and tensor metadata are in `results/torch_graph.txt` and `results/tensor_inspection.txt`. Raw measurements and versions are in `results/`.

## Conclusions :-
1. The scalar engine passed both gradient checks. The shared-node test confirms that multiple gradient contributions must be accumulated instead of overwritten.
2. The scalar/PyTorch training-time ratio was 62.18x. PyTorch uses batched tensor kernels, while the scalar implementation allocates individual Python graph nodes; this explains why a custom scalar engine is useful for understanding differentiation but inefficient for large workloads.
3. The eager/traced latency ratios were 1.39x (batch 1) and 1.24x (batch 128). Tracing or compilation can help when a repeatedly executed, stable graph avoids interpreter overhead and amortizes setup costs; speedup is not guaranteed. The non-contiguous/contiguous reduction-time ratio was 0.95x, showing that strides and kernel access patterns matter. These are CPU-specific measurements for this model and operation, not universal speedups.
