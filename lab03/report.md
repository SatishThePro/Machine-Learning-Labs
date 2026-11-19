
# Lab 03: Architectures and Their Costs

## Goal

Compare MLP, CNN and Attention architectures using
Fashion-MNIST. Evaluate their classification accuracy,
parameter counts, computational costs and inference latency.

## Method

- Dataset: Fashion-MNIST.
- Training samples: 55,000.
- Validation samples: 5,000.
- Test samples: 10,000.
- Normalization: mean 0.2860, standard deviation 0.3530.
- Batch size: 128.
- Optimizer: Adam.
- Learning rate: 0.001.
- Training epochs: 5 per model.
- Random seed: 42.
- Hardware: CPU with 4 PyTorch threads.
- Latency: median of 100 runs for batch size 1
  and 20 runs for batch size 128, after warm-up.

The three architectures follow the layer configurations
specified in the lab manual. Learnable positional embeddings
were included in the Attention model.

## Results

| Model | Parameters | Test accuracy | THOP MACs | Estimated FLOPs | Batch 1 (ms) | Batch 128 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| MLP | 235146 | 88.01% | 234752 | 469504 | 0.0404 | 0.2648 |
| CNN | 20490 | 89.83% | 1031744 | 2063488 | 0.1045 | 5.2912 |
| Attention | 71818 | 85.33% | 50816 | 101632 | 0.2732 | 5.2290 |

## Hand-calculated FLOPs

### MLP: First linear layer

2 x 784 x 256 = 401,408 FLOPs.

Total linear-layer FLOPs:
2 x (784 x 256 + 256 x 128 + 128 x 10)
= 469,504 FLOPs.

### CNN: First convolutional layer

2 x 3 x 3 x 1 x 16 x 28 x 28
= 225,792 FLOPs.

Total convolutional and linear-layer FLOPs:
225,792 + 1,806,336 + 31,360
= 2,063,488 FLOPs.

### Attention: QKV projections

2 x 16 x 64 x 3 x 64
= 393,216 FLOPs.

Attention score calculation:
2 x 16 x 16 x 64
= 32,768 FLOPs.

The QKV projections alone require more FLOPs than
the total reported by THOP for the Attention model.
This indicates incomplete profiling of Transformer
operations.

THOP reports MACs, which were multiplied by two
to estimate FLOPs. The MLP and CNN calculations
match the profiler estimates for their main arithmetic
operations. Bias additions, activation functions and
other operations may not be included.

## Architecture comparison

The MLP uses dense matrix multiplication, which
provides efficient and regular memory access but
requires a large number of parameters.

The CNN uses local spatial connections and weight
sharing. This reduces parameter storage and helps
the model recognize image features, although applying
filters across spatial positions increases computation.

The Attention model uses patch embeddings and
self-attention to capture relationships between
different image regions. Attention introduces
additional matrix operations and intermediate memory
requirements.

The specified architectures produce different
parameter counts despite the suggested target of
100,000 to 150,000 parameters. The explicit layer
configurations were prioritized over resizing the
models.

## Comparison plots

![Accuracy vs Parameters](results/accuracy_vs_parameters.png)

![Accuracy vs Latency](results/accuracy_vs_latency.png)

## Conclusions

1. The CNN achieved the highest test accuracy
   (89.83%) while using the fewest parameters.
   It provided the best accuracy-to-parameter trade-off
   in this experiment.

2. The MLP achieved the lowest inference latency
   for both batch sizes. It is the most suitable
   of the tested models when inference speed is
   the main priority.

3. The Attention model achieved lower accuracy
   and higher single-image latency than the other
   models. Its reported FLOP count was also
   underestimated by THOP, showing that profiler
   limitations must be considered when comparing
   architectures.
