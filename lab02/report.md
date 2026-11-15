# Lab 02: A neural network from scratch (Chapter 3)

## Goal
Implement a two-hidden-layer neural network using NumPy, test its gradients,
compare learning rates and hidden widths, and measure forward/backward runtimes.

## Method
- Dataset: `sklearn.datasets.load_digits`, pixel values divided by 16, one-hot labels.
- Stratified train/test split: 70%/30%, `random_state=42` (1257 training, 540 testing).
- Network: 64 input → W ReLU → W ReLU → 10 softmax; W ∈ {16, 64}.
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
- Initial untrained loss: **2.302586** (expected approximately ln(10) = 2.302585).
- Gradient check: **10/10** randomly sampled nontrivial weight gradients have relative error < 1e-6.
- Gradient-check details: `results/gradient_check.csv`.

### Training results (final epoch)
| Hidden width | Learning rate | Train loss | Test accuracy |
|---:|---:|---:|---:|
| 16 | 0.001 | 2.302550 | 10.19% |
| 16 | 0.01 | 2.302476 | 10.19% |
| 16 | 0.1 | 1.597017 | 32.59% |
| 64 | 0.001 | 2.302526 | 10.19% |
| 64 | 0.01 | 2.302343 | 10.19% |
| 64 | 0.1 | 0.168405 | 93.89% |

![Loss curves](results/loss_curves.png)

### Timing (100 repeats after warm-up; median per pass)
| Hidden width | Batch size | Forward median (ms) | Backward median (ms) |
|---:|---:|---:|---:|
| 16 | 32 | 0.0179 | 0.0195 |
| 64 | 32 | 0.0261 | 0.0353 |

Forward propagation involves matrix multiplications `X @ W1`, `A1 @ W2`, and `A2 @ W3`.
Backward propagation also multiplies by the transposed matrices and forms weight-gradient
products such as `A1.T @ dZ2`, so it typically requires more matrix operations.
Measured values depend on the machine and BLAS implementation; the table above is the
actual measurement on the machine used to execute the script.


## Three conclusions

1. The neural network with a hidden width of 64 and a learning rate of 0.1 achieved the highest test accuracy of 93.89%. This shows that the choice of network size and learning rate significantly affects performance.

2. The gradient checking process passed all 10 tests with a relative error below 1e-6. This indicates that the backpropagation calculations were implemented correctly.

3. Backward propagation took slightly longer than forward propagation for both network sizes. This is because calculating gradients requires additional matrix multiplications.
  

## Evidence files
- `results/loss_curves.png`: six loss curves, one for each width/learning-rate combination.
- `results/training_log.csv`: loss and test accuracy logged after every epoch.
- `results/gradient_check.csv`: numeric versus analytic gradient slopes.
- `results/timing_breakdown.csv`: per-pass timing medians over 100 repeats.
- `results/versions.txt`: Python and library versions used for this run.
