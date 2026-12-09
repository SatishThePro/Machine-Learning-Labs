# Lab 08 — Quantization and export

## Goal
Evaluate compression and export of the Lab 07 Fashion-MNIST models.

## Method
All seven variants used the same 10,000 test images scaled to [0,1]. CPU backend fbgemm, one thread, batch one, ten warmups and median of 100 timed calls. Sizes are serialized state dictionaries in decimal MB.
Dynamic INT8 covers linear layers. Static INT8 covers convolution and linear layers. Calibration used the same 500 random training images (seed 42) for each model. Their activation ranges determine scale and zero point. Unrepresentative images can cause clipping or waste available levels.
Manual quantization used conv2 weights, symmetric signed codes, zero point zero and maximum absolute weight divided by 127, 7 or 1. Per-channel scales use the output channel. The symmetric 2-bit experiment uses three levels.

## Results

| Bits | Scaling | Reconstruction MSE |
|---:|---|---:|
| 8 | per-tensor | 1.897259e-06 |
| 8 | per-channel | 7.67696e-07 |
| 4 | per-tensor | 0.0006446394 |
| 4 | per-channel | 0.0002483091 |
| 2 | per-tensor | 0.007727587 |
| 2 | per-channel | 0.005851802 |

| Variant | Accuracy (%) | Median CPU ms | Size (MB) |
|---|---:|---:|---:|
| baseline | 91.81 | 0.2905 | 4.1066 |
| pruned | 91.56 | 0.1591 | 2.0430 |
| distilled | 88.84 | 0.1364 | 0.4266 |
| dynamic | 91.85 | 0.3646 | 1.0875 |
| static | 91.82 | 0.2283 | 1.0416 |
| pruned+quant | 91.48 | 0.2314 | 0.5259 |
| distilled+quant | 88.66 | 0.1970 | 0.1169 |

![Accuracy vs latency and size](results/tradeoffs.png)

ONNX Runtime FP32 validation: PASS. Maximum absolute logit difference was 9.54e-06 (limit 0.0001). Median latency was 0.1016 ms.

## Deployment choices
Cloud: dynamic for highest observed accuracy. Edge: pruned for lowest latency within one percentage point of the best. Mobile: benchmark distilled+quant on-device first because it has the smallest weight file. TinyML: investigate that same variant only if converted weights, runtime and activation buffers fit the board. Desktop measurements do not establish MCU feasibility.

## Conclusions
1. Per-channel quantization consistently produced lower reconstruction errors than per-tensor quantization. Reducing the bit width increased the reconstruction error.
2. Static INT8 quantization reduced the baseline model size by approximately 74.6% while maintaining nearly identical accuracy.
3. The pruned model provided a good balance between accuracy and inference latency, achieving 91.56% accuracy in 0.1591 ms.
4. Combining distillation and quantization reduced model storage by approximately 97.15%, with an accuracy decrease of 3.15 percentage points.
5. ONNX export successfully passed numerical validation and achieved a lower inference latency than the original PyTorch model.