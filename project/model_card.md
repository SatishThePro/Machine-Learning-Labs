# Model card — FP32 baseline

Lab 03 architecture: Conv(1,16), ReLU, pool, Conv(16,32), ReLU, pool, flatten, Linear(1568,10). 20,490 parameters. Intended for classifying curated Fashion-MNIST clothing images, not unrestricted real-world photos.

Training provenance: {"method": "fresh_training", "device": "cuda", "epochs": 5, "batch_size": 128, "optimizer": "Adam", "lr": 0.001}.

Validation accuracy 89.66%; official test accuracy 89.94%. Single-image median CPU latency 0.1943 ms; serialized weights 84,690 bytes. Targets: accuracy >=88%, latency <=50 ms, size <=5 MB. Results: {'accuracy': True, 'latency': True, 'size': True}.

Failure cases: see results/failure_cases.csv (first 50 misclassifications, if available). Real-device performance and generalization to real retail photos are unverified. Quantization and model selection are not part of this baseline milestone.
