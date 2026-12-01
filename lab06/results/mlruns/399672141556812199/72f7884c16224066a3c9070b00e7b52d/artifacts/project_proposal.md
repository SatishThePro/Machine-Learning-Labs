# Individual project proposal — Fashion image classification

**Student:** Satish Thakur  
**Student ID:** 78985  
**Approval:** Pending instructor approval

## Problem and dataset
Build a compact classifier for ten categories of grayscale clothing images for a resource-constrained retail or edge application. Use Fashion-MNIST (60,000 official training and 10,000 test images, 28×28 pixels); split the training set into 55,000 training and 5,000 validation examples using seed 42. The dataset is distributed under the MIT license. It represents curated grayscale fashion images and does not fully represent real-world photos, backgrounds, or all garments.

## Success criteria and deployment constraints
Target at least 88% accuracy on the held-out test set, median single-image end-to-end inference latency no greater than 50 ms on a documented CPU, and serialized model size no greater than 5 MB. Report accuracy, latency (one warm-up, then 100 repetitions), size in bytes, environment, and failure cases. Keep test data separate from model selection.

## Planned approach and optimization
Start with the Lab 03 CNN, compare an FP32 baseline with post-training INT8 quantization and, if useful, structured pruning. Evaluate accuracy loss, CPU latency and file size using identical preprocessing and data splits. Select the variant that meets all limits with the best accuracy; if none qualifies, document trade-offs and revise the model. Deliver a reproducible training pipeline, checkpoint, metrics, and deployment model.
