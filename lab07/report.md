# Lab 07: Compression: pruning and distillation

## Goal
Compare unstructured magnitude pruning, physical filter pruning, and knowledge distillation on Fashion-MNIST.

## Method
- Fashion-MNIST official 60,000 training / 10,000 test split; pixels scaled to [0,1]. Seed 42. Training device: cuda.
- Baseline CNN 32/64 convolution channels and 320 hidden units (1,025,866 parameters); student CNN 16/32 channels and 64 hidden units (105,866 parameters). Adam, batch 256, baseline/student 10 epochs, pruning fine-tuning 3 epochs.
- Each pruning experiment starts from the same trained baseline. Global and layer-wise magnitude masks cover Conv/Linear weights only; biases remain dense. Masks are enforced on gradients and parameters. Structured pruning physically removes Conv filters by L2 norm and transfers matching downstream weights; actual filter counts are rounded.
- Both student models start with identical weights and batch order. Distillation uses T=4, alpha=0.5 and KL(student || teacher), following the written manual; teacher is frozen.
- CPU latency: one thread, batch 1, 10 warmups and median of 100 timed forwards; no data transfer or preprocessing. Dense and custom sparse COO sizes measured using the same torch.save serialization (decimal MB). Dense MAC counts exclude biases, activations and pooling. No power meter used; energy is not measured.

## Results

| Variant | Target % | Accuracy % | Parameters | Zero weights % | Weights removed % | Dense MB | Sparse MB | CPU ms | Dense MACs (M) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 91.81 | 1,025,866 | 0.00 | 0.00 | 4.106 | 8.209 | 0.2867 | 4.845 |
| global_0 | 0 | 92.43 | 1,025,866 | 0.00 | 0.00 | 4.106 | 8.209 | 0.2873 | 4.845 |
| global_25 | 25 | 92.32 | 1,025,866 | 25.00 | 0.00 | 4.106 | 6.158 | 0.2881 | 4.845 |
| global_50 | 50 | 92.37 | 1,025,866 | 50.00 | 0.00 | 4.106 | 4.107 | 0.2885 | 4.845 |
| global_75 | 75 | 92.36 | 1,025,866 | 75.00 | 0.00 | 4.106 | 2.056 | 0.2883 | 4.845 |
| global_90 | 90 | 91.96 | 1,025,866 | 90.00 | 0.00 | 4.106 | 0.826 | 0.2873 | 4.845 |
| global_95 | 95 | 91.00 | 1,025,866 | 95.00 | 0.00 | 4.106 | 0.416 | 0.2884 | 4.845 |
| layerwise_0 | 0 | 92.44 | 1,025,866 | 0.00 | 0.00 | 4.106 | 8.209 | 0.2864 | 4.845 |
| layerwise_25 | 25 | 92.42 | 1,025,866 | 25.00 | 0.00 | 4.106 | 6.158 | 0.2878 | 4.845 |
| layerwise_50 | 50 | 92.18 | 1,025,866 | 50.00 | 0.00 | 4.106 | 4.107 | 0.3094 | 4.845 |
| layerwise_75 | 75 | 91.11 | 1,025,866 | 75.00 | 0.00 | 4.106 | 2.056 | 0.3302 | 4.845 |
| layerwise_90 | 90 | 87.14 | 1,025,866 | 90.00 | 0.00 | 4.106 | 0.826 | 0.2906 | 4.845 |
| layerwise_95 | 95 | 80.40 | 1,025,866 | 95.00 | 0.00 | 4.106 | 0.415 | 0.3023 | 4.845 |
| structured_10 | 10 | 92.48 | 928,456 | 0.00 | 9.50 | 3.717 | 7.430 | 0.2717 | 4.084 |
| structured_25 | 25 | 92.39 | 766,826 | 0.00 | 25.26 | 3.070 | 6.137 | 0.2233 | 2.957 |
| structured_50 | 50 | 91.56 | 510,090 | 0.00 | 50.29 | 2.043 | 4.083 | 0.1623 | 1.521 |
| student_plain | 0 | 89.64 | 105,866 | 0.00 | 89.69 | 0.426 | 0.850 | 0.1477 | 1.117 |
| student_distilled | 0 | 88.84 | 105,866 | 0.00 | 89.69 | 0.426 | 0.850 | 0.1346 | 1.117 |

![Accuracy vs target sparsity](results/sparsity_accuracy.png)

![Accuracy vs CPU latency](results/accuracy_latency.png)

![Dense vs sparse storage](results/storage_comparison.png)

### Chapter 9 efficiency pillars

| Pillar | Evidence and implications |
|---|---|
| Data | All variants use the same training/test split. Compression does not reduce dataset size; distillation adds teacher predictions during training. |
| Model | Baseline 1,025,866 parameters; student 105,866. Unstructured masks do not change tensor dimensions. Structured pruning physically removes channels. |
| Compute | Baseline 4.845 M dense MACs; distilled student 1.117 M. CPU median baseline 0.2867 ms vs student 0.1346 ms. |
| Energy | Not directly measured. Reduced MACs and latency can suggest lower inference energy, but hardware power, memory traffic and training overhead matter. No measured joules are claimed. |

### Latency and storage analysis
At 95% global pruning, dense storage is 4.106 MB and sparse storage is 0.416 MB. Dense inference still performs the same shaped operations; ordinary CPU kernels do not skip arbitrary zero weights. Sparse index overhead can outweigh saved values at low sparsity. Physical filter removal changes tensor dimensions and dense MACs; measured speed also depends on kernel implementation and hardware.

## Conclusions

1. Global pruning performed better than layer-wise pruning at high sparsity levels. Even after removing 90% of the weights, global pruning maintained 91.96% accuracy. However, unstructured pruning did not significantly improve CPU inference speed.

2. Structured pruning was more effective for reducing actual computational costs. Removing 50% of the filters reduced CPU inference latency by approximately 43.4%, while maintaining 91.56% accuracy.

3. Both student models were considerably smaller and faster than the baseline. However, knowledge distillation did not improve accuracy in this experiment, as the distilled student achieved 88.84% compared to 89.64% for the plain student.