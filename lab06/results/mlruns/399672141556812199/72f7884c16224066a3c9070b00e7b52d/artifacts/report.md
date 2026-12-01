# Lab 06: Training pipelines and project proposal

## Goal
Restructure the Lab 03 CNN into a reproducible training pipeline, examine its execution costs, compare training configurations and verify gradient accumulation and checkpoint recovery.

## Method
Fashion-MNIST: Lab 03 CNN (20,490 parameters), same normalization and 55,000/5,000 seeded train/validation split; separate official test set. Train from fresh weights for fair comparisons, rather than continuing the already-trained Lab 03 checkpoint. YAML controls the seed, device, batches, workers, optimizer and scheduler settings. Device: cuda; CPU threads: 4. Adam LR 0.001; SGD LR 0.01, momentum 0.9. Each run logs configuration, per-epoch metrics, history and checkpoint in local MLflow. The batch-size study reports median training throughput across five epochs after a separate one-batch warm-up. CPU memory is peak sampled aggregate process-tree RSS (includes runtime overhead and possibly shared pages); CUDA memory is peak allocated tensor memory, zero on CPU. Peak memory is measured during training, not validation. Accuracy in study tables is validation accuracy; held-out baseline test accuracy is 0.8937.

Profiling uses one full training epoch with named CPU profiler scopes and explicit device synchronization for GPU work; data scope includes transfers. Shares are normalized to the four scoped stages, excluding unscoped bookkeeping; they describe synchronized wall time, not unsynchronized GPU kernel utilization. Worker benchmark uses six successive equal windows of 30 batches on one loader: one warm-up and five measured windows; worker startup is excluded from timed windows. Loading and compute are synchronized to estimate the visible wait bottleneck. All other experiments use 0 workers.

## Results
### 1. Profiling
| stage | time_ms | share_pct |
| --- | --- | --- |
| data_loading | 6086.9 | 86.833 |
| forward | 201.08 | 2.8685 |
| backward | 468.52 | 6.6837 |
| optimizer | 253.41 | 3.615 |

![Profile](results/profile_breakdown.png)

### 2. Worker study
| num_workers | median_samples_per_second | median_data_share_pct | median_compute_share_pct |
| --- | --- | --- | --- |
| 0 | 3608 | 78.828 | 21.172 |
| 1 | 12708 | 61.529 | 38.471 |
| 2 | 25471 | 72.977 | 27.023 |
| 4 | 47342 | 45.293 | 54.707 |
| 8 | 69506 | 14.006 | 85.994 |

![Workers](results/worker_study.png)

### 3. Batch size (five epochs each)
| batch_size | median_samples_per_second | peak_rss_mib | peak_cuda_allocated_mib | final_val_accuracy | final_val_loss |
| --- | --- | --- | --- | --- | --- |
| 32 | 3494.6 | 7079.7 | 23.424 | 0.9028 | 0.26726 |
| 64 | 3818.1 | 7084.3 | 27.387 | 0.8986 | 0.27572 |
| 128 | 4035.4 | 7084.9 | 36.994 | 0.897 | 0.28415 |
| 256 | 4165.3 | 5587.9 | 58.804 | 0.8872 | 0.31434 |
| 512 | 4249.7 | 5575.5 | 98.19 | 0.8708 | 0.36157 |

![Throughput](results/batch_median_samples_per_second.png)
![Memory](results/batch_peak_rss_mib.png)
![Accuracy](results/batch_final_val_accuracy.png)

### 4. Optimizer and schedule (ten epochs each)
| optimizer | scheduler | median_samples_per_second | peak_rss_mib | peak_cuda_allocated_mib | final_val_accuracy | final_val_loss |
| --- | --- | --- | --- | --- | --- | --- |
| SGD | StepLR | 4008.4 | 5579.4 | 37.727 | 0.901 | 0.28038 |
| SGD | CosineAnnealingLR | 4027.2 | 4290.5 | 37.727 | 0.904 | 0.27188 |
| SGD | ReduceLROnPlateau | 4045.3 | 4290.5 | 37.727 | 0.8998 | 0.28104 |
| Adam | StepLR | 4053.6 | 2516.7 | 37.807 | 0.9038 | 0.26632 |
| Adam | CosineAnnealingLR | 4029.5 | 2517 | 37.807 | 0.9062 | 0.26097 |
| Adam | ReduceLROnPlateau | 4015.5 | 1235.3 | 37.807 | 0.9058 | 0.26359 |

![Accuracy](results/scheduler_val_accuracy.png)
![LR](results/scheduler_learning_rate.png)

### 5. Gradient accumulation
Effective batch 256 vs physical batch 64 accumulated four times. Sum gradients are normalized by the actual group size, including a partial final group. Same seed and data order.

| epoch | direct_256_val_accuracy | accumulated_val_accuracy | direct_train_loss | accumulated_train_loss | absolute_accuracy_gap |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.8454 | 0.8456 | 0.61455 | 0.61455 | 0.0002 |
| 2 | 0.8666 | 0.8664 | 0.38252 | 0.38262 | 0.0002 |
| 3 | 0.878 | 0.8772 | 0.34029 | 0.34046 | 0.0008 |
| 4 | 0.886 | 0.886 | 0.31536 | 0.31548 | 0 |
| 5 | 0.8872 | 0.8872 | 0.29262 | 0.2927 | 0 |

Final absolute validation accuracy gap: 0.000000; within two percentage points: True.

![Accumulation](results/accumulation_val_accuracy.png)
![Loss](results/accumulation_train_loss.png)

### 6. Checkpoint resume
Training stops after epoch 3; a new model, optimizer and scheduler are reconstructed from a saved checkpoint containing epoch, history and RNG states. Training then continues to epoch 5 in the same MLflow run. Compare with the uninterrupted batch-128 run.

| epoch | continuous_accuracy | resumed_accuracy | continuous_train_loss | resumed_train_loss | absolute_accuracy_gap |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.8608 | 0.8608 | 0.53061 | 0.53061 | 0 |
| 2 | 0.871 | 0.871 | 0.34691 | 0.34691 | 0 |
| 3 | 0.8892 | 0.8892 | 0.30728 | 0.30728 | 0 |
| 4 | 0.892 | 0.892 | 0.2838 | 0.2838 | 0 |
| 5 | 0.897 | 0.897 | 0.2636 | 0.2636 | 0 |

Maximum accuracy gap: 0; maximum training-loss gap: 0; maximum parameter difference: 0. Curves match within 1e-4 tolerance: True.

![Resume](results/resume_val_accuracy.png)
![Loss](results/resume_train_loss.png)

### 7. Tracking and proposal
MLflow runs: `results/mlruns/`. Configurations, histories and checkpoints: `results/runs/`. The project proposal is in `project_proposal.md` and still requires instructor approval. Environment and package versions: `results/versions.txt`.

## Three suggested conclusions — review and rewrite in your own words before committing
1. The largest profiled stage was data_loading (86.83%). The highest measured worker throughput was with 8 workers (69505.8 samples/s); its median loading share was 14.0%. The preferable setting depends on visible loading wait, compute and worker overhead on this machine.
2. Batch 512 produced the highest median throughput (4249.7 samples/s), while Adam with CosineAnnealingLR achieved the highest validation accuracy among the ten-epoch optimizer/scheduler combinations (0.9062). Throughput, memory and accuracy should be considered together.
3. Accumulation changed final validation accuracy by 0.00000; the resumed run differed by at most 0 in validation accuracy and 0 in training loss. These measured differences determine whether accumulation and checkpoint recovery meet the stated tolerances; see verification.json.
