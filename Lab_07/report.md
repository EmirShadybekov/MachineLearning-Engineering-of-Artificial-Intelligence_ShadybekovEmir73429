# Lab 7 — Compression on Fashion-MNIST

The saved 997,434-parameter teacher scored 92.86% on all 10,000 test images. The 0% rows reuse that checkpoint. Each nonzero pruning level starts from the same weights and uses three epochs on the same 1,024 seeded training examples to limit CPU cost. This short recovery budget may penalize aggressive pruning.

![Accuracy by pruning method](results/pruning_sparsity_curves.png)

At 90% sparsity, global ranking retained 91.71% accuracy, versus 64.31% with a quota for each layer. The latter forces even small, sensitive layers to lose most connections. [Compressed CSR storage](results/sparse_storage_latency.csv) fell to 489.9 KiB versus 3,900.4 KiB dense. Dense kernels still process zero entries. Timing varied even for identical tensor shapes, so these measurements cannot establish a sparse speedup. Removing half the convolution filters physically reduced the network to 476,474 parameters and retained 90.46% accuracy.

Both [students](results/distillation_comparison.csv) used 10,000 seeded examples for eight epochs. The plain student reached 85.89% and distillation reached 85.01%. The student distribution is the target argument of PyTorch KL divergence to compute KL(student || teacher), with T=4 and equal loss weights. The 0.88 percentage point deficit gives no evidence of improvement in this run.

[Efficiency table](results/ch9_efficiency_pillars.csv) · [Pruning measurements](results/pruning_results.csv)

The smaller student uses about 13% of teacher MACs, a compute proxy for energy. For the 89% project target, structured pruning is the better compact FP32 option. Direct energy estimates appear in Lab 9.
