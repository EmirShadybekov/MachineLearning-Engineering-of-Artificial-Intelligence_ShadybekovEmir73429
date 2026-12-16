# Lab 6. Training the Fashion-MNIST CNN

I used the CNN from Lab 3 to compare training speed and accuracy. The [YAML file](config.yaml) sets the seed, loader, optimizer, schedule and checkpoint paths. MLflow records parameters, metrics and artifacts. The [run table](results/mlflow_runs.csv) includes the corrected accumulation comparison.

## Where the time went

| Stage | Full epoch, seconds | Wall time share | Profiled CPU share |
|---|---:|---:|---:|
| Loading | 15.174 | 55.65% | 65.00% |
| Forward | 5.342 | 19.59% | 14.87% |
| Backward | 6.277 | 23.02% | 18.10% |
| Optimizer | 0.472 | 1.73% | 2.04% |

The [profiler](results/profiler_breakdown.csv) sampled 40 active steps. Full-epoch timings cover all batches. Loading and normalizing images took the most time. [One worker](results/workers_study.csv) gave 2,398 samples/s, compared with 2,250 at zero and 1,002 at eight. Extra processes added overhead on this CPU.

## Training comparisons

For the remaining runs I used preloaded tensors. [Batch 128](results/batch_size_study.csv) had the highest throughput at 3,746 samples/s. Batch 64 gave the best five-epoch accuracy at 90.15%. The CSV distinguishes peak Python heap, process RSS and summed tensor allocations. The last measure includes nested profiler events and cannot be interpreted as peak RAM.

![Batch sizes](results/batch_size_study.png)

| Optimizer | Schedule | Test accuracy after 10 epochs |
|---|---|---:|
| Adam | StepLR | 90.27% |
| Adam | CosineAnnealingLR | 90.32% |
| Adam | ReduceLROnPlateau | 90.53% |
| SGD with momentum 0.9 | CosineAnnealingLR | 91.05% |

[SGD with cosine decay](results/scheduler_optimizer_study.csv) scored highest on this split. The starting learning rates were 0.02 for SGD and 0.001 for Adam, so the comparison applies to these settings.

Four batches of 64 gave 88.77% test accuracy, compared with 88.83% for a native batch of 256. The last update had 216 examples. I weighted each mean loss by its actual share of the group so the shorter final batch counted correctly. [Accumulation results](results/grad_accumulation.csv)

I saved the model, optimizer, schedule and random state at epoch three. After resuming, loss and validation accuracy matched the uninterrupted run at the recorded precision for all six epochs. Both finished at 89.72% validation accuracy. [Checkpoint comparison](results/checkpoint_resume.csv)

[Individual project proposal](project_proposal.pdf)
