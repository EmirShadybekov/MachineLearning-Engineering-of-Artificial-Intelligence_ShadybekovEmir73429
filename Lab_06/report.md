# Lab 6: Training Pipelines and Project Proposal

**Course:** Machine Learning [CII5SE039CI], Group 03  
**Institution:** Faculty of Computer Science, Graphics and Architecture, Akademia Finansów i Biznesu Vistula w Warszawie  
**Instructor:** mgr. inż. Kumar Nalinaksh  
**Student:** Emir Shadybekov (Album: 73429)  
**Prescribed Reading:** Vijay Janapa Reddi, *Introduction to Machine Learning Systems: Principles and Practices of Engineering Artificially Intelligent Systems*, Chapter 8 AI Training (§8.7 Optimization Techniques), Chapter 5 (§5.5 Model Development), and Chapter 13 (§13.3 MLOps Key Components).

---

## 1. Goal

The objective of Laboratory 6 is to transition from ad-hoc model training scripts to a reproducible, observable, and fault-tolerant machine learning training pipeline built around our top-performing Lab 3 model (`FashionCNN`, 20,490 parameters on Fashion-MNIST):
1. **YAML-Driven Reproducible Pipeline & MLflow Tracking:** Decouple hyperparameters from training code into `config.yaml`, enforce deterministic seeding (`seed=42`), persist best/latest checkpoints, and log parameters, epoch-by-epoch metrics, and model artifacts via MLflow (`mlflow.db` + `mlflow_runs.csv`).
2. **CPU Bottleneck Profiling (`torch.profiler`):** Quantify the exact wall-clock and profiler CPU time share across Data Loading, Forward Pass, Backward Pass, and Optimizer Step within a full training epoch.
3. **DataLoader Worker Scaling Study:** Measure total epoch time, data wait time, and throughput across `num_workers` $\in \{0, 1, 2, 4, 8\}$ on Windows to pinpoint multiprocessing bottlenecks.
4. **Batch-Size Trade-Off Study:** Evaluate batch sizes $[32, 64, 128, 256, 512]$ over 5 epochs across throughput (`samples/s`), per-step tensor memory allocation, and held-out test accuracy.
5. **Learning Rate Schedulers & Optimizers:** Compare `StepLR`, `CosineAnnealingLR`, and `ReduceLROnPlateau` alongside `SGD + momentum (0.9)` vs. `Adam` under equal 10-epoch budgets.
6. **Gradient Accumulation & Fault-Tolerant Resumption:** Verify micro-batch gradient accumulation ($64 \times 4$ vs. native $256$) and demonstrate seamless training continuation after interrupting execution at Epoch 3.
7. **Individual Project Proposal:** Define a feasible end-to-end project (`Lab_06/project_proposal.md`) targeting strict edge deployment constraints ($\text{latency} \le 50\text{ ms}$, $\text{size} \le 5\text{ MB}$).

---

## 2. Method

- **Architecture & Dataset:** `FashionCNN` (`Conv2d(1,16) -> ReLU -> MaxPool -> Conv2d(16,32) -> ReLU -> MaxPool -> Flatten -> Linear(1568,10)`) trained on Fashion-MNIST (55,000 train / 5,000 validation / 10,000 test, normalized with $\mu=0.2860, \sigma=0.3530$).
- **YAML Config & MLflow:** All pipeline runs consume a unified YAML structure specifying `experiment`, `data`, `model`, `training`, and `checkpoints` (`src/train_pipeline.py`). MLflow logs all 14 comparative runs to a local SQLite backend (`results/mlflow.db`) and exports a consolidated summary to `results/mlflow_runs.csv`.
- **Profiling & Hardware Instrumentation:** `torch.profiler.profile(activities=[ProfilerActivity.CPU], schedule=schedule(wait=10, warmup=10, active=40))` with explicit `record_function` blocks isolates data loading, forward, backward, and optimizer steps (`src/profiler_study.py`) without trace-bloat artifacts. Per-step tensor memory allocation is captured via `profile_memory=True` alongside host `psutil` RSS (`src/studies.py`).
- **Deterministic Checkpointing:** Checkpoints store `epoch`, `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, accumulated `history`, and `torch.get_rng_state()`, enabling exact continuation across simulated interruptions.

---

## 3. Results Tables and Visual Evidence

### 3.1 Task 2: `torch.profiler` One-Epoch Breakdown (`num_workers=0`, live transforms)

| Pipeline Stage | Profiler Active Window CPU (ms) | Full Epoch Wall Time (ms) | Share of Profiled CPU Time (%) |
|:---|---:|---:|---:|
| **Data Loading** | 2,245.48 | 15,173.77 | **65.00%** |
| **Forward Pass** | 513.55 | 5,342.01 | **14.87%** |
| **Backward Pass** | 625.10 | 6,276.96 | **18.10%** |
| **Optimizer Step** | 70.40 | 471.96 | **2.04%** |

*Visualized in `results/profiler_breakdown.png`; full operator table in `results/profiler_table.txt`.*

Across the four measured stages, full-epoch elapsed shares were 55.65%, 19.59%, 23.02%, 1.73% respectively. The chart uses the active profiler window. Data loading dominates at **65.00%** of sampled CPU time when per-sample `PIL` image conversion and normalization execute synchronously in the main process (`num_workers=0`).

---

### 3.2 Task 3: `num_workers` Bottleneck Study (`[0, 1, 2, 4, 8]`)

| `num_workers` | Total Epoch Time (s) | Data Wait Time (s) | Compute Time (s) | Data Share (%) | Throughput (samples/s) |
|:---:|---:|---:|---:|---:|---:|
| **0** | 24.442 | 13.244 | 11.198 | 54.2% | 2,250.2 |
| **1** | **22.934** | **0.279** | 22.655 | 1.2% | **2,398.2** |
| **2** | 28.675 | 0.346 | 28.329 | 1.2% | 1,918.0 |
| **4** | 35.935 | 0.297 | 35.638 | 0.8% | 1,530.6 |
| **8** | 54.889 | 0.268 | 54.621 | 0.5% | 1,002.0 |

*Visualized in `results/workers_study.png` and saved in `results/workers_study.csv`.*

**Bottleneck Diagnosis:** Moving from `num_workers=0` to `1` slashes data stall time from $13.24\text{ s}$ ($54.2\%$) to $0.28\text{ s}$ ($1.2\%$), yielding peak throughput ($2,398.2\text{ samples/s}$). However, beyond `num_workers=1`, data loading is no longer the bottleneck—Windows `spawn` IPC overhead and CPU thread contention between worker processes and PyTorch compute threads double compute time ($22.66\text{ s} \to 54.62\text{ s}$), cutting throughput more than in half at `num_workers=8`.

---

### 3.3 Task 4: Batch-Size Study (`[32, 64, 128, 256, 512]`, 5 Epochs)

| Batch Size | Throughput (samples/s) | Step Tensor Alloc (MB) | Process RSS (MB) | Train Acc (%) | Val Acc (%) | Final Test Acc (%) |
|:---:|---:|---:|---:|---:|---:|---:|
| **32** | 3,021.3 | 31.84 | 3,415.3 | 92.05% | 90.40% | 90.13% |
| **64** | 3,727.3 | 62.67 | 3,208.4 | 91.37% | **90.58%** | **90.15%** |
| **128** | **3,746.3** | 124.33 | 3,400.2 | 90.61% | 89.82% | 89.49% |
| **256** | 3,490.2 | 247.64 | 3,209.0 | 89.44% | 88.92% | 88.83% |
| **512** | 3,254.6 | 494.25 | 3,438.3 | 88.32% | 87.80% | 87.64% |

*Visualized in `results/batch_size_study.png` and saved in `results/batch_size_study.csv`.*

Throughput peaks at **batch size 128** ($3,746.3\text{ samples/s}$) where vector utilization saturates CPU L2/L3 caches, before declining at batch 512 ($3,254.6\text{ samples/s}$) as working-set activations reach $494.25\text{ MB}$ and spill to main DRAM. Under a fixed 5-epoch budget, smaller batches (32/64) perform $4\times–16\times$ more optimizer updates per epoch and reach higher test accuracy ($90.15\%$ vs. $87.64\%$).

---

### 3.4 Task 5: Learning-Rate Schedulers & Optimizers (10-Epoch Budget, Batch 128)

| Run Name | Optimizer | Initial LR | Scheduler | Final Train Loss | Best Val Acc (%) | Final Test Acc (%) | Mean Epoch Time (s) |
|:---|:---|:---:|:---|---:|---:|---:|---:|
| `Adam_StepLR` | Adam | 0.001 | `StepLR` | 0.2201 | 90.76% | 90.27% | 15.23 |
| `Adam_CosineAnnealingLR` | Adam | 0.001 | `CosineAnnealingLR` | 0.2140 | 90.64% | 90.32% | 14.14 |
| `Adam_ReduceLROnPlateau` | Adam | 0.001 | `ReduceLROnPlateau` | 0.2108 | **91.06%** | 90.53% | 10.66 |
| `SGD_Momentum_Cosine` | SGD (`m=0.9`) | 0.020 | `CosineAnnealingLR` | **0.1901** | 90.84% | **91.05%** | **9.09** |

*Visualized in `results/scheduler_optimizer_curves.png` and logged in `results/scheduler_optimizer_study.csv` & `results/mlflow_runs.csv`.*

---

### 3.5 Task 6: Gradient Accumulation (`256` Native vs. `64 x 4` Emulated, 5 Epochs)

| Mode | Micro-Batch | Accum Steps | Effective Batch | Epoch 1 Loss | Epoch 5 Loss | Final Val Acc (%) | Final Test Acc (%) | Throughput (samples/s) |
|:---|:---:|:---:|:---:|---:|---:|---:|---:|---:|
| **Native_Batch_256** | 256 | 1 | 256 | 0.6159 | 0.2942 | 88.92% | 88.83% | 5,476.0 |
| **Accum_Batch_64x4** | 64 | 4 | 256 | 0.6159 | 0.2941 | 88.82% | 88.81% | **5,901.6** |

*Visualized in `results/grad_accumulation.png` and saved in `results/grad_accumulation.csv`.*

Because `FashionCNN` contains no `BatchNorm` layers, scaling loss by $1/4$ over 4 micro-batches of 64 produces nearly identical gradient steps to native batch 256 (`Epoch 5 Loss`: $0.2941$ vs. $0.2942$; `Test Acc`: $88.81\%$ vs. $88.83\%$) while cutting per-step activation memory by $4\times$.

---

### 3.6 Task 7: Interrupt at Epoch 3 & Checkpoint Resumption Verification

| Epoch | Uninterrupted Train Loss | Resumed Train Loss | Abs Loss Diff | Uninterrupted Val Acc (%) | Resumed Val Acc (%) | Learning Rate |
|:---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.5347 | 0.5347 | 0.00000 | 86.44% | 86.44% | 0.001000 |
| 2 | 0.3499 | 0.3499 | 0.00000 | 87.80% | 87.80% | 0.000933 |
| **3 (Interrupt)** | 0.3034 | 0.3034 | **0.00000** | 88.70% | 88.70% | 0.000750 |
| **4 (Resumed)** | 0.2790 | 0.2790 | **0.00000** | 89.26% | 89.26% | 0.000500 |
| 5 | 0.2614 | 0.2614 | 0.00000 | 89.46% | 89.46% | 0.000250 |
| 6 | 0.2502 | 0.2502 | 0.00000 | 89.72% | 89.72% | 0.000067 |

*Visualized in `results/checkpoint_resume.png` and saved in `results/checkpoint_resume.csv`.*

Persisting model weights, Adam momentum moments, `CosineAnnealingLR` state, and PyTorch PRNG state yields **zero discrepancy** (`0.00000` loss difference) across simulated preemption at Epoch 3.

---

### 3.7 Task 8: Individual Project Proposal
The [one-page Individual Project Proposal](project_proposal.pdf) is documented in [`Lab_06/project_proposal.md`](./project_proposal.md) for **Emir Shadybekov (ID: 73429)**, targeting edge-ready Fashion-MNIST deployment under $\le 50\text{ ms}$ latency and $\le 5\text{ MB}$ artifact size constraints.

---

## 4. Three Conclusions in Your Own Words

1. **Always Profile Before Tuning Infrastructure (`num_workers` & Data Bottlenecks):**  
   `torch.profiler` revealed that 65.00% of sampled CPU time was spent decoding and normalizing images rather than computing gradients. Offloading transforms to 1 background worker cut data stall from 54.2% to 1.2%, but blindly scaling workers to 4 or 8 on Windows degraded end-to-end throughput by more than half because inter-process serialization and CPU thread oversubscription starved forward/backward compute.

2. **Hardware Cache Residency and Optimizer Geometry Govern Effective Batch Scaling:**  
   Increasing batch size does not scale linearly on CPUs: throughput peaked at batch 128 ($3,746.3\text{ samples/s}$) and dropped once per-step tensor allocations exceeded cache capacity at batch 512 ($494.25\text{ MB}$), while gradient accumulation ($64 \times 4$) reproduced batch-256 convergence ($88.81\%$ vs. $88.83\%$) with $4\times$ lower activation footprint. Under a fixed 10-epoch budget, well-tuned `SGD + momentum (0.9)` paired with cosine annealing outperformed `Adam` both in wall-clock epoch speed ($9.09\text{ s}$ vs. $10.66\text{–}15.23\text{ s}$) and test accuracy ($91.05\%$ vs. $90.27\text{–}90.53\%$).

3. **Resume accuracy at recorded precision:**  
   Saving model parameters alone breaks learning-rate decay trajectories and resets optimizer momentum buffers upon restart. By persisting optimizer moment estimates, scheduler state dictionaries, and the RNG generator state alongside the weights, an interrupted job resumed at Epoch 3 tracks an uninterrupted 6-epoch run with zero loss difference at the reported precision, which is essential for spot-instance and preemptible cluster training.
