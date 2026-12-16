"""
Lab 6: Tasks 4, 5, 6, 7 - Batch Size, LR Schedulers & Optimizers, Gradient Accumulation, Checkpoint Resume
Course: Machine Learning [CII5SE039CI], Group 03
Author: Emir Shadybekov (Album: 73429)
"""

import os
import copy
import time
import psutil
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.profiler import profile, ProfilerActivity

from model import FashionCNN, set_seed
from data import get_dataloaders
from train_pipeline import run_training_from_config


def measure_step_tensor_memory_mb(batch_size: int) -> float:
    """Measure PyTorch CPU tensor memory footprint for one forward+backward+step at batch_size."""
    set_seed(42)
    model = FashionCNN()
    x = torch.randn(batch_size, 1, 28, 28)
    y = torch.randint(0, 10, (batch_size,))
    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        opt.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        opt.step()

    total_alloc_bytes = sum(max(0, e.cpu_memory_usage) for e in prof.key_averages())
    return total_alloc_bytes / (1024.0 * 1024.0)


def run_batch_size_study(base_cfg: dict, lab_dir: str, results_dir: str):
    """Task 4: Batch-size study [32, 64, 128, 256, 512], 5 epochs each."""
    batch_sizes = [32, 64, 128, 256, 512]
    proc = psutil.Process(os.getpid())
    rows = []

    for bs in batch_sizes:
        print(f"\n--- Batch Size Study: batch_size={bs} ---")
        cfg = copy.deepcopy(base_cfg)
        cfg["experiment"]["run_name"] = f"batch_size_{bs}"
        cfg["data"]["batch_size"] = bs
        cfg["training"]["epochs"] = 5
        cfg["training"]["scheduler"] = "none"
        cfg["checkpoints"]["save_every_epoch"] = False

        step_mem_mb = measure_step_tensor_memory_mb(bs)
        res = run_training_from_config(cfg, lab_dir=lab_dir, use_mlflow=True)
        rss_mb = proc.memory_info().rss / (1024.0 * 1024.0)

        rows.append({
            "Batch Size": bs,
            "Throughput (samples/s)": round(res["avg_throughput_samples_s"], 1),
            "Step Tensor Memory (MB)": round(step_mem_mb, 2),
            "Process RSS (MB)": round(rss_mb, 1),
            "Peak Py Heap (MB)": round(res["peak_mem_mb"], 2),
            "Final Train Acc (%)": round(res["history"]["train_acc"].iloc[-1] * 100.0, 2),
            "Final Val Acc (%)": round(res["history"]["val_acc"].iloc[-1] * 100.0, 2),
            "Final Test Acc (%)": round(res["test_acc"] * 100.0, 2),
        })

    df_bs = pd.DataFrame(rows)
    df_bs.to_csv(os.path.join(results_dir, "batch_size_study.csv"), index=False)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    bs_labels = [str(b) for b in batch_sizes]

    axes[0].plot(bs_labels, df_bs["Throughput (samples/s)"], "o-", color="#1f77b4", linewidth=2)
    axes[0].set_xlabel("Batch Size")
    axes[0].set_ylabel("Throughput (samples/s)")
    axes[0].set_title("Training Throughput vs. Batch Size", fontweight="bold")
    axes[0].grid(True, linestyle=":", alpha=0.6)

    axes[1].plot(bs_labels, df_bs["Step Tensor Memory (MB)"], "s-", color="#d62728", linewidth=2)
    axes[1].set_xlabel("Batch Size")
    axes[1].set_ylabel("Step Tensor Allocation (MB)")
    axes[1].set_title("Per-Step Tensor Memory vs. Batch Size", fontweight="bold")
    axes[1].grid(True, linestyle=":", alpha=0.6)

    axes[2].plot(bs_labels, df_bs["Final Test Acc (%)"], "^-", color="#2ca02c", linewidth=2)
    axes[2].set_xlabel("Batch Size")
    axes[2].set_ylabel("5-Epoch Test Accuracy (%)")
    axes[2].set_title("Final Accuracy vs. Batch Size", fontweight="bold")
    axes[2].grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "batch_size_study.png"), dpi=300)
    plt.close()

    print("\n[Task 4] Batch Size Study Summary:")
    print(df_bs.to_string(index=False))
    return df_bs


def run_scheduler_and_optimizer_study(base_cfg: dict, lab_dir: str, results_dir: str):
    """Task 5: Compare StepLR, CosineAnnealingLR, ReduceLROnPlateau, and SGD+momentum vs Adam (10 epochs)."""
    experiments = [
        ("Adam_StepLR", "adam", 1e-3, "steplr"),
        ("Adam_CosineAnnealingLR", "adam", 1e-3, "cosine"),
        ("Adam_ReduceLROnPlateau", "adam", 1e-3, "plateau"),
        ("SGD_Momentum_Cosine", "sgd", 0.02, "cosine"),
    ]

    summary_rows = []
    histories = {}

    for label, opt_name, lr, sched_name in experiments:
        print(f"\n--- Scheduler/Optimizer Study: {label} (10 epochs) ---")
        cfg = copy.deepcopy(base_cfg)
        cfg["experiment"]["run_name"] = label
        cfg["training"]["epochs"] = 10
        cfg["training"]["optimizer"] = opt_name
        cfg["training"]["lr"] = lr
        cfg["training"]["scheduler"] = sched_name
        cfg["checkpoints"]["save_every_epoch"] = False

        res = run_training_from_config(cfg, lab_dir=lab_dir, use_mlflow=True)
        hist = res["history"]
        histories[label] = hist

        summary_rows.append({
            "Run Name": label,
            "Optimizer": opt_name.upper() + (" (m=0.9)" if opt_name == "sgd" else ""),
            "Initial LR": lr,
            "Scheduler": sched_name,
            "Final Train Loss": round(hist["train_loss"].iloc[-1], 4),
            "Final Val Acc (%)": round(hist["val_acc"].iloc[-1] * 100.0, 2),
            "Best Val Acc (%)": round(res["best_val_acc"] * 100.0, 2),
            "Final Test Acc (%)": round(res["test_acc"] * 100.0, 2),
            "Mean Epoch Time (s)": round(hist["epoch_time_s"].mean(), 2),
        })

    df_sched = pd.DataFrame(summary_rows)
    df_sched.to_csv(os.path.join(results_dir, "scheduler_optimizer_study.csv"), index=False)

    # Save per-epoch curves CSV
    curve_frames = []
    for label, h in histories.items():
        hc = h.copy()
        hc["run"] = label
        curve_frames.append(hc)
    pd.concat(curve_frames, ignore_index=True).to_csv(
        os.path.join(results_dir, "scheduler_optimizer_curves.csv"), index=False
    )

    # Plot validation accuracy & LR schedules
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for label, h in histories.items():
        axes[0].plot(h["epoch"], h["val_acc"] * 100.0, marker="o", markersize=4, label=label)
        axes[1].plot(h["epoch"], h["train_loss"], marker="s", markersize=4, label=label)
        axes[2].plot(h["epoch"], h["lr"], marker="^", markersize=4, label=label)

    axes[0].set_title("Validation Accuracy (10 Epochs)", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Val Accuracy (%)")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, linestyle=":", alpha=0.6)

    axes[1].set_title("Training Loss Curves (10 Epochs)", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, linestyle=":", alpha=0.6)

    axes[2].set_title("Learning Rate Trajectory", fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Learning Rate")
    axes[2].set_yscale("log")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "scheduler_optimizer_curves.png"), dpi=300)
    plt.close()

    print("\n[Task 5] Scheduler & Optimizer Study Summary:")
    print(df_sched.to_string(index=False))
    return df_sched


def run_gradient_accumulation_study(base_cfg: dict, lab_dir: str, results_dir: str):
    """Task 6: Emulate batch 256 with batch 64 + grad_accum_steps=4 over 5 epochs."""
    configs = [
        ("Native_Batch_256", 256, 1),
        ("Accum_Batch_64x4", 64, 4),
    ]
    rows = []
    hist_map = {}

    for label, bs, accum in configs:
        print(f"\n--- Gradient Accumulation Study: {label} ---")
        cfg = copy.deepcopy(base_cfg)
        cfg["experiment"]["run_name"] = label
        cfg["data"]["batch_size"] = bs
        cfg["training"]["grad_accum_steps"] = accum
        cfg["training"]["epochs"] = 5
        cfg["training"]["scheduler"] = "none"
        cfg["checkpoints"]["save_every_epoch"] = False

        res = run_training_from_config(cfg, lab_dir=lab_dir, use_mlflow=True)
        hist = res["history"]
        hist_map[label] = hist

        rows.append({
            "Mode": label,
            "Micro-Batch Size": bs,
            "Accumulation Steps": accum,
            "Effective Batch Size": bs * accum,
            "Epoch 1 Loss": round(hist["train_loss"].iloc[0], 4),
            "Epoch 5 Loss": round(hist["train_loss"].iloc[-1], 4),
            "Final Val Acc (%)": round(hist["val_acc"].iloc[-1] * 100.0, 2),
            "Final Test Acc (%)": round(res["test_acc"] * 100.0, 2),
            "Throughput (samples/s)": round(res["avg_throughput_samples_s"], 1),
        })

    df_accum = pd.DataFrame(rows)
    df_accum.to_csv(os.path.join(results_dir, "grad_accumulation.csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for label, h in hist_map.items():
        style = "o-" if "Native" in label else "s--"
        axes[0].plot(h["epoch"], h["train_loss"], style, linewidth=2, label=label)
        axes[1].plot(h["epoch"], h["val_acc"] * 100.0, style, linewidth=2, label=label)

    axes[0].set_title("Training Loss: Native B256 vs. B64 x Accum 4", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Training Loss")
    axes[0].legend()
    axes[0].grid(True, linestyle=":", alpha=0.6)

    axes[1].set_title("Validation Accuracy: Native B256 vs. B64 x Accum 4", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Val Accuracy (%)")
    axes[1].legend()
    axes[1].grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "grad_accumulation.png"), dpi=300)
    plt.close()

    print("\n[Task 6] Gradient Accumulation Summary:")
    print(df_accum.to_string(index=False))
    return df_accum


def run_checkpoint_resume_study(base_cfg: dict, lab_dir: str, results_dir: str):
    """Task 7: Interrupt at epoch 3, resume from checkpoint to epoch 6, compare vs uninterrupted 1..6."""
    print("\n--- Checkpoint Resume Study: Uninterrupted Baseline (Epochs 1..6) ---")
    cfg_full = copy.deepcopy(base_cfg)
    cfg_full["experiment"]["run_name"] = "uninterrupted_6ep"
    cfg_full["training"]["epochs"] = 6
    res_full = run_training_from_config(cfg_full, lab_dir=lab_dir, use_mlflow=True)
    h_full = res_full["history"].copy()
    h_full["mode"] = "Uninterrupted (1-6)"

    print("\n--- Checkpoint Resume Study: Phase 1 (Interrupt after Epoch 3) ---")
    cfg_p1 = copy.deepcopy(base_cfg)
    cfg_p1["experiment"]["run_name"] = "interrupted_resumed_6ep"
    cfg_p1["training"]["epochs"] = 6
    res_p1 = run_training_from_config(cfg_p1, lab_dir=lab_dir, use_mlflow=False, stop_after_epoch=3)
    ckpt_epoch3 = res_p1["last_ckpt_path"]
    print(f"  [Simulated SIGINT Interrupt at Epoch 3] Saved checkpoint: {ckpt_epoch3}")

    print("\n--- Checkpoint Resume Study: Phase 2 (Resume Epoch 4..6 from Checkpoint) ---")
    res_p2 = run_training_from_config(cfg_p1, lab_dir=lab_dir, use_mlflow=True, resume_path=ckpt_epoch3)
    h_resumed = res_p2["history"].copy()
    h_resumed["mode"] = "Interrupted @3 + Resumed (4-6)"

    df_compare = pd.DataFrame({
        "Epoch": h_full["epoch"],
        "Uninterrupted Train Loss": h_full["train_loss"].round(4),
        "Resumed Train Loss": h_resumed["train_loss"].round(4),
        "Loss Diff": (h_full["train_loss"] - h_resumed["train_loss"]).abs().round(5),
        "Uninterrupted Val Acc (%)": (h_full["val_acc"] * 100.0).round(2),
        "Resumed Val Acc (%)": (h_resumed["val_acc"] * 100.0).round(2),
        "LR": h_resumed["lr"].round(6),
    })
    df_compare.to_csv(os.path.join(results_dir, "checkpoint_resume.csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(h_full["epoch"], h_full["train_loss"], "o-", label="Uninterrupted (1-6)", color="#1f77b4", linewidth=2)
    axes[0].plot(h_resumed["epoch"][:3], h_resumed["train_loss"][:3], "s--", label="Pre-Interrupt (1-3)", color="#ff7f0e", linewidth=2)
    axes[0].plot(h_resumed["epoch"][2:], h_resumed["train_loss"][2:], "^:", label="Resumed (3->6)", color="#2ca02c", linewidth=2)
    axes[0].axvline(3, color="red", linestyle="-.", alpha=0.7, label="Interrupt @ Epoch 3")
    axes[0].set_title("Training Loss Continuity Across Resume", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Training Loss")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, linestyle=":", alpha=0.6)

    axes[1].plot(h_full["epoch"], h_full["val_acc"] * 100.0, "o-", label="Uninterrupted (1-6)", color="#1f77b4", linewidth=2)
    axes[1].plot(h_resumed["epoch"], h_resumed["val_acc"] * 100.0, "^--", label="Interrupted & Resumed", color="#2ca02c", linewidth=2)
    axes[1].axvline(3, color="red", linestyle="-.", alpha=0.7, label="Interrupt @ Epoch 3")
    axes[1].set_title("Validation Accuracy Continuity Across Resume", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Val Accuracy (%)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "checkpoint_resume.png"), dpi=300)
    plt.close()

    print("\n[Task 7] Checkpoint Resume Comparison:")
    print(df_compare.to_string(index=False))
    return df_compare
