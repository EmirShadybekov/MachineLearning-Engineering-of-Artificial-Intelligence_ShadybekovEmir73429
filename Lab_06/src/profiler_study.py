"""
Lab 6: Tasks 2 & 3 - PyTorch Profiler Breakdown & num_workers Bottleneck Study
Course: Machine Learning [CII5SE039CI], Group 03
Author: Emir Shadybekov (Album: 73429)
"""

import os
import time
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.profiler import profile, ProfilerActivity, record_function, schedule

from model import FashionCNN, set_seed
from data import get_dataloaders


def run_profiler_epoch(lab_dir: str, results_dir: str):
    """Task 2: Profile one full training epoch with torch.profiler (using schedule to prevent trace bloat)."""
    set_seed(42)
    device = torch.device("cpu")
    data_root = os.path.abspath(os.path.join(lab_dir, "..", "data"))
    train_loader, _, _ = get_dataloaders(
        root_data_dir=data_root, batch_size=128, num_workers=0, seed=42, preloaded=False
    )

    model = FashionCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    model.train()

    loader_iter = iter(train_loader)
    t_data_ms = 0.0
    t_fwd_ms = 0.0
    t_bwd_ms = 0.0
    t_opt_ms = 0.0

    # Profile across full 1 epoch with active window of 40 batches (after 10 wait + 10 warmup)
    with profile(
        activities=[ProfilerActivity.CPU],
        schedule=schedule(wait=10, warmup=10, active=40, repeat=1),
        record_shapes=True,
    ) as prof:
        while True:
            t0 = time.perf_counter()
            with record_function("data_loading"):
                try:
                    x, y = next(loader_iter)
                except StopIteration:
                    break
            t1 = time.perf_counter()
            t_data_ms += (t1 - t0) * 1000.0

            with record_function("forward_pass"):
                optimizer.zero_grad()
                logits = model(x)
                loss = criterion(logits, y)
            t2 = time.perf_counter()
            t_fwd_ms += (t2 - t1) * 1000.0

            with record_function("backward_pass"):
                loss.backward()
            t3 = time.perf_counter()
            t_bwd_ms += (t3 - t2) * 1000.0

            with record_function("optimizer_step"):
                optimizer.step()
            t4 = time.perf_counter()
            t_opt_ms += (t4 - t3) * 1000.0

            prof.step()

    events = {e.key: e for e in prof.key_averages()}
    phase_map = [
        ("Data Loading", "data_loading", t_data_ms),
        ("Forward Pass", "forward_pass", t_fwd_ms),
        ("Backward Pass", "backward_pass", t_bwd_ms),
        ("Optimizer Step", "optimizer_step", t_opt_ms),
    ]

    prof_total_ms = sum(events[k].cpu_time_total / 1000.0 for _, k, _ in phase_map if k in events)
    wall_total_ms = sum(w for _, _, w in phase_map)

    rows = []
    for label, key, wall_ms in phase_map:
        p_ms = events[key].cpu_time_total / 1000.0 if key in events else wall_ms
        share = (p_ms / prof_total_ms * 100.0) if prof_total_ms > 0 else (wall_ms / wall_total_ms * 100.0)
        rows.append({
            "Stage": label,
            "Profiler Window CPU Time (ms)": round(p_ms, 2),
            "Full Epoch Wall Time (ms)": round(wall_ms, 2),
            "Share of Profiled CPU Time (%)": round(share, 2),
        })

    df_prof = pd.DataFrame(rows)
    csv_path = os.path.join(results_dir, "profiler_breakdown.csv")
    df_prof.to_csv(csv_path, index=False)

    table_txt = prof.key_averages().table(sort_by="cpu_time_total", row_limit=20)
    with open(os.path.join(results_dir, "profiler_table.txt"), "w", encoding="utf-8") as f:
        f.write(table_txt)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    colors = ["#4c72b0", "#55a868", "#c44e52", "#8172b3"]

    axes[0].bar(df_prof["Stage"], df_prof["Full Epoch Wall Time (ms)"], color=colors)
    axes[0].set_ylabel("Full Epoch Time (ms)")
    axes[0].set_title("One-Epoch Time Breakdown (torch.profiler)", fontweight="bold")
    axes[0].grid(axis="y", linestyle=":", alpha=0.6)
    for i, v in enumerate(df_prof["Full Epoch Wall Time (ms)"]):
        axes[0].text(i, v + max(df_prof["Full Epoch Wall Time (ms)"]) * 0.02, f"{v:.0f} ms", ha="center", fontsize=9)

    axes[1].pie(
        df_prof["Share of Profiled CPU Time (%)"],
        labels=df_prof["Stage"],
        autopct="%1.1f%%",
        colors=colors,
        startangle=140,
    )
    axes[1].set_title("Profiler Share of Time (%)", fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "profiler_breakdown.png"), dpi=300)
    plt.close()

    print("\n[Task 2] torch.profiler One-Epoch Breakdown:")
    print(df_prof.to_string(index=False))
    return df_prof


def run_num_workers_study(lab_dir: str, results_dir: str):
    """Task 3: Vary num_workers in [0, 1, 2, 4, 8] and plot bottleneck."""
    worker_counts = [0, 1, 2, 4, 8]
    data_root = os.path.abspath(os.path.join(lab_dir, "..", "data"))
    device = torch.device("cpu")

    rows = []
    for nw in worker_counts:
        set_seed(42)
        train_loader, _, _ = get_dataloaders(
            root_data_dir=data_root, batch_size=128, num_workers=nw, seed=42, preloaded=False
        )
        model = FashionCNN().to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=1e-3)
        model.train()

        t_ep0 = time.perf_counter()
        data_t = 0.0
        n_samples = 0
        loader_iter = iter(train_loader)
        while True:
            td0 = time.perf_counter()
            try:
                x, y = next(loader_iter)
            except StopIteration:
                break
            data_t += time.perf_counter() - td0
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            n_samples += x.size(0)
        epoch_time = time.perf_counter() - t_ep0
        compute_time = epoch_time - data_t

        rows.append({
            "num_workers": nw,
            "Total Epoch Time (s)": round(epoch_time, 3),
            "Data Loading Time (s)": round(data_t, 3),
            "Compute Time (s)": round(compute_time, 3),
            "Data Share (%)": round(data_t / epoch_time * 100.0, 1),
            "Throughput (samples/s)": round(n_samples / epoch_time, 1),
        })
        print(
            f"  num_workers={nw} | Total={epoch_time:.2f}s | Data={data_t:.2f}s ({data_t/epoch_time*100:.1f}%) | "
            f"Compute={compute_time:.2f}s | {n_samples/epoch_time:.1f} samples/s"
        )

    df_workers = pd.DataFrame(rows)
    df_workers.to_csv(os.path.join(results_dir, "workers_study.csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    x_pos = range(len(worker_counts))
    labels = [str(w) for w in worker_counts]

    axes[0].plot(x_pos, df_workers["Total Epoch Time (s)"], "o-", label="Total Epoch Time", color="#1f77b4", linewidth=2)
    axes[0].plot(x_pos, df_workers["Data Loading Time (s)"], "s--", label="Data Wait + IPC Time", color="#d62728", linewidth=2)
    axes[0].plot(x_pos, df_workers["Compute Time (s)"], "^:", label="Forward+Backward+Step", color="#2ca02c", linewidth=2)
    axes[0].set_xticks(list(x_pos))
    axes[0].set_xticklabels(labels)
    axes[0].set_xlabel("num_workers")
    axes[0].set_ylabel("Time per Epoch (s)")
    axes[0].set_title("Epoch & Data-Loading Time vs. num_workers", fontweight="bold")
    axes[0].legend()
    axes[0].grid(True, linestyle=":", alpha=0.6)

    axes[1].bar(labels, df_workers["Throughput (samples/s)"], color="#1f77b4")
    axes[1].set_xlabel("num_workers")
    axes[1].set_ylabel("Throughput (samples/s)")
    axes[1].set_title("Training Throughput vs. num_workers", fontweight="bold")
    axes[1].grid(axis="y", linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "workers_study.png"), dpi=300)
    plt.close()

    print("\n[Task 3] num_workers Study Summary:")
    print(df_workers.to_string(index=False))
    return df_workers
