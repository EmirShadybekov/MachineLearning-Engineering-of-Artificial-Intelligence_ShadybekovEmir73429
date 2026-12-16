"""
Lab 9: Tasks 5 & 6 - Roofline Analysis (MatMul vs Element-Wise Add) & CodeCarbon Energy/CO2 Estimates
Course: Machine Learning [CII5SE039CI], Group 03
Author: Emir Shadybekov (Album: 73429)
"""

import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from codecarbon import OfflineEmissionsTracker as EmissionsTracker


def run_roofline_experiment(results_dir: str):
    """
    Task 5:
    - Time MatMul sizes [128, 256, 512, 1024, 2048], compute FLOP/s = 2*n^3 / time.
      Arithmetic Intensity AI = (2*n^3) / (3 * 4 * n^2) = n / 6 FLOP/byte.
    - Time element-wise add on large vector N = 16,777,216 float32 (192 MB total DRAM traffic),
      compute achieved memory bandwidth = 3*4*N / time, AI = N / (3*4*N) = 1/12 = 0.0833 FLOP/byte.
    - Compare against host Intel Core i5-13420H + Dual-Channel DDR4-3200 peaks.
    """
    torch.set_num_threads(4)
    torch.manual_seed(42)

    # Intel Core i5-13420H (4P + 4E, AVX2 FMA) + Dual-channel DDR4-3200 specs
    published_bw_gb_s = 51.2     # 2 channels * 8 bytes * 3.2 GT/s
    estimated_peak_gflops = 4 * 4.6 * 32  # optimistic four P-core AVX2 ceiling at max turbo
    ridge_point = estimated_peak_gflops / published_bw_gb_s  # FLOP/byte

    records = []

    # 1. Element-wise Add (memory-bound workload)
    N = 16_777_216  # 64 MB per tensor -> 192 MB > 12 MB L3 cache
    a = torch.randn(N, dtype=torch.float32)
    b = torch.randn(N, dtype=torch.float32)
    for _ in range(5):
        _ = a + b
    add_times = []
    for _ in range(30):
        t0 = time.perf_counter()
        _ = a + b
        add_times.append(time.perf_counter() - t0)
    add_t = float(np.median(add_times))
    bytes_moved = 3 * 4 * N
    achieved_bw_gb_s = (bytes_moved / add_t) / 1e9
    add_gflops = (N / add_t) / 1e9
    add_ai = N / bytes_moved  # 1/12 = 0.0833 FLOP/byte

    records.append({
        "Workload": f"Element-wise Add (N={N:,})",
        "Size / Dim": N,
        "Median Time (ms)": round(add_t * 1000.0, 3),
        "Arithmetic Intensity (FLOP/Byte)": round(add_ai, 4),
        "Achieved GFLOP/s": round(add_gflops, 2),
        "Achieved Bandwidth (GB/s)": round(achieved_bw_gb_s, 2),
        "Classification": "Memory-Bound",
    })

    # 2. Matrix Multiplications [128, 256, 512, 1024, 2048]
    for n in [128, 256, 512, 1024, 2048]:
        m1 = torch.randn(n, n, dtype=torch.float32)
        m2 = torch.randn(n, n, dtype=torch.float32)
        reps = 100 if n <= 512 else (30 if n == 1024 else 10)
        for _ in range(5):
            _ = torch.matmul(m1, m2)
        mm_times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            _ = torch.matmul(m1, m2)
            mm_times.append(time.perf_counter() - t0)
        mm_t = float(np.median(mm_times))
        flops = 2.0 * (n ** 3)
        gflops = (flops / mm_t) / 1e9
        ai = flops / (3.0 * 4.0 * (n ** 2))  # n / 6
        bw = (3.0 * 4.0 * (n ** 2) / mm_t) / 1e9
        cls = "Compute-Bound" if ai >= ridge_point else "Transition / Cache-Bound"
        records.append({
            "Workload": f"MatMul ({n}x{n})",
            "Size / Dim": n,
            "Median Time (ms)": round(mm_t * 1000.0, 3),
            "Arithmetic Intensity (FLOP/Byte)": round(ai, 2),
            "Achieved GFLOP/s": round(gflops, 2),
            "Achieved Bandwidth (GB/s)": round(bw, 2),
            "Classification": cls,
        })

    df_roof = pd.DataFrame(records)
    df_roof.to_csv(os.path.join(results_dir, "roofline.csv"), index=False)

    # Plot Roofline diagram
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ai_grid = np.logspace(-1.5, 3.0, 400)
    roof = np.minimum(estimated_peak_gflops, ai_grid * published_bw_gb_s)
    ax.loglog(ai_grid, roof, "k-", linewidth=2.5, label=f"Hardware Roof (Peak={estimated_peak_gflops:.0f} GFLOP/s, BW={published_bw_gb_s:.1f} GB/s)")
    ax.axvline(ridge_point, color="gray", linestyle="--", alpha=0.7, label=f"Ridge Point ({ridge_point:.1f} FLOP/Byte)")

    for i, row in df_roof.iterrows():
        color = "#d62728" if "Add" in row["Workload"] else "#1f77b4"
        marker = "s" if "Add" in row["Workload"] else "o"
        ax.scatter(row["Arithmetic Intensity (FLOP/Byte)"], row["Achieved GFLOP/s"], s=110, color=color, marker=marker, zorder=5)
        ax.annotate(
            row["Workload"].replace("Element-wise ", ""),
            (row["Arithmetic Intensity (FLOP/Byte)"], row["Achieved GFLOP/s"]),
            textcoords="offset points", xytext=(6, 6), fontsize=8.5, fontweight="bold",
        )

    ax.set_xlabel("Arithmetic Intensity (FLOP / Byte) [Log Scale]")
    ax.set_ylabel("Achieved Performance (GFLOP/s) [Log Scale]")
    ax.set_title("Empirical Roofline Analysis (Intel Core i5-13420H + DDR4-3200)", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "roofline.png"), dpi=300)
    plt.close()

    print("\n[Task 5] Roofline Experiment Summary:")
    print(df_roof.to_string(index=False))
    return df_roof


def run_codecarbon_study(model_train, model_infer, train_loader, test_loader, results_dir: str):
    """Task 6: Estimate energy (kWh) and carbon (kg CO2eq) of 1 training run and 1 inference run with CodeCarbon."""
    torch.set_num_threads(4)
    records = []

    # 1. Training run (1 epoch of FashionCNN)
    cc_dir = os.path.join(results_dir, "codecarbon_logs")
    os.makedirs(cc_dir, exist_ok=True)
    tracker_tr = EmissionsTracker(country_iso_code="POL", measure_power_secs=1,
        project_name="Lab09_Train_FashionCNN",
        output_dir=cc_dir,
        output_file="emissions_train.csv",
        log_level="error",
        save_to_file=True,
    )
    criterion = nn.CrossEntropyLoss()
    opt = optim.Adam(model_train.parameters(), lr=1e-3)
    model_train.train()

    t0 = time.perf_counter()
    tracker_tr.start()
    for _ in range(1):
        for x, y in train_loader:
            opt.zero_grad()
            loss = criterion(model_train(x), y)
            loss.backward()
            opt.step()
    emissions_tr = tracker_tr.stop() or 0.0
    dur_tr = time.perf_counter() - t0
    energy_tr_kwh = getattr(tracker_tr.final_emissions_data, "energy_consumed", 0.0)
    cpu_power_w = getattr(tracker_tr.final_emissions_data, "cpu_power", 0.0)

    records.append({
        "Workload": "Training Run (1 Epoch, 55k samples)",
        "Duration (s)": round(dur_tr, 2),
        "Estimated CPU Power (W)": round(float(cpu_power_w), 2),
        "Energy Consumed (kWh)": f"{float(energy_tr_kwh):.6e}",
        "Energy Consumed (Wh)": round(float(energy_tr_kwh) * 1000.0, 4),
        "Carbon Emissions (kg CO2eq)": f"{float(emissions_tr):.6e}",
    })

    # 2. Inference run (3 passes over 10k test images = 30,000 samples for stable measurement window)
    model_infer.eval()
    tracker_inf = EmissionsTracker(country_iso_code="POL", measure_power_secs=1,
        project_name="Lab09_Infer_FashionCNN",
        output_dir=cc_dir,
        output_file="emissions_infer.csv",
        log_level="error",
        save_to_file=True,
    )
    t1 = time.perf_counter()
    tracker_inf.start()
    with torch.no_grad():
        for _ in range(3):
            for x, _ in test_loader:
                _ = model_infer(x)
    emissions_inf = tracker_inf.stop() or 0.0
    dur_inf = time.perf_counter() - t1
    energy_inf_kwh = getattr(tracker_inf.final_emissions_data, "energy_consumed", 0.0)
    cpu_power_inf = getattr(tracker_inf.final_emissions_data, "cpu_power", 0.0)

    records.append({
        "Workload": "Inference Run (3x 10k = 30k samples)",
        "Duration (s)": round(dur_inf, 2),
        "Estimated CPU Power (W)": round(float(cpu_power_inf), 2),
        "Energy Consumed (kWh)": f"{float(energy_inf_kwh):.6e}",
        "Energy Consumed (Wh)": round(float(energy_inf_kwh) * 1000.0, 4),
        "Carbon Emissions (kg CO2eq)": f"{float(emissions_inf):.6e}",
    })

    df_cc = pd.DataFrame(records)
    df_cc.to_csv(os.path.join(results_dir, "codecarbon_summary.csv"), index=False)
    print("\n[Task 6] CodeCarbon Energy & Carbon Estimates:")
    print(df_cc.to_string(index=False))
    return df_cc
