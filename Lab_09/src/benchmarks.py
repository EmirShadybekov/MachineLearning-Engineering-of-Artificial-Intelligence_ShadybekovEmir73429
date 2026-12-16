"""
Lab 9: Tasks 1, 2, 3, 4, 7 - Latency Percentiles, Batch Throughput, Thread Scaling, PyTorch vs ONNX Runtime
Course: Machine Learning [CII5SE039CI], Group 03
Author: Emir Shadybekov (Album: 73429)
"""

import os
import gc
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.stats as stats
import onnxruntime as ort
import torch


def measure_cold_and_warm_latency(model: torch.nn.Module, warmup: int = 10, reps: int = 100, seed: int = 42):
    """Task 2: Capture cold-start runs (before warmup) and 100 warm steady-state runs."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)
    model.eval()

    x = torch.randn(1, 1, 28, 28, dtype=torch.float32)
    cold_ms = []
    warm_ms = []

    with torch.no_grad():
        for _ in range(warmup):
            t0 = time.perf_counter()
            _ = model(x)
            cold_ms.append((time.perf_counter() - t0) * 1000.0)

        for _ in range(reps):
            t0 = time.perf_counter()
            _ = model(x)
            warm_ms.append((time.perf_counter() - t0) * 1000.0)

    return np.array(cold_ms), np.array(warm_ms)


def run_single_sample_latency_study(model: torch.nn.Module, results_dir: str):
    cold_ms, warm_ms = measure_cold_and_warm_latency(model, warmup=10, reps=100, seed=42)
    p50 = float(np.percentile(warm_ms, 50))
    p95 = float(np.percentile(warm_ms, 95))
    p99 = float(np.percentile(warm_ms, 99))
    mean_ms = float(np.mean(warm_ms))
    std_ms = float(np.std(warm_ms, ddof=1))

    df_summary = pd.DataFrame([{
        "Cold Run #1 (ms)": round(float(cold_ms[0]), 4),
        "Warmup Mean (ms)": round(float(np.mean(cold_ms)), 4),
        "Warm Mean (ms)": round(mean_ms, 4),
        "Warm Std (ms)": round(std_ms, 4),
        "p50 (ms)": round(p50, 4),
        "p95 (ms)": round(p95, 4),
        "p99 (ms)": round(p99, 4),
        "Throughput (samples/s)": round(1000.0 / p50, 1),
    }])
    df_summary.to_csv(os.path.join(results_dir, "single_sample_latency.csv"), index=False)

    # Plot histogram + cold-start trace
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].hist(warm_ms, bins=20, color="#1f77b4", edgecolor="white", alpha=0.85, label="Steady-State (n=100)")
    axes[0].axvline(p50, color="#2ca02c", linestyle="--", linewidth=2, label=f"p50 = {p50:.3f} ms")
    axes[0].axvline(p95, color="#ff7f0e", linestyle="--", linewidth=2, label=f"p95 = {p95:.3f} ms")
    axes[0].axvline(p99, color="#d62728", linestyle="--", linewidth=2, label=f"p99 = {p99:.3f} ms")
    axes[0].set_title("Single-Sample Inference Latency Distribution", fontweight="bold")
    axes[0].set_xlabel("Latency (ms)")
    axes[0].set_ylabel("Frequency")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(axis="y", linestyle=":", alpha=0.6)

    iter_idx = np.arange(1, len(cold_ms) + len(warm_ms) + 1)
    all_runs = np.concatenate([cold_ms, warm_ms])
    axes[1].plot(iter_idx[:len(cold_ms)], cold_ms, "ro-", markersize=5, label="Cold-Start / Warmup (1..10)")
    axes[1].plot(iter_idx[len(cold_ms):], warm_ms, "b.-", alpha=0.8, label="Steady-State (11..110)")
    axes[1].axvline(10.5, color="gray", linestyle="--", alpha=0.7)
    axes[1].set_title("Cold-Start Effect vs. Steady-State Latency", fontweight="bold")
    axes[1].set_xlabel("Inference Call Index")
    axes[1].set_ylabel("Latency (ms)")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "latency_histogram.png"), dpi=300)
    plt.close()

    print("\n[Task 2] Single-Sample Latency Summary:")
    print(df_summary.to_string(index=False))
    return df_summary, warm_ms


def run_batch_throughput_study(model: torch.nn.Module, results_dir: str):
    """Task 3: Plot throughput against batch size [1, 2, 4, 8, 16, 32, 64, 128]."""
    torch.set_num_threads(4)
    model.eval()
    batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128]
    rows = []

    with torch.no_grad():
        for bs in batch_sizes:
            x = torch.randn(bs, 1, 28, 28, dtype=torch.float32)
            for _ in range(10):
                _ = model(x)
            times = []
            for _ in range(100):
                t0 = time.perf_counter()
                _ = model(x)
                times.append(time.perf_counter() - t0)
            p50_s = float(np.percentile(times, 50))
            mean_s = float(np.mean(times))
            tp_p50 = bs / p50_s
            rows.append({
                "Batch Size": bs,
                "p50 Batch Latency (ms)": round(p50_s * 1000.0, 3),
                "Mean Batch Latency (ms)": round(mean_s * 1000.0, 3),
                "Throughput (samples/s)": round(tp_p50, 1),
            })

    df_tp = pd.DataFrame(rows)
    df_tp.to_csv(os.path.join(results_dir, "batch_throughput.csv"), index=False)

    fig, ax1 = plt.subplots(figsize=(8.5, 4.5))
    bs_str = [str(b) for b in batch_sizes]
    ax1.plot(bs_str, df_tp["Throughput (samples/s)"], "o-", color="#1f77b4", linewidth=2.2, label="Throughput (samples/s)")
    ax1.set_xlabel("Batch Size")
    ax1.set_ylabel("Throughput (samples/s)", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1.grid(True, linestyle=":", alpha=0.6)

    ax2 = ax1.twinx()
    ax2.plot(bs_str, df_tp["p50 Batch Latency (ms)"], "s--", color="#d62728", linewidth=2, label="Batch Latency p50 (ms)")
    ax2.set_ylabel("Batch Latency p50 (ms)", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")

    plt.title("Throughput Scaling & Saturation vs. Batch Size", fontweight="bold")
    fig.tight_layout()
    plt.savefig(os.path.join(results_dir, "batch_throughput.png"), dpi=300)
    plt.close()

    print("\n[Task 3] Batch-Size Throughput Scaling:")
    print(df_tp.to_string(index=False))
    return df_tp


def run_thread_scaling_study(model: torch.nn.Module, results_dir: str):
    """Task 4: Vary CPU thread count [1, 2, 4, 8, max] on Batch-64 inference & plot speedup vs ideal."""
    max_threads = os.cpu_count() or 12
    thread_counts = sorted(list(set([1, 2, 4, 8, max_threads])))
    model.eval()
    x = torch.randn(64, 1, 28, 28, dtype=torch.float32)

    rows = []
    t1_ms = None
    with torch.no_grad():
        for nt in thread_counts:
            torch.set_num_threads(nt)
            gc.collect()
            for _ in range(10):
                _ = model(x)
            times = []
            for _ in range(100):
                t0 = time.perf_counter()
                _ = model(x)
                times.append((time.perf_counter() - t0) * 1000.0)
            p50 = float(np.percentile(times, 50))
            if t1_ms is None:
                t1_ms = p50
            speedup = t1_ms / p50
            rows.append({
                "Threads": nt,
                "Batch-64 p50 Latency (ms)": round(p50, 3),
                "Throughput (samples/s)": round(64.0 / (p50 / 1000.0), 1),
                "Actual Speedup": round(speedup, 2),
                "Ideal Linear Speedup": nt,
                "Parallel Efficiency (%)": round(speedup / nt * 100.0, 1),
            })

    torch.set_num_threads(4)
    df_threads = pd.DataFrame(rows)
    df_threads.to_csv(os.path.join(results_dir, "thread_scaling.csv"), index=False)

    plt.figure(figsize=(7.5, 4.8))
    plt.plot(df_threads["Threads"], df_threads["Ideal Linear Speedup"], "--", color="gray", linewidth=1.8, label="Ideal Linear Speedup")
    plt.plot(df_threads["Threads"], df_threads["Actual Speedup"], "o-", color="#1f77b4", linewidth=2.2, label="Measured CNN Inference Speedup")
    plt.xticks(df_threads["Threads"])
    plt.xlabel("CPU Thread Count (`torch.set_num_threads`)")
    plt.ylabel("Speedup Relative to 1 Thread")
    plt.title("CPU Thread Scaling vs. Ideal Linear Speedup (Batch=64)", fontweight="bold")
    plt.legend()
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "thread_scaling.png"), dpi=300)
    plt.close()

    print("\n[Task 4] CPU Thread Scaling Summary:")
    print(df_threads.to_string(index=False))
    return df_threads


def run_pytorch_vs_onnx_comparison(pt_model: torch.nn.Module, onnx_path: str, results_dir: str):
    """Task 7: Compare PyTorch vs ONNX Runtime under exact same protocol (warmup=10, reps=100, threads=4)."""
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(4)
    pt_model.eval()

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 4
    sess_opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(onnx_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    x_pt = torch.randn(1, 1, 28, 28, dtype=torch.float32)
    x_np = x_pt.numpy()

    # PyTorch run
    pt_times = []
    with torch.no_grad():
        for _ in range(10):
            _ = pt_model(x_pt)
        for _ in range(100):
            t0 = time.perf_counter()
            _ = pt_model(x_pt)
            pt_times.append((time.perf_counter() - t0) * 1000.0)

    # ONNX Runtime run
    ort_times = []
    for _ in range(10):
        _ = sess.run(None, {in_name: x_np})
    for _ in range(100):
        t0 = time.perf_counter()
        _ = sess.run(None, {in_name: x_np})
        ort_times.append((time.perf_counter() - t0) * 1000.0)

    pt_arr = np.array(pt_times)
    ort_arr = np.array(ort_times)
    pooled_std = float(np.sqrt((np.var(pt_arr, ddof=1) + np.var(ort_arr, ddof=1)) / 2.0))
    mean_diff = float(np.mean(pt_arr) - np.mean(ort_arr))
    cohens_d = abs(mean_diff) / pooled_std if pooled_std > 0 else 0.0
    t_stat, p_val = stats.ttest_ind(pt_arr, ort_arr, equal_var=False)

    df_cmp = pd.DataFrame([
        {
            "Runtime": "PyTorch 2.15 (CPU, 4 threads)",
            "Mean (ms)": round(float(np.mean(pt_arr)), 4),
            "Std (ms)": round(float(np.std(pt_arr, ddof=1)), 4),
            "p50 (ms)": round(float(np.percentile(pt_arr, 50)), 4),
            "p95 (ms)": round(float(np.percentile(pt_arr, 95)), 4),
            "p99 (ms)": round(float(np.percentile(pt_arr, 99)), 4),
            "Speedup vs PyTorch": "1.00x",
        },
        {
            "Runtime": "ONNX Runtime 1.32 (CPU, 4 threads)",
            "Mean (ms)": round(float(np.mean(ort_arr)), 4),
            "Std (ms)": round(float(np.std(ort_arr, ddof=1)), 4),
            "p50 (ms)": round(float(np.percentile(ort_arr, 50)), 4),
            "p95 (ms)": round(float(np.percentile(ort_arr, 95)), 4),
            "p99 (ms)": round(float(np.percentile(ort_arr, 99)), 4),
            "Speedup vs PyTorch": f"{np.median(pt_arr) / np.median(ort_arr):.2f}x",
        },
    ])
    df_cmp.to_csv(os.path.join(results_dir, "runtime_comparison.csv"), index=False)

    stat_summary = {
        "mean_diff_ms": round(mean_diff, 4),
        "pooled_std_ms": round(pooled_std, 4),
        "cohens_d": round(cohens_d, 2),
        "welch_t_stat": round(float(t_stat), 2),
        "welch_p_value": float(p_val),
        "exceeds_run_to_run_variation": bool(abs(mean_diff) > pooled_std and p_val < 0.01),
    }
    pd.DataFrame([stat_summary]).to_csv(os.path.join(results_dir, "runtime_stat_test.csv"), index=False)

    print("\n[Task 7] PyTorch vs ONNX Runtime Comparison:")
    print(df_cmp.to_string(index=False))
    print(f"  Statistical Check: |delta_mean|={abs(mean_diff):.4f} ms vs pooled_std={pooled_std:.4f} ms, "
          f"Cohen's d={cohens_d:.2f}, p={p_val:.2e} -> Exceeds variation: {stat_summary['exceeds_run_to_run_variation']}")
    return df_cmp, stat_summary
