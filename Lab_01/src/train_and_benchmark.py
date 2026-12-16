import os
import sys
import time
import threading
import psutil
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score



def measure(operation, repeats):
    process = psutil.Process()
    samples = [process.memory_info().rss]
    done = threading.Event()

    def sample_rss():
        while not done.wait(0.001):
            samples.append(process.memory_info().rss)

    times = []
    monitor = threading.Thread(target=sample_rss)
    monitor.start()
    try:
        for _ in range(repeats):
            start = time.perf_counter()
            result = operation()
            times.append(time.perf_counter() - start)
            samples.append(process.memory_info().rss)
            del result
    finally:
        done.set()
        monitor.join()
    return float(np.median(times) * 1000), max(samples) / 2**20


def measure_training_time(model_cls, model_kwargs, X_train, y_train, warmups=1, repeats=5):
    def fit():
        return model_cls(**model_kwargs).fit(X_train, y_train)

    for _ in range(warmups):
        fit()
    return measure(fit, repeats)


def measure_single_sample_inference(model, sample_x, repeats=100):
    for _ in range(5):
        model.predict(sample_x)
    return measure(lambda: model.predict(sample_x), repeats)


def evaluate_deployment_fit(mem_mb, latency_ms, size_kb):
    # Compare against the largest device in each range and a 1 GiB cloud instance.
    limits = {
        "Cloud": (1024, 100, 500 * 1024),
        "Edge": (1024, 50, 50 * 1024),
        "Mobile": (256, 20, 10 * 1024),
        "TinyML": (0.25, 10, 100),
    }
    return {
        tier: mem_mb <= ram and latency_ms <= delay and size_kb <= storage
        for tier, (ram, delay, storage) in limits.items()
    }


def main():
    if sys.stdout.encoding.lower() != 'utf-8':
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass

    print(" LAB 1: ENVIRONMENT AND FIRST SYSTEM MEASUREMENTS")
    print(" Course: Machine Learning [CII5SE039CI], Group 03 - Vistula University")
    print(" Author: Emir Shadybekov (Album: 73429)")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(os.path.dirname(script_dir), "results")
    os.makedirs(results_dir, exist_ok=True)

    print("\nLoading Breast Cancer Wisconsin Dataset...")
    X, y = load_breast_cancer(return_X_y=True)
    print(f"Dataset shape: {X.shape} (569 samples, 30 features)")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=42
    )
    print(f"Train samples: {X_train.shape[0]} (70%), Test samples: {X_test.shape[0]} (30%)")

    models_config = {
        "LogisticRegression": {
            "cls": LogisticRegression,
            "kwargs": {"max_iter": 1000, "random_state": 42},
            "filename": "logistic_regression.joblib"
        },
        "RandomForestClassifier": {
            "cls": RandomForestClassifier,
            "kwargs": {"n_estimators": 100, "random_state": 42},
            "filename": "random_forest.joblib"
        }
    }

    accuracy_records = []
    system_records = []

    print("\nTraining Models and Measuring System Costs...")
    for name, cfg in models_config.items():
        print(f"\n--- Benchmarking {name} ---")

        median_train_ms, peak_train_mem = measure_training_time(
            cfg["cls"], cfg["kwargs"], X_train, y_train, warmups=1, repeats=5
        )
        print(f"  Training Time (median of 5 runs): {median_train_ms:.3f} ms")
        print(f"  Peak Memory during training:     {peak_train_mem:.2f} MB")

        final_model = cfg["cls"](**cfg["kwargs"])
        final_model.fit(X_train, y_train)

        y_pred = final_model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        acc_rounded = round(acc, 4)
        print(f"  Test Accuracy:                    {acc_rounded:.4f} ({acc*100:.2f}%)")
        accuracy_records.append({
            "model": name,
            "test_accuracy": f"{acc_rounded:.4f}"
        })

        single_sample = X_test[0:1]
        median_inf_latency_ms, peak_inf_mem = measure_single_sample_inference(
            final_model, single_sample, repeats=100
        )
        print(f"  Single-sample Inference Latency:  {median_inf_latency_ms:.4f} ms (median of 100 runs)")

        model_save_path = os.path.join(results_dir, cfg["filename"])
        joblib.dump(final_model, model_save_path)
        size_bytes = os.path.getsize(model_save_path)
        size_kb = size_bytes / 1024.0
        print(f"  Model Size:                       {size_bytes} bytes ({size_kb:.2f} KB)")

        if name == "LogisticRegression":
            generic_model_path = os.path.join(results_dir, "model.joblib")
            joblib.dump(final_model, generic_model_path)

        fits = evaluate_deployment_fit(peak_inf_mem, median_inf_latency_ms, size_kb)

        system_records.append({
            "Model": name,
            "Accuracy": f"{acc_rounded:.4f}",
            "Train Time (ms)": round(median_train_ms, 3),
            "Inference Latency (ms)": round(median_inf_latency_ms, 4),
            "Model Size (Bytes)": size_bytes,
            "Model Size (KB)": round(size_kb, 2),
            "Training RSS (MB)": round(peak_train_mem, 2),
            "Inference RSS (MB)": round(peak_inf_mem, 2),
            "Cloud Fit": "YES" if fits['Cloud'] else "NO",
            "Edge Fit": "YES" if fits['Edge'] else "NO",
            "Mobile Fit": "YES" if fits['Mobile'] else "NO",
            "TinyML Fit": "YES" if fits['TinyML'] else "NO"
        })

    acc_df = pd.DataFrame(accuracy_records)
    acc_csv_path = os.path.join(results_dir, "baseline_accuracy.csv")
    acc_df.to_csv(acc_csv_path, index=False)
    print(f"\n[Saved] Baseline accuracy saved to: {acc_csv_path}")

    sys_df = pd.DataFrame(system_records)
    sys_csv_path = os.path.join(results_dir, "system_measurements.csv")
    sys_df.to_csv(sys_csv_path, index=False)
    print(f"[Saved] System measurements saved to: {sys_csv_path}")

    print(" SYSTEM MEASUREMENT SUMMARY TABLE")
    print(sys_df.to_string(index=False))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    model_names = [r["Model"] for r in system_records]

    ax1 = axes[0]
    train_times = [r["Train Time (ms)"] for r in system_records]
    ax1.bar(model_names, train_times, color=['#1f77b4', '#ff7f0e'])
    ax1.set_ylabel("Training Time (ms)")
    ax1.set_title("Training Time (Median of 5 runs)")
    for i, v in enumerate(train_times):
        ax1.text(i, v + 1.0, f"{v:.1f} ms", ha='center', fontweight='bold')

    ax2 = axes[1]
    latencies = [r["Inference Latency (ms)"] for r in system_records]
    ax2.bar(model_names, latencies, color=['#2ca02c', '#d62728'])
    ax2.set_ylabel("Latency (ms)")
    ax2.set_title("Single-Sample Inference Latency (100 runs)")
    for i, v in enumerate(latencies):
        ax2.text(i, v + 0.005, f"{v:.4f} ms", ha='center', fontweight='bold')

    ax3 = axes[2]
    sizes_kb = [r["Model Size (KB)"] for r in system_records]
    ax3.bar(model_names, sizes_kb, color=['#9467bd', '#8c564b'])
    ax3.set_ylabel("Model Size (KB)")
    ax3.set_title("Model Footprint (joblib)")
    for i, v in enumerate(sizes_kb):
        ax3.text(i, v + 5.0, f"{v:.1f} KB", ha='center', fontweight='bold')

    plt.tight_layout()
    plot_path = os.path.join(results_dir, "system_measurements.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"[Saved] Visualization plot saved to: {plot_path}")

    print("\n[Complete] Lab 1 data collection and benchmarking finished successfully!")

if __name__ == "__main__":
    main()
