"""
Lab 10: Task 4 - Automated Locust Load Test Harness at Concurrency [1, 10, 50, 100]
Starts local uvicorn server, executes headless Locust runs, parses CSV stats, and tears down cleanly.
Course: Machine Learning [CII5SE039CI], Group 03
Author: Emir Shadybekov (Album: 73429)
"""

import os
import sys
import time
import subprocess
import urllib.request
import pandas as pd
import matplotlib.pyplot as plt

LAB10_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def wait_for_server(url: str, timeout: float = 20.0):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"Server did not become ready at {url} within {timeout}s")


def run_locust_suite(results_dir: str):
    py = sys.executable
    host = "http://127.0.0.1:8010"
    server_proc = subprocess.Popen(
        [py, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", "8010", "--log-level", "warning"],
        cwd=LAB10_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    rows = []
    try:
        wait_for_server(f"{host}/health", timeout=25.0)
        for users in [1, 10, 50, 100]:
            prefix = os.path.join(results_dir, f"_locust_u{users}")
            spawn_rate = max(1, min(users, 25))
            cmd = [
                py, "-m", "locust",
                "-f", os.path.join(LAB10_DIR, "locustfile.py"),
                "--headless",
                "-u", str(users),
                "-r", str(spawn_rate),
                "--run-time", "8s",
                "--host", host,
                "--csv", prefix,
                "--only-summary",
            ]
            print(f"  Running Locust load test with concurrency={users}...")
            subprocess.run(cmd, cwd=LAB10_DIR, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

            stats_csv = f"{prefix}_stats.csv"
            df_s = pd.read_csv(stats_csv)
            pred_row = df_s[df_s["Name"] == "/predict"].iloc[0]

            rows.append({
                "Concurrency (Users)": users,
                "Total Requests": int(pred_row["Request Count"]),
                "Failures": int(pred_row["Failure Count"]),
                "RPS (req/s)": round(float(pred_row["Requests/s"]), 1),
                "p50 (ms)": round(float(pred_row["50%"]), 2),
                "p95 (ms)": round(float(pred_row["95%"]), 2),
                "p99 (ms)": round(float(pred_row["99%"]), 2),
                "Avg Latency (ms)": round(float(pred_row["Average Response Time"]), 2),
            })

            for suffix in ["_stats.csv", "_stats_history.csv", "_failures.csv", "_exceptions.csv"]:
                p = f"{prefix}{suffix}"
                if os.path.exists(p):
                    os.remove(p)
    finally:
        server_proc.terminate()
        try:
            server_proc.wait(timeout=5)
        except Exception:
            server_proc.kill()

    df_load = pd.DataFrame(rows)
    df_load.to_csv(os.path.join(results_dir, "locust_load_test.csv"), index=False)

    # Plot latency percentiles and RPS vs concurrency
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    u_str = [str(u) for u in df_load["Concurrency (Users)"]]
    axes[0].plot(u_str, df_load["p50 (ms)"], "o-", label="p50 (ms)", linewidth=2)
    axes[0].plot(u_str, df_load["p95 (ms)"], "s--", label="p95 (ms)", linewidth=2)
    axes[0].plot(u_str, df_load["p99 (ms)"], "^-", label="p99 (ms)", linewidth=2)
    axes[0].axhline(50.0, color="red", linestyle=":", label="SLA Limit (50 ms)")
    axes[0].set_title("Online FastAPI Latency Percentiles vs. Concurrency", fontweight="bold")
    axes[0].set_xlabel("Concurrent Locust Users")
    axes[0].set_ylabel("Latency (ms)")
    axes[0].legend()
    axes[0].grid(True, linestyle=":", alpha=0.6)

    axes[1].bar(u_str, df_load["RPS (req/s)"], color="#1f77b4")
    axes[1].set_title("Aggregate Throughput (Requests/sec)", fontweight="bold")
    axes[1].set_xlabel("Concurrent Locust Users")
    axes[1].set_ylabel("Requests / second")
    axes[1].grid(axis="y", linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "locust_load_test.png"), dpi=300)
    plt.close()

    print("\n[Task 4] Locust Load-Test Results:")
    print(df_load.to_string(index=False))
    return df_load
