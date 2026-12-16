"""
Lab 10: Task 6 - Request Logging Audit & Covariate Drift Detection (KS Test + PSI)
Course: Machine Learning [CII5SE039CI], Group 03
Author: Emir Shadybekov (Album: 73429)
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp
from fastapi.testclient import TestClient

LAB10_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(LAB10_DIR)
sys.path.insert(0, LAB10_DIR)
sys.path.insert(0, os.path.join(LAB10_DIR, "tests"))

from app import app
from test_regression import _load_test_1000


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index comparing reference vs production distributions."""
    quantiles = np.linspace(0, 100, bins + 1)
    bin_edges = np.percentile(expected, quantiles)
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    exp_counts, _ = np.histogram(expected, bins=bin_edges)
    act_counts, _ = np.histogram(actual, bins=bin_edges)

    exp_pct = np.clip(exp_counts / max(1, len(expected)), 1e-4, None)
    act_pct = np.clip(act_counts / max(1, len(actual)), 1e-4, None)
    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return psi


def run_monitoring_and_drift_simulation(results_dir: str):
    log_path = os.path.join(results_dir, "simulation.jsonl")
    if os.path.exists(log_path):
        os.remove(log_path)
    os.environ["REQUEST_LOG_PATH"] = log_path

    # Use training split only for the reference, with disjoint test windows.
    x_all, _ = _load_test_1000()
    sys.path.insert(0, os.path.join(os.path.dirname(LAB10_DIR), "Lab_07", "src"))
    from models import get_fashion_loaders
    training = get_fashion_loaders(seed=42)[0].dataset
    ref_images = np.stack([training[i][0].numpy() for i in range(5000)])
    clean_prod = x_all[500:750]
    drifted_prod = np.clip(x_all[750:1000] + 1.25, -4.5, 4.5)  # Brightness/exposure shift

    ref_means = np.mean(ref_images, axis=(1, 2, 3))

    with TestClient(app) as client:
        # Phase 1: 250 Clean In-Distribution Requests
        for img in clean_prod:
            resp = client.post("/predict", json={"image": img[0].tolist()})
            assert resp.status_code == 200

        # Phase 2: 250 Covariate-Drifted Requests
        for img in drifted_prod:
            resp = client.post("/predict", json={"image": img[0].tolist()})
            assert resp.status_code == 200

    # Read logged JSONL entries
    entries = []
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            entries.append(json.loads(line))

    clean_means = np.array([e["input_mean"] for e in entries[:250]])
    drift_means = np.array([e["input_mean"] for e in entries[250:500]])

    ks_clean_stat, ks_clean_p = ks_2samp(ref_means, clean_means)
    psi_clean = compute_psi(ref_means, clean_means, bins=10)
    alert_clean = bool(ks_clean_p < 0.01 or psi_clean > 0.2)

    ks_drift_stat, ks_drift_p = ks_2samp(ref_means, drift_means)
    psi_drift = compute_psi(ref_means, drift_means, bins=10)
    alert_drift = bool(ks_drift_p < 0.01 or psi_drift > 0.2)

    df_drift = pd.DataFrame([
        {
            "Traffic Window": "Clean In-Distribution (n=250)",
            "Ref Mean": round(float(np.mean(ref_means)), 4),
            "Prod Mean": round(float(np.mean(clean_means)), 4),
            "KS Statistic": round(float(ks_clean_stat), 4),
            "KS p-value": f"{ks_clean_p:.4e}",
            "PSI": round(psi_clean, 4),
            "Alert Triggered (p<0.01 or PSI>0.2)": alert_clean,
        },
        {
            "Traffic Window": "Simulated Brightness Drift (+1.25 std, n=250)",
            "Ref Mean": round(float(np.mean(ref_means)), 4),
            "Prod Mean": round(float(np.mean(drift_means)), 4),
            "KS Statistic": round(float(ks_drift_stat), 4),
            "KS p-value": f"{ks_drift_p:.4e}",
            "PSI": round(psi_drift, 4),
            "Alert Triggered (p<0.01 or PSI>0.2)": alert_drift,
        },
    ])
    df_drift.to_csv(os.path.join(results_dir, "drift_report.csv"), index=False)

    alert_lines = [
        f"[MONITORING CHECK] Window=Clean | KS_stat={ks_clean_stat:.4f}, p={ks_clean_p:.4e}, PSI={psi_clean:.4f} -> ALERT={alert_clean}",
        f"[MONITORING ALERT] Window=Drifted (+1.25 std) | KS_stat={ks_drift_stat:.4f}, p={ks_drift_p:.4e}, PSI={psi_drift:.4f} -> ALERT={alert_drift}",
        "ACTION: Log anomaly day count (1/3 consecutive days toward retraining policy trigger).",
    ]
    with open(os.path.join(results_dir, "drift_alert.log"), "w", encoding="utf-8") as f:
        f.write("\n".join(alert_lines) + "\n")

    # Plot distribution shift
    plt.figure(figsize=(8.5, 4.5))
    plt.hist(ref_means, bins=25, density=True, alpha=0.55, color="#1f77b4", label="Training reference")
    plt.hist(clean_means, bins=25, density=True, alpha=0.45, color="#2ca02c", label=f"Clean Prod (KS p={ks_clean_p:.3f}, PSI={psi_clean:.3f})")
    plt.hist(drift_means, bins=25, density=True, alpha=0.55, color="#d62728", label=f"Shifted Prod (KS p={ks_drift_p:.1e}, PSI={psi_drift:.2f} [ALERT])")
    plt.xlabel("Per-Image Normalized Pixel Mean")
    plt.ylabel("Density")
    plt.title("Covariate Drift Monitoring via Logged Request Means", fontweight="bold")
    plt.legend(fontsize=8.5)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "drift_detection.png"), dpi=300)
    plt.close()

    print("\n[Task 6] Drift Monitoring Summary:")
    print(df_drift.to_string(index=False))
    return df_drift
