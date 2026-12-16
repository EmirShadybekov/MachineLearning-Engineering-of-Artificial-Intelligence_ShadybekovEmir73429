"""
Lab 8: Task 1 - Manual Tensor Quantization (8-bit, 4-bit, 2-bit; Per-Tensor vs Per-Channel)
Course: Machine Learning [CII5SE039CI], Group 03
Author: Emir Shadybekov (Album: 73429)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch


def symmetric_quantize_per_tensor(w: np.ndarray, num_bits: int):
    """Symmetric signed quantization: scale = max(abs(W)) / qmax, zp = 0."""
    qmax = (2 ** (num_bits - 1)) - 1
    qmin = -qmax
    max_abs = float(np.max(np.abs(w)))
    scale = max_abs / qmax if max_abs > 0 else 1.0
    q = np.clip(np.round(w / scale), qmin, qmax).astype(np.int8)
    w_hat = q.astype(np.float32) * scale
    return q, scale, w_hat


def symmetric_quantize_per_channel(w: np.ndarray, num_bits: int, ch_axis: int = 0):
    """Per-output-channel symmetric quantization along ch_axis."""
    qmax = (2 ** (num_bits - 1)) - 1
    qmin = -qmax
    reduce_axes = tuple(i for i in range(w.ndim) if i != ch_axis)
    max_abs = np.max(np.abs(w), axis=reduce_axes, keepdims=True)
    scales = np.where(max_abs > 0, max_abs / qmax, 1.0)
    q = np.clip(np.round(w / scales), qmin, qmax).astype(np.int8)
    w_hat = q.astype(np.float32) * scales
    return q, scales.squeeze(), w_hat


def compute_error_metrics(w: np.ndarray, w_hat: np.ndarray):
    mse = float(np.mean((w - w_hat) ** 2))
    mae = float(np.mean(np.abs(w - w_hat)))
    max_err = float(np.max(np.abs(w - w_hat)))
    signal_power = float(np.mean(w ** 2))
    sqnr_db = 10.0 * np.log10(signal_power / mse) if mse > 0 else float("inf")
    return mse, mae, max_err, sqnr_db


def run_manual_quantization_study(weight_tensor: torch.Tensor, tensor_name: str, results_dir: str):
    w = weight_tensor.detach().cpu().numpy().astype(np.float32)
    rows = []

    for bits in [8, 4, 2]:
        _, scale_pt, w_hat_pt = symmetric_quantize_per_tensor(w, bits)
        mse_pt, mae_pt, max_pt, sqnr_pt = compute_error_metrics(w, w_hat_pt)
        rows.append({
            "Tensor": tensor_name,
            "Shape": str(tuple(w.shape)),
            "Granularity": "Per-Tensor",
            "Bit-Width": f"{bits}-bit",
            "Mean Scale": round(float(scale_pt), 6),
            "MSE": mse_pt,
            "MAE": mae_pt,
            "Max Abs Error": round(max_pt, 6),
            "SQNR (dB)": round(sqnr_pt, 2),
        })

        _, scales_pc, w_hat_pc = symmetric_quantize_per_channel(w, bits, ch_axis=0)
        mse_pc, mae_pc, max_pc, sqnr_pc = compute_error_metrics(w, w_hat_pc)
        rows.append({
            "Tensor": tensor_name,
            "Shape": str(tuple(w.shape)),
            "Granularity": "Per-Channel",
            "Bit-Width": f"{bits}-bit",
            "Mean Scale": round(float(np.mean(scales_pc)), 6),
            "MSE": mse_pc,
            "MAE": mae_pc,
            "Max Abs Error": round(max_pc, 6),
            "SQNR (dB)": round(sqnr_pc, 2),
        })

    df_manual = pd.DataFrame(rows)
    df_manual.to_csv(os.path.join(results_dir, "manual_quant_error.csv"), index=False)

    # Plot MSE & SQNR comparison
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    bits_labels = ["8-bit", "4-bit", "2-bit"]
    x = np.arange(len(bits_labels))
    width = 0.35

    pt_df = df_manual[df_manual["Granularity"] == "Per-Tensor"]
    pc_df = df_manual[df_manual["Granularity"] == "Per-Channel"]

    axes[0].bar(x - width / 2, pt_df["MSE"], width, label="Per-Tensor", color="#1f77b4")
    axes[0].bar(x + width / 2, pc_df["MSE"], width, label="Per-Channel", color="#2ca02c")
    axes[0].set_yscale("log")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(bits_labels)
    axes[0].set_ylabel("Mean Squared Error (log scale)")
    axes[0].set_title(f"Reconstruction MSE: {tensor_name}", fontweight="bold")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle=":", alpha=0.6)

    axes[1].bar(x - width / 2, pt_df["SQNR (dB)"], width, label="Per-Tensor", color="#1f77b4")
    axes[1].bar(x + width / 2, pc_df["SQNR (dB)"], width, label="Per-Channel", color="#2ca02c")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(bits_labels)
    axes[1].set_ylabel("SQNR (dB) [Higher is Better]")
    axes[1].set_title("Signal-to-Quantization-Noise Ratio", fontweight="bold")
    axes[1].legend()
    axes[1].grid(axis="y", linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "manual_quant_error.png"), dpi=300)
    plt.close()

    print("\n[Task 1] Manual Tensor Quantization Summary:")
    print(df_manual.to_string(index=False))
    return df_manual
