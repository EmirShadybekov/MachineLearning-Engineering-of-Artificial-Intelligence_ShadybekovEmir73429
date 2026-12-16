"""
Lab 8: Quantization and Export - Main Execution Runner
Course: Machine Learning [CII5SE039CI], Group 03
Author: Emir Shadybekov (Album: 73429)

Executes all Lab 8 requirements:
1. Manual weight quantization (8-bit, 4-bit, 2-bit; per-tensor vs per-channel).
2. Post-training dynamic quantization (fbgemm).
3. Post-training static quantization (calibrated on 500 random training images).
4. ONNX export & numerical verification (< 1e-4) + ONNX Runtime latency.
5. 7-variant comparison table & trade-off plots + Cloud/Edge/Mobile/TinyML recommendations.
6. Individual project milestone (pipeline, baseline model, ONNX artifact, metrics.json).
"""

import os
import sys
import json
import hashlib
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

torch.set_num_threads(4)

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(LAB_DIR)
sys.path.insert(0, os.path.join(LAB_DIR, "src"))
sys.path.insert(0, os.path.join(REPO_ROOT, "Lab_07", "src"))

from models import OversizedFashionCNN, StudentFashionCNN, get_fashion_loaders, set_seed, count_parameters
from manual_quant import run_manual_quantization_study
from quantization import (
    QuantizableOversizedCNN,
    QuantizableStudentCNN,
    evaluate_acc_and_latency,
    apply_dynamic_quant,
    apply_static_quant,
    save_size_kb,
)
from onnx_export import export_and_verify_onnx


def build_calibration_subset(train_loader, n_samples: int = 500, seed: int = 42) -> torch.Tensor:
    set_seed(seed)
    xs = []
    collected = 0
    for x, _ in train_loader:
        xs.append(x)
        collected += x.size(0)
        if collected >= n_samples:
            break
    return torch.cat(xs, dim=0)[:n_samples]


def main():
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    results_dir = os.path.join(LAB_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)
    lab7_results = os.path.join(REPO_ROOT, "Lab_07", "results")

    print("=" * 80)
    print(" EXECUTING LAB 8: QUANTIZATION AND EXPORT")
    print(" Student: Emir Shadybekov (Album: 73429) - Vistula University")
    print("=" * 80)

    train_loader, _, test_loader = get_fashion_loaders(batch_size=128, seed=42)
    calib_500 = build_calibration_subset(train_loader, n_samples=500, seed=42)

    # Load Lab 7 trained checkpoints
    teacher = OversizedFashionCNN()
    teacher.load_state_dict(torch.load(os.path.join(lab7_results, "teacher_oversized.pt"), weights_only=True))
    teacher.eval()

    pruned_50 = OversizedFashionCNN(c1=16, c2=32, c3=64, fc_hidden=144)
    pruned_50.load_state_dict(torch.load(os.path.join(lab7_results, "structured_pruned_50.pt"), weights_only=True))
    pruned_50.eval()

    distilled = StudentFashionCNN()
    distilled.load_state_dict(torch.load(os.path.join(lab7_results, "student_distilled.pt"), weights_only=True))
    distilled.eval()

    # Task 1: Manual Tensor Quantization (conv2.weight of teacher)
    print("\n[Task 1] Quantizing teacher.conv2.weight by hand (8/4/2-bit, Per-Tensor vs Per-Channel)...")
    run_manual_quantization_study(teacher.conv2.weight, "teacher.conv2.weight", results_dir)

    backend = "fbgemm"
    print(f"\n[Tasks 2, 3, 5] Applying Dynamic & Static Quantization (Backend={backend})...")

    # Variant 1: Baseline (Teacher FP32)
    b_acc, b_lat = evaluate_acc_and_latency(teacher, test_loader)
    b_kb = os.path.getsize(os.path.join(lab7_results, "teacher_oversized.pt")) / 1024.0

    # Variant 2: Pruned (Structured 50% FP32)
    p_acc, p_lat = evaluate_acc_and_latency(pruned_50, test_loader)
    p_kb = os.path.getsize(os.path.join(lab7_results, "structured_pruned_50.pt")) / 1024.0

    # Variant 3: Distilled (Student FP32)
    d_acc, d_lat = evaluate_acc_and_latency(distilled, test_loader)
    d_kb = os.path.getsize(os.path.join(lab7_results, "student_distilled.pt")) / 1024.0

    # Variant 4: Dynamic Quant (Teacher INT8 Linear)
    dyn_teacher = apply_dynamic_quant(teacher, backend=backend)
    dyn_acc, dyn_lat = evaluate_acc_and_latency(dyn_teacher, test_loader)
    dyn_kb = save_size_kb(dyn_teacher, os.path.join(results_dir, "teacher_dynamic_int8.pt"))

    # Variant 5: Static Quant (Teacher INT8, calibrated on 500 real train images)
    q_teacher_wrap = QuantizableOversizedCNN()
    q_teacher_wrap.load_state_dict(teacher.state_dict())
    stat_teacher = apply_static_quant(q_teacher_wrap, calib_500, backend=backend)
    stat_acc, stat_lat = evaluate_acc_and_latency(stat_teacher, test_loader)
    stat_kb = save_size_kb(stat_teacher, os.path.join(results_dir, "teacher_static_int8.pt"))

    # Variant 6: Pruned + Static Quant (Structured 50% + INT8)
    q_pruned_wrap = QuantizableOversizedCNN(c1=16, c2=32, c3=64, fc_hidden=144)
    q_pruned_wrap.load_state_dict(pruned_50.state_dict())
    pq_model = apply_static_quant(q_pruned_wrap, calib_500, backend=backend)
    pq_acc, pq_lat = evaluate_acc_and_latency(pq_model, test_loader)
    pq_kb = save_size_kb(pq_model, os.path.join(results_dir, "pruned50_static_int8.pt"))

    # Variant 7: Distilled + Static Quant (Student ~106k + INT8)
    q_dist_wrap = QuantizableStudentCNN()
    q_dist_wrap.load_state_dict(distilled.state_dict())
    dq_model = apply_static_quant(q_dist_wrap, calib_500, backend=backend)
    dq_acc, dq_lat = evaluate_acc_and_latency(dq_model, test_loader)
    dq_kb = save_size_kb(dq_model, os.path.join(results_dir, "distilled_static_int8.pt"))

    # Task 4: Export to ONNX & Verify (< 1e-4)
    print("\n[Task 4] Exporting Teacher & Distilled Student to ONNX & Verifying Numerical Parity (<1e-4)...")
    onnx_teacher_res = export_and_verify_onnx(
        teacher, os.path.join(results_dir, "teacher_oversized.onnx"), test_loader, tol=1e-4
    )
    onnx_student_res = export_and_verify_onnx(
        distilled, os.path.join(results_dir, "student_distilled.onnx"), test_loader, tol=1e-4
    )
    df_onnx = pd.DataFrame([
        {
            "Model": "Oversized Teacher CNN",
            "ONNX Size (KB)": round(onnx_teacher_res["onnx_size_kb"], 1),
            "Max Abs Diff vs PyTorch": f"{onnx_teacher_res['max_abs_diff']:.2e}",
            "Within 1e-4": onnx_teacher_res["within_tol"],
            "ORT Test Acc (%)": round(onnx_teacher_res["ort_acc_pct"], 2),
            "ORT B1 Latency (ms)": round(onnx_teacher_res["ort_latency_b1_ms"], 3),
        },
        {
            "Model": "Distilled Student CNN",
            "ONNX Size (KB)": round(onnx_student_res["onnx_size_kb"], 1),
            "Max Abs Diff vs PyTorch": f"{onnx_student_res['max_abs_diff']:.2e}",
            "Within 1e-4": onnx_student_res["within_tol"],
            "ORT Test Acc (%)": round(onnx_student_res["ort_acc_pct"], 2),
            "ORT B1 Latency (ms)": round(onnx_student_res["ort_latency_b1_ms"], 3),
        },
    ])
    df_onnx.to_csv(os.path.join(results_dir, "onnx_verification.csv"), index=False)
    print(df_onnx.to_string(index=False))

    # Build 7-variant unified comparison table
    variants = [
        {"Variant": "1. Baseline (Teacher FP32)", "Precision": "FP32", "Backend": "PyTorch CPU", "Accuracy (%)": round(b_acc, 2), "Size (KB)": round(b_kb, 1), "Latency B1 (ms)": round(b_lat, 3), "Target Tier": "Cloud"},
        {"Variant": "2. Pruned (Structured 50% FP32)", "Precision": "FP32", "Backend": "PyTorch CPU", "Accuracy (%)": round(p_acc, 2), "Size (KB)": round(p_kb, 1), "Latency B1 (ms)": round(p_lat, 3), "Target Tier": "Cloud / Server"},
        {"Variant": "3. Distilled (Student FP32)", "Precision": "FP32", "Backend": "PyTorch CPU", "Accuracy (%)": round(d_acc, 2), "Size (KB)": round(d_kb, 1), "Latency B1 (ms)": round(d_lat, 3), "Target Tier": "Edge (ONNX FP32)"},
        {"Variant": "4. Dynamic Quant (Teacher INT8)", "Precision": "INT8 (Linear)", "Backend": backend, "Accuracy (%)": round(dyn_acc, 2), "Size (KB)": round(dyn_kb, 1), "Latency B1 (ms)": round(dyn_lat, 3), "Target Tier": "Cloud CPU"},
        {"Variant": "5. Static Quant (Teacher INT8)", "Precision": "INT8 (Full)", "Backend": backend, "Accuracy (%)": round(stat_acc, 2), "Size (KB)": round(stat_kb, 1), "Latency B1 (ms)": round(stat_lat, 3), "Target Tier": "Edge"},
        {"Variant": "6. Pruned + Static Quant (INT8)", "Precision": "INT8 (Full)", "Backend": backend, "Accuracy (%)": round(pq_acc, 2), "Size (KB)": round(pq_kb, 1), "Latency B1 (ms)": round(pq_lat, 3), "Target Tier": "Mobile"},
        {"Variant": "7. Distilled + Static Quant (INT8)", "Precision": "INT8 (Full)", "Backend": backend, "Accuracy (%)": round(dq_acc, 2), "Size (KB)": round(dq_kb, 1), "Latency B1 (ms)": round(dq_lat, 3), "Target Tier": "TinyML / Mobile"},
    ]
    df_variants = pd.DataFrame(variants)
    df_variants.to_csv(os.path.join(results_dir, "quantization_comparison.csv"), index=False)
    print("\n[Task 5] 7-Variant Compression & Quantization Table:")
    print(df_variants.to_string(index=False))

    # Plot Accuracy vs Latency and Accuracy vs Size
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#d62728"]

    for idx, row in df_variants.iterrows():
        axes[0].scatter(row["Latency B1 (ms)"], row["Accuracy (%)"], s=130, color=colors[idx], label=row["Variant"])
        axes[0].annotate(row["Variant"].split(".")[0], (row["Latency B1 (ms)"], row["Accuracy (%)"]),
                         textcoords="offset points", xytext=(5, 4), fontsize=9, fontweight="bold")

        axes[1].scatter(row["Size (KB)"], row["Accuracy (%)"], s=130, color=colors[idx], label=row["Variant"])
        axes[1].annotate(row["Variant"].split(".")[0], (row["Size (KB)"], row["Accuracy (%)"]),
                         textcoords="offset points", xytext=(5, 4), fontsize=9, fontweight="bold")

    axes[0].set_xlabel("Batch-1 Latency (ms)")
    axes[0].set_ylabel("Test Accuracy (%)")
    axes[0].set_title("Accuracy vs. Single-Sample Latency", fontweight="bold")
    axes[0].grid(True, linestyle=":", alpha=0.6)

    axes[1].set_xlabel("Serialized Model Size (KB)")
    axes[1].set_ylabel("Test Accuracy (%)")
    axes[1].set_title("Accuracy vs. Model Disk Footprint", fontweight="bold")
    axes[1].set_xscale("log")
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend(fontsize=7.5, loc="lower right")

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "variant_tradeoffs.png"), dpi=300)
    plt.close()

    # Task 6: Individual Project Milestone (commit pipeline, baseline model, metrics.json)
    print("\n[Task 6] Saving Individual Project Milestone in project/ ...")
    proj_dir = os.path.join(REPO_ROOT, "project")
    proj_models = os.path.join(proj_dir, "models")
    proj_src = os.path.join(proj_dir, "src")
    os.makedirs(proj_models, exist_ok=True)
    os.makedirs(proj_src, exist_ok=True)

    shutil.copy2(os.path.join(lab7_results, "teacher_oversized.pt"), os.path.join(proj_models, "baseline_teacher.pt"))
    shutil.copy2(os.path.join(lab7_results, "student_distilled.pt"), os.path.join(proj_models, "student_distilled.pt"))
    shutil.copy2(os.path.join(results_dir, "student_distilled.onnx"), os.path.join(proj_models, "student_distilled.onnx"))

    shutil.copy2(os.path.join(results_dir, "teacher_oversized.onnx"), proj_models)

    # Also compute dataset hash using FashionMNIST test tensor for lineage
    raw_te_x = torch.cat([x for x, _ in test_loader], dim=0).numpy()
    fm_sha256 = hashlib.sha256(raw_te_x.tobytes()).hexdigest()

    metrics_payload = {
        "student_name": "Emir Shadybekov",
        "student_id": "73429",
        "project": "Edge-Ready Fashion-MNIST Visual Classifier",
        "deployment_constraints": {"max_latency_ms": 50.0, "max_size_mb": 5.0},
        "datasets": {
            "primary_vision": "Fashion-MNIST (55k train / 5k val / 10k test)",
            "primary_test_sha256": fm_sha256,
            "tabular_pipeline_reference": "Lab_04 UCI Adult LeakageFreePreprocessor (sha256: c2eceb3535a5efb4f2628934b40480f5e48097fef271bd4d45eec084fb6eceb5)",
        },
        "baseline_model": {
            "architecture": "OversizedFashionCNN",
            "parameters": count_parameters(teacher),
            "test_accuracy_pct": round(b_acc, 2),
            "size_mb": round(b_kb / 1024.0, 3),
            "latency_b1_ms": round(b_lat, 3),
        },
        "deployed_candidate": {
            "architecture": "OversizedFashionCNN (ONNX Runtime)",
            "artifact": "teacher_oversized.onnx",
            "parameters": count_parameters(teacher),
            "onnx_test_accuracy_pct": round(onnx_teacher_res["ort_acc_pct"], 2),
            "onnx_size_mb": round(onnx_teacher_res["onnx_size_kb"] / 1024.0, 3),
            "ort_latency_b1_ms": round(onnx_teacher_res["ort_latency_b1_ms"], 3),
            "max_abs_diff_vs_pytorch": onnx_teacher_res["max_abs_diff"],
        },
        "compact_alternative": {
            "architecture": "StudentFashionCNN (Distilled + ONNX Runtime)",
            "parameters": count_parameters(distilled),
            "onnx_test_accuracy_pct": round(onnx_student_res["ort_acc_pct"], 2),
            "onnx_size_mb": round(onnx_student_res["onnx_size_kb"] / 1024.0, 3),
            "ort_latency_b1_ms": round(onnx_student_res["ort_latency_b1_ms"], 3),
            "max_abs_diff_vs_pytorch": onnx_student_res["max_abs_diff"],
            "quantized_int8_accuracy_pct": round(dq_acc, 2),
            "quantized_int8_size_mb": round(dq_kb / 1024.0, 3),
        },
    }
    for out_json in [os.path.join(proj_dir, "metrics.json"), os.path.join(results_dir, "metrics.json")]:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(metrics_payload, f, indent=2)

    print(f"[Saved] Project baseline & metrics.json written to: {proj_dir}")
    print("\n" + "=" * 80)
    print(" ALL LAB 8 EXPERIMENTS COMPLETED SUCCESSFULLY!")
    print("=" * 80)


if __name__ == "__main__":
    main()
