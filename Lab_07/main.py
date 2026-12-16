"""
Lab 7: Compression: Pruning and Distillation - Main Execution Runner
Course: Machine Learning [CII5SE039CI], Group 03
Author: Emir Shadybekov (Album: 73429)
"""

import os
import sys
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from thop import profile as thop_profile

torch.set_num_threads(4)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from models import (
    OversizedFashionCNN,
    StudentFashionCNN,
    get_fashion_loaders,
    set_seed,
    count_parameters,
    evaluate_model,
    measure_latency_ms,
)
from pruning import run_pruning_experiments
from distillation import run_distillation_study


def train_oversized_teacher(train_loader, val_loader, test_loader, results_dir: str, epochs: int = 8):
    set_seed(42)
    teacher = OversizedFashionCNN()
    criterion = nn.CrossEntropyLoss()
    cached = os.path.join(results_dir, "teacher_oversized.pt")
    if os.path.exists(cached):
        teacher.load_state_dict(torch.load(cached, weights_only=True))
        epochs = 0
    optimizer = optim.Adam(teacher.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for ep in range(1, epochs + 1):
        teacher.train()
        correct, total = 0, 0
        for x, y in train_loader:
            optimizer.zero_grad()
            logits = teacher(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            correct += (logits.argmax(dim=-1) == y).sum().item()
            total += x.size(0)
        scheduler.step()
        val_acc = evaluate_model(teacher, val_loader)
        print(f"  [Teacher ~1M] Ep {ep:02d}/{epochs} | Train Acc: {correct/total*100:.2f}% | Val Acc: {val_acc*100:.2f}%")

    ckpt_path = os.path.join(results_dir, "teacher_oversized.pt")
    torch.save(teacher.state_dict(), ckpt_path)
    test_acc = evaluate_model(teacher, test_loader)
    lat = measure_latency_ms(teacher, batch_size=1)
    size_kb = os.path.getsize(ckpt_path) / 1024.0

    print(
        f"\n[Task 1] Oversized Teacher Summary: Params={count_parameters(teacher):,}, "
        f"Test Acc={test_acc*100:.2f}%, Size={size_kb:.1f} KB ({size_kb/1024:.2f} MB), Latency={lat:.3f} ms"
    )
    return teacher, test_acc, size_kb, lat


def compute_macs(model: nn.Module) -> int:
    dummy = torch.randn(1, 1, 28, 28)
    macs, _ = thop_profile(model, inputs=(dummy,), verbose=False)
    return int(macs)


def main():
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    lab_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(lab_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    print("=" * 80)
    print(" EXECUTING LAB 7: COMPRESSION - PRUNING AND DISTILLATION")
    print(" Student: Emir Shadybekov (Album: 73429) - Vistula University")
    print("=" * 80)

    train_loader, val_loader, test_loader = get_fashion_loaders(batch_size=128, seed=42)

    print("\n[Task 1] Training Oversized Baseline CNN (~1M Parameters)...")
    teacher, t_acc, t_kb, t_lat = train_oversized_teacher(train_loader, val_loader, test_loader, results_dir, epochs=8)

    print("\n[Tasks 2 & 3] Running Global, Layer-wise, and Structured Pruning + Sparse Storage Study...")
    # Fixed training budget for CPU replication. Keep the official test set intact.
    n = int(os.getenv("PRUNE_SAMPLES", "1024"))
    full_loader = train_loader
    train_loader = torch.utils.data.DataLoader(torch.utils.data.Subset(full_loader.dataset, range(n)), batch_size=128, shuffle=True)
    if os.getenv("RESUME_PRUNING") == "1":
        df_prune = pd.read_csv(os.path.join(results_dir, "pruning_results.csv"))
        df_sparse = pd.read_csv(os.path.join(results_dir, "sparse_storage_latency.csv"))
    else:
        df_prune, df_sparse, _ = run_pruning_experiments(teacher, train_loader, test_loader, results_dir)

    print("\n[Task 4] Running Knowledge Distillation (Teacher -> 100k Student)...")
    train_loader = torch.utils.data.DataLoader(torch.utils.data.Subset(full_loader.dataset, range(10000)), batch_size=128, shuffle=True)
    teacher.to(memory_format=torch.channels_last)
    df_dist = run_distillation_study(teacher, train_loader, val_loader, test_loader, results_dir, epochs=8)

    # Task 5: Chapter 9 Efficiency Pillars Summary Table
    struct_50_model = OversizedFashionCNN(c1=16, c2=32, c3=64, fc_hidden=144)
    struct_50_path = os.path.join(results_dir, "structured_pruned_50.pt")
    struct_50_model.load_state_dict(torch.load(struct_50_path, weights_only=True))
    struct_50_acc = evaluate_model(struct_50_model, test_loader)
    struct_50_lat = measure_latency_ms(struct_50_model, batch_size=1)
    struct_50_kb = os.path.getsize(struct_50_path) / 1024.0

    student_dist = StudentFashionCNN()
    student_dist_path = os.path.join(results_dir, "student_distilled.pt")
    student_dist.load_state_dict(torch.load(student_dist_path, weights_only=True))

    macs_teacher = compute_macs(teacher)
    macs_struct50 = compute_macs(struct_50_model)
    macs_student = compute_macs(student_dist)

    csr_90_kb = df_sparse[df_sparse["Sparsity (%)"] == 90]["CSR Compressed .npz (KB)"].iloc[0]
    nz_90 = int(df_sparse[df_sparse["Sparsity (%)"] == 90]["NonZero Weights"].iloc[0])

    pillars_rows = [
        {
            "Model Variant": "Oversized Teacher (Baseline)",
            "Data Pillar": "55k Train / 28x28 Normalized",
            "Model Pillar (Params / Size)": f"{count_parameters(teacher):,} ({t_kb/1024:.2f} MB)",
            "Compute Pillar (FLOPs / Latency)": f"{2*macs_teacher/1e6:.2f}M FLOPs / {t_lat:.3f} ms",
            "Energy Proxy (Relative Compute)": "1.00x (Baseline)",
            "Test Accuracy (%)": round(t_acc * 100.0, 2),
        },
        {
            "Model Variant": "Unstructured Global Pruned (90%)",
            "Data Pillar": "Teacher + 1024 examples, 3-ep Masked FT",
            "Model Pillar (Params / Size)": f"{nz_90:,} nonzero ({csr_90_kb/1024:.2f} MB CSR)",
            "Compute Pillar (FLOPs / Latency)": f"{2*macs_teacher/1e6:.2f}M dense / {df_prune[(df_prune['Method']=='Global Magnitude') & (df_prune['Target Sparsity (%)']==90.0)]['Latency B1 (ms)'].iloc[0]:.3f} ms",
            "Energy Proxy (Relative Compute)": "~1.00x (Dense CPU kernel)",
            "Test Accuracy (%)": df_prune[(df_prune["Method"] == "Global Magnitude") & (df_prune["Target Sparsity (%)"] == 90.0)]["Test Accuracy (%)"].iloc[0],
        },
        {
            "Model Variant": "Structured L2 Pruned (50% Filters)",
            "Data Pillar": "Teacher + 1024 examples, 3-ep Dense FT",
            "Model Pillar (Params / Size)": f"{count_parameters(struct_50_model):,} ({struct_50_kb/1024:.2f} MB)",
            "Compute Pillar (FLOPs / Latency)": f"{2*macs_struct50/1e6:.2f}M FLOPs / {struct_50_lat:.3f} ms",
            "Energy Proxy (Relative Compute)": f"{macs_struct50/macs_teacher:.2f}x",
            "Test Accuracy (%)": round(struct_50_acc * 100.0, 2),
        },
        {
            "Model Variant": "Distilled Student CNN (T=4, a=0.5)",
            "Data Pillar": "10k examples, teacher logits + labels",
            "Model Pillar (Params / Size)": f"{count_parameters(student_dist):,} ({df_dist.iloc[2]['Disk Size (KB)']/1024:.2f} MB)",
            "Compute Pillar (FLOPs / Latency)": f"{2*macs_student/1e6:.2f}M FLOPs / {df_dist.iloc[2]['Batch-1 Latency (ms)']:.3f} ms",
            "Energy Proxy (Relative Compute)": f"{macs_student/macs_teacher:.2f}x",
            "Test Accuracy (%)": df_dist.iloc[2]["Test Accuracy (%)"],
        },
    ]
    df_pillars = pd.DataFrame(pillars_rows)
    df_pillars.to_csv(os.path.join(results_dir, "ch9_efficiency_pillars.csv"), index=False)
    print("\n[Task 5] Chapter 9 Efficiency Pillars Summary:")
    print(df_pillars.to_string(index=False))

    print("\n" + "=" * 80)
    print(" ALL LAB 7 EXPERIMENTS COMPLETED SUCCESSFULLY!")
    print("=" * 80)


if __name__ == "__main__":
    main()
