"""
Lab 7: Task 4 - Knowledge Distillation (Oversized ~1M Teacher -> Compact ~100k Student)
Course: Machine Learning [CII5SE039CI], Group 03
Author: Emir Shadybekov (Album: 73429)
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from models import (
    StudentFashionCNN,
    set_seed,
    count_parameters,
    evaluate_model,
    measure_latency_ms,
)


def train_student_plain(train_loader, val_loader, test_loader, epochs: int = 8, lr: float = 1e-3):
    set_seed(42)
    student = StudentFashionCNN().to(memory_format=torch.channels_last)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(student.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = []
    for ep in range(1, epochs + 1):
        student.train()
        tot_loss, correct, total = 0.0, 0, 0
        for x, y in train_loader:
            optimizer.zero_grad()
            logits = student(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            tot_loss += loss.item() * x.size(0)
            correct += (logits.argmax(dim=-1) == y).sum().item()
            total += x.size(0)
        scheduler.step()
        val_acc = evaluate_model(student, val_loader)
        history.append({"epoch": ep, "train_loss": tot_loss / total, "val_acc": val_acc})
        print(f"  [Plain Student] Ep {ep:02d}/{epochs} | Train Acc: {correct/total*100:.2f}% | Val Acc: {val_acc*100:.2f}%")

    test_acc = evaluate_model(student, test_loader)
    return student, test_acc, pd.DataFrame(history)


def train_student_distilled(
    teacher_model: nn.Module,
    train_loader,
    val_loader,
    test_loader,
    T: float = 4.0,
    alpha: float = 0.5,
    epochs: int = 8,
    lr: float = 1e-3,
):
    """
    Distillation Loss:
    Loss = alpha * CE(student, labels) + (1 - alpha) * T^2 * KL(softmax(student/T) || softmax(teacher/T))
    """
    set_seed(42)
    teacher_model.eval()
    student = StudentFashionCNN().to(memory_format=torch.channels_last)
    ce_loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(student.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = []
    for ep in range(1, epochs + 1):
        student.train()
        tot_loss, correct, total = 0.0, 0, 0
        for x, y in train_loader:
            optimizer.zero_grad()
            with torch.no_grad():
                teacher_logits = teacher_model(x)
            student_logits = student(x)

            hard_loss = ce_loss_fn(student_logits, y)
            soft_loss = F.kl_div(
                F.log_softmax(teacher_logits / T, dim=-1),
                F.softmax(student_logits / T, dim=-1),
                reduction="batchmean",
            ) * (T ** 2)
            loss = alpha * hard_loss + (1.0 - alpha) * soft_loss
            loss.backward()
            optimizer.step()

            tot_loss += loss.item() * x.size(0)
            correct += (student_logits.argmax(dim=-1) == y).sum().item()
            total += x.size(0)
        scheduler.step()
        val_acc = evaluate_model(student, val_loader)
        history.append({"epoch": ep, "train_loss": tot_loss / total, "val_acc": val_acc})
        print(f"  [Distilled Student T={T}, a={alpha}] Ep {ep:02d}/{epochs} | Train Acc: {correct/total*100:.2f}% | Val Acc: {val_acc*100:.2f}%")

    test_acc = evaluate_model(student, test_loader)
    return student, test_acc, pd.DataFrame(history)


def run_distillation_study(teacher_model, train_loader, val_loader, test_loader, results_dir: str, epochs: int = 8):
    teacher_acc = evaluate_model(teacher_model, test_loader)
    teacher_lat = measure_latency_ms(teacher_model, batch_size=1)
    teacher_params = count_parameters(teacher_model)
    teacher_kb = os.path.getsize(os.path.join(results_dir, "teacher_oversized.pt")) / 1024.0

    print("\n--- Training Plain Student (No Teacher, ~100k params) ---")
    plain_student, plain_acc, h_plain = train_student_plain(train_loader, val_loader, test_loader, epochs=epochs)
    plain_path = os.path.join(results_dir, "student_plain.pt")
    torch.save(plain_student.state_dict(), plain_path)
    plain_kb = os.path.getsize(plain_path) / 1024.0
    plain_lat = measure_latency_ms(plain_student, batch_size=1)

    print("\n--- Training Distilled Student (Teacher T=4, alpha=0.5) ---")
    dist_student, dist_acc, h_dist = train_student_distilled(
        teacher_model, train_loader, val_loader, test_loader, T=4.0, alpha=0.5, epochs=epochs
    )
    dist_path = os.path.join(results_dir, "student_distilled.pt")
    torch.save(dist_student.state_dict(), dist_path)
    dist_kb = os.path.getsize(dist_path) / 1024.0
    dist_lat = measure_latency_ms(dist_student, batch_size=1)

    rows = [
        {
            "Model": "Oversized Teacher CNN (~1M)",
            "Parameters": teacher_params,
            "Disk Size (KB)": round(teacher_kb, 1),
            "Batch-1 Latency (ms)": round(teacher_lat, 3),
            "Test Accuracy (%)": round(teacher_acc * 100.0, 2),
        },
        {
            "Model": "Plain Student CNN (~100k)",
            "Parameters": count_parameters(plain_student),
            "Disk Size (KB)": round(plain_kb, 1),
            "Batch-1 Latency (ms)": round(plain_lat, 3),
            "Test Accuracy (%)": round(plain_acc * 100.0, 2),
        },
        {
            "Model": "Distilled Student CNN (T=4, a=0.5)",
            "Parameters": count_parameters(dist_student),
            "Disk Size (KB)": round(dist_kb, 1),
            "Batch-1 Latency (ms)": round(dist_lat, 3),
            "Test Accuracy (%)": round(dist_acc * 100.0, 2),
        },
    ]
    df_dist = pd.DataFrame(rows)
    df_dist.to_csv(os.path.join(results_dir, "distillation_comparison.csv"), index=False)

    # Plot validation curve + comparison bar
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(h_plain["epoch"], h_plain["val_acc"] * 100.0, "o--", color="#ff7f0e", linewidth=2, label="Plain Student")
    axes[0].plot(h_dist["epoch"], h_dist["val_acc"] * 100.0, "s-", color="#2ca02c", linewidth=2, label="Distilled Student (T=4, a=0.5)")
    axes[0].axhline(teacher_acc * 100.0, color="#1f77b4", linestyle="-.", label=f"Teacher ({teacher_acc*100:.2f}%)")
    axes[0].set_title("Student Validation Accuracy: Plain vs. Distilled", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation Accuracy (%)")
    axes[0].legend()
    axes[0].grid(True, linestyle=":", alpha=0.6)

    names = ["Teacher\n(997k)", "Plain Student\n(106k)", "Distilled Student\n(106k)"]
    accs = [teacher_acc * 100.0, plain_acc * 100.0, dist_acc * 100.0]
    bars = axes[1].bar(names, accs, color=["#1f77b4", "#ff7f0e", "#2ca02c"])
    axes[1].set_ylim(min(accs) - 2.0, max(accs) + 1.5)
    axes[1].set_ylabel("Test Accuracy (%)")
    axes[1].set_title("Final Test Accuracy & Knowledge Transfer", fontweight="bold")
    axes[1].grid(axis="y", linestyle=":", alpha=0.6)
    for bar, val in zip(bars, accs):
        axes[1].text(bar.get_x() + bar.get_width() / 2.0, val + 0.15, f"{val:.2f}%", ha="center", fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "distillation_comparison.png"), dpi=300)
    plt.close()

    print("\n[Task 4] Knowledge Distillation Summary:")
    print(df_dist.to_string(index=False))
    return df_dist
