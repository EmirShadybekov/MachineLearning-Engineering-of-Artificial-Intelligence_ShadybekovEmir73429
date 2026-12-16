"""
Lab 7: Tasks 2 & 3 - Global, Layer-wise, and Structured L2 Pruning + Sparse Storage Analysis
Course: Machine Learning [CII5SE039CI], Group 03
Author: Emir Shadybekov (Album: 73429)
"""

import os
import copy
import numpy as np
import pandas as pd
import scipy.sparse as sp
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

from models import (
    OversizedFashionCNN,
    count_parameters,
    count_nonzero_parameters,
    evaluate_model,
    measure_latency_ms,
)


def _prunable_weights(model: nn.Module):
    """Return list of (module, param) pairs for all Conv2d and Linear weight tensors."""
    return [(m, m.weight) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]


def compute_global_masks(model: nn.Module, sparsity: float) -> dict:
    if sparsity <= 0.0:
        return {id(w): torch.ones_like(w, dtype=torch.bool) for _, w in _prunable_weights(model)}
    all_abs = torch.cat([w.detach().abs().view(-1) for _, w in _prunable_weights(model)])
    k = int(round(sparsity * all_abs.numel()))
    if k <= 0:
        return {id(w): torch.ones_like(w, dtype=torch.bool) for _, w in _prunable_weights(model)}
    threshold = torch.kthvalue(all_abs, min(k, all_abs.numel())).values
    masks = {}
    for _, w in _prunable_weights(model):
        masks[id(w)] = (w.detach().abs() > threshold)
    return masks


def compute_layerwise_masks(model: nn.Module, sparsity: float) -> dict:
    masks = {}
    for _, w in _prunable_weights(model):
        if sparsity <= 0.0:
            masks[id(w)] = torch.ones_like(w, dtype=torch.bool)
            continue
        flat = w.detach().abs().view(-1)
        k = int(round(sparsity * flat.numel()))
        if k <= 0:
            masks[id(w)] = torch.ones_like(w, dtype=torch.bool)
        else:
            threshold = torch.kthvalue(flat, min(k, flat.numel())).values
            masks[id(w)] = (w.detach().abs() > threshold)
    return masks


def apply_masks_(model: nn.Module, masks: dict):
    with torch.no_grad():
        for _, w in _prunable_weights(model):
            w.mul_(masks[id(w)])


def fine_tune_with_fixed_masks(model: nn.Module, masks: dict, train_loader, epochs: int = 3, lr: float = 5e-4):
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    apply_masks_(model, masks)

    for _ in range(epochs):
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            # Enforce fixed zero mask on gradients so pruned weights stay exactly 0
            for _, w in _prunable_weights(model):
                if w.grad is not None:
                    w.grad.mul_(masks[id(w)])
            optimizer.step()
            apply_masks_(model, masks)


def build_structurally_pruned_cnn(teacher: OversizedFashionCNN, prune_ratio: float) -> OversizedFashionCNN:
    """
    Physically remove whole Conv2d filters ranked lowest by L2 norm (||F_j||_2)
    at prune_ratio across conv1, conv2, and conv3, updating downstream input channels.
    """
    if prune_ratio <= 0.0:
        return copy.deepcopy(teacher)

    def topk_filter_indices(conv_layer: nn.Conv2d, ratio: float):
        w = conv_layer.weight.detach()
        l2 = torch.sqrt((w ** 2).sum(dim=(1, 2, 3)))
        keep_k = max(1, int(round((1.0 - ratio) * conv_layer.out_channels)))
        idx = torch.topk(l2, k=keep_k, largest=True).indices
        return torch.sort(idx).values

    idx1 = topk_filter_indices(teacher.conv1, prune_ratio)
    idx2 = topk_filter_indices(teacher.conv2, prune_ratio)
    idx3 = topk_filter_indices(teacher.conv3, prune_ratio)

    pruned = OversizedFashionCNN(
        c1=len(idx1),
        c2=len(idx2),
        c3=len(idx3),
        fc_hidden=teacher.fc_hidden,
    )

    with torch.no_grad():
        # conv1: (c1, 1, 3, 3)
        pruned.conv1.weight.copy_(teacher.conv1.weight[idx1])
        pruned.conv1.bias.copy_(teacher.conv1.bias[idx1])

        # conv2: (c2, c1, 3, 3)
        pruned.conv2.weight.copy_(teacher.conv2.weight[idx2][:, idx1, :, :])
        pruned.conv2.bias.copy_(teacher.conv2.bias[idx2])

        # conv3: (c3, c2, 3, 3)
        pruned.conv3.weight.copy_(teacher.conv3.weight[idx3][:, idx2, :, :])
        pruned.conv3.bias.copy_(teacher.conv3.bias[idx3])

        # fc1: input features are reshaped (c3, 7, 7) -> slice 49 features per kept conv3 channel
        w_fc1_reshaped = teacher.fc1.weight.view(teacher.fc_hidden, teacher.c3, 7, 7)
        pruned.fc1.weight.copy_(w_fc1_reshaped[:, idx3, :, :].reshape(teacher.fc_hidden, len(idx3) * 49))
        pruned.fc1.bias.copy_(teacher.fc1.bias)

        # fc2 unchanged
        pruned.fc2.weight.copy_(teacher.fc2.weight)
        pruned.fc2.bias.copy_(teacher.fc2.bias)

    return pruned


def measure_sparse_npz_size_kb(model: nn.Module, out_path: str) -> float:
    """Save 2D-reshaped weight matrices in scipy CSR sparse compressed NPZ format and measure size."""
    arrays = {}
    for name, p in model.named_parameters():
        arr = p.detach().cpu().numpy()
        if arr.ndim >= 2:
            mat = sp.csr_matrix(arr.reshape(arr.shape[0], -1))
            arrays[f"{name}_data"] = mat.data.astype(np.float32)
            arrays[f"{name}_indices"] = mat.indices.astype(np.int32)
            arrays[f"{name}_indptr"] = mat.indptr.astype(np.int32)
        else:
            arrays[name] = arr.astype(np.float32)
    np.savez_compressed(out_path, **arrays)
    return os.path.getsize(out_path) / 1024.0


def run_pruning_experiments(
    teacher_model: OversizedFashionCNN,
    train_loader,
    test_loader,
    results_dir: str,
):
    device = torch.device("cpu")
    sparsities = [0.0, 0.25, 0.50, 0.75, 0.90, 0.95]
    structured_ratios = [0.10, 0.25, 0.50]

    records = []
    sparse_size_records = []
    best_struct_model = None

    baseline_acc = evaluate_model(teacher_model, test_loader, device)
    baseline_lat = measure_latency_ms(teacher_model, batch_size=1)
    baseline_pt_path = os.path.join(results_dir, "teacher_oversized.pt")
    baseline_pt_kb = os.path.getsize(baseline_pt_path) / 1024.0

    # 1. Global & Layer-wise Unstructured Magnitude Pruning
    for method in ["Global Magnitude", "Layer-wise Magnitude"]:
        for s in sparsities:
            if s == 0.0:
                m = copy.deepcopy(teacher_model)
                acc = baseline_acc
                lat = baseline_lat
                pt_kb = baseline_pt_kb
            else:
                m = copy.deepcopy(teacher_model)
                masks = compute_global_masks(m, s) if method == "Global Magnitude" else compute_layerwise_masks(m, s)
                fine_tune_with_fixed_masks(m, masks, train_loader, epochs=3, lr=5e-4)
                acc = evaluate_model(m, test_loader, device)
                lat = measure_latency_ms(m, batch_size=1)
                tmp_pt = os.path.join(results_dir, f"_tmp_{method.split()[0].lower()}_{int(s*100)}.pt")
                torch.save(m.state_dict(), tmp_pt)
                pt_kb = os.path.getsize(tmp_pt) / 1024.0
                if os.path.exists(tmp_pt):
                    os.remove(tmp_pt)

            nz = count_nonzero_parameters(m)
            tot = count_parameters(m)
            actual_sp = 1.0 - (nz / tot)

            records.append({
                "Method": method,
                "Target Sparsity (%)": round(s * 100, 1),
                "Actual Zero Fraction (%)": round(actual_sp * 100, 2),
                "Total Params": tot,
                "NonZero Params": nz,
                "Test Accuracy (%)": round(acc * 100, 2),
                "Latency B1 (ms)": round(lat, 3),
                "Dense .pt Size (KB)": round(pt_kb, 1),
            })

            if method == "Global Magnitude" and s in [0.0, 0.50, 0.75, 0.90, 0.95]:
                npz_path = os.path.join(results_dir, f"global_pruned_{int(s*100)}_csr.npz")
                csr_kb = measure_sparse_npz_size_kb(m, npz_path)
                raw_dense_kb = tot * 4.0 / 1024.0
                sparse_size_records.append({
                    "Sparsity (%)": int(s * 100),
                    "NonZero Weights": nz,
                    "Raw FP32 Dense (KB)": round(raw_dense_kb, 1),
                    "Uncompressed Dense .pt (KB)": round(pt_kb, 1),
                    "CSR Compressed .npz (KB)": round(csr_kb, 1),
                    "Compression Ratio vs Raw": round(raw_dense_kb / csr_kb, 2),
                    "Latency B1 (ms)": round(lat, 3),
                })

            print(
                f"  [{method}] Sparsity={s*100:4.0f}% | NonZero={nz:,}/{tot:,} | "
                f"Acc={acc*100:.2f}% | Latency={lat:.3f} ms"
            )

    # 2. Structured L2 Filter Pruning
    criterion = nn.CrossEntropyLoss()
    for r in structured_ratios:
        sm = build_structurally_pruned_cnn(teacher_model, prune_ratio=r)
        sm.train()
        opt = optim.Adam(sm.parameters(), lr=5e-4)
        for _ in range(3):
            for x, y in train_loader:
                opt.zero_grad()
                loss = criterion(sm(x), y)
                loss.backward()
                opt.step()

        acc = evaluate_model(sm, test_loader, device)
        lat = measure_latency_ms(sm, batch_size=1)
        tot = count_parameters(sm)
        param_reduction = 1.0 - (tot / count_parameters(teacher_model))
        sm_path = os.path.join(results_dir, f"structured_pruned_{int(r*100)}.pt")
        torch.save(sm.state_dict(), sm_path)
        sm_kb = os.path.getsize(sm_path) / 1024.0

        if r == 0.25:
            best_struct_model = (sm, acc, sm_kb, lat)

        records.append({
            "Method": "Structured L2 Filter",
            "Target Sparsity (%)": round(r * 100, 1),
            "Actual Zero Fraction (%)": round(param_reduction * 100, 2),
            "Total Params": tot,
            "NonZero Params": tot,
            "Test Accuracy (%)": round(acc * 100, 2),
            "Latency B1 (ms)": round(lat, 3),
            "Dense .pt Size (KB)": round(sm_kb, 1),
        })
        print(
            f"  [Structured L2] Filter Drop={r*100:2.0f}% | Params={tot:,} (-{param_reduction*100:.1f}%) | "
            f"Acc={acc*100:.2f}% | Latency={lat:.3f} ms | Size={sm_kb:.1f} KB"
        )

    df_prune = pd.DataFrame(records)
    df_prune.to_csv(os.path.join(results_dir, "pruning_results.csv"), index=False)

    df_sparse = pd.DataFrame(sparse_size_records)
    df_sparse.to_csv(os.path.join(results_dir, "sparse_storage_latency.csv"), index=False)

    # Plot Accuracy vs Sparsity & Latency Comparison
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for method, marker, color in [
        ("Global Magnitude", "o-", "#1f77b4"),
        ("Layer-wise Magnitude", "s--", "#ff7f0e"),
        ("Structured L2 Filter", "^-", "#2ca02c"),
    ]:
        sub = df_prune[df_prune["Method"] == method]
        axes[0].plot(sub["Target Sparsity (%)"], sub["Test Accuracy (%)"], marker, color=color, linewidth=2, label=method)

    axes[0].set_title("Accuracy vs. Pruning Target (%)", fontweight="bold")
    axes[0].set_xlabel("Target Sparsity / Filter Drop Ratio (%)")
    axes[0].set_ylabel("Test Accuracy (%)")
    axes[0].legend()
    axes[0].grid(True, linestyle=":", alpha=0.6)

    # Plot Latency vs Pruning Method
    sub_glob = df_prune[df_prune["Method"] == "Global Magnitude"]
    sub_struct = df_prune[df_prune["Method"] == "Structured L2 Filter"]
    axes[1].plot(sub_glob["Target Sparsity (%)"], sub_glob["Latency B1 (ms)"], "o-", color="#1f77b4", linewidth=2, label="Unstructured Global (Dense Kernel)")
    axes[1].plot(sub_struct["Target Sparsity (%)"], sub_struct["Latency B1 (ms)"], "^-", color="#2ca02c", linewidth=2, label="Structured L2 (Physically Smaller)")
    axes[1].set_title("Single-Sample Latency: Unstructured vs. Structured", fontweight="bold")
    axes[1].set_xlabel("Pruning Target (%)")
    axes[1].set_ylabel("Batch-1 Latency (ms)")
    axes[1].legend()
    axes[1].grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "pruning_sparsity_curves.png"), dpi=300)
    plt.close()

    return df_prune, df_sparse, best_struct_model
