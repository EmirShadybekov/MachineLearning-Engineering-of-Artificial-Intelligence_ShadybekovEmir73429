"""
Lab 8: Task 4 - ONNX Export, Numerical Verification (<1e-4), and ONNX Runtime Benchmarking
Course: Machine Learning [CII5SE039CI], Group 03
Author: Emir Shadybekov (Album: 73429)
"""

import os
import time
import numpy as np
import onnx
import onnxruntime as ort
import torch


def export_and_verify_onnx(
    model: torch.nn.Module,
    onnx_path: str,
    test_loader,
    tol: float = 1e-4,
):
    model.eval()
    dummy = torch.randn(1, 1, 28, 28, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy,
        onnx_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
        dynamo=False,
    )

    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(onnx_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    # Numerical fidelity check over 128 real test samples
    x_sample, _ = next(iter(test_loader))
    with torch.no_grad():
        pt_out = model(x_sample).numpy()
    ort_out = sess.run(None, {input_name: x_sample.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    mean_diff = float(np.mean(np.abs(pt_out - ort_out)))
    assert max_diff < tol, f"ONNX output mismatch {max_diff} exceeds {tol}"

    # Full test set accuracy in ONNX Runtime
    correct, total = 0, 0
    for x, y in test_loader:
        logits = sess.run(None, {input_name: x.numpy()})[0]
        preds = np.argmax(logits, axis=1)
        correct += int(np.sum(preds == y.numpy()))
        total += len(y)
    ort_acc = correct / total * 100.0

    # Latency measurement (Batch 1)
    x1 = np.random.randn(1, 1, 28, 28).astype(np.float32)
    for _ in range(20):
        _ = sess.run(None, {input_name: x1})
    times = []
    for _ in range(150):
        t0 = time.perf_counter()
        _ = sess.run(None, {input_name: x1})
        times.append((time.perf_counter() - t0) * 1000.0)

    return {
        "onnx_path": onnx_path,
        "onnx_size_kb": os.path.getsize(onnx_path) / 1024.0,
        "max_abs_diff": max_diff,
        "mean_abs_diff": mean_diff,
        "within_tol": max_diff < tol,
        "ort_acc_pct": ort_acc,
        "ort_latency_b1_ms": float(np.median(times)),
    }
