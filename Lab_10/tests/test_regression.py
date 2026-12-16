"""
Lab 10: Task 3 - Model Accuracy Regression Test on Fixed 1,000 Test Images
Threshold = Lab 8 ONNX model accuracy minus 0.02 (2.0 percentage points).
Course: Machine Learning [CII5SE039CI], Group 03
Author: Emir Shadybekov (Album: 73429)
"""

import os
import json
import gzip
import struct
import urllib.request
import numpy as np
import onnxruntime as ort

LAB10_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(LAB10_DIR)


def _load_test_1000():
    raw_dir = os.path.join(REPO_ROOT, "data", "FashionMNIST", "raw")
    os.makedirs(raw_dir, exist_ok=True)
    img_gz = os.path.join(raw_dir, "t10k-images-idx3-ubyte.gz")
    lbl_gz = os.path.join(raw_dir, "t10k-labels-idx1-ubyte.gz")

    mirror = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
    for fname, dest in [("t10k-images-idx3-ubyte.gz", img_gz), ("t10k-labels-idx1-ubyte.gz", lbl_gz)]:
        unzipped = dest[:-3]
        if not os.path.exists(unzipped) and not os.path.exists(dest):
            req = urllib.request.Request(mirror + fname, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp, open(dest, "wb") as out:
                out.write(resp.read())

    def read_images(gz_path):
        raw_path = gz_path[:-3]
        opener = open(raw_path, "rb") if os.path.exists(raw_path) else gzip.open(gz_path, "rb")
        with opener as f:
            _, num, rows, cols = struct.unpack(">IIII", f.read(16))
            data = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, 1, rows, cols)
        return data[:1000]

    def read_labels(gz_path):
        raw_path = gz_path[:-3]
        opener = open(raw_path, "rb") if os.path.exists(raw_path) else gzip.open(gz_path, "rb")
        with opener as f:
            _, num = struct.unpack(">II", f.read(8))
            data = np.frombuffer(f.read(), dtype=np.uint8)
        return data[:1000]

    imgs = read_images(img_gz).astype(np.float32) / 255.0
    imgs = (imgs - 0.2860) / 0.3530
    labels = read_labels(lbl_gz)
    return imgs.astype(np.float32), labels


def test_fixed_1000_regression_gate():
    metrics_path = os.path.join(REPO_ROOT, "project", "metrics.json")
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    lab8_acc = float(metrics["deployed_candidate"]["onnx_test_accuracy_pct"]) / 100.0
    threshold = float(os.environ.get("REGRESSION_ACC_THRESHOLD", lab8_acc - 0.02))

    model_path = os.path.join(REPO_ROOT, "project", "models", "teacher_oversized.onnx")
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    x_1000, y_1000 = _load_test_1000()
    logits = sess.run(None, {in_name: x_1000})[0]
    preds = np.argmax(logits, axis=1)
    acc = float(np.mean(preds == y_1000))

    assert acc >= threshold, (
        f"Regression gate FAILED: accuracy {acc:.4f} < required threshold {threshold:.4f} "
        f"(Lab 8 baseline {lab8_acc:.4f} - 0.02)"
    )
