"""
Lab 8: Tasks 2, 3, 5 - Dynamic Quantization, Static Quantization (500-image calibration), & 7-Variant Study
Course: Machine Learning [CII5SE039CI], Group 03
Author: Emir Shadybekov (Album: 73429)
"""

import os
import copy
import time
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.ao.quantization import (
    QuantStub,
    DeQuantStub,
    fuse_modules,
    get_default_qconfig,
    prepare,
    convert,
    quantize_dynamic,
)

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)


class QuantizableOversizedCNN(nn.Module):
    """Quantization-ready version of OversizedFashionCNN / Structurally Pruned CNN."""
    def __init__(self, c1: int = 32, c2: int = 64, c3: int = 128, fc_hidden: int = 144, num_classes: int = 10):
        super().__init__()
        self.quant = QuantStub()
        self.conv1 = nn.Conv2d(1, c1, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv3 = nn.Conv2d(c2, c3, kernel_size=3, padding=1)
        self.relu3 = nn.ReLU()

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(c3 * 7 * 7, fc_hidden)
        self.relu4 = nn.ReLU()
        self.fc2 = nn.Linear(fc_hidden, num_classes)
        self.dequant = DeQuantStub()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.quant(x)
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.relu3(self.conv3(x))
        x = self.flatten(x)
        x = self.relu4(self.fc1(x))
        x = self.fc2(x)
        return self.dequant(x)

    def fuse_model(self):
        fuse_modules(self, [["conv1", "relu1"], ["conv2", "relu2"], ["conv3", "relu3"], ["fc1", "relu4"]], inplace=True)


class QuantizableStudentCNN(nn.Module):
    """Quantization-ready version of StudentFashionCNN (~106k params)."""
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.quant = QuantStub()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(32 * 7 * 7, 64)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(64, num_classes)
        self.dequant = DeQuantStub()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.quant(x)
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.flatten(x)
        x = self.relu3(self.fc1(x))
        x = self.fc2(x)
        return self.dequant(x)

    def fuse_model(self):
        fuse_modules(self, [["conv1", "relu1"], ["conv2", "relu2"], ["fc1", "relu3"]], inplace=True)


def evaluate_acc_and_latency(model: nn.Module, test_loader, warmup: int = 20, reps: int = 120):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in test_loader:
            preds = model(x).argmax(dim=-1)
            correct += (preds == y).sum().item()
            total += x.size(0)
    acc = correct / total

    dummy = torch.randn(1, 1, 28, 28)
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy)
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            _ = model(dummy)
            times.append((time.perf_counter() - t0) * 1000.0)
    return acc * 100.0, float(np.median(times))


def apply_dynamic_quant(fp32_model: nn.Module, backend: str = "fbgemm"):
    torch.backends.quantized.engine = backend
    m = copy.deepcopy(fp32_model).eval()
    qmodel = quantize_dynamic(m, {nn.Linear}, dtype=torch.qint8)
    return qmodel


def apply_static_quant(quantizable_model: nn.Module, calib_tensors: torch.Tensor, backend: str = "fbgemm"):
    torch.backends.quantized.engine = backend
    m = copy.deepcopy(quantizable_model).eval()
    m.fuse_model()
    m.qconfig = get_default_qconfig(backend)
    prepare(m, inplace=True)
    with torch.no_grad():
        for i in range(0, len(calib_tensors), 64):
            _ = m(calib_tensors[i : i + 64])
    convert(m, inplace=True)
    return m


def save_size_kb(model: nn.Module, path: str) -> float:
    torch.save(model.state_dict(), path)
    return os.path.getsize(path) / 1024.0
