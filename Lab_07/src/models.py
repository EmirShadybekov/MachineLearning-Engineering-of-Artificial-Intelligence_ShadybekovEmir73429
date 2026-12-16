"""
Lab 7: Compression Architectures (Oversized ~1M Teacher CNN & Compact ~100k Student CNN)
Course: Machine Learning [CII5SE039CI], Group 03
Author: Emir Shadybekov (Album: 73429)
"""

import os
import random
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from torchvision import datasets


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_fashion_loaders(root_data_dir: str = None, batch_size: int = 128, seed: int = 42):
    if root_data_dir is None:
        curr_dir = os.path.dirname(os.path.abspath(__file__))
        root_data_dir = os.path.abspath(os.path.join(curr_dir, "..", "..", "data"))

    raw_exists = os.path.exists(os.path.join(root_data_dir, "FashionMNIST", "raw", "train-images-idx3-ubyte"))
    raw_train = datasets.FashionMNIST(root=root_data_dir, train=True, download=not raw_exists)
    raw_test = datasets.FashionMNIST(root=root_data_dir, train=False, download=not raw_exists)

    x_tr = (raw_train.data.float().unsqueeze(1) / 255.0 - 0.2860) / 0.3530
    x_te = (raw_test.data.float().unsqueeze(1) / 255.0 - 0.2860) / 0.3530
    full_train = TensorDataset(x_tr, raw_train.targets)
    test_dataset = TensorDataset(x_te, raw_test.targets)

    gen = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset = random_split(full_train, [55000, 5000], generator=gen)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=max(batch_size, 256), shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=max(batch_size, 256), shuffle=False, num_workers=0)
    return train_loader, val_loader, test_loader


class OversizedFashionCNN(nn.Module):
    """
    Oversized Baseline CNN (~997,434 parameters, ~1M target):
    Conv(1, 32, 3, pad=1) -> ReLU -> MaxPool(2) ->
    Conv(32, 64, 3, pad=1) -> ReLU -> MaxPool(2) ->
    Conv(64, 128, 3, pad=1) -> ReLU ->
    Flatten(128*7*7=6272) -> Linear(6272, 144) -> ReLU -> Linear(144, 10)
    """
    def __init__(self, c1: int = 32, c2: int = 64, c3: int = 128, fc_hidden: int = 144, num_classes: int = 10):
        super().__init__()
        self.c1 = c1
        self.c2 = c2
        self.c3 = c3
        self.fc_hidden = fc_hidden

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.relu3(self.conv3(x))
        x = self.flatten(x)
        x = self.relu4(self.fc1(x))
        return self.fc2(x)


class StudentFashionCNN(nn.Module):
    """
    Compact Student CNN (~105,866 parameters, ~100k target):
    Conv(1, 16, 3, pad=1) -> ReLU -> MaxPool(2) ->
    Conv(16, 32, 3, pad=1) -> ReLU -> MaxPool(2) ->
    Flatten(1568) -> Linear(1568, 64) -> ReLU -> Linear(64, 10)
    """
    def __init__(self, num_classes: int = 10):
        super().__init__()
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.flatten(x)
        x = self.relu3(self.fc1(x))
        return self.fc2(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_nonzero_parameters(model: nn.Module) -> int:
    return sum(int((p != 0).sum().item()) for p in model.parameters())


def evaluate_model(model: nn.Module, loader, device: torch.device = torch.device("cpu")) -> float:
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            preds = model(x).argmax(dim=-1)
            correct += (preds == y).sum().item()
            total += x.size(0)
    return correct / total


def measure_latency_ms(model: nn.Module, batch_size: int = 1, warmup: int = 20, reps: int = 150) -> float:
    model.eval()
    x = torch.randn(batch_size, 1, 28, 28)
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            _ = model(x)
            times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))
