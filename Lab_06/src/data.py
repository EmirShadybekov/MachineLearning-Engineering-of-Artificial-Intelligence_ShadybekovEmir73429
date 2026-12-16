"""
Lab 6: Fashion-MNIST DataLoader Module
Course: Machine Learning [CII5SE039CI], Group 03
Author: Emir Shadybekov (Album: 73429)
"""

import os
import torch
from torch.utils.data import DataLoader, TensorDataset, random_split
from torchvision import datasets, transforms


def get_dataloaders(
    root_data_dir: str = None,
    batch_size: int = 128,
    num_workers: int = 0,
    val_size: int = 5000,
    seed: int = 42,
    preloaded: bool = True,
):
    """
    Return deterministic train, val, and test DataLoaders for Fashion-MNIST.
    When preloaded=True, pre-normalizes tensors identically to ToTensor()+Normalize(0.2860, 0.3530)
    to eliminate redundant per-sample PIL conversion overhead during optimization studies.
    When preloaded=False, uses live torchvision transforms for DataLoader/worker profiling.
    """
    if root_data_dir is None:
        curr_dir = os.path.dirname(os.path.abspath(__file__))
        root_data_dir = os.path.abspath(os.path.join(curr_dir, "..", "..", "data"))

    raw_exists = os.path.exists(os.path.join(root_data_dir, "FashionMNIST", "raw", "train-images-idx3-ubyte"))

    if preloaded and num_workers == 0:
        raw_train = datasets.FashionMNIST(root=root_data_dir, train=True, download=not raw_exists)
        raw_test = datasets.FashionMNIST(root=root_data_dir, train=False, download=not raw_exists)
        x_tr = (raw_train.data.float().unsqueeze(1) / 255.0 - 0.2860) / 0.3530
        x_te = (raw_test.data.float().unsqueeze(1) / 255.0 - 0.2860) / 0.3530
        full_train = TensorDataset(x_tr, raw_train.targets)
        test_dataset = TensorDataset(x_te, raw_test.targets)
    else:
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.2860,), (0.3530,)),
        ])
        full_train = datasets.FashionMNIST(root=root_data_dir, train=True, download=not raw_exists, transform=transform)
        test_dataset = datasets.FashionMNIST(root=root_data_dir, train=False, download=not raw_exists, transform=transform)

    train_size = len(full_train) - val_size
    gen = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset = random_split(full_train, [train_size, val_size], generator=gen)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=max(batch_size, 256),
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=max(batch_size, 256),
        shuffle=False,
        num_workers=0,
    )
    return train_loader, val_loader, test_loader
