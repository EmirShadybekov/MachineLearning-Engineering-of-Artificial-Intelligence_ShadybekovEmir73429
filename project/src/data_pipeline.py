"""
Individual Project Data Pipeline Module (integrating Lab 4 leakage-free principles & Fashion-MNIST loader)
Course: Machine Learning [CII5SE039CI], Group 03
Author: Emir Shadybekov (Album: 73429)
"""

import os
import sys
import hashlib
import numpy as np
import torch
from torchvision import datasets

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO_ROOT, "Lab_04", "src"))

try:
    from pipeline import LeakageFreePreprocessor  # noqa: F401
except ImportError:
    LeakageFreePreprocessor = None


FASHION_MEAN = 0.2860
FASHION_STD = 0.3530
FASHION_CLASSES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


def preprocess_image_array(raw_28x28: np.ndarray) -> np.ndarray:
    """Validate and normalize a 28x28 uint8 or [0,1] float grayscale image to float32 NCHW."""
    arr = np.asarray(raw_28x28, dtype=np.float32)
    if arr.shape != (28, 28):
        raise ValueError(f"Expected shape (28, 28), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input contains NaN or Inf values")
    is_byte = np.asarray(raw_28x28).dtype == np.uint8
    if arr.min() < 0 or arr.max() > (255 if is_byte else 1):
        raise ValueError("Expected uint8 pixels or normalized [0,1] intensity")
    if is_byte:
        arr = arr / 255.0
    norm = (arr - FASHION_MEAN) / FASHION_STD
    return norm.reshape(1, 1, 28, 28).astype(np.float32)


def load_project_test_split(data_dir: str = None):
    if data_dir is None:
        data_dir = os.path.join(REPO_ROOT, "data")
    raw_exists = os.path.exists(os.path.join(data_dir, "FashionMNIST", "raw", "t10k-images-idx3-ubyte"))
    test_ds = datasets.FashionMNIST(root=data_dir, train=False, download=not raw_exists)
    x = (test_ds.data.float().unsqueeze(1) / 255.0 - FASHION_MEAN) / FASHION_STD
    y = test_ds.targets
    sha256 = hashlib.sha256(x.numpy().tobytes()).hexdigest()
    return x, y, sha256
