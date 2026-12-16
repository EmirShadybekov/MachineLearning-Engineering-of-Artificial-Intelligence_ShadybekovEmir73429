"""
Lab 10: Input/Output Validation Schemas & Preprocessing Helpers
Course: Machine Learning [CII5SE039CI], Group 03
Author: Emir Shadybekov (Album: 73429)
"""

import hashlib
import numpy as np
from typing import List
from pydantic import BaseModel

FASHION_MEAN = 0.2860
FASHION_STD = 0.3530
FASHION_CLASSES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

# Expected normalized bounds for Fashion-MNIST: (0-0.286)/0.353 = -0.81, (1-0.286)/0.353 = +2.02
# Allow reasonable tolerance [-5.0, 5.0] for drifted inputs while rejecting unnormalized [0,255] or corrupt arrays
NORM_MIN_BOUND = -5.0
NORM_MAX_BOUND = 5.0


class PredictRequest(BaseModel):
    image: List[List[float]]


class PredictResponse(BaseModel):
    prediction: int
    predicted_label: str
    confidence: float
    probabilities: List[float]
    latency_ms: float
    input_hash: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_path: str
    input_schema: str
    output_schema: str


def validate_and_prepare_input(image_data) -> tuple[np.ndarray, str]:
    """
    Validate 28x28 normalized float32 grayscale input array and compute SHA-256 hash.
    Raises ValueError on invalid shape, non-finite values, or out-of-range unnormalized values.
    """
    try:
        arr = np.asarray(image_data, dtype=np.float32)
    except Exception as exc:
        raise ValueError(f"Could not convert input to float32 array: {exc}")

    if arr.shape != (28, 28):
        raise ValueError(f"Invalid input shape {arr.shape}; expected (28, 28) grayscale matrix.")

    if not np.all(np.isfinite(arr)):
        raise ValueError("Input contains NaN or Inf values.")

    min_v, max_v = float(arr.min()), float(arr.max())
    if min_v < NORM_MIN_BOUND or max_v > NORM_MAX_BOUND:
        raise ValueError(
            f"Input values out of normalized range [{NORM_MIN_BOUND}, {NORM_MAX_BOUND}]: "
            f"observed [{min_v:.3f}, {max_v:.3f}]. Ensure float32 normalized inputs."
        )

    tensor = arr.reshape(1, 1, 28, 28).astype(np.float32)
    input_hash = hashlib.sha256(tensor.tobytes()).hexdigest()[:16]
    return tensor, input_hash


def softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)
