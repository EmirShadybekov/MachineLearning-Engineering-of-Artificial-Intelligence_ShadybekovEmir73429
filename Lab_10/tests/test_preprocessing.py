"""
Lab 10: Task 3 - Preprocessing Unit Tests
Course: Machine Learning [CII5SE039CI], Group 03
Author: Emir Shadybekov (Album: 73429)
"""

import os
import sys
import numpy as np
import pytest

LAB10_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(LAB10_DIR, "src"))

from schemas import validate_and_prepare_input, softmax_np


def test_valid_normalized_input():
    img = np.zeros((28, 28), dtype=np.float32)
    tensor, h = validate_and_prepare_input(img.tolist())
    assert tensor.shape == (1, 1, 28, 28)
    assert tensor.dtype == np.float32
    assert len(h) == 16


def test_invalid_shape_raises():
    bad_img = np.zeros((28, 27), dtype=np.float32)
    with pytest.raises(ValueError, match="Invalid input shape"):
        validate_and_prepare_input(bad_img.tolist())


def test_nan_inf_raises():
    img = np.zeros((28, 28), dtype=np.float32)
    img[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        validate_and_prepare_input(img.tolist())


def test_unnormalized_range_raises():
    raw_pixels = np.full((28, 28), 255.0, dtype=np.float32)
    with pytest.raises(ValueError, match="out of normalized range"):
        validate_and_prepare_input(raw_pixels.tolist())


def test_softmax_sums_to_one():
    logits = np.array([[2.0, 1.0, 0.1, -1.0, 0.5, 0.0, 0.2, 3.0, -0.5, 1.2]], dtype=np.float32)
    probs = softmax_np(logits)
    assert probs.shape == (1, 10)
    assert np.isclose(np.sum(probs), 1.0, atol=1e-6)
    assert np.all(probs >= 0.0)
