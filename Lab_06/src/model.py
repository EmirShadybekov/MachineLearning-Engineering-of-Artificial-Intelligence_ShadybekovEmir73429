"""
Lab 6: Best Model Architecture from Lab 3 (FashionCNN) and Reproducibility Utilities
Course: Machine Learning [CII5SE039CI], Group 03
Author: Emir Shadybekov (Album: 73429)
"""

import random
import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int = 42):
    """Set all random seeds for deterministic reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class FashionCNN(nn.Module):
    """
    Best-performing architecture from Lab 3 (89.69% accuracy, 20,490 parameters):
    Conv2d(1, 16, 3, padding=1) -> ReLU -> MaxPool2d(2) ->
    Conv2d(16, 32, 3, padding=1) -> ReLU -> MaxPool2d(2) ->
    Flatten -> Linear(32 * 7 * 7, 10)
    """
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)
