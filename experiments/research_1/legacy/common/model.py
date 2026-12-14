"""Frozen Gate 1 MLP architecture for GPU experiments."""

from __future__ import annotations

import torch
from torch import nn


class BaselineMLP(nn.Module):
    """The unchanged 78-256-128-64-4 Gate 1 baseline MLP."""

    def __init__(self, input_dim: int, num_classes: int) -> None:
        super().__init__()
        self.feature_layers = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
        )
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = self.feature_layers(values)
        logits = self.classifier(embedding)
        return logits, embedding
