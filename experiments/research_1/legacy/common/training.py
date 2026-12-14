"""Explicit-CUDA training and prediction for the frozen MLP."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from common.model import BaselineMLP
from common.runtime import configure_determinism


def _require_cuda_argument(device: torch.device) -> None:
    if device.type != "cuda":
        raise RuntimeError("GPU training requires an explicit CUDA device")


def predict_mlp(
    model: BaselineMLP,
    values: np.ndarray,
    *,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """Predict class indices with explicit host-to-GPU transfers."""
    _require_cuda_argument(device)
    model.eval()
    dataset = TensorDataset(torch.as_tensor(values, dtype=torch.float32))
    loader = DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        pin_memory=True,
    )
    predictions: list[np.ndarray] = []
    with torch.no_grad():
        for (batch_values,) in loader:
            batch_values = batch_values.to(device, non_blocking=True)
            logits, _ = model(batch_values)
            predictions.append(logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(predictions).astype(np.int64)


def train_mlp(
    train_values: np.ndarray,
    train_labels: np.ndarray,
    validation_values: np.ndarray,
    validation_labels: np.ndarray,
    *,
    num_classes: int,
    seed: int,
    batch_size: int,
    epochs: int,
    patience: int,
    learning_rate: float,
    weight_decay: float,
    device: torch.device,
    class_weights: np.ndarray | None = None,
) -> tuple[BaselineMLP, list[dict[str, Any]]]:
    """Train on CUDA and restore the best validation Macro-F1 checkpoint."""
    _require_cuda_argument(device)
    configure_determinism(seed)
    model = BaselineMLP(train_values.shape[1], num_classes).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(learning_rate),
        weight_decay=float(weight_decay),
    )
    weight_tensor = None
    if class_weights is not None:
        weight_tensor = torch.as_tensor(
            class_weights, dtype=torch.float32, device=device
        )
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    generator = torch.Generator().manual_seed(seed)
    dataset = TensorDataset(
        torch.as_tensor(train_values, dtype=torch.float32),
        torch.as_tensor(train_labels, dtype=torch.long),
    )
    loader = DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=True,
        generator=generator,
        drop_last=len(dataset) > int(batch_size),
        pin_memory=True,
    )

    best_macro_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, int(epochs) + 1):
        model.train()
        total_loss = 0.0
        observed = 0
        for batch_values, batch_labels in loader:
            batch_values = batch_values.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(batch_values)
            loss = criterion(logits, batch_labels)
            loss.backward()
            optimizer.step()
            batch_count = len(batch_labels)
            total_loss += float(loss.detach()) * batch_count
            observed += batch_count

        validation_predictions = predict_mlp(
            model,
            validation_values,
            batch_size=batch_size,
            device=device,
        )
        validation_macro_f1 = float(
            f1_score(validation_labels, validation_predictions, average="macro")
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / max(observed, 1),
                "validation_macro_f1": validation_macro_f1,
            }
        )

        if validation_macro_f1 > best_macro_f1 + 1e-8:
            best_macro_f1 = validation_macro_f1
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= int(patience):
                break

    model.load_state_dict(best_state)
    return model, history
