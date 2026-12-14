"""Joint class-balanced cross-entropy and supervised contrastive training."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from C2.weights import class_balanced_weights
from C3.losses import supervised_contrastive_loss
from common.model import BaselineMLP
from common.runtime import configure_determinism
from common.training import predict_mlp


def train_joint_balanced_mlp(
    train_values: np.ndarray,
    train_labels: np.ndarray,
    validation_values: np.ndarray,
    validation_labels: np.ndarray,
    *,
    device: torch.device,
    seed: int,
    batch_size: int,
    epochs: int,
    patience: int,
    learning_rate: float,
    weight_decay: float,
    beta: float,
    contrastive_weight: float,
    temperature: float,
) -> tuple[BaselineMLP, list[dict[str, Any]], np.ndarray]:
    """Train frozen GPU-C4 loss and restore best validation Macro-F1 state."""
    if device.type != "cuda":
        raise RuntimeError("GPU-C4 training requires an explicit CUDA device")
    if float(beta) != 0.9999:
        raise ValueError("GPU-C4 requires beta=0.9999")
    if float(contrastive_weight) != 0.1:
        raise ValueError("GPU-C4 requires contrastive_weight=0.1")
    if float(temperature) != 0.07:
        raise ValueError("GPU-C4 requires temperature=0.07")

    configure_determinism(seed)
    num_classes = int(np.max(train_labels)) + 1
    counts = np.bincount(train_labels, minlength=num_classes)
    weights = class_balanced_weights(counts, beta=beta)
    model = BaselineMLP(train_values.shape[1], num_classes).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(learning_rate),
        weight_decay=float(weight_decay),
    )
    cross_entropy = nn.CrossEntropyLoss(
        weight=torch.as_tensor(weights, dtype=torch.float32, device=device)
    )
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
        ce_sum = 0.0
        supcon_sum = 0.0
        total_sum = 0.0
        observed = 0
        for batch_values, batch_labels in loader:
            batch_values = batch_values.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits_1, embedding_1 = model(batch_values)
            logits_2, embedding_2 = model(batch_values)
            class_balanced_ce_loss = 0.5 * (
                cross_entropy(logits_1, batch_labels)
                + cross_entropy(logits_2, batch_labels)
            )
            supcon_loss = supervised_contrastive_loss(
                torch.stack([embedding_1, embedding_2], dim=1),
                batch_labels,
                temperature=temperature,
            )
            total_loss = (
                class_balanced_ce_loss
                + float(contrastive_weight) * supcon_loss
            )
            total_loss.backward()
            optimizer.step()

            count = len(batch_labels)
            ce_sum += float(class_balanced_ce_loss.detach()) * count
            supcon_sum += float(supcon_loss.detach()) * count
            total_sum += float(total_loss.detach()) * count
            observed += count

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
                "class_balanced_ce_loss": ce_sum / max(observed, 1),
                "supcon_loss": supcon_sum / max(observed, 1),
                "total_loss": total_sum / max(observed, 1),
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
    return model, history, weights
