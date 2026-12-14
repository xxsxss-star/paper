"""One-pass CUDA inference for logits, confidence, and embeddings."""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from common.model import BaselineMLP


def infer_logits_embeddings(
    model: BaselineMLP,
    values: np.ndarray,
    *,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return class prediction, max softmax, and L2-normalized embedding."""
    if device.type != "cuda":
        raise RuntimeError("GPU-C5 inference requires an explicit CUDA device")
    model.eval()
    loader = DataLoader(
        TensorDataset(torch.as_tensor(values, dtype=torch.float32)),
        batch_size=int(batch_size),
        shuffle=False,
        pin_memory=True,
    )
    prediction_parts: list[np.ndarray] = []
    confidence_parts: list[np.ndarray] = []
    embedding_parts: list[np.ndarray] = []
    with torch.no_grad():
        for (batch,) in loader:
            logits, embedding = model(batch.to(device, non_blocking=True))
            probabilities = torch.softmax(logits, dim=1)
            confidence, predictions = probabilities.max(dim=1)
            normalized = F.normalize(embedding, dim=1)
            prediction_parts.append(predictions.cpu().numpy())
            confidence_parts.append(confidence.cpu().numpy())
            embedding_parts.append(normalized.cpu().numpy())
    return (
        np.concatenate(prediction_parts).astype(np.int64),
        np.concatenate(confidence_parts).astype(np.float32),
        np.concatenate(embedding_parts).astype(np.float32),
    )
