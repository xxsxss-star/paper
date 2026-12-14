"""Embedding extraction and representation-quality metrics."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
from sklearn.metrics import silhouette_score
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from common.model import BaselineMLP


def extract_embeddings(
    model: BaselineMLP,
    values: np.ndarray,
    *,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """Return L2-normalized 64-dimensional embeddings on CPU."""
    if device.type != "cuda":
        raise RuntimeError("embedding extraction requires an explicit CUDA device")
    model.eval()
    loader = DataLoader(
        TensorDataset(torch.as_tensor(values, dtype=torch.float32)),
        batch_size=int(batch_size),
        shuffle=False,
        pin_memory=True,
    )
    parts: list[np.ndarray] = []
    with torch.no_grad():
        for (batch,) in loader:
            _, embedding = model(batch.to(device, non_blocking=True))
            parts.append(F.normalize(embedding, dim=1).cpu().numpy())
    return np.concatenate(parts).astype(np.float32)


def representation_metrics(
    embeddings: np.ndarray,
    labels: np.ndarray,
    *,
    class_names: Sequence[str],
    silhouette_cap_per_class: int = 2500,
    seed: int = 42,
) -> dict[str, Any]:
    """Measure known-class compactness and separation in normalized space."""
    values = np.asarray(embeddings, dtype=np.float64)
    label_values = np.asarray(labels, dtype=np.int64)
    if values.ndim != 2 or len(values) != len(label_values):
        raise ValueError("embeddings and labels must have matching rows")
    if int(silhouette_cap_per_class) <= 0:
        raise ValueError("silhouette_cap_per_class must be positive")
    values = values / np.maximum(
        np.linalg.norm(values, axis=1, keepdims=True), 1e-12
    )

    centers: list[np.ndarray] = []
    intra: dict[str, float] = {}
    sampled_indices: list[int] = []
    rng = np.random.default_rng(seed)
    for class_index, class_name in enumerate(class_names):
        class_indices = np.flatnonzero(label_values == class_index)
        if len(class_indices) == 0:
            raise ValueError(f"class has no embeddings: {class_name}")
        rows = values[class_indices]
        center = rows.mean(axis=0)
        center = center / max(float(np.linalg.norm(center)), 1e-12)
        centers.append(center)
        intra[str(class_name)] = float(
            np.linalg.norm(rows - center, axis=1).mean()
        )
        chosen = rng.choice(
            class_indices,
            size=min(len(class_indices), int(silhouette_cap_per_class)),
            replace=False,
        )
        sampled_indices.extend(chosen.astype(int).tolist())

    pair_distances: dict[str, float] = {}
    for first in range(len(centers)):
        for second in range(first + 1, len(centers)):
            key = f"{class_names[first]}__{class_names[second]}"
            pair_distances[key] = float(
                np.linalg.norm(centers[first] - centers[second])
            )
    macro_intra = float(np.mean(list(intra.values())))
    mean_inter = float(np.mean(list(pair_distances.values())))
    sampled = np.asarray(sampled_indices, dtype=np.int64)
    return {
        "per_class_intra_distance": intra,
        "pairwise_center_distances": pair_distances,
        "macro_intra_distance": macro_intra,
        "mean_inter_center_distance": mean_inter,
        "separation_ratio": mean_inter / max(macro_intra, 1e-12),
        "silhouette_score": float(
            silhouette_score(
                values[sampled], label_values[sampled], metric="euclidean"
            )
        ),
        "silhouette_rows": int(len(sampled)),
    }


def compare_representations(
    c1: dict[str, Any], c3: dict[str, Any]
) -> dict[str, Any]:
    """Return C3-minus-C1 deltas for every representation measure."""
    result = {
        f"{key}_delta": float(c3[key] - c1[key])
        for key in [
            "macro_intra_distance",
            "mean_inter_center_distance",
            "separation_ratio",
            "silhouette_score",
        ]
    }
    result["per_class_intra_distance_delta"] = {
        name: float(c3["per_class_intra_distance"][name] - value)
        for name, value in c1["per_class_intra_distance"].items()
    }
    return result
