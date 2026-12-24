"""Replay the frozen C4 classifier and C5Q2 support-domain rule."""

from pathlib import Path

import joblib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class StageOneClassifier(nn.Module):
    """Match the C4 checkpoint's layer names and tensor shapes."""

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
        return self.classifier(embedding), embedding


def _normalize(rows: np.ndarray) -> np.ndarray:
    rows = rows.astype(np.float64, copy=False)
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12)


@torch.inference_mode()
def replay_decisions(
    values: np.ndarray, num_classes: int, q: float,
    checkpoint: Path, preprocessor: Path, support_domain: Path,
    device: torch.device, batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the predicted class and support-domain decision for each row."""
    model = StageOneClassifier(values.shape[1], num_classes)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.to(device).eval()
    # The file must be the trusted, hash-verified Gate 1 artifact.
    fitted = joblib.load(preprocessor)
    with np.load(support_domain, allow_pickle=False) as support:
        points = np.flatnonzero(np.isclose(support["working_points"], q))
        if len(points) != 1 or not np.isclose(support["selected_working_point"].item(), q):
            raise ValueError("C5Q2 support domain and decision file use different working points.")
        centers = _normalize(support["centers"])
        radii = support["class_radii"][points.item()]
    if centers.shape != (num_classes, 64) or radii.shape != (num_classes,):
        raise ValueError("C5Q2 support domain has incompatible center or radius dimensions.")
    if not np.all(np.isfinite(centers)) or not np.all(np.isfinite(radii)) or np.any(radii < 0):
        raise ValueError("C5Q2 support domain has invalid centers or radii.")

    predictions = np.empty(len(values), dtype=np.int64)
    accepted = np.empty(len(values), dtype=bool)
    for start in range(0, len(values), batch_size):
        stop = min(start + batch_size, len(values))
        batch = values[start:stop].astype(np.float64, copy=True)
        batch[~np.isfinite(batch)] = np.nan
        batch = fitted["scaler"].transform(fitted["imputer"].transform(batch))
        tensor = torch.as_tensor(batch, dtype=torch.float32, device=device)
        logits, embeddings = model(tensor)
        preds = torch.softmax(logits, dim=1).argmax(1).cpu().numpy()
        embedded = _normalize(F.normalize(embeddings, dim=1).cpu().numpy())
        distance = np.linalg.norm(embedded - centers[preds], axis=1)
        predictions[start:stop] = preds
        accepted[start:stop] = distance <= radii[preds]
    return predictions, accepted


def replay_normal_route(
    values: np.ndarray, normal_label: int, num_classes: int, q: float,
    checkpoint: Path, preprocessor: Path, support_domain: Path,
    device: torch.device, batch_size: int,
) -> np.ndarray:
    """Return which input rows are classified and accepted as Normal."""
    predictions, accepted = replay_decisions(
        values, num_classes, q, checkpoint, preprocessor, support_domain, device, batch_size,
    )
    return (predictions == normal_label) & accepted
