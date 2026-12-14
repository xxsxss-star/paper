"""Directional features, reconstruction models, and Normal-only calibration."""

from dataclasses import dataclass
from math import floor

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


FORWARD_FEATURES = (
    "Total Fwd Packets", "Total Length of Fwd Packets",
    "Fwd Packet Length Min", "Fwd Packet Length Max",
    "Fwd Packet Length Mean", "Fwd Packet Length Std",
)
BACKWARD_FEATURES = (
    "Total Backward Packets", "Total Length of Bwd Packets",
    "Bwd Packet Length Min", "Bwd Packet Length Max",
    "Bwd Packet Length Mean", "Bwd Packet Length Std",
)
FORWARD = slice(0, len(FORWARD_FEATURES))
BACKWARD = slice(len(FORWARD_FEATURES), len(FORWARD_FEATURES) + len(BACKWARD_FEATURES))
FORWARD_TARGETS = slice(0, 2)
BACKWARD_TARGETS = slice(len(FORWARD_FEATURES), len(FORWARD_FEATURES) + 2)


@dataclass(frozen=True)
class FeatureScaling:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> "FeatureScaling":
        logged = log_features(values)
        scale = logged.std(axis=0, dtype=np.float64)
        scale[scale == 0] = 1.0
        return cls(logged.mean(axis=0, dtype=np.float64), scale)

    def transform(self, values: np.ndarray) -> np.ndarray:
        return ((log_features(values) - self.mean) / self.scale).astype(np.float32)


def log_features(values: np.ndarray) -> np.ndarray:
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("Directional flow features must be finite and non-negative.")
    return np.log1p(values)


def fit_reconstruction(
    values: np.ndarray, inputs: slice, targets: slice, device: torch.device,
    epochs: int, batch_size: int, seed: int,
    *, loss_columns: tuple[int, ...] | None = None,
) -> nn.Module:
    """Train the configured reconstruction, optionally restricting the output loss."""
    target_count = values[:, targets].shape[1]
    loss_indices = None
    if loss_columns is not None:
        if not loss_columns or len(set(loss_columns)) != len(loss_columns) or any(
            not 0 <= column < target_count for column in loss_columns
        ):
            raise ValueError("Loss columns must be unique indices in the reconstruction output.")
        loss_indices = torch.tensor(loss_columns, dtype=torch.long, device=device)

    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(values[:, inputs].shape[1], 64), nn.ReLU(),
        nn.Linear(64, 4), nn.ReLU(),
        nn.Linear(4, 64), nn.ReLU(),
        nn.Linear(64, target_count),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = DataLoader(
        torch.from_numpy(values), batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed), pin_memory=device.type == "cuda",
    )
    model.train()
    for _ in range(epochs):
        for batch in loader:
            batch = batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            output = model(batch[:, inputs])
            expected = batch[:, targets]
            if loss_indices is not None:
                output = output.index_select(1, loss_indices)
                expected = expected.index_select(1, loss_indices)
            loss = nn.functional.mse_loss(output, expected)
            loss.backward()
            optimizer.step()
        if not torch.isfinite(loss).item():
            raise ValueError("Non-finite training loss in the reconstruction model.")
    return model.eval()


@torch.inference_mode()
def squared_errors(
    model: nn.Module, values: np.ndarray, inputs: slice, targets: slice,
    device: torch.device, batch_size: int,
) -> np.ndarray:
    errors = np.empty((len(values), values[:, targets].shape[1]), dtype=np.float32)
    for start in range(0, len(values), batch_size):
        stop = min(start + batch_size, len(values))
        batch = torch.as_tensor(values[start:stop], device=device)
        errors[start:stop] = (model(batch[:, inputs]) - batch[:, targets]).square().cpu().numpy()
    if not np.all(np.isfinite(errors)):
        raise ValueError("Non-finite reconstruction scores.")
    return errors


def raw_scores(
    models: dict[str, nn.Module], values: np.ndarray,
    device: torch.device, batch_size: int,
    *, include_mse: bool = False,
) -> dict[str, np.ndarray]:
    ordinary = squared_errors(models["B"], values, slice(None), slice(None), device, batch_size)
    scores = {
        "B_forward": ordinary[:, FORWARD_TARGETS].mean(axis=1),
        "B_backward": ordinary[:, BACKWARD_TARGETS].mean(axis=1),
        "C": squared_errors(
            models["C"], values, FORWARD, BACKWARD_TARGETS, device, batch_size
        ).mean(axis=1),
        "D": squared_errors(
            models["D"], values, BACKWARD, FORWARD_TARGETS, device, batch_size
        ).mean(axis=1),
    }
    if include_mse:
        scores["MSE"] = ordinary.mean(axis=1)
    return scores


def fusion_scales(reference_scores: dict[str, np.ndarray]) -> dict[str, float]:
    return {
        name: max(float(np.quantile(values, 0.95)), 1e-8)
        for name, values in reference_scores.items()
    }


def comparison_scores(
    scores: dict[str, np.ndarray], scales: dict[str, float]
) -> dict[str, np.ndarray]:
    forward = scores["D"] / scales["D"]
    backward = scores["C"] / scales["C"]
    return {
        "B": np.maximum(
            scores["B_forward"] / scales["B_forward"],
            scores["B_backward"] / scales["B_backward"],
        ),
        "C": backward,
        "D": forward,
        "E": np.maximum(forward, backward),
    }


def threshold_at_budget(scores: np.ndarray, budget: float) -> float:
    """Use a strict greater-than comparison; handle tied values conservatively."""
    if scores.ndim != 1 or not len(scores) or not np.all(np.isfinite(scores)):
        raise ValueError("Calibration needs a nonempty vector of finite Normal scores.")
    if not 0 <= budget < 1:
        raise ValueError("The additional false-positive budget must be in [0, 1).")
    allowed = floor(budget * len(scores))
    rank = len(scores) - allowed - 1
    return float(np.partition(scores, rank)[rank])
