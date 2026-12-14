"""Five-candidate class-center geometry and support-domain calibration."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


WORKING_POINTS = (0.95, 0.96, 0.97, 0.98, 0.99)


def _normalize(values: np.ndarray) -> np.ndarray:
    rows = np.asarray(values, dtype=np.float64)
    if rows.ndim != 2 or len(rows) == 0:
        raise ValueError("embeddings must be a non-empty two-dimensional array")
    return rows / np.maximum(
        np.linalg.norm(rows, axis=1, keepdims=True), 1e-12
    )


def _validate_rows(embeddings: np.ndarray, labels: np.ndarray) -> None:
    if np.asarray(embeddings).ndim != 2:
        raise ValueError("embeddings must be two-dimensional")
    if np.asarray(labels).ndim != 1 or len(embeddings) != len(labels):
        raise ValueError("embedding and label rows must match")


def _validate_calibration(
    quantiles: Sequence[float], method: str
) -> tuple[float, ...]:
    values = tuple(float(value) for value in quantiles)
    if values != WORKING_POINTS:
        raise ValueError(f"working points must be exactly {WORKING_POINTS}")
    if method != "higher":
        raise ValueError("quantile method must be higher")
    return values


def compute_class_centers(
    embeddings: np.ndarray,
    labels: np.ndarray,
    *,
    num_classes: int,
) -> np.ndarray:
    """Return one L2-normalized mean center per true training class."""
    _validate_rows(embeddings, labels)
    values = _normalize(embeddings)
    label_values = np.asarray(labels, dtype=np.int64)
    centers: list[np.ndarray] = []
    for class_index in range(int(num_classes)):
        rows = values[label_values == class_index]
        if len(rows) == 0:
            raise ValueError(f"class {class_index} has no calibration rows")
        center = rows.mean(axis=0)
        centers.append(center / max(float(np.linalg.norm(center)), 1e-12))
    return np.asarray(centers, dtype=np.float32)


def _true_class_distances(
    embeddings: np.ndarray,
    labels: np.ndarray,
    centers: np.ndarray,
) -> np.ndarray:
    _validate_rows(embeddings, labels)
    values = _normalize(embeddings)
    label_values = np.asarray(labels, dtype=np.int64)
    center_values = _normalize(centers)
    if np.any(label_values < 0) or np.any(label_values >= len(center_values)):
        raise ValueError("labels must index an existing center")
    return np.linalg.norm(values - center_values[label_values], axis=1)


def calibrate_class_radii(
    validation_embeddings: np.ndarray,
    validation_labels: np.ndarray,
    centers: np.ndarray,
    *,
    quantiles: Sequence[float],
    method: str,
) -> dict[float, np.ndarray]:
    """Calibrate one validation-only radius per class and working point."""
    points = _validate_calibration(quantiles, method)
    labels = np.asarray(validation_labels, dtype=np.int64)
    distances = _true_class_distances(
        validation_embeddings, labels, centers
    )
    result: dict[float, np.ndarray] = {}
    for point in points:
        class_values: list[float] = []
        for class_index in range(len(centers)):
            rows = distances[labels == class_index]
            if len(rows) == 0:
                raise ValueError(f"class {class_index} has no validation rows")
            class_values.append(float(np.quantile(rows, point, method=method)))
        result[point] = np.asarray(class_values, dtype=np.float32)
    return result


def calibrate_global_radii(
    validation_embeddings: np.ndarray,
    validation_labels: np.ndarray,
    centers: np.ndarray,
    *,
    quantiles: Sequence[float],
    method: str,
) -> dict[float, float]:
    """Calibrate one pooled validation radius per working point."""
    points = _validate_calibration(quantiles, method)
    distances = _true_class_distances(
        validation_embeddings, validation_labels, centers
    )
    return {
        point: float(np.quantile(distances, point, method=method))
        for point in points
    }


def support_decisions(
    embeddings: np.ndarray,
    predicted_labels: np.ndarray,
    centers: np.ndarray,
    selected_radii: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Accept when distance to the classifier-predicted class is in-domain."""
    _validate_rows(embeddings, predicted_labels)
    values = _normalize(embeddings)
    predictions = np.asarray(predicted_labels, dtype=np.int64)
    center_values = _normalize(centers)
    radii = np.asarray(selected_radii, dtype=np.float64)
    if radii.ndim != 1 or len(radii) != len(center_values):
        raise ValueError("selected radii must have one value per center")
    if np.any(predictions < 0) or np.any(predictions >= len(center_values)):
        raise ValueError("predicted labels must index an existing center")
    distances = np.linalg.norm(values - center_values[predictions], axis=1)
    return distances.astype(np.float32), distances <= radii[predictions]


def nearest_center_labels(
    embeddings: np.ndarray, centers: np.ndarray
) -> np.ndarray:
    """Return nearest-center labels for diagnostics, not final decisions."""
    values = _normalize(embeddings)
    center_values = _normalize(centers)
    distances = np.linalg.norm(
        values[:, None, :] - center_values[None, :, :], axis=2
    )
    return distances.argmin(axis=1).astype(np.int64)
