"""Open-set metrics with retention and correctness kept separate."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def _validate_equal_rows(*arrays: np.ndarray) -> None:
    lengths = [len(np.asarray(value)) for value in arrays]
    if not lengths or len(set(lengths)) != 1:
        raise ValueError("all metric arrays must have matching rows")


def known_open_set_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    accepted: np.ndarray,
    *,
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Measure known retention independently from accepted correctness."""
    _validate_equal_rows(y_true, y_pred, accepted)
    truth = np.asarray(y_true, dtype=np.int64)
    predictions = np.asarray(y_pred, dtype=np.int64)
    kept = np.asarray(accepted, dtype=bool)
    if len(truth) == 0:
        raise ValueError("known metric arrays must not be empty")
    num_classes = len(class_names)
    if (
        np.any(truth < 0)
        or np.any(truth >= num_classes)
        or np.any(predictions < 0)
        or np.any(predictions >= num_classes)
    ):
        raise ValueError("known labels must index class_names")

    correct_accepted = kept & (truth == predictions)
    per_class: dict[str, dict[str, Any]] = {}
    for class_index, class_name in enumerate(class_names):
        mask = truth == class_index
        if not np.any(mask):
            raise ValueError(f"known class has no rows: {class_name}")
        retention = float(kept[mask].mean())
        per_class[str(class_name)] = {
            "support": int(mask.sum()),
            "retention_rate": retention,
            "false_rejection_rate": 1.0 - retention,
            "correct_acceptance_rate": float(correct_accepted[mask].mean()),
        }

    open_predictions = predictions.copy()
    open_predictions[~kept] = num_classes
    matrix = np.zeros((num_classes, num_classes + 1), dtype=np.int64)
    np.add.at(matrix, (truth, open_predictions), 1)
    return {
        "known_retention_rate": float(kept.mean()),
        "correct_known_acceptance_rate": float(correct_accepted.mean()),
        "accepted_known_accuracy": float(
            correct_accepted.sum() / max(int(kept.sum()), 1)
        ),
        "normal_false_rejection_rate": per_class[str(class_names[0])][
            "false_rejection_rate"
        ],
        "per_class": per_class,
        "open_set_confusion_matrix": matrix.tolist(),
        "prediction_columns": [*map(str, class_names), "Unknown"],
    }


def _confidence_summary(values: np.ndarray) -> dict[str, Any]:
    if len(values) == 0:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "p95": None,
            "max": None,
        }
    return {
        "count": int(len(values)),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p95": float(np.quantile(values, 0.95)),
        "max": float(np.max(values)),
    }


def unknown_open_set_metrics(
    *,
    predicted_labels: np.ndarray,
    accepted: np.ndarray,
    max_softmax: np.ndarray,
    nearest_labels: np.ndarray,
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Measure unknown rejection and characterize known-class misacceptance."""
    _validate_equal_rows(
        predicted_labels, accepted, max_softmax, nearest_labels
    )
    predictions = np.asarray(predicted_labels, dtype=np.int64)
    kept = np.asarray(accepted, dtype=bool)
    confidence = np.asarray(max_softmax, dtype=np.float64)
    nearest = np.asarray(nearest_labels, dtype=np.int64)
    if len(predictions) == 0:
        raise ValueError("unknown metric arrays must not be empty")
    num_classes = len(class_names)
    if (
        np.any(predictions < 0)
        or np.any(predictions >= num_classes)
        or np.any(nearest < 0)
        or np.any(nearest >= num_classes)
    ):
        raise ValueError("unknown diagnostic labels must index class_names")

    misaccepted: dict[str, dict[str, Any]] = {}
    for class_index, class_name in enumerate(class_names):
        count = int(np.sum(kept & (predictions == class_index)))
        misaccepted[str(class_name)] = {
            "count": count,
            "proportion": float(count / len(predictions)),
        }
    return {
        "unknown_rejection_rate": float((~kept).mean()),
        "unknown_misacceptance_rate": float(kept.mean()),
        "misaccepted_by_class": misaccepted,
        "misaccepted_confidence": _confidence_summary(confidence[kept]),
        "prediction_nearest_center_agreement": float(
            np.mean(predictions == nearest)
        ),
    }
