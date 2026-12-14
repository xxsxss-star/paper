"""Frozen beta=0.9999 effective-number class weights."""

from __future__ import annotations

import numpy as np


def class_balanced_weights(counts: np.ndarray, *, beta: float) -> np.ndarray:
    """Return mean-one effective-number weights for the frozen C2 beta."""
    values = np.asarray(counts, dtype=np.float64)
    if values.ndim != 1 or len(values) == 0 or np.any(values <= 0):
        raise ValueError("counts must be a non-empty one-dimensional positive array")
    if float(beta) != 0.9999:
        raise ValueError("GPU-C2 requires beta=0.9999")
    denominator = -np.expm1(values * np.log(float(beta)))
    raw = (1.0 - float(beta)) / denominator
    return raw / raw.mean()
