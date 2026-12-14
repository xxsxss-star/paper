"""Comparison helpers for the GPU-C4 ablation experiment."""

from __future__ import annotations

from typing import Any


FIELDS = [
    "macro_f1",
    "balanced_accuracy",
    "attack_average_recall",
    "separation_ratio",
    "silhouette_score",
    "macro_intra_distance",
]


def compare_c4_with_baselines(
    *,
    c1: dict[str, float],
    c2: dict[str, float],
    c3: dict[str, float],
    c4: dict[str, float],
) -> dict[str, Any]:
    """Return C4-minus-baseline deltas for all frozen summary fields."""
    return {
        f"c4_minus_{name}": {
            field: float(c4[field] - baseline[field]) for field in FIELDS
        }
        for name, baseline in [("c1", c1), ("c2", c2), ("c3", c3)]
    }
