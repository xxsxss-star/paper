"""Pure validation-only working-point selection for GPU-C5Q2."""

from __future__ import annotations

import math
from typing import Any, Mapping


def select_working_point(
    candidate_metrics: Mapping[float, Mapping[str, Any]],
    *,
    minimum_known_retention_rate: float,
    maximum_normal_false_rejection_rate: float,
) -> dict[str, Any]:
    """Select the smallest q satisfying both frozen validation constraints.

    Only known validation metrics are accepted by this function. Unknown-attack
    measurements therefore cannot participate in candidate selection.
    """
    if not candidate_metrics:
        raise ValueError("candidate_metrics must not be empty")
    if not 0.0 <= minimum_known_retention_rate <= 1.0:
        raise ValueError("minimum_known_retention_rate must be in [0, 1]")
    if not 0.0 <= maximum_normal_false_rejection_rate <= 1.0:
        raise ValueError("maximum_normal_false_rejection_rate must be in [0, 1]")

    candidates: list[dict[str, Any]] = []
    for point in sorted(float(value) for value in candidate_metrics):
        metrics = candidate_metrics[point]
        retention = float(metrics["known_retention_rate"])
        normal_frr = float(metrics["normal_false_rejection_rate"])
        if not math.isfinite(retention) or not math.isfinite(normal_frr):
            raise ValueError(f"non-finite validation metric at q={point:.2f}")
        feasible = (
            retention >= minimum_known_retention_rate
            and normal_frr <= maximum_normal_false_rejection_rate
        )
        candidates.append(
            {
                "working_point": point,
                "known_retention_rate": retention,
                "normal_false_rejection_rate": normal_frr,
                "feasible": feasible,
            }
        )

    feasible_points = [
        row["working_point"] for row in candidates if row["feasible"]
    ]
    if not feasible_points:
        raise ValueError(
            "no candidate working point satisfies the frozen validation constraints"
        )
    return {
        "rule": "minimum_feasible_working_point",
        "selection_dataset": "known_validation",
        "unknown_attack_used_for_selection": False,
        "constraints": {
            "minimum_known_retention_rate": minimum_known_retention_rate,
            "maximum_normal_false_rejection_rate": (
                maximum_normal_false_rejection_rate
            ),
        },
        "selected_working_point": min(feasible_points),
        "candidates": candidates,
    }
