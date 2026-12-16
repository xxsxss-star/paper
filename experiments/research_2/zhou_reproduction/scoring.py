"""Validation ROC, Youden threshold, and paper score fusion."""

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import auc, roc_curve


@dataclass(frozen=True)
class OperatingPoint:
    auc: float
    threshold: float
    tpr: float
    fpr: float


def validation_point(is_attack: np.ndarray, errors: np.ndarray) -> OperatingPoint:
    if len(np.unique(is_attack)) != 2 or not np.isfinite(errors).all():
        raise ValueError("Need Normal and attack validation rows with finite reconstruction errors.")
    errors = errors.astype(np.float64, copy=False)
    fpr, tpr, cutoffs = roc_curve(is_attack, errors, drop_intermediate=False)
    # Descending ROC cutoffs prefer the stricter operating point when Youden
    # indices tie. Select the first maximum, allowing roundoff-scale ties.
    youden = tpr - fpr
    best = int(np.flatnonzero(youden >= youden.max() - 1e-12)[0])
    if best == 0:
        threshold = float(errors.max())  # This ROC point raises no alarms.
    elif best + 1 == len(cutoffs):
        threshold = float(np.nextafter(cutoffs[best], -np.inf))
    else:
        # sklearn's ROC points use >=. A cutoff between observed scores
        # retains the same validation decisions under the paper's strict >.
        high, low = cutoffs[best], cutoffs[best + 1]
        threshold = float(low + (high - low) / 2)
        if threshold >= high:
            threshold = float(low)
    return OperatingPoint(float(auc(fpr, tpr)), threshold, float(tpr[best]), float(fpr[best]))


def abnormal_score(errors: np.ndarray, sorted_normal: np.ndarray, threshold: float) -> np.ndarray:
    """Equations 3–6. Reference scores are from normal training flows."""
    if not len(sorted_normal):
        raise ValueError("Normal training error distribution cannot be empty.")
    errors = errors.astype(np.float64, copy=False)
    sorted_normal = sorted_normal.astype(np.float64, copy=False)
    left_count = int(np.searchsorted(sorted_normal, threshold, side="left"))
    right_start = int(np.searchsorted(sorted_normal, threshold, side="right"))
    right_count = len(sorted_normal) - right_start
    scores = np.full(len(errors), 0.5, dtype=np.float64)
    left = errors < threshold
    right = errors > threshold

    # On either side count the interval up to and including the test error,
    # excluding values exactly equal to the threshold. An empty side uses the
    # limiting score because the test error is beyond every reference error there.
    if left_count:
        crossed = left_count - np.searchsorted(sorted_normal, errors[left], side="left")
        scores[left] = 0.5 * (1 - crossed / left_count)
    else:
        scores[left] = 0.0
    if right_count:
        crossed = np.searchsorted(sorted_normal, errors[right], side="right") - right_start
        scores[right] = 0.5 * (1 + crossed / right_count)
    else:
        scores[right] = 1.0
    return scores


def select_candidates(groups: dict[str, list[str]], points: dict[str, OperatingPoint],
                      per_direction: int) -> tuple[list[str], dict[str, float]]:
    # Resolve AUC ties by smaller groups. The single-AE baseline never joins fusion.
    chosen = []
    for prefix in ("forward_", "backward_"):
        ranked = sorted((name for name in groups if name.startswith(prefix)),
                        key=lambda name: (-points[name].auc, len(groups[name])))
        chosen.extend(ranked[:per_direction])
    # Eq. 8 writes the denominator over N candidate AEs. Eq. 9 sums
    # only the selected terms. Comparing the two totals is invariant
    # to normalizing over all candidates or just the selected ones.
    total = sum(points[name].auc for name in groups if name.startswith(("forward_", "backward_")))
    if total <= 0 or sum(points[name].auc for name in chosen) <= 0:
        raise ValueError("Positive validation AUC mass is required to fuse the selected models.")
    return chosen, {name: points[name].auc / total for name in chosen}


def fuse(scores: dict[str, np.ndarray], weights: dict[str, float]):
    """Equation 9. Return the actual weighted totals for both outcomes."""
    abnormal = sum(weights[name] * values for name, values in scores.items())
    normal = sum(weights[name] * (1.0 - values) for name, values in scores.items())
    return normal, abnormal
