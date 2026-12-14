"""Compare four scoring rules on one autoencoder's squared errors."""

from dataclasses import dataclass

import numpy as np

from experiments.research_2.review import (
    BACKWARD,
    BACKWARD_TARGETS,
    FORWARD,
    FORWARD_TARGETS,
    fusion_scales,
)


@dataclass(frozen=True)
class ScoreScales:
    feature: np.ndarray
    original_forward: float
    original_backward: float

    @classmethod
    def fit(cls, normal_reference_errors: np.ndarray) -> "ScoreScales":
        directional = fusion_scales({
            "forward": normal_reference_errors[:, FORWARD_TARGETS].mean(axis=1),
            "backward": normal_reference_errors[:, BACKWARD_TARGETS].mean(axis=1),
        })
        feature = np.maximum(np.quantile(normal_reference_errors, 0.95, axis=0), 1e-8)
        return cls(feature, directional["forward"], directional["backward"])

    def score(self, errors: np.ndarray) -> dict[str, np.ndarray]:
        scaled = errors / self.feature
        return {
            "MSE": errors.mean(axis=1),
            "B_original": np.maximum(
                errors[:, FORWARD_TARGETS].mean(axis=1) / self.original_forward,
                errors[:, BACKWARD_TARGETS].mean(axis=1) / self.original_backward,
            ),
            "B_4": np.maximum(
                scaled[:, FORWARD_TARGETS].mean(axis=1),
                scaled[:, BACKWARD_TARGETS].mean(axis=1),
            ),
            "B_12": np.maximum(
                scaled[:, FORWARD].mean(axis=1),
                scaled[:, BACKWARD].mean(axis=1),
            ),
        }


def class_result(method: str, label: str, is_normal: bool, flags: np.ndarray) -> dict:
    flagged = int(np.count_nonzero(flags))
    test_rows = len(flags)
    flagged_rate = flagged / test_rows
    return {
        "method": method,
        "label": label,
        "is_normal": is_normal,
        "test_rows": test_rows,
        "predicted_anomaly": flagged,
        "predicted_normal": test_rows - flagged,
        "correct": test_rows - flagged if is_normal else flagged,
        "incorrect": flagged if is_normal else test_rows - flagged,
        "false_positive_rate": flagged_rate if is_normal else None,
        "specificity": 1 - flagged_rate if is_normal else None,
        "detection_rate": None if is_normal else flagged_rate,
        "miss_rate": None if is_normal else 1 - flagged_rate,
    }


def overall_result(method: str, rows: list[dict], threshold: float, validation_fpr: float) -> dict:
    normal = next(row for row in rows if row["is_normal"])
    attacks = [row for row in rows if not row["is_normal"]]
    fp = normal["predicted_anomaly"]
    tn = normal["predicted_normal"]
    tp = sum(row["predicted_anomaly"] for row in attacks)
    fn = sum(row["predicted_normal"] for row in attacks)
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    return {
        "method": method,
        "threshold": threshold,
        "validation_fpr": validation_fpr,
        "test_rows": tp + fp + tn + fn,
        "normal_rows": tn + fp,
        "attack_rows": tp + fn,
        "attack_classes": len(attacks),
        "true_positive": tp,
        "false_negative": fn,
        "false_positive": fp,
        "true_negative": tn,
        "attack_detection_rate": recall,
        "attack_miss_rate": fn / (tp + fn),
        "normal_false_positive_rate": fp / (fp + tn),
        "specificity": specificity,
        "attack_precision": tp / (tp + fp) if tp + fp else 0.0,
        "accuracy": (tp + tn) / (tp + fp + tn + fn),
        "balanced_accuracy": (recall + specificity) / 2,
        "f1": 2 * tp / (2 * tp + fp + fn),
        "macro_attack_detection_rate": float(np.mean([row["detection_rate"] for row in attacks])),
    }
