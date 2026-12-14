"""Validate the cached data and C5Q2 decisions for the Normal review experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def normal_review_mask(
    sample_ids: np.ndarray,
    decision_ids: np.ndarray,
    predictions: np.ndarray,
    accepted: np.ndarray,
    normal_label: int,
) -> np.ndarray:
    if sample_ids.ndim != 1 or not np.array_equal(sample_ids, decision_ids):
        raise ValueError("Sample IDs must match in the cache and stage-one decisions, in order.")
    if predictions.shape != sample_ids.shape or accepted.shape != sample_ids.shape:
        raise ValueError("Stage-one predictions and acceptance flags must align with sample IDs.")
    return (predictions == normal_label) & accepted.astype(bool)


def inspect_inputs(cache_path: Path, decisions_path: Path) -> dict:
    with np.load(cache_path, allow_pickle=False) as cache, np.load(
        decisions_path, allow_pickle=False
    ) as decisions:
        normal_label = cache["class_names"].tolist().index("Normal")
        feature_names = cache["feature_names"].tolist()
        targets = ("Total Backward Packets", "Total Length of Bwd Packets")
        missing = [name for name in targets if name not in feature_names]
        if missing:
            raise ValueError(f"Missing reverse-direction features: {', '.join(missing)}")

        working_point = round(float(decisions["selected_working_point"].item()), 2)
        suffix = int(round(working_point * 100))
        known_labels = cache["y_test"]
        if not np.array_equal(known_labels, decisions["known_true_labels"]):
            raise ValueError("Known test labels differ between the cache and stage-one decisions.")

        known_review = normal_review_mask(
            cache["sample_ids_test"], decisions["known_sample_ids"],
            decisions["known_predictions"], decisions[f"known_adaptive_q{suffix}"],
            normal_label,
        )
        unknown_review = normal_review_mask(
            cache["unknown_sample_ids"], decisions["unknown_sample_ids"],
            decisions["unknown_predictions"], decisions[f"unknown_adaptive_q{suffix}"],
            normal_label,
        )
        return {
            "stage_one_working_point": working_point,
            "feature_count": len(feature_names),
            "normal_training_rows": int(np.count_nonzero(cache["y_train"] == normal_label)),
            "normal_validation_rows_before_stage_one": int(
                np.count_nonzero(cache["y_validation"] == normal_label)
            ),
            "known_test_rows_routed_to_review": {
                name: int(np.count_nonzero(known_review & (known_labels == index)))
                for index, name in enumerate(cache["class_names"].tolist())
            },
            "unknown_test_rows_routed_to_review": int(np.count_nonzero(unknown_review)),
            "unknown_test_rows_total": int(unknown_review.size),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--decisions", required=True, type=Path)
    args = parser.parse_args()
    try:
        report = inspect_inputs(args.cache, args.decisions)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"Preflight failed: {error}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
