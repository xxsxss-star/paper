"""Run five matched comparisons on traffic that C5Q2 accepted as Normal."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from common.stage_one import replay_normal_route
from experiments.research_2.preflight import normal_review_mask
from experiments.research_2.review import (
    BACKWARD,
    BACKWARD_FEATURES,
    BACKWARD_TARGETS,
    FORWARD,
    FORWARD_FEATURES,
    FORWARD_TARGETS,
    FeatureScaling,
    comparison_scores,
    fit_reconstruction,
    fusion_scales,
    raw_scores,
    threshold_at_budget,
)


def read_stage_one_metadata(args: argparse.Namespace) -> dict:
    report = json.loads(args.stage_one_metrics.read_text(encoding="utf-8"))
    if report["run_status"] != "COMPLETE" or report["outer_unknown_used_for_selection"]:
        raise ValueError("Use a completed stage-one run that excluded unknown attacks from selection.")
    fingerprints = report["input_fingerprint"]
    for key, path in (
        ("cache_file_sha256", args.cache),
        ("preprocessor_sha256", args.preprocessor),
        ("gpu_c4_state_dict_sha256", args.checkpoint),
    ):
        with path.open("rb") as source:
            actual = hashlib.file_digest(source, "sha256").hexdigest()
        if actual != fingerprints[key]:
            raise ValueError(f"{path} does not match the original stage-one run ({key}).")
    return report


def selected_columns(feature_names: list[str]) -> list[int]:
    # A directional allowlist excludes flow-level aggregates and cross-direction aliases.
    return [feature_names.index(name) for name in FORWARD_FEATURES + BACKWARD_FEATURES]


def load_training(cache: np.lib.npyio.NpzFile, columns: list[int], normal: int,
                  cap: int | None, rng: np.random.Generator) -> np.ndarray:
    rows = np.flatnonzero(cache["y_train"] == normal)
    if cap is not None and cap < len(rows):
        rows = rng.choice(rows, size=cap, replace=False)
    if not len(rows):
        raise ValueError("The training split contains no Normal rows.")
    return cache["X_train"][np.ix_(rows, columns)]


def train_models(values: np.ndarray, args: argparse.Namespace,
                 device: torch.device) -> dict:
    models = {}
    for name, inputs, targets in (
        ("B", slice(None), slice(None)),
        ("C", FORWARD, BACKWARD_TARGETS),
        ("D", BACKWARD, FORWARD_TARGETS),
    ):
        print(f"Training {name} on {len(values):,} Normal rows", flush=True)
        models[name] = fit_reconstruction(
            values, inputs, targets, device, args.epochs, args.batch_size, args.seed
        )
    return models


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def summarize(
    name: str, validation_flags: np.ndarray, known_flags: np.ndarray,
    unknown_flags: np.ndarray, true_normal: np.ndarray, known_review: np.ndarray,
    unknown_review: np.ndarray, unknown_accepted: np.ndarray,
) -> dict:
    normal_count = int(true_normal.sum())
    routed_normal = int((true_normal & known_review).sum())
    extra_normal_alerts = int((known_flags & true_normal[known_review]).sum())
    caught_unknown = int(unknown_flags.sum())
    routed_unknown = int(unknown_review.sum())
    total_unknown = len(unknown_review)
    stage_one_unknown = int((~unknown_accepted).sum())
    stage_one_alerted = total_unknown - routed_unknown
    return {
        "method": name,
        "calibration_added_false_positive_rate": float(validation_flags.mean()),
        "normal_routed_to_review": routed_normal,
        "extra_normal_alerts": extra_normal_alerts,
        "extra_normal_alert_rate_in_review": ratio(extra_normal_alerts, routed_normal),
        "extra_normal_alert_rate_in_all_normal": ratio(extra_normal_alerts, normal_count),
        "total_normal_alert_rate": ratio(normal_count - routed_normal + extra_normal_alerts,
                                         normal_count),
        "unknown_routed_to_review": routed_unknown,
        "unknown_caught_by_review": caught_unknown,
        "unknown_recovery_rate": ratio(caught_unknown, routed_unknown),
        "overall_unknown_rejection_rate": ratio(stage_one_unknown + caught_unknown, total_unknown),
        "overall_unknown_attack_alert_rate": ratio(stage_one_alerted + caught_unknown, total_unknown),
    }


def run(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise ValueError(f"Choose a fresh output directory: {args.output}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("PyTorch cannot access CUDA. Use --device cpu for a local smoke test.")
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    report = read_stage_one_metadata(args)
    rng = np.random.default_rng(args.seed)

    with np.load(args.cache, allow_pickle=False) as cache, np.load(
        args.decisions, allow_pickle=False
    ) as decisions:
        class_names = cache["class_names"].tolist()
        normal = class_names.index("Normal")
        q = round(float(decisions["selected_working_point"].item()), 2)
        suffix = int(round(q * 100))
        columns = selected_columns(cache["feature_names"].tolist())
        training = load_training(cache, columns, normal, args.max_train_rows, rng)
        scaling = FeatureScaling.fit(training)
        training_rows = len(training)
        models = train_models(scaling.transform(training), args, device)
        del training

        print("Replaying stage one on real Normal validation traffic", flush=True)
        validation = cache["X_validation"][cache["y_validation"] == normal]
        validation_route = replay_normal_route(
            validation, normal, len(class_names), q, args.checkpoint, args.preprocessor,
            args.support_domain, device, args.batch_size,
        )
        validation = scaling.transform(validation[np.ix_(validation_route, columns)])
        if len(validation) < 2:
            raise ValueError("Need at least two routed Normal validation rows for calibration.")
        val_raw = raw_scores(models, validation, device, args.batch_size)
        order = rng.permutation(len(validation))
        reference, calibration = np.split(order, [len(order) // 2])
        scales = fusion_scales({name: values[reference] for name, values in val_raw.items()})
        val_scores = comparison_scores(
            {name: values[calibration] for name, values in val_raw.items()}, scales
        )
        thresholds = {
            name: threshold_at_budget(values, args.false_positive_budget)
            for name, values in val_scores.items()
        }

        print("Thresholds locked; evaluating the known and held-out test sets", flush=True)
        known_labels = cache["y_test"]
        if not np.array_equal(known_labels, decisions["known_true_labels"]):
            raise ValueError("Known test labels differ from the first-stage decisions.")
        known_review = normal_review_mask(
            cache["sample_ids_test"], decisions["known_sample_ids"],
            decisions["known_predictions"], decisions[f"known_adaptive_q{suffix}"], normal,
        )
        unknown_accepted = decisions[f"unknown_adaptive_q{suffix}"].astype(bool)
        unknown_review = normal_review_mask(
            cache["unknown_sample_ids"], decisions["unknown_sample_ids"],
            decisions["unknown_predictions"], unknown_accepted, normal,
        )
        known = scaling.transform(cache["X_test"][np.ix_(known_review, columns)])
        unknown = scaling.transform(cache["X_unknown_probe"][np.ix_(unknown_review, columns)])

    known_scores = comparison_scores(raw_scores(models, known, device, args.batch_size), scales)
    unknown_scores = comparison_scores(raw_scores(models, unknown, device, args.batch_size), scales)
    val_flags = {"A": np.zeros(len(calibration), dtype=bool)}
    known_flags = {"A": np.zeros(len(known), dtype=bool)}
    unknown_flags = {"A": np.zeros(len(unknown), dtype=bool)}
    for name, threshold in thresholds.items():
        val_flags[name] = val_scores[name] > threshold
        known_flags[name] = known_scores[name] > threshold
        unknown_flags[name] = unknown_scores[name] > threshold

    results = [
        summarize(
            name, val_flags[name], known_flags[name], unknown_flags[name],
            known_labels == normal, known_review, unknown_review, unknown_accepted,
        )
        for name in ("A", "B", "C", "D", "E")
    ]
    metadata = {
        "stage_one_protocol": report["protocol"],
        "stage_one_fingerprints": report["input_fingerprint"],
        "stage_one_selected_quantile": q,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "torch_version": torch.__version__,
        "training": {
            "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
            "max_train_rows": args.max_train_rows, "actual_normal_rows": training_rows,
        },
        "forward_features": FORWARD_FEATURES,
        "backward_features": BACKWARD_FEATURES,
        "false_positive_budget": args.false_positive_budget,
        "validation_reference_rows": len(reference),
        "validation_calibration_rows": len(calibration),
        "fusion_scales": scales,
        "thresholds": thresholds,
        "single_direction_overlap_on_routed_unknown": {
            "C_only": int(np.count_nonzero(unknown_flags["C"] & ~unknown_flags["D"])),
            "D_only": int(np.count_nonzero(unknown_flags["D"] & ~unknown_flags["C"])),
            "both": int(np.count_nonzero(unknown_flags["C"] & unknown_flags["D"])),
        },
        "results": results,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "comparison.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    torch.save(
        {
            "models": {
                name: {key: tensor.detach().cpu() for key, tensor in model.state_dict().items()}
                for name, model in models.items()
            },
            "feature_mean": scaling.mean.tolist(),
            "feature_scale": scaling.scale.tolist(),
            "fusion_scales": scales,
            "thresholds": thresholds,
        },
        args.output / "review_models.pt",
    )
    (args.output / "report.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Finished: {args.output / 'comparison.csv'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("cache", "decisions", "stage-one-metrics", "support-domain",
                   "checkpoint", "preprocessor", "output"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-rows", type=int, help="Use a seeded subset for a smoke test.")
    parser.add_argument("--false-positive-budget", type=float, default=0.01)
    args = parser.parse_args()
    if (min(args.epochs, args.batch_size) < 1 or
            (args.max_train_rows is not None and args.max_train_rows < 1)):
        parser.error("Training sizes and epochs must be positive.")
    if not 0 <= args.false_positive_budget < 1:
        parser.error("The additional false-positive budget must be in [0, 1).")
    run(args)


if __name__ == "__main__":
    main()
