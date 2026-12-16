"""Compare fixed fusion with packet-count-aware IAT fusion using saved models."""

import argparse
from pathlib import Path

import numpy as np
import torch

from ..zhou_reproduction.data import read_flows
from ..zhou_reproduction.features import BASELINE_COLUMNS
from ..zhou_reproduction.model import make_autoencoder, reconstruction_errors
from ..zhou_reproduction.recalibrate import restore_splits
from ..zhou_reproduction.run import save_results, summarize_scores
from ..zhou_reproduction.scoring import abnormal_score, fuse
from .run import FEATURE_GROUPS, METHOD


AVAILABILITY_METHOD = "zhou_five_groups_skip_iat"
IAT_GROUPS = ("forward_iat", "backward_iat")


def availability_patterns(raw: np.ndarray) -> dict[tuple[str, ...], np.ndarray]:
    # A directional interval requires two packets in the same direction.
    forward = raw[:, BASELINE_COLUMNS.index("Total Fwd Packets")] >= 2
    backward = raw[:, BASELINE_COLUMNS.index("Total Backward Packets")] >= 2
    return {
        (): ~forward & ~backward,
        ("forward_iat",): forward & ~backward,
        ("backward_iat",): ~forward & backward,
        IAT_GROUPS: forward & backward,
    }


def fusion_margins(
    scores: dict[str, np.ndarray], weights: dict[str, float], patterns: dict[tuple[str, ...], np.ndarray]
) -> dict[str, np.ndarray]:
    normal, abnormal = fuse(scores, weights)
    fixed_margin = abnormal - normal
    # Reuse the exact fixed scores whenever both IAT groups are available.
    availability_margin = fixed_margin.copy()
    for available_iat, rows in patterns.items():
        if available_iat == IAT_GROUPS or not rows.any():
            continue
        active_scores = {name: values[rows] for name, values in scores.items()
                         if name not in IAT_GROUPS or name in available_iat}
        active_weight = sum(weights[name] for name in active_scores)
        if active_weight <= 0:
            raise ValueError(f"Need positive weight among available groups for IAT pattern {available_iat}.")
        active_weights = {name: weights[name] / active_weight for name in active_scores}
        normal, abnormal = fuse(active_scores, active_weights)
        availability_margin[rows] = abnormal - normal
    return {METHOD: fixed_margin, AVAILABILITY_METHOD: availability_margin}


def evaluate_split(raw, labels, score_groups, weights):
    # Capture packet counts before the shared Min-Max transform changes them.
    patterns = availability_patterns(raw)
    scores = fusion_margins(score_groups(raw), weights, patterns)
    flags = {name: margin > 0 for name, margin in scores.items()}
    attack = labels != "BENIGN"
    details = {}
    for available_iat, rows in patterns.items():
        name = "+".join(available_iat) or "neither_iat"
        normal_rows, attack_rows = rows & ~attack, rows & attack
        details[name] = {
            "normal_rows": int(normal_rows.sum()),
            "attack_rows": int(attack_rows.sum()),
            "alerts": {
                method: {"false_positive": int((alerts & normal_rows).sum()),
                         "true_positive": int((alerts & attack_rows).sum())}
                for method, alerts in flags.items()
            },
        }
    return scores, flags, details


def run(args: argparse.Namespace) -> None:
    source = args.run_dir.resolve()
    output = (args.output or source.with_name(source.name + "_iat_availability")).resolve()
    if output == source or source in output.parents:
        raise ValueError("Choose a separate output directory outside the original run.")
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Activate the A100 environment with CUDA PyTorch.")
    torch.set_float32_matmul_precision("highest")
    checkpoint_path = source / "models.pt"
    manifest_path = source / "split_manifest.npz"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    prior = checkpoint["report"]
    if prior["baseline_columns"] != list(BASELINE_COLUMNS):
        raise ValueError("The stored feature order differs from the current CSV loader.")

    column_numbers = {name: i for i, name in enumerate(BASELINE_COLUMNS)}
    scale = np.asarray(prior["minmax_scale"], dtype=np.float32)
    offset = np.asarray(prior["minmax_offset"], dtype=np.float32)
    batch_size = prior["training"]["batch_size"]
    weights = {name: prior["eq8_weights"][name] for name in FEATURE_GROUPS}
    models, columns, references, thresholds = {}, {}, {}, {}
    for name, features in FEATURE_GROUPS.items():
        entry = prior["models"][name]
        if entry["features"] != list(features):
            raise ValueError(f"The stored columns for {name} differ from the fixed five groups.")
        columns[name] = [column_numbers[col] for col in features]
        model = make_autoencoder(len(features))
        model.load_state_dict(checkpoint["models"][name])
        models[name] = model.to(device).eval()
        references[name] = checkpoint["sorted_normal_training_errors"][name].numpy()
        thresholds[name] = entry["validation"]["threshold"]

    def score_groups(matrix: np.ndarray) -> dict[str, np.ndarray]:
        # The row selection passes a copy. Match training's float32 operation order.
        matrix *= scale
        matrix += offset
        return {
            name: abnormal_score(reconstruction_errors(model, matrix, columns[name], device, batch_size),
                                 references[name], thresholds[name])
            for name, model in models.items()
        }

    csv_dir = (args.csv_dir or Path(prior["csv_root"])).resolve()
    flows = read_flows(csv_dir)
    splits = restore_splits(flows, manifest_path, prior)
    validation_rows = splits["validation"]
    validation_labels = flows.labels[validation_rows]
    _, validation_flags, validation_details = evaluate_split(
        flows.values[validation_rows], validation_labels, score_groups, weights,
    )
    validation_normal = validation_labels == "BENIGN"
    validation_fpr = {name: float(flags[validation_normal].mean()) for name, flags in validation_flags.items()}

    test_rows = splits["test"]
    test_labels = flows.labels[test_rows]
    test_scores, test_flags, test_details = evaluate_split(
        flows.values[test_rows], test_labels, score_groups, weights,
    )
    final_thresholds = {name: 0.0 for name in test_scores}
    per_class, overall = summarize_scores(test_labels, test_flags, test_scores, final_thresholds, validation_fpr)
    report = {
        "source_model": str(checkpoint_path),
        "source_split_manifest": str(manifest_path),
        "csv_root": str(csv_dir),
        "split_by_label": prior["split_by_label"],
        "saved_group_youden_thresholds": thresholds,
        "saved_eq8_weights": weights,
        "availability_rule": {"forward_iat": "Total Fwd Packets >= 2",
                              "backward_iat": "Total Backward Packets >= 2"},
        "thresholds": final_thresholds,
        "decision": "weighted abnormal score > weighted normal score",
        "pipeline_validation_fpr": validation_fpr,
        "by_iat_availability": {"validation": validation_details, "test": test_details},
    }
    save_results(output, per_class, overall, report)
    print(overall[["method", "attack_detection_rate", "normal_false_positive_rate", "f1"]]
          .to_string(index=False, float_format=lambda value: f"{value:.3%}"))
    print(f"Results: {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True,
                        help="Fixed five-group run containing models.pt and split_manifest.npz.")
    parser.add_argument("--csv-dir", type=Path, help="Defaults to the CSV location saved in models.pt.")
    parser.add_argument("--output", type=Path, help="Defaults to a sibling ending in _iat_availability.")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
