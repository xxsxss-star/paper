"""Evaluate a saved Zhou experiment at a lower validation false-positive budget."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from experiments.research_2.review import threshold_at_budget

from .data import Flows, read_flows
from .features import BASELINE_COLUMNS
from .model import make_autoencoder, reconstruction_errors
from .run import BASELINE, GROUPED, save_results, summarize_scores
from .scoring import abnormal_score, fuse


FALSE_POSITIVE_BUDGET = 0.01


def record_keys(rows: np.ndarray) -> np.ndarray:
    # A file ID and a one-based record number form an exact, sortable key.
    return (rows[:, 0].astype(np.uint64) << 32) | rows[:, 1].astype(np.uint64)


def restore_splits(flows: Flows, manifest_path: Path, report: dict) -> dict[str, np.ndarray]:
    current = {Path(entry["file"]).name.lower(): entry for entry in flows.files}
    file_ids = {}
    for original in report["source_files"]:
        filename = Path(original["file"]).name.lower()
        actual = current.get(filename)
        if actual is None or actual["sha256"] != original["sha256"]:
            raise ValueError(f"CSV differs from the saved run: {original['file']}. "
                             "Point --csv-dir to the original files.")
        file_ids[original["file_id"]] = actual["file_id"]

    # read_flows emits records in ascending file ID and record order.
    available = record_keys(flows.source_rows)
    splits = {}
    with np.load(manifest_path, allow_pickle=False) as manifest:
        for name in ("train", "validation", "test"):
            rows = manifest[name].copy()
            if (rows.ndim != 2 or rows.shape[1] != 2 or rows.dtype.kind not in "iu"
                    or (rows[:, 1] <= 0).any() or (rows[:, 1] > np.iinfo(np.uint32).max).any()):
                raise ValueError(f"Invalid record coordinates in manifest split {name}.")
            saved_ids = rows[:, 0].copy()
            for file_id in np.unique(saved_ids):
                if file_id not in file_ids:
                    raise ValueError(f"Unknown file ID in manifest split {name}: {file_id}")
                rows[saved_ids == file_id, 0] = file_ids[file_id]
            requested = record_keys(rows)
            indices = np.searchsorted(available, requested)
            if (indices >= len(available)).any() or not np.array_equal(available[indices], requested):
                raise ValueError(f"Saved records could not be found in the CSVs for split {name}.")
            if Counter(flows.labels[indices]) != report["split_by_label"][name]:
                raise ValueError(f"Restored label counts differ from the checkpoint for split {name}.")
            splits[name] = indices

    used = np.concatenate(list(splits.values()))
    if len(np.unique(used)) != len(used):
        raise ValueError("The saved split manifest uses one or more records more than once.")
    return splits


def saved_scorer(checkpoint: dict, device: torch.device):
    report = checkpoint["report"]
    if report["baseline_columns"] != list(BASELINE_COLUMNS):
        raise ValueError("The checkpoint feature order differs from the current CSV loader.")

    scale = np.asarray(report["minmax_scale"], dtype=np.float32)
    offset = np.asarray(report["minmax_offset"], dtype=np.float32)
    batch_size = report["training"]["batch_size"]
    feature_indices = {name: i for i, name in enumerate(BASELINE_COLUMNS)}
    selected = report["selected_in_order"]
    weights = report["eq8_weights"]
    models, columns, reference, group_thresholds = {}, {}, {}, {}
    for name in (BASELINE, *selected):
        columns[name] = [feature_indices[feature] for feature in report["models"][name]["features"]]
        net = make_autoencoder(len(columns[name]))
        net.load_state_dict(checkpoint["models"][name])
        models[name] = net.to(device).eval()
    for name in selected:
        reference[name] = checkpoint["sorted_normal_training_errors"][name].numpy()
        # These are the inner Youden thresholds for Equations 3–6.
        group_thresholds[name] = report["models"][name]["validation"]["threshold"]

    def score(matrix):
        # matrix is a copy selected by row index. Apply the stored Min-Max
        # transform in the same float32 operation order as the original run.
        matrix *= scale
        matrix += offset
        errors = {name: reconstruction_errors(net, matrix, columns[name], device, batch_size)
                  for name, net in models.items()}
        normal, abnormal = fuse(
            {name: abnormal_score(errors[name], reference[name], group_thresholds[name])
             for name in selected},
            weights,
        )
        return {BASELINE: errors[BASELINE], GROUPED: abnormal - normal}

    return score


def recalibrate(args: argparse.Namespace) -> None:
    source = args.run_dir.resolve()
    output = (args.output or source.with_name(source.name + "_fpr01")).resolve()
    if output == source or source in output.parents:
        raise ValueError("Choose a separate output directory outside the original run.")
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Activate the A100 environment with CUDA PyTorch.")
    torch.set_float32_matmul_precision("highest")
    model_path = source / "models.pt"
    manifest_path = source / "split_manifest.npz"
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    prior = checkpoint["report"]
    csv_dir = (args.csv_dir or Path(prior["csv_root"])).resolve()
    score = saved_scorer(checkpoint, device)
    flows = read_flows(csv_dir)
    splits = restore_splits(flows, manifest_path, prior)
    validation_rows = splits["validation"]
    validation_normal = flows.is_normal[validation_rows]

    # Score in the original order and batches. Only Normal validation scores
    # enter the threshold calculation. Test scores are calculated afterwards.
    validation_scores = score(flows.values[validation_rows])
    thresholds = {name: threshold_at_budget(values[validation_normal], FALSE_POSITIVE_BUDGET)
                  for name, values in validation_scores.items()}
    counts = {name: int((values[validation_normal] > thresholds[name]).sum())
              for name, values in validation_scores.items()}
    validation_count = int(validation_normal.sum())
    validation_fpr = {name: count / validation_count for name, count in counts.items()}
    print(f"Final thresholds locked using {validation_count:,} Normal validation rows.", flush=True)

    test_rows = splits["test"]
    test_scores = score(flows.values[test_rows])
    predictions = {name: values > thresholds[name] for name, values in test_scores.items()}
    per_class, overall = summarize_scores(flows.labels[test_rows], predictions, test_scores,
                                          thresholds, validation_fpr)
    report = {
        "source_model": str(model_path),
        "source_split_manifest": str(manifest_path),
        "csv_root": str(csv_dir),
        "source_csv_sha256_verified": True,
        "split_by_label": prior["split_by_label"],
        "selected_in_order": prior["selected_in_order"],
        "eq8_weights": prior["eq8_weights"],
        "saved_group_youden_thresholds": {
            name: prior["models"][name]["validation"]["threshold"]
            for name in prior["selected_in_order"]
        },
        "original_final_thresholds": prior["thresholds"],
        "calibration_normal_count": validation_count,
        "false_positive_budget": FALSE_POSITIVE_BUDGET,
        "validation_normal_alerts": counts,
        "pipeline_validation_fpr": validation_fpr,
        "thresholds": thresholds,
        "decision": {
            BASELINE: "reconstruction error > final threshold",
            GROUPED: "weighted abnormal score minus weighted normal score > final threshold",
        },
    }
    save_results(output, per_class, overall, report)
    print(overall[["method", "validation_fpr", "normal_false_positive_rate", "attack_detection_rate", "f1"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3%}"))
    print(f"Results: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True,
                        help="Previous run containing models.pt and split_manifest.npz.")
    parser.add_argument("--csv-dir", type=Path, help="Defaults to the CSV location saved in models.pt.")
    parser.add_argument("--output", type=Path, help="Defaults to a sibling directory ending in _fpr01.")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    recalibrate(parser.parse_args())


if __name__ == "__main__":
    main()
