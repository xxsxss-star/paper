"""Run the CICIDS2017 experiments described by Zhou et al., DOI 10.1049/ell2.70103."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_auc_score
import torch

from experiments.research_2.full_dataset_scoring.scoring import class_result, overall_result

from .data import TABLE1, read_flows, scale_splits, split_rows
from .features import BASELINE_COLUMNS, GROUP_SIZES, METADATA_COLUMNS, POOLS
from .model import HIDDEN_WIDTHS, reconstruction_errors, train_autoencoder
from .scoring import abnormal_score, fuse, select_candidates, validation_point


BASELINE = "single_ae"
GROUPED = "grouped_ae"


def feature_groups(validation: np.ndarray):
    # Rank each column on the combined Normal and attack validation rows.
    variance = validation.var(axis=0, dtype=np.float64)
    order = {name: i for i, name in enumerate(BASELINE_COLUMNS)}
    for_pool = {
        direction: sorted(columns, key=lambda name: (-variance[order[name]], order[name]))
        for direction, columns in POOLS.items()
    }
    groups = {BASELINE: list(BASELINE_COLUMNS)}
    for direction, ranked in for_pool.items():
        groups.update({f"{direction}_{size}": ranked[:size] for size in GROUP_SIZES})
    return groups, for_pool, {name: float(variance[order[name]]) for name in order}


def summarize_scores(labels, predictions, scores, thresholds, validation_fpr):
    normal = labels == "BENIGN"
    classes = [("Normal", normal)]
    classes.extend((name, labels == name) for name in sorted(set(labels[~normal])))
    per_class, overall = [], []
    for method, flags in predictions.items():
        rows = [class_result(method, label, label == "Normal", flags[mask])
                for label, mask in classes]
        per_class.extend(rows)
        summary = overall_result(method, rows, thresholds[method], validation_fpr[method])
        summary["roc_auc"] = float(roc_auc_score(~normal, scores[method]))
        overall.append(summary)
    return pd.DataFrame(per_class), pd.DataFrame(overall)


def save_results(output: Path, per_class, overall, report, checkpoint=None, split_manifest=None):
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        staging = Path(temp)
        per_class.to_csv(staging / "by_attack_type.csv", index=False)
        overall.to_csv(staging / "overall.csv", index=False)
        (staging / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if checkpoint is not None:
            torch.save(checkpoint, staging / "models.pt")
        if split_manifest is not None:
            np.savez_compressed(staging / "split_manifest.npz", **split_manifest)
        staging.rename(output)


def run(args):
    output = args.output.resolve()
    if not args.check_only and output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    if not args.check_only and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required. Activate the A100 environment with CUDA PyTorch.")
    if not args.check_only:
        torch.set_float32_matmul_precision("highest")  # Avoid reduced-precision FP32 comparisons.

    flows = read_flows(args.csv_dir.resolve())
    indices = split_rows(flows.labels, args.seed)
    labels = {name: flows.labels[ids] for name, ids in indices.items()}
    counts = {name: {"normal": int((y == "BENIGN").sum()), "attack": int((y != "BENIGN").sum())}
              for name, y in labels.items()}
    if counts != TABLE1:
        raise ValueError(f"Split counts {counts} differ from paper Table 1.")
    print(f"Paper sample counts matched: {counts}", flush=True)

    scaler, matrix = scale_splits(flows.values, indices)
    groups, ranks, variance = feature_groups(matrix["validation"])
    print(f"Feature pools: forward={len(POOLS['forward'])}, backward={len(POOLS['backward'])}, "
          f"baseline={len(BASELINE_COLUMNS)}. Candidates: {list(groups)[1:]}", flush=True)
    if args.check_only:
        print(json.dumps({"counts": counts, "files": flows.files, "candidate_columns": groups},
                         ensure_ascii=False, indent=2))
        return

    files = flows.files
    split_manifest = {name: flows.source_rows[ids] for name, ids in indices.items()}
    del flows, indices

    device = torch.device("cuda")
    column_numbers = {name: i for i, name in enumerate(BASELINE_COLUMNS)}
    group_indices = {name: [column_numbers[feature] for feature in columns]
                     for name, columns in groups.items()}
    validation_normal = labels["validation"] == "BENIGN"
    models, points, losses, val_errors = {}, {}, {}, {}
    for name, columns in group_indices.items():
        print(f"Training {name}: {len(columns)} columns", flush=True)
        models[name], losses[name] = train_autoencoder(
            matrix["train"][:, columns], device, args.epochs, args.batch_size, args.learning_rate, args.seed)
        val_errors[name] = reconstruction_errors(
            models[name], matrix["validation"], columns, device, args.batch_size)
        points[name] = validation_point(~validation_normal, val_errors[name])
        print(f"  validation AUC={points[name].auc:.6f}  Youden threshold={points[name].threshold:.8g}",
              flush=True)

    selected, weights = select_candidates(groups, points, args.models_per_direction)
    reference = {
        name: np.sort(reconstruction_errors(models[name], matrix["train"], group_indices[name],
                                            device, args.batch_size))
        for name in selected
    }

    def weighted_totals(errors):
        return fuse({name: abnormal_score(errors[name], reference[name], points[name].threshold)
                     for name in selected}, weights)

    # The single-AE threshold is an implementation choice. The grouped rule
    # compares the two weighted totals as written in the paper.
    val_normal, val_abnormal = weighted_totals(val_errors)
    thresholds = {BASELINE: points[BASELINE].threshold, GROUPED: 0.0}
    validation_flags = {BASELINE: val_errors[BASELINE] > thresholds[BASELINE],
                        GROUPED: val_abnormal > val_normal}
    validation_fpr = {name: float(flags[validation_normal].mean())
                      for name, flags in validation_flags.items()}
    validation_tpr = {name: float(flags[~validation_normal].mean())
                      for name, flags in validation_flags.items()}
    print(f"Selected candidates: {selected}. Thresholds and weights locked.", flush=True)

    test_errors = {
        name: reconstruction_errors(models[name], matrix["test"], group_indices[name],
                                    device, args.batch_size)
        for name in (BASELINE, *selected)
    }
    test_normal, test_abnormal = weighted_totals(test_errors)
    scores = {BASELINE: test_errors[BASELINE], GROUPED: test_abnormal - test_normal}
    predictions = {BASELINE: scores[BASELINE] > thresholds[BASELINE],
                   GROUPED: test_abnormal > test_normal}

    per_class, overall = summarize_scores(labels["test"], predictions, scores, thresholds, validation_fpr)
    weight_sum = sum(weights.values())
    candidate_results = {
        name: {"features": groups[name], "validation": asdict(points[name]),
               "normal_training_mse_by_epoch": losses[name]}
        for name in groups
    }
    report = {
        "paper_doi": "10.1049/ell2.70103", "dataset": "CICIDS2017 GeneratedLabelledFlows",
        "csv_root": str(args.csv_dir.resolve()), "source_files": files,
        "split_table1_counts": counts,
        "split_by_label": {name: pd.Series(y).value_counts().to_dict() for name, y in labels.items()},
        "valid_rows_not_sampled": sum(f["rows_used"] for f in files) - sum(len(y) for y in labels.values()),
        "split_manifest_columns": ["file_id", "parsed_record_1_based_excluding_header"],
        "baseline_columns": list(BASELINE_COLUMNS), "excluded_metadata": list(METADATA_COLUMNS),
        "candidate_pools": {name: list(p) for name, p in POOLS.items()},
        "pool_rankings": ranks, "validation_column_variance": variance,
        "models": candidate_results, "selected_in_order": selected, "eq8_weights": weights,
        "selected_model_weight_shares": {name: weight / weight_sum for name, weight in weights.items()},
        "pipeline_validation_tpr": validation_tpr, "pipeline_validation_fpr": validation_fpr,
        "thresholds": thresholds,
        "decision": {"single_ae": "reconstruction error > validation Youden threshold",
                     "grouped_ae": "weighted abnormal score minus weighted normal score > 0"},
        "minmax_data_min": scaler.data_min_.tolist(), "minmax_data_max": scaler.data_max_.tolist(),
        "minmax_scale": scaler.scale_.tolist(), "minmax_offset": scaler.min_.tolist(),
        "training": {
            "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
            "learning_rate": args.learning_rate, "optimizer": "Adam", "loss": "MSE",
            "hidden_widths": HIDDEN_WIDTHS, "hidden_activation": "ReLU", "output": "linear",
            "models_per_direction": args.models_per_direction,
            "gpu": torch.cuda.get_device_name(device), "torch": str(torch.__version__),
            "cuda": torch.version.cuda, "pandas": pd.__version__, "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "implementation_choices": {
            "splitting": "Table 1 counts; seeded uniform Normal sampling; stratify attack rows by original label",
            "scaler_fit": "Normal training only; retain values outside [0,1] on validation and test",
            "features": "Direction pools reconstructed from the published examples and 85-column schema",
            "baseline_threshold": "Validation Youden on the single AE; not specified in the paper",
            "score_ties": "An exact threshold tie gives 0.5. On an empty reference side use the endpoint.",
            "fusion_denominator": "Equation 8 uses all six candidate AUCs; baseline excluded",
        },
    }
    checkpoint = {
        "models": {name: {key: value.detach().cpu() for key, value in model.state_dict().items()}
                   for name, model in models.items()},
        "sorted_normal_training_errors": {name: torch.from_numpy(values) for name, values in reference.items()},
        "report": report,
    }
    save_results(output, per_class, overall, report, checkpoint, split_manifest)
    print(overall[["method", "accuracy", "f1", "attack_detection_rate", "normal_false_positive_rate"]]
          .to_string(index=False, float_format=lambda x: f"{x:.2%}"))
    print(f"Results: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv-dir", type=Path, default=Path("data/cicids2017_85/csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs/research_2/zhou_cicids2017_seed42"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models-per-direction", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--check-only", action="store_true",
                        help="Read CSVs, check split counts, and list candidate columns without training.")
    args = parser.parse_args()
    if args.seed < 0 or args.seed >= 2**32 or min(args.epochs, args.batch_size) < 1:
        parser.error("Seed must be in [0, 2**32). Epochs and batch size must be positive.")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Learning rate must be finite and positive.")
    run(args)


if __name__ == "__main__":
    main()
