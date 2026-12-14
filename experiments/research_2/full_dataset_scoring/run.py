"""Train one 12-feature autoencoder and evaluate four scores on CICIDS2017."""

import argparse
import json
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.research_2.full_dataset_scoring.scoring import (
    ScoreScales,
    class_result,
    overall_result,
)
from experiments.research_2.review import (
    BACKWARD_FEATURES,
    BACKWARD_TARGETS,
    FORWARD_FEATURES,
    FORWARD_TARGETS,
    FeatureScaling,
    fit_reconstruction,
    squared_errors,
    threshold_at_budget,
)


FEATURES = list(FORWARD_FEATURES + BACKWARD_FEATURES)
METHODS = ("MSE", "B_original", "B_4", "B_12")
VOLUME_COLUMNS = tuple(range(*FORWARD_TARGETS.indices(len(FEATURES)))) + tuple(
    range(*BACKWARD_TARGETS.indices(len(FEATURES)))
)
EXPECTED_CSV_NAMES = {
    "monday-workinghours.pcap_iscx.csv",
    "tuesday-workinghours.pcap_iscx.csv",
    "wednesday-workinghours.pcap_iscx.csv",
    "thursday-workinghours-morning-webattacks.pcap_iscx.csv",
    "thursday-workinghours-afternoon-infilteration.pcap_iscx.csv",
    "friday-workinghours-morning.pcap_iscx.csv",
    "friday-workinghours-afternoon-portscan.pcap_iscx.csv",
    "friday-workinghours-afternoon-ddos.pcap_iscx.csv",
}


def read_dataset(root: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    files = sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.name.lower() in EXPECTED_CSV_NAMES
    )
    names = {path.name.lower() for path in files}
    if names != EXPECTED_CSV_NAMES or len(files) != len(names):
        missing = sorted(EXPECTED_CSV_NAMES - names)
        raise ValueError(f"Expected one of each of the eight CICIDS2017 CSVs under {root}. "
                         f"Found {len(files)}; missing: {missing}.")

    required = set(FEATURES) | {"Label"}
    value_chunks = []
    label_chunks = []
    file_counts = {}
    dropped_by_label: dict[str, int] = {}
    for path in files:
        print(f"Reading {path.name}", flush=True)
        data = pd.read_csv(
            path, encoding="utf-8-sig", encoding_errors="replace",
            usecols=lambda name: name.strip() in required, low_memory=False,
        )
        data.columns = data.columns.str.strip()
        missing = required - set(data.columns)
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")

        labels = (
            data["Label"].astype("string").str.strip()
            .str.replace(r"\s*[\u2013\u2014\ufffd]+\s*", " - ", regex=True)
            .fillna("")
        )
        values = data[FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        valid = np.isfinite(values).all(axis=1) & (values >= 0).all(axis=1)
        valid &= labels.ne("").to_numpy(dtype=bool)
        valid_count = int(valid.sum())
        file_counts[str(path.relative_to(root))] = {
            "rows_read": len(data), "rows_used": valid_count, "rows_dropped": len(data) - valid_count,
        }
        for label, count in labels[~valid].value_counts().items():
            name = label or "(empty label)"
            dropped_by_label[name] = dropped_by_label.get(name, 0) + int(count)
        value_chunks.append(values[valid])
        label_chunks.append(labels[valid].to_numpy(dtype=str))

    values = np.concatenate(value_chunks)
    labels = np.concatenate(label_chunks)
    audit = {"files": file_counts, "dropped_rows_by_label": dropped_by_label}
    return values, labels, audit


def split_normal(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Keep the original full-CSV split and group identical feature vectors.
    buckets = pd.util.hash_pandas_object(pd.DataFrame(values), index=False).to_numpy() % 100
    train = values[buckets < 60]
    validation = values[(buckets >= 60) & (buckets < 80)]
    test = values[buckets >= 80]
    if not len(train) or len(validation) < 2 or not len(test):
        raise ValueError("Need normal samples in all splits and at least two for validation.")
    return train, validation, test


def calibrate_thresholds(
    scores: dict[str, np.ndarray], budget: float,
) -> tuple[dict[str, float], dict[str, float]]:
    thresholds = {method: threshold_at_budget(values, budget) for method, values in scores.items()}
    validation_fpr = {
        method: float((values > thresholds[method]).mean()) for method, values in scores.items()
    }
    return thresholds, validation_fpr


def evaluate_test(
    values: np.ndarray, labels: np.ndarray, attack_labels: list[str], test_normal: np.ndarray,
    score: Callable[[np.ndarray], dict[str, np.ndarray]],
    thresholds: dict[str, float], validation_fpr: dict[str, float],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("Thresholds locked; scoring held-out traffic by class", flush=True)
    class_rows = []

    def add_class(label: str, is_normal: bool, samples: np.ndarray) -> None:
        print(f"Scoring {label}: {len(samples):,} rows", flush=True)
        scores = score(samples)
        for method, threshold in thresholds.items():
            class_rows.append(class_result(method, label, is_normal, scores[method] > threshold))

    add_class("Normal", True, test_normal)
    for label in attack_labels:
        add_class(label, False, values[labels == label])
    overall_rows = [
        overall_result(method, [row for row in class_rows if row["method"] == method],
                       threshold, validation_fpr[method])
        for method, threshold in thresholds.items()
    ]
    return pd.DataFrame(class_rows), pd.DataFrame(overall_rows)


def save_results(
    output: Path, per_class: pd.DataFrame, overall: pd.DataFrame, report: dict,
    checkpoints: dict[str, dict],
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as directory:
        staging = Path(directory)
        per_class.to_csv(staging / "by_attack_type.csv", index=False)
        overall.to_csv(staging / "overall.csv", index=False)
        (staging / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        for filename, checkpoint in checkpoints.items():
            torch.save(checkpoint, staging / filename)
        staging.rename(output)

    columns = ["method", "normal_false_positive_rate", "attack_detection_rate",
               "macro_attack_detection_rate", "f1"]
    print(overall[columns].to_string(index=False, float_format=lambda value: f"{value:.2%}"))
    print(f"Finished: {output}", flush=True)


def run(args: argparse.Namespace, *, align_loss_to_score: bool = False) -> None:
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    if not torch.cuda.is_available():
        raise RuntimeError("Activate the server environment with CUDA PyTorch before starting.")

    values, labels, data_audit = read_dataset(args.csv_dir)
    normal = np.char.upper(labels) == "BENIGN"
    attack_labels = sorted(set(labels[~normal]))
    if not attack_labels:
        raise ValueError("Need at least one valid attack class for testing.")
    train, validation, test_normal = split_normal(values[normal])
    print(f"Normal rows: train={len(train):,} validation={len(validation):,} "
          f"test={len(test_normal):,}; attack test rows={int((~normal).sum()):,}", flush=True)

    device = torch.device("cuda")
    all_features = slice(None)
    scaling = FeatureScaling.fit(train)
    scaled_train = scaling.transform(train)
    loss_columns = {"all_12": tuple(range(len(FEATURES)))}
    model_for_method = dict.fromkeys(METHODS, "all_12")
    if align_loss_to_score:
        loss_columns["volume_4"] = VOLUME_COLUMNS
        model_for_method.update(B_original="volume_4", B_4="volume_4")

    models = {}
    for name, columns in loss_columns.items():
        print(f"Training {name} on {torch.cuda.get_device_name(device)} "
              f"with {len(columns)} loss features", flush=True)
        models[name] = fit_reconstruction(
            scaled_train, all_features, all_features, device,
            args.epochs, args.batch_size, args.seed,
            loss_columns=columns if name == "volume_4" else None,
        )
    del scaled_train

    def reconstruct(samples: np.ndarray) -> dict[str, np.ndarray]:
        scaled = scaling.transform(samples)
        return {
            name: squared_errors(model, scaled, all_features, all_features, device, args.batch_size)
            for name, model in models.items()
        }

    print("Calibrating on normal validation traffic", flush=True)
    val_errors = reconstruct(validation)
    order = np.random.default_rng(args.seed).permutation(len(validation))
    reference, calibration = np.split(order, [len(order) // 2])
    scales = {name: ScoreScales.fit(errors[reference]) for name, errors in val_errors.items()}
    valid_scores = {
        name: scales[name].score(errors[calibration]) for name, errors in val_errors.items()
    }
    calibration_scores = {method: valid_scores[name][method] for method, name in model_for_method.items()}
    thresholds, validation_fpr = calibrate_thresholds(calibration_scores, args.false_positive_budget)

    def score_test(samples: np.ndarray) -> dict[str, np.ndarray]:
        test_scores = {
            name: scales[name].score(errors) for name, errors in reconstruct(samples).items()
        }
        return {method: test_scores[name][method] for method, name in model_for_method.items()}

    per_class, overall = evaluate_test(
        values, labels, attack_labels, test_normal, score_test, thresholds, validation_fpr,
    )
    calibration_by_model = {
        name: {
            "per_feature_error_scale": scale.feature.tolist(),
            "original_direction_scales": [scale.original_forward, scale.original_backward],
        }
        for name, scale in scales.items()
    }
    report = {
        "csv_dir": str(args.csv_dir.resolve()),
        "features": FEATURES,
        "data_audit": data_audit,
        "normal_split": {
            "rule": "pandas_feature_vector_hash_mod_100",
            "train_rows": len(train),
            "validation_reference_rows": len(reference),
            "validation_calibration_rows": len(calibration),
            "test_rows": len(test_normal),
        },
        "training": {
            "objective": (
                "mean_squared_error_over_selected_reconstruction_features" if align_loss_to_score
                else "mean_squared_error_over_all_12_features"
            ),
            "models": {
                name: {"loss_features": [FEATURES[column] for column in columns]}
                for name, columns in loss_columns.items()
            },
            "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
            "device": torch.cuda.get_device_name(device), "torch_version": str(torch.__version__),
            "numpy_version": np.__version__, "pandas_version": pd.__version__,
        },
        "scoring": {
            "false_positive_budget": args.false_positive_budget,
            "reference_percentile": 0.95,
            "method_to_model": model_for_method,
            **({"scales_by_model": calibration_by_model} if align_loss_to_score
               else calibration_by_model["all_12"]),
            "thresholds": thresholds,
            "validation_fpr": validation_fpr,
        },
    }
    if align_loss_to_score:
        for table in (per_class, overall):
            table.insert(1, "training_model", table["method"].map(model_for_method))

    checkpoints = {}
    for name, model in models.items():
        model_methods = [method for method, source in model_for_method.items() if source == name]
        filename = f"b_model_{name}.pt" if align_loss_to_score else "b_model.pt"
        checkpoints[filename] = {
            "model": {key: tensor.detach().cpu() for key, tensor in model.state_dict().items()},
            "features": FEATURES,
            "loss_features": [FEATURES[column] for column in loss_columns[name]],
            "feature_mean": scaling.mean.tolist(),
            "feature_scale": scaling.scale.tolist(),
            "false_positive_budget": args.false_positive_budget,
            "reference_percentile": 0.95,
            **calibration_by_model[name],
            "thresholds": {method: thresholds[method] for method in model_methods},
            "validation_fpr": {method: validation_fpr[method] for method in model_methods},
        }
    save_results(output, per_class, overall, report, checkpoints)


def parse_args(description: str, output_name: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--csv-dir", type=Path, default=Path("data/cicids2017_full/csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs/research_2") / output_name)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--false-positive-budget", type=float, default=0.01)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or args.seed < 0:
        parser.error("Epochs and batch size must be positive; seed must be nonnegative.")
    if not 0 <= args.false_positive_budget < 1:
        parser.error("The validation false-positive budget must be in [0, 1).")
    return args


def main(*, align_loss_to_score: bool = False) -> None:
    description = (
        "Compare four scores using matching 4- and 12-feature training losses."
        if align_loss_to_score else __doc__
    )
    output_name = ("cicids2017_full_aligned_training_fpr01" if align_loss_to_score
                   else "cicids2017_full_four_scores_fpr01")
    args = parse_args(description, output_name)
    run(args, align_loss_to_score=align_loss_to_score)


if __name__ == "__main__":
    main()
