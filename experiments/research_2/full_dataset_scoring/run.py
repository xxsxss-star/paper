"""Train one 12-feature autoencoder and evaluate four scores on CICIDS2017."""

import argparse
import json
import tempfile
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
    FORWARD_FEATURES,
    FeatureScaling,
    fit_reconstruction,
    squared_errors,
    threshold_at_budget,
)


FEATURES = list(FORWARD_FEATURES + BACKWARD_FEATURES)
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


def run(args: argparse.Namespace) -> None:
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
    print(f"Training one autoencoder on {torch.cuda.get_device_name(device)}", flush=True)
    model = fit_reconstruction(
        scaling.transform(train), all_features, all_features, device,
        args.epochs, args.batch_size, args.seed,
    )

    def reconstruct(samples: np.ndarray) -> np.ndarray:
        return squared_errors(
            model, scaling.transform(samples), all_features, all_features,
            device, args.batch_size,
        )

    print("Calibrating on normal validation traffic", flush=True)
    val_errors = reconstruct(validation)
    order = np.random.default_rng(args.seed).permutation(len(validation))
    reference, calibration = np.split(order, [len(order) // 2])
    scales = ScoreScales.fit(val_errors[reference])
    calibration_scores = scales.score(val_errors[calibration])
    thresholds = {
        method: threshold_at_budget(scores, args.false_positive_budget)
        for method, scores in calibration_scores.items()
    }
    validation_fpr = {
        method: float((scores > thresholds[method]).mean())
        for method, scores in calibration_scores.items()
    }

    print("Thresholds locked; scoring held-out traffic by class", flush=True)
    class_rows = []
    for label in ("Normal", *attack_labels):
        is_normal = label == "Normal"
        samples = test_normal if is_normal else values[labels == label]
        print(f"Scoring {label}: {len(samples):,} rows", flush=True)
        for method, scores in scales.score(reconstruct(samples)).items():
            flags = scores > thresholds[method]
            class_rows.append(class_result(method, label, is_normal, flags))

    overall_rows = [
        overall_result(method, [row for row in class_rows if row["method"] == method],
                       threshold, validation_fpr[method])
        for method, threshold in thresholds.items()
    ]
    per_class = pd.DataFrame(class_rows)
    overall = pd.DataFrame(overall_rows)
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
            "objective": "mean_squared_error_over_all_12_features",
            "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
            "device": torch.cuda.get_device_name(device), "torch_version": str(torch.__version__),
            "numpy_version": np.__version__, "pandas_version": pd.__version__,
        },
        "scoring": {
            "false_positive_budget": args.false_positive_budget,
            "reference_percentile": 0.95,
            "per_feature_error_scale": scales.feature.tolist(),
            "original_direction_scales": [scales.original_forward, scales.original_backward],
            "thresholds": thresholds,
            "validation_fpr": validation_fpr,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as directory:
        staging = Path(directory)
        per_class.to_csv(staging / "by_attack_type.csv", index=False)
        overall.to_csv(staging / "overall.csv", index=False)
        (staging / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        torch.save({
            "model": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
            "features": FEATURES,
            "feature_mean": scaling.mean.tolist(),
            "feature_scale": scaling.scale.tolist(),
            **report["scoring"],
        }, staging / "b_model.pt")
        staging.rename(output)

    columns = ["method", "normal_false_positive_rate", "attack_detection_rate",
               "macro_attack_detection_rate", "f1"]
    print(overall[columns].to_string(index=False, float_format=lambda value: f"{value:.2%}"))
    print(f"Finished: {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv-dir", type=Path, default=Path("data/cicids2017_full/csv"))
    parser.add_argument("--output", type=Path,
                        default=Path("outputs/research_2/cicids2017_full_four_scores_fpr01"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--false-positive-budget", type=float, default=0.01)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or args.seed < 0:
        parser.error("Epochs and batch size must be positive; seed must be nonnegative.")
    if not 0 <= args.false_positive_budget < 1:
        parser.error("The validation false-positive budget must be in [0, 1).")
    run(args)


if __name__ == "__main__":
    main()
