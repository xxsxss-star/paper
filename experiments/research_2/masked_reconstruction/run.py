"""Evaluate directional masking on all attack classes in CICIDS2017."""

import argparse

import numpy as np
import pandas as pd
import torch

from experiments.research_2.full_dataset_scoring.run import (
    FEATURES,
    calibrate_thresholds,
    evaluate_test,
    parse_args,
    read_dataset,
    save_results,
    split_normal,
)
from experiments.research_2.review import (
    BACKWARD,
    BACKWARD_TARGETS,
    FORWARD,
    FORWARD_TARGETS,
    FeatureScaling,
    comparison_scores,
    fusion_scales,
    raw_scores,
)
from experiments.research_2.run import train_models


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
    scaling = FeatureScaling.fit(train)
    models = train_models(scaling.transform(train), args, device)

    def reconstruct(samples: np.ndarray) -> dict[str, np.ndarray]:
        return raw_scores(models, scaling.transform(samples), device, args.batch_size, include_mse=True)

    def score(raw: dict[str, np.ndarray], scales: dict[str, float]) -> dict[str, np.ndarray]:
        directional = comparison_scores(raw, scales)
        return {"MSE": raw["MSE"], "B_original": directional["B"],
                "C": directional["C"], "D": directional["D"], "E": directional["E"]}

    print("Calibrating on normal validation traffic", flush=True)
    val_raw = reconstruct(validation)
    order = np.random.default_rng(args.seed).permutation(len(validation))
    reference, calibration = np.split(order, [len(order) // 2])
    scales = fusion_scales({name: values[reference] for name, values in val_raw.items() if name != "MSE"})
    val_scores = score({name: values[calibration] for name, values in val_raw.items()}, scales)
    thresholds, validation_fpr = calibrate_thresholds(val_scores, args.false_positive_budget)

    per_class, overall = evaluate_test(
        values, labels, attack_labels, test_normal,
        lambda samples: score(reconstruct(samples), scales), thresholds, validation_fpr,
    )
    model_for_method = {"MSE": "B", "B_original": "B", "C": "C", "D": "D", "E": "C+D"}
    for table in (per_class, overall):
        table.insert(1, "training_model", table["method"].map(model_for_method))

    model_features = {
        "B": {"inputs": FEATURES, "targets": FEATURES},
        "C": {"inputs": FEATURES[FORWARD], "targets": FEATURES[BACKWARD_TARGETS]},
        "D": {"inputs": FEATURES[BACKWARD], "targets": FEATURES[FORWARD_TARGETS]},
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
            "objective": "mean_squared_error_over_each_models_target_features",
            "models": model_features,
            "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
            "device": torch.cuda.get_device_name(device), "torch_version": str(torch.__version__),
            "numpy_version": np.__version__, "pandas_version": pd.__version__,
        },
        "scoring": {
            "method_to_model": model_for_method,
            "false_positive_budget": args.false_positive_budget,
            "reference_percentile": 0.95,
            "fusion_scales": scales,
            "thresholds": thresholds,
            "validation_fpr": validation_fpr,
        },
    }
    checkpoint = {
        "models": {
            name: {key: tensor.detach().cpu() for key, tensor in model.state_dict().items()}
            for name, model in models.items()
        },
        "features": FEATURES,
        "model_features": model_features,
        "feature_mean": scaling.mean.tolist(),
        "feature_scale": scaling.scale.tolist(),
        **report["scoring"],
    }
    save_results(output, per_class, overall, report, {"review_models.pt": checkpoint})


if __name__ == "__main__":
    run(parse_args(__doc__, "cicids2017_full_masked_reconstruction_fpr01"))
