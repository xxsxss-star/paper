"""Evaluate Zhou et al.'s grouping and score fusion on our 12 CICIDS2017 features."""

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import auc, roc_curve
from sklearn.preprocessing import MinMaxScaler

from experiments.research_2.full_dataset_scoring.run import (
    FEATURES, calibrate_thresholds, evaluate_test, parse_args,
    read_dataset, save_results, split_normal,
)
from experiments.research_2.review import BACKWARD, FORWARD, fit_reconstruction, squared_errors


def youden_point(labels, errors):
    fpr, tpr, thresholds = roc_curve(labels, errors, drop_intermediate=False)
    index = int(np.argmax(tpr - fpr))
    # ROC thresholds use >=; the common evaluator uses >.
    if np.isfinite(thresholds[index]):
        as_score = errors.dtype.type
        cutoff = float(np.nextafter(as_score(thresholds[index]), as_score(-np.inf)))
    else:
        cutoff = float(errors.max())
    return float(auc(fpr, tpr)), cutoff


def anomaly_probability(errors, normal_reference, threshold):
    """Convert errors to the piecewise empirical score in paper equations 3–6."""
    reference = np.sort(normal_reference)
    boundary = np.searchsorted(reference, threshold, side="right")
    rank = np.searchsorted(reference, errors, side="right")
    below = 0.5 * (1 - (boundary - rank) / max(boundary, 1))
    above = 0.5 * (1 + (rank - boundary) / max(len(reference) - boundary, 1))
    if boundary == 0:
        below = np.zeros_like(below)
    if boundary == len(reference):
        above = np.ones_like(above)
    scores = np.where(errors > threshold, above, below)
    return np.where(errors == threshold, 0.5, scores)


def run(args):
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    if not torch.cuda.is_available():
        raise RuntimeError("Activate the server environment with CUDA PyTorch before starting.")

    values, labels, audit = read_dataset(args.csv_dir)
    normal = np.char.upper(labels) == "BENIGN"
    train, validation, test_normal = split_normal(values[normal])
    attack_values, attack_labels = values[~normal], labels[~normal]
    buckets = pd.util.hash_pandas_object(pd.DataFrame(attack_values), index=False).to_numpy() % 100
    attack_validation = buckets < 25
    if not attack_validation.any() or attack_validation.all():
        raise ValueError("Need attack flows in the validation and test splits.")
    order = np.random.default_rng(args.seed).permutation(len(validation))
    selection, calibration = np.split(order, [len(order) // 2])

    scaler = MinMaxScaler().fit(train)
    train_x = scaler.transform(train).astype(np.float32)
    normal_selection = scaler.transform(validation[selection]).astype(np.float32)
    attack_selection = scaler.transform(attack_values[attack_validation]).astype(np.float32)
    select_x = np.concatenate((normal_selection, attack_selection))
    select_y = np.arange(len(select_x)) >= len(normal_selection)
    all_columns = np.arange(len(FEATURES))
    variance = select_x.var(axis=0, dtype=np.float64)

    groups = {"baseline": all_columns}
    for direction, columns in (("forward", all_columns[FORWARD]), ("backward", all_columns[BACKWARD])):
        ranked = columns[np.argsort(-variance[columns], kind="stable")]
        for size in (4, 5, 6):
            groups[f"{direction}_{size}"] = ranked[:size]

    device = torch.device("cuda")
    full = slice(None)
    models = {}
    results = {}

    def errors(model, samples):
        return squared_errors(model, samples, full, full, device, args.batch_size).mean(axis=1)

    for name, columns in groups.items():
        print(f"Training {name} on {len(train_x):,} normal flows", flush=True)
        model = fit_reconstruction(
            train_x[:, columns].copy(order="C"), full, full, device,
            args.epochs, args.batch_size, args.seed,
        )
        model_auc, threshold = youden_point(select_y, errors(model, select_x[:, columns]))
        models[name] = model
        results[name] = {"columns": columns.tolist(), "features": [FEATURES[i] for i in columns],
                         "validation_auc": model_auc, "youden_threshold": threshold}

    selected = [
        max((name for name in groups if name.startswith(direction)),
            key=lambda name: results[name]["validation_auc"])
        for direction in ("forward", "backward")
    ]
    weights = np.array([results[name]["validation_auc"] for name in selected])
    weights = weights / weights.sum() if weights.sum() else np.full(len(selected), 1 / len(selected))
    reference_errors = {
        name: errors(models[name], train_x[:, groups[name]]) for name in selected
    }

    def scores(samples):
        data = scaler.transform(samples).astype(np.float32)
        baseline = errors(models["baseline"], data)
        fused = np.zeros(len(data), dtype=np.float64)
        for name, weight in zip(selected, weights):
            residuals = errors(models[name], data[:, groups[name]])
            fused += weight * anomaly_probability(
                residuals, reference_errors[name], results[name]["youden_threshold"],
            )
        return {"single_AE_Youden": baseline, "grouped_AE_paper_rule": fused,
                "single_AE_fixed_fpr": baseline, "grouped_AE_fixed_fpr": fused}

    normal_scores = scores(validation[calibration])
    thresholds, _ = calibrate_thresholds(normal_scores, args.false_positive_budget)
    thresholds.update(single_AE_Youden=results["baseline"]["youden_threshold"], grouped_AE_paper_rule=0.5)
    validation_fpr = {
        name: float((score > thresholds[name]).mean()) for name, score in normal_scores.items()
    }
    held_out_values = attack_values[~attack_validation]
    held_out_labels = attack_labels[~attack_validation]
    per_class, overall = evaluate_test(
        held_out_values, held_out_labels, sorted(set(held_out_labels)), test_normal,
        scores, thresholds, validation_fpr,
    )
    report = {
        "paper_doi": "10.1049/ell2.70103",
        "features": FEATURES,
        "data_audit": audit,
        "split": {
            "normal_train": len(train), "normal_selection": len(selection),
            "normal_calibration": len(calibration), "normal_test": len(test_normal),
            "attack_validation_by_label": pd.Series(attack_labels[attack_validation]).value_counts().to_dict(),
            "attack_test_by_label": pd.Series(held_out_labels).value_counts().to_dict(),
        },
        "training": {"epochs": args.epochs, "batch_size": args.batch_size, "seed": args.seed},
        "candidate_models": results,
        "selected_models": selected,
        "weights": dict(zip(selected, weights.tolist())),
        "validation_fpr_budget": args.false_positive_budget,
        "thresholds": thresholds,
        "validation_fpr": validation_fpr,
    }
    checkpoint = {
        "models": {name: {key: value.detach().cpu() for key, value in model.state_dict().items()}
                   for name, model in models.items() if name in ("baseline", *selected)},
        "minmax_scale": scaler.scale_.tolist(),
        "minmax_offset": scaler.min_.tolist(),
        "normal_training_errors": {name: torch.from_numpy(data) for name, data in reference_errors.items()},
        "report": report,
    }
    save_results(output, per_class, overall, report, {"grouped_models.pt": checkpoint})


if __name__ == "__main__":
    run(parse_args(__doc__, "cicids2017_grouped_autoencoders"))
