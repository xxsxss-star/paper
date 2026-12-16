"""Train five fixed autoencoders and evaluate Zhou score fusion on CICIDS2017."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from ..zhou_reproduction.data import read_flows
from ..zhou_reproduction.features import BACKWARD_ONLY, BASELINE_COLUMNS, FORWARD_ONLY, SHARED
from ..zhou_reproduction.model import HIDDEN_WIDTHS, reconstruction_errors, train_autoencoder
from ..zhou_reproduction.recalibrate import restore_splits
from ..zhou_reproduction.run import save_results, summarize_scores
from ..zhou_reproduction.scoring import abnormal_score, fuse, validation_point


METHOD = "zhou_five_groups"
FEATURE_GROUPS = {
    "forward_other": tuple(name for name in FORWARD_ONLY if not name.startswith("Fwd IAT ")),
    "backward_other": tuple(name for name in BACKWARD_ONLY if not name.startswith("Bwd IAT ")),
    "forward_iat": tuple(name for name in FORWARD_ONLY if name.startswith("Fwd IAT ")),
    "backward_iat": tuple(name for name in BACKWARD_ONLY if name.startswith("Bwd IAT ")),
    "flow_shared": (*SHARED, "Packet Length Variance"),
}


def run(args: argparse.Namespace) -> None:
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required. Activate the A100 environment with CUDA PyTorch.")
    torch.set_float32_matmul_precision("highest")

    source = args.reference_run.resolve()
    previous = json.loads((source / "report.json").read_text(encoding="utf-8"))
    if previous["baseline_columns"] != list(BASELINE_COLUMNS):
        raise ValueError("The original report's feature order differs from the current CSV loader.")
    csv_dir = (args.csv_dir or Path(previous["csv_root"])).resolve()
    manifest_path = source / "split_manifest.npz"
    flows = read_flows(csv_dir)
    indices = restore_splits(flows, manifest_path, previous)
    labels = {name: flows.labels[rows] for name, rows in indices.items()}
    if not np.all(labels["train"] == "BENIGN"):
        raise ValueError("The original training split must contain only normal flows.")

    # Use the original normal-training Min-Max transform and exact row order.
    scale = np.asarray(previous["minmax_scale"], dtype=np.float32)
    offset = np.asarray(previous["minmax_offset"], dtype=np.float32)
    matrices = {}
    for name, rows in indices.items():
        matrix = flows.values[rows]
        matrix *= scale
        matrix += offset
        matrices[name] = matrix
    files = flows.files
    manifest = {name: flows.source_rows[rows] for name, rows in indices.items()}
    del flows, indices

    training = previous["training"]
    device = torch.device("cuda")
    batch_size = training["batch_size"]
    column_numbers = {name: i for i, name in enumerate(BASELINE_COLUMNS)}
    group_indices = {name: [column_numbers[col] for col in features]
                     for name, features in FEATURE_GROUPS.items()}
    validation_attack = labels["validation"] != "BENIGN"
    models, model_reports, references, validation_scores = {}, {}, {}, {}
    for name, cols in group_indices.items():
        print(f"Training {name}: {len(cols)} columns", flush=True)
        model, losses = train_autoencoder(matrices["train"][:, cols], device, training["epochs"],
                                          batch_size, training["learning_rate"], training["seed"])
        models[name] = model
        errors = reconstruction_errors(model, matrices["validation"], cols, device, batch_size)
        point = validation_point(validation_attack, errors)
        # Keep each group's own normal-training reference errors and Youden cutoff.
        references[name] = np.sort(reconstruction_errors(model, matrices["train"], cols, device, batch_size))
        model_reports[name] = {"features": list(FEATURE_GROUPS[name]), "validation": asdict(point),
                               "normal_training_mse_by_epoch": losses}
        validation_scores[name] = abnormal_score(errors, references[name], point.threshold)
        print(f"  validation AUC={point.auc:.6f}  Youden threshold={point.threshold:.8g}", flush=True)

    aucs = {name: report["validation"]["auc"] for name, report in model_reports.items()}
    auc_sum = sum(aucs.values())
    if auc_sum <= 0:
        raise ValueError("The five models must have positive total validation AUC for fusion.")
    weights = {name: auc / auc_sum for name, auc in aucs.items()}
    validation_normal, validation_abnormal = fuse(validation_scores, weights)
    validation_flags = validation_abnormal > validation_normal
    validation_fpr = float(validation_flags[~validation_attack].mean())
    validation_tpr = float(validation_flags[validation_attack].mean())
    print("Group Youden cutoffs and fusion weights locked. Evaluating test rows.", flush=True)

    test_scores = {}
    for name, cols in group_indices.items():
        errors = reconstruction_errors(models[name], matrices["test"], cols, device, batch_size)
        test_scores[name] = abnormal_score(errors, references[name], model_reports[name]["validation"]["threshold"])
    test_normal, test_abnormal = fuse(test_scores, weights)
    per_class, overall = summarize_scores(
        labels["test"], {METHOD: test_abnormal > test_normal}, {METHOD: test_abnormal - test_normal},
        {METHOD: 0.0}, {METHOD: validation_fpr},
    )
    report = {
        "dataset": "CICIDS2017 GeneratedLabelledFlows",
        "paper_doi": "10.1049/ell2.70103",
        "source_report": str(source / "report.json"),
        "source_split_manifest": str(manifest_path),
        "csv_root": str(csv_dir),
        "source_files": files,
        "split_by_label": previous["split_by_label"],
        "baseline_columns": list(BASELINE_COLUMNS),
        "minmax_scale": previous["minmax_scale"],
        "minmax_offset": previous["minmax_offset"],
        "training": {
            **{key: training[key] for key in ("epochs", "batch_size", "learning_rate", "seed")},
            "hidden_widths": HIDDEN_WIDTHS,
            "gpu": torch.cuda.get_device_name(device),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
        },
        "models": model_reports,
        "eq8_weights": weights,
        "pipeline_validation_tpr": {METHOD: validation_tpr},
        "pipeline_validation_fpr": {METHOD: validation_fpr},
        "thresholds": {METHOD: 0.0},
        "decision": {METHOD: "weighted abnormal score > weighted normal score"},
    }
    checkpoint = {
        "models": {name: {key: value.detach().cpu() for key, value in model.state_dict().items()}
                   for name, model in models.items()},
        "sorted_normal_training_errors": {name: torch.from_numpy(errors) for name, errors in references.items()},
        "report": report,
    }
    save_results(output, per_class, overall, report, checkpoint, manifest)
    print(overall[["method", "accuracy", "f1", "attack_detection_rate", "normal_false_positive_rate"]]
          .to_string(index=False, float_format=lambda value: f"{value:.2%}"))
    print(f"Results: {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-run", type=Path, required=True,
                        help="Original Zhou run directory containing report.json and split_manifest.npz.")
    parser.add_argument("--csv-dir", type=Path, help="Defaults to the CSV location saved in the original report.")
    parser.add_argument("--output", type=Path, default=Path("outputs/research_2/zhou_five_groups_seed42"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
