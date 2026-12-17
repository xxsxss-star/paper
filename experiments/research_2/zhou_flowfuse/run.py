"""Compare Zhou AUC fusion and FlowFuse on a saved five-group CICIDS2017 run."""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ..zhou_five_groups.run import FEATURE_GROUPS, METHOD as ZHOU_METHOD
from ..zhou_reproduction.data import read_flows
from ..zhou_reproduction.features import BASELINE_COLUMNS
from ..zhou_reproduction.model import make_autoencoder, reconstruction_errors
from ..zhou_reproduction.recalibrate import restore_splits
from ..zhou_reproduction.run import save_results, summarize_scores
from ..zhou_reproduction.scoring import abnormal_score, fuse, validation_point
from .model import COUPLING_BLOCKS, MEMBER_TRAIN_FRACTION, fit_flowfuse


FLOWFUSE_METHOD = "zhou_five_groups_flowfuse"
GROUP_ORDER = tuple(FEATURE_GROUPS)
RESULT_COLUMNS = {
    "method": "method",
    "validation_fpr": "validation FPR",
    "true_positive": "test detections",
    "attack_detection_rate": "test TPR",
    "false_positive": "test false positives",
    "normal_false_positive_rate": "test FPR",
    "f1": "test F1",
    "roc_auc": "test ROC-AUC",
}


def saved_group_scorer(checkpoint: dict, device: torch.device):
    report = checkpoint["report"]
    if report["baseline_columns"] != list(BASELINE_COLUMNS):
        raise ValueError("The checkpoint feature order differs from the current CSV loader.")
    if set(checkpoint["models"]) != set(GROUP_ORDER):
        raise ValueError("--run-dir must point to the fixed five-group run.")

    scale = np.asarray(report["minmax_scale"], dtype=np.float32)
    offset = np.asarray(report["minmax_offset"], dtype=np.float32)
    batch_size = report["training"]["batch_size"]
    feature_indices = {name: index for index, name in enumerate(BASELINE_COLUMNS)}
    groups = {}
    for name, features in FEATURE_GROUPS.items():
        saved = report["models"][name]
        if saved["features"] != list(features):
            raise ValueError(f"The checkpoint columns for {name} differ from the fixed groups.")
        model = make_autoencoder(len(features))
        model.load_state_dict(checkpoint["models"][name])
        groups[name] = (
            model.to(device).eval(),
            [feature_indices[feature] for feature in features],
            checkpoint["sorted_normal_training_errors"][name].numpy(),
            saved["validation"]["threshold"],
        )

    def score(matrix: np.ndarray) -> dict[str, np.ndarray]:
        # Row indexing provides a copy. Keep the original float32 operation order.
        matrix *= scale
        matrix += offset
        return {
            name: abnormal_score(reconstruction_errors(model, matrix, columns, device, batch_size),
                                 reference, threshold)
            for name, (model, columns, reference, threshold) in groups.items()
        }

    return score


def flowfuse_inputs(group_scores: dict[str, np.ndarray]) -> np.ndarray:
    return np.column_stack([group_scores[name] for name in GROUP_ORDER])


def fusion_scores(group_scores: dict[str, np.ndarray], weights: dict[str, float],
                  flowfuse, batch_size: int) -> dict[str, np.ndarray]:
    normal, abnormal = fuse(group_scores, weights)
    return {
        ZHOU_METHOD: abnormal - normal,
        FLOWFUSE_METHOD: flowfuse.score(flowfuse_inputs(group_scores), batch_size=batch_size),
    }


def endpoint_fractions(scores: np.ndarray) -> dict[str, float]:
    return {"zero": float((scores == 0.0).mean()), "one": float((scores == 1.0).mean())}


def run(args: argparse.Namespace) -> None:
    source = args.run_dir.resolve()
    output = (args.output or source.with_name(source.name + "_flowfuse")).resolve()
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
    group_score = saved_group_scorer(checkpoint, device)
    weights = {name: prior["eq8_weights"][name] for name in GROUP_ORDER}
    csv_dir = (args.csv_dir or Path(prior["csv_root"])).resolve()
    flows = read_flows(csv_dir)
    splits = restore_splits(flows, manifest_path, prior)

    train_rows = splits["train"]
    if not flows.is_normal[train_rows].all():
        raise ValueError("The saved training split must contain only BENIGN rows.")
    print(f"Scoring {len(train_rows):,} benign training flows once with the saved AEs.", flush=True)
    train_scores = flowfuse_inputs(group_score(flows.values[train_rows]))
    seed = args.seed if args.seed is not None else int(prior["training"]["seed"])
    flowfuse = fit_flowfuse(train_scores, device=device, seed=seed, epochs=args.epochs,
                           batch_size=args.batch_size, learning_rate=args.learning_rate,
                           ensemble_size=args.ensemble_size)
    del train_scores

    validation_rows = splits["validation"]
    validation_attack = ~flows.is_normal[validation_rows]
    print(f"Scoring {len(validation_rows):,} validation flows for both methods.", flush=True)
    validation_scores = fusion_scores(group_score(flows.values[validation_rows]), weights,
                                      flowfuse, args.batch_size)
    point = validation_point(validation_attack, validation_scores[FLOWFUSE_METHOD])
    thresholds = {ZHOU_METHOD: 0.0, FLOWFUSE_METHOD: point.threshold}
    validation_fpr = {
        name: float((scores[~validation_attack] > thresholds[name]).mean())
        for name, scores in validation_scores.items()
    }
    validation_tpr = {
        name: float((scores[validation_attack] > thresholds[name]).mean())
        for name, scores in validation_scores.items()
    }
    validation_endpoints = endpoint_fractions(validation_scores[FLOWFUSE_METHOD])
    del validation_scores
    print(f"Locked FlowFuse validation Youden threshold: {point.threshold:.8g} "
          f"(TPR {validation_tpr[FLOWFUSE_METHOD]:.2%}, FPR {validation_fpr[FLOWFUSE_METHOD]:.2%}).",
          flush=True)

    test_rows = splits["test"]
    print(f"Scoring {len(test_rows):,} test flows for both methods.", flush=True)
    test_scores = fusion_scores(group_score(flows.values[test_rows]), weights, flowfuse, args.batch_size)
    predictions = {name: scores > thresholds[name] for name, scores in test_scores.items()}
    per_class, overall = summarize_scores(flows.labels[test_rows], predictions, test_scores,
                                          thresholds, validation_fpr)
    indexed = overall.set_index("method")
    metrics = [name for name in RESULT_COLUMNS if name != "method"]
    delta = (indexed.loc[FLOWFUSE_METHOD, metrics] - indexed.loc[ZHOU_METHOD, metrics]).to_dict()
    report = {
        "dataset": prior["dataset"],
        "source_model": str(checkpoint_path),
        "source_split_manifest": str(manifest_path),
        "source_csv_sha256_verified": True,
        "csv_root": str(csv_dir),
        "split_by_label": prior["split_by_label"],
        "group_order": list(GROUP_ORDER),
        "group_features": {name: list(features) for name, features in FEATURE_GROUPS.items()},
        "saved_group_youden_thresholds": {
            name: prior["models"][name]["validation"]["threshold"] for name in GROUP_ORDER
        },
        "saved_eq8_weights": weights,
        "thresholds": thresholds,
        "decision": {
            ZHOU_METHOD: "weighted abnormal score minus weighted normal score > 0",
            FLOWFUSE_METHOD: "mean NLL percentile > threshold maximizing validation TPR minus FPR",
        },
        "pipeline_validation_fpr": validation_fpr,
        "pipeline_validation_tpr": validation_tpr,
        "flowfuse_validation_point": asdict(point),
        "flowfuse_score_endpoint_fractions": {
            "validation": validation_endpoints,
            "test": endpoint_fractions(test_scores[FLOWFUSE_METHOD]),
        },
        "flowfuse_training": {
            "paper_doi": "10.24963/ijcai.2026/332",
            "normal_rows": len(train_rows),
            "seed": seed,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "ensemble_size": args.ensemble_size,
            "coupling_blocks_per_flow": COUPLING_BLOCKS,
            "normal_training_fraction_per_flow": MEMBER_TRAIN_FRACTION,
            "device": str(device),
            "torch": str(torch.__version__),
        },
        "delta_vs_fixed_five": delta,
    }
    save_results(output, per_class, overall, report,
                 checkpoint={"flowfuse": flowfuse.checkpoint(), "report": report})
    formatters = dict.fromkeys(("validation FPR", "test TPR", "test FPR", "test F1"),
                              lambda value: f"{value:.4%}")
    formatters["test ROC-AUC"] = lambda value: f"{value:.4f}"
    print(overall[list(RESULT_COLUMNS)].rename(columns=RESULT_COLUMNS)
          .to_string(index=False, formatters=formatters))
    print(f"Results: {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True,
                        help="Fixed five-group run with models.pt and split_manifest.npz.")
    parser.add_argument("--csv-dir", type=Path, help="Defaults to the CSV path in models.pt.")
    parser.add_argument("--output", type=Path, help="Defaults to a sibling ending in _flowfuse.")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--seed", type=int, help="Defaults to the saved AE training seed.")
    parser.add_argument("--epochs", type=int, default=20, help="Epochs per coupling flow.")
    parser.add_argument("--batch-size", type=int, default=4096, help="FlowFuse batch size.")
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--ensemble-size", type=int, default=4)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
