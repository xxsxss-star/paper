"""Train T1–T4 on normal CICIDS2017 flows and compare their alerts on the same test set."""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import torch

from experiments.research_2.review import raw_scores, comparison_scores, fusion_scales
from experiments.research_2.run import train_models

from .data import COLUMNS, FEATURES, fit_scaling, read_flows, split_rows, transform
from .evaluation import calibrate, evaluate
from .model import TASKS, fit, network, predict


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv-dir", type=Path, default=Path("data/cicids2017_85/csv"))
    p.add_argument("--output", type=Path, default=Path("outputs/research_2/time_masking_seed42"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--false-positive-budget", type=float, default=0.01)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--check-only", action="store_true", help="Check CSVs and split, without fitting models.")
    baseline = p.add_mutually_exclusive_group()
    baseline.add_argument("--baseline-checkpoint", type=Path,
                          help="Reuse masked_reconstruction/review_models.pt for MSE/B_original/C/D/E.")
    baseline.add_argument("--with-baselines", action="store_true",
                          help="Also train the original three B/C/D models.")
    args = p.parse_args()
    if args.seed < 0 or min(args.epochs, args.batch_size) < 1 or not 0 <= args.false_positive_budget < 1:
        p.error("Require non-negative seed, positive epochs/batch-size and budget in [0, 1).")
    return args


def load_baselines(path, scaling, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (list(checkpoint.get("features", [])) != FEATURES
            or set(checkpoint.get("models", {})) != {"B", "C", "D"}):
        raise ValueError("Expected review_models.pt from the full-data masked_reconstruction run.")
    for key, expected in (("feature_mean", scaling.mean[:12]), ("feature_scale", scaling.scale[:12])):
        if not np.allclose(checkpoint[key], expected, rtol=1e-7, atol=1e-9):
            raise ValueError(f"Baseline {key} differs from this Normal training set. "
                             "Verify the data version or use --with-baselines.")
    result = {}
    for name, dims in {"B": (12, 12), "C": (6, 2), "D": (6, 2)}.items():
        model = network(*dims)
        model.load_state_dict(checkpoint["models"][name])
        result[name] = model.to(device).eval()
    return result


def run(args):
    if not args.check_only and args.output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {args.output}")
    device = torch.device(args.device)
    if not args.check_only and device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check the A100 environment and PyTorch build.")
    x, labels, audit = read_flows(args.csv_dir)
    split = split_rows(x, labels, args.seed)
    counts = {k: len(v) for k, v in vars(split).items()}
    classes = pd.Series(labels[split.test]).value_counts().to_dict()
    print("Split:", counts, "\nTest labels:", classes, flush=True)
    if len(classes) != 15:
        print("WARNING: expected BENIGN and 14 attack labels. Check report and filenames.")
    scaling = fit_scaling(x[split.train])
    baselines = {}
    if args.baseline_checkpoint:
        baselines = load_baselines(args.baseline_checkpoint, scaling,
                                   torch.device("cpu") if args.check_only else device)
    if args.check_only:
        print(json.dumps(audit, ensure_ascii=False, indent=2))
        print("Input checks complete. No models trained, no results written.")
        return

    train = transform(x[split.train], scaling)
    if args.with_baselines:
        baselines = train_models(np.ascontiguousarray(train[:, :12]), args, device)
    networks, training = {}, {}
    for name, task in TASKS.items():
        print(f"Training {name} ({len(task.inputs)} -> {len(task.targets)})", flush=True)
        networks[name], training[name] = fit(train, task, args, device)
    del train

    def raw(rows):
        predictions = {}
        if baselines:
            predictions = raw_scores(baselines, rows[:, :12], device, args.batch_size, include_mse=True)
        for name, task in TASKS.items():
            predictions[name] = predict(networks[name], rows, task, args.batch_size, device)
        return predictions

    reference = raw(transform(x[split.reference], scaling))
    scales = {}
    for name, scores in reference.items():
        valid = scores[np.isfinite(scores)]
        if not len(valid):
            raise ValueError(f"{name}: no available scores in the Normal reference split.")
        scales.update(fusion_scales({name: valid}))

    def score(indices):
        preds = raw(transform(x[indices], scaling))
        result = {}
        if baselines:
            directional = comparison_scores(preds, scales)
            result = {"MSE": preds["MSE"], "B_original": directional["B"],
                      **{name: directional[name] for name in ("C", "D", "E")}}
        for name in TASKS:
            result[name] = preds[name] / scales[name]
        return result

    params = calibrate(score(split.calibration), args.false_positive_budget)
    print("Normal calibration locked. Scoring test flows.", flush=True)
    per_class, overall, overlap = evaluate(labels[split.test], score(split.test), params)
    meta = dict(features=COLUMNS, tasks={k: t.describe() for k, t in TASKS.items()},
                feature_mean=scaling.mean.tolist(), feature_scale=scaling.scale.tolist(),
                reference_p95=scales, calibration=params, false_positive_budget=args.false_positive_budget,
                split="Normal original 12-feature float64 hash mod 100, 60/20/20; all attacks test",
                split_rows=counts, test_labels=classes, seed=args.seed, epochs=args.epochs,
                batch_size=args.batch_size, lr=1e-3, training=training,
                baseline_source=(str(args.baseline_checkpoint) if args.baseline_checkpoint else
                                 "train" if args.with_baselines else "none"),
                csv_dir=str(args.csv_dir.resolve()), files=audit,
                device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                torch_version=str(torch.__version__), numpy_version=np.__version__, pandas_version=pd.__version__)
    weights = {name: {k: v.detach().cpu() for k, v in model.state_dict().items()}
               for name, model in {**networks, **baselines}.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        folder = Path(temp)
        per_class.to_csv(folder / "by_attack_type.csv", index=False)
        overall.to_csv(folder / "overall.csv", index=False)
        overlap.to_csv(folder / "overlap.csv", index=False)
        (folder / "report.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False)
                                             + "\n", encoding="utf-8")
        torch.save({"models": weights, **meta}, folder / "time_models.pt")
        folder.rename(args.output)
    cols = ["method", "attack_coverage", "normal_false_positive_rate", "attack_detection_rate",
            "macro_attack_detection_rate", "detection_without_dos_ddos"]
    print(overall[cols].to_string(index=False, float_format=lambda x: f"{x:.3%}"))
    print("Finished:", args.output)


if __name__ == "__main__":
    run(parse_args())
