"""Compare second-stage detectors on the DoS/42 Normal pass stream."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler

from common.checksums import sha256
from common.stage_one import replay_decisions
from ...research_1.legacy.common.data import load_preprocessor, transform_with_preprocessor
from ..preflight import normal_review_mask
from ..review import threshold_at_budget
from ..run import ratio, read_stage_one_metadata
from ..zhou_five_groups.compare_availability import AVAILABILITY_METHOD, availability_patterns
from ..zhou_five_groups.run import METHOD
from ..zhou_reproduction.data import columns_in_file, discover_csvs
from ..zhou_reproduction.features import BASELINE_COLUMNS
from ..zhou_reproduction.run import save_results
from .data import audit_alignment, feature_hashes, read_matched_csv, record_keys, validation_halves
from .models import score_methods, train_dae, train_grouped


SEED = 42
BUDGETS = (0.0025, 0.005, 0.01)


def stage_inputs(args):
    gate = args.gate1_root
    gpu = args.gpu_root
    c5 = gpu / "C5Q2/formal/dos_seed42/artifacts"
    args.cache = gate / "cache/dos_seed42_full.npz"
    args.preprocessor = gate / "artifacts/preprocessor.joblib"
    args.checkpoint = gpu / "C4/formal/dos_seed42/artifacts/gpu_c4_state_dict.pt"
    args.stage_one_metrics = c5 / "gpu_c5q2_metrics.json"
    args.decisions = c5 / "gpu_c5q2_decisions.npz"
    args.support_domain = c5 / "gpu_c5q2_support_domain.npz"
    missing = [str(path) for path in (args.cache, args.preprocessor, args.checkpoint,
               args.stage_one_metrics, args.decisions, args.support_domain) if not path.is_file()]
    if missing:
        raise FileNotFoundError("Check --gate1-root and --gpu-root. Missing files:\n  " +
                                "\n  ".join(missing))
    report = read_stage_one_metadata(args)
    protocol = report["protocol"]
    if (protocol["outer_unknown_family"], protocol["seed"]) != ("DoS", SEED):
        raise ValueError("This experiment requires the DoS, seed 42 stage-one artifacts.")
    if report["outer_unknown_used_for_calibration"]:
        raise ValueError("Stage one must calibrate without the held-out family.")
    with np.load(args.support_domain, allow_pickle=False) as domain:
        radii = [report["radii"]["class_adaptive"][f"{q:.2f}"] for q in domain["working_points"]]
        np.testing.assert_allclose(domain["class_radii"], radii, rtol=1e-7)
    return report


def pipeline_known(truth_normal, accepted, predicts_normal, extra_normal, extra_known_attack):
    normal_rejected = int((truth_normal & ~accepted).sum()) + extra_normal
    normal_as_attack = int((truth_normal & accepted & ~predicts_normal).sum())
    return {
        "normal_rejected_rate": ratio(normal_rejected, int(truth_normal.sum())),
        "normal_total_alert_rate": ratio(normal_rejected + normal_as_attack, int(truth_normal.sum())),
        "known_retention_rate": ratio(int(accepted.sum()) - extra_normal - extra_known_attack, len(accepted)),
    }


def meets_constraints(metrics):
    return metrics["normal_rejected_rate"] <= 0.03 and metrics["known_retention_rate"] >= 0.95


def calibrate(score, normal, validation_accepted, validation_predicted_normal):
    # V2 only. Score arrays are already restricted to the Normal pass stream.
    routed = validation_accepted & validation_predicted_normal
    routed_normal = normal[routed]
    calibration, summary = {}, {}
    for budget in BUDGETS:
        calibration[budget], summary[budget] = {}, {}
        for name, values in score.items():
            threshold = threshold_at_budget(values[routed_normal], budget)
            alarms = values > threshold
            fp, known_alarms = int((alarms & routed_normal).sum()), int((alarms & ~routed_normal).sum())
            calibration[budget][name] = threshold
            summary[budget][name] = {
                "validation_normal_rows": int(routed_normal.sum()),
                "validation_added_false_positives": fp,
                "validation_fpr": fp / int(routed_normal.sum()),
                "validation_known_attack_realerts": known_alarms,
                **pipeline_known(normal, validation_accepted, validation_predicted_normal, fp, known_alarms),
            }
    # Choose the primary point from validation alone, at a common budget.
    main = next((b for b in (0.005, 0.0025)
                 if all(meets_constraints(item) for item in summary[b].values())), None)
    return calibration, summary, main


def run(args):
    report = stage_inputs(args)
    paths = discover_csvs(args.csv_dir)
    if args.check_inputs:
        for path in paths:
            columns_in_file(path)
        print(f"Input check passed for DoS, seed {SEED}: verified Gate 1/C4 fingerprints, "
              f"C5Q2 radii and {len(paths)} CSV headers.", flush=True)
        return
    if args.output.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use --device cpu for a local run.")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.set_float32_matmul_precision("highest")
    file_ids = {path.name.lower(): i for i, path in enumerate(paths)}
    with np.load(args.cache, allow_pickle=False) as cache, np.load(args.decisions, allow_pickle=False) as decisions:
        class_names, feature_names = cache["class_names"], cache["feature_names"].tolist()
        normal = class_names.tolist().index("Normal")
        q = round(float(decisions["selected_working_point"].item()), 2)
        np.testing.assert_allclose(q, report["selection"]["selected_working_point"])
        suffix = round(q * 100)
        train_y, val_y, known_y = (cache[f"y_{name}"] for name in ("train", "validation", "test"))
        np.testing.assert_array_equal(known_y, decisions["known_true_labels"])
        test_keys, accepted, predicted, routes = [], {}, {}, {}
        for name, ids in (("known", "sample_ids_test"), ("unknown", "unknown_sample_ids")):
            sample_ids = cache[ids]
            accepted[name] = decisions[f"{name}_adaptive_q{suffix}"].astype(bool)
            predicted[name] = decisions[f"{name}_predictions"]
            routes[name] = normal_review_mask(sample_ids, decisions[f"{name}_sample_ids"],
                                              predicted[name], accepted[name], normal)
            test_keys.append(record_keys(sample_ids, file_ids))
            del sample_ids
        train_keys = record_keys(cache["sample_ids_train"], file_ids)
        val_keys = record_keys(cache["sample_ids_validation"], file_ids)
        all_keys = np.concatenate((train_keys, val_keys, *test_keys))
        if len(np.unique(all_keys)) != len(all_keys):
            raise ValueError("There are repeated record IDs across the frozen splits.")
        del all_keys
        rows = np.flatnonzero(train_y == normal)
        if args.max_train_rows is not None and args.max_train_rows < len(rows):
            rows = np.sort(np.random.default_rng(SEED).choice(rows, args.max_train_rows, replace=False))
        selected = {
            "train": train_keys[rows],
            "validation": val_keys,
            "known": test_keys[0][routes["known"]],
            "unknown": test_keys[1][routes["unknown"]],
        }
        x, y, files = read_matched_csv(paths, np.concatenate(list(selected.values())))
        splits = np.split(x, np.cumsum([len(v) for v in selected.values()])[:-1])
        raw_train, raw_val, raw_known, raw_unknown = splits
        labels_train, labels_val, labels_known, labels_unknown = np.split(
            y, np.cumsum([len(v) for v in selected.values()])[:-1])
        train78 = cache["X_train"][rows]
        val78 = cache["X_validation"]
        known78 = cache["X_test"][routes["known"]]
        unknown78 = cache["X_unknown_probe"][routes["unknown"]]
        audit_alignment(raw_train, labels_train, train78, np.repeat("Normal", len(rows)), feature_names)
        audit_alignment(raw_val, labels_val, val78, class_names[val_y], feature_names)
        audit_alignment(raw_known, labels_known, known78, class_names[known_y[routes["known"]]], feature_names)
        audit_alignment(raw_unknown, labels_unknown, unknown78, np.repeat("DoS", len(unknown78)), feature_names)

    routed_counts = (int((routes["known"] & (known_y == normal)).sum()), int(routes["unknown"].sum()),
                     int((routes["known"] & (known_y != normal)).sum()))
    print(f"Matched test pass stream: {routed_counts[0]:,} Normal, {routed_counts[1]:,} DoS, "
          f"{routed_counts[2]:,} known attacks", flush=True)
    if not all(routed_counts[:2]):
        raise ValueError("Need true Normal and held-out DoS in the test pass stream.")

    print("Replaying C4+C5Q2 on known validation and splitting V1/V2", flush=True)
    val_pred, val_accepted = replay_decisions(
        val78, len(class_names), q, args.checkpoint, args.preprocessor, args.support_domain, device, 512,
    )
    val_route = val_accepted & (val_pred == normal)
    common = [i for i, name in enumerate(BASELINE_COLUMNS) if name in feature_names]
    v1, v2 = validation_halves(raw_val, val_y, common, SEED)
    calib = v2 & val_route
    if not np.any(calib & (val_y == normal)):
        raise ValueError("No V2 Normal rows passed stage one.")
    prep = load_preprocessor(args.preprocessor)
    dae, dae_history = train_dae(
        transform_with_preprocessor(prep, train78),
        transform_with_preprocessor(prep, val78[v1 & (val_y == normal)]),
        device, SEED, args.dae_epochs,
    )
    del train78

    # Track duplicate 79-feature vectors across the historically frozen split.
    train_hash = np.unique(feature_hashes(raw_train))
    hash_overlap = {name: int(np.isin(feature_hashes(values), train_hash).sum())
                    for name, values in (("validation", raw_val), ("known", raw_known), ("unknown", raw_unknown))}
    del train_hash
    raw_calibration = raw_val[calib]
    patterns = availability_patterns(raw_calibration)
    affected = {name: int((~np.isfinite(values)).any(axis=1).sum()) for name, values in
                (("train", raw_train), ("validation", raw_val), ("known", raw_known), ("unknown", raw_unknown))}
    # Fit median and Min-Max exclusively on the Normal training rows.
    raw_train[~np.isfinite(raw_train)] = np.nan
    medians = np.nanmedian(raw_train, axis=0).astype(np.float32)
    if not np.isfinite(medians).all():
        raise ValueError("At least one feature has no finite Normal training values.")
    np.copyto(raw_train, medians, where=~np.isfinite(raw_train))
    scaler = MinMaxScaler(copy=False).fit(raw_train)
    raw_train = scaler.transform(raw_train)

    def transform(values):
        np.copyto(values, medians, where=~np.isfinite(values))
        return scaler.transform(values)

    groups, selected_zhou, zhou_weights, fixed_weights, group_details = train_grouped(
        raw_train, transform(raw_val[v1]), val_y[v1] != normal, device, args.epochs, args.batch_size, SEED,
    )
    validation_scores = score_methods(
        groups, selected_zhou, zhou_weights, fixed_weights, dae, transform(raw_calibration),
        transform_with_preprocessor(prep, val78[calib]), patterns, device, args.batch_size,
    )
    thresholds, validation, main = calibrate(validation_scores, val_y[v2] == normal,
                                             val_accepted[v2], val_pred[v2] == normal)
    print(f"Thresholds locked on V2; primary budget: {main}. Scoring test stream.", flush=True)
    raw_test = np.concatenate((raw_known, raw_unknown))
    patterns = availability_patterns(raw_test)
    test_scores = score_methods(
        groups, selected_zhou, zhou_weights, fixed_weights, dae, transform(raw_test),
        transform_with_preprocessor(prep, np.concatenate((known78, unknown78))),
        patterns, device, args.batch_size,
    )

    totals, strata = [], []
    test_labels = np.concatenate((labels_known, labels_unknown))
    populations = np.concatenate((np.where(labels_known == "BENIGN", "Normal", "known_attack"),
                                  np.full(len(labels_unknown), "unknown_DoS")))
    normal_test, unknown_test = populations == "Normal", populations == "unknown_DoS"
    for budget, limits in thresholds.items():
        alarms = {method: test_scores[method] > threshold for method, threshold in limits.items()}
        alarms = {"stage_one_only": np.zeros(len(test_labels), dtype=bool), **alarms}
        for method, flags in alarms.items():
            fp = int((flags & normal_test).sum())
            caught = int((flags & unknown_test).sum())
            known_realerts = int((flags & (populations == "known_attack")).sum())
            metrics = pipeline_known(known_y == normal, accepted["known"], predicted["known"] == normal,
                                     fp, known_realerts)
            newly_rejected_known = routes["known"].copy()
            newly_rejected_known[routes["known"]] = flags[:len(labels_known)]
            correctly_accepted = accepted["known"] & (predicted["known"] == known_y) & ~newly_rejected_known
            totals.append({
                "budget": budget, "primary_budget": budget == main, "method": method,
                "threshold": limits.get(method),
                "validation_fpr": validation[budget].get(method, {}).get("validation_fpr", 0.0),
                "routed_normal": routed_counts[0], "routed_unknown": routed_counts[1],
                "routed_known_attack": routed_counts[2], "recovered_unknown": caught,
                "unknown_recovery_rate": caught / routed_counts[1],
                "added_normal_false_positives": fp, "added_normal_fpr": fp / routed_counts[0],
                "known_attack_realerts": known_realerts,
                "unknown_rejection_rate": (int((~accepted["unknown"]).sum()) + caught) / len(routes["unknown"]),
                "unknown_total_alert_rate": 1 - (routed_counts[1] - caught) / len(routes["unknown"]),
                "known_correct_accept_rate": float(correctly_accepted.mean()),
                **metrics, "test_constraints_met": meets_constraints(metrics),
            })
        fixed, skip = alarms[METHOD], alarms[AVAILABILITY_METHOD]
        for iat, mask in {**patterns, ("all",): np.ones(len(test_labels), dtype=bool)}.items():
            for label in np.unique(test_labels[mask]):
                rows = mask & (test_labels == label)
                strata.append({
                    "budget": budget, "iat_available": "+".join(iat) or "neither", "label": label,
                    "population": populations[rows][0], "routed_rows": int(rows.sum()),
                    **{f"{method}_alerts": int((flags & rows).sum()) for method, flags in alarms.items()},
                    "skip_only": int((skip & ~fixed & rows).sum()),
                    "fixed_only": int((fixed & ~skip & rows).sum()),
                })

    overview = {
        "stage_one_protocol": report["protocol"], "stage_one_quantile": q,
        "stage_one_hashes": {
            **report["input_fingerprint"], "decisions_sha256": sha256(args.decisions),
            "support_domain_sha256": sha256(args.support_domain),
        },
        "device": str(device), "torch_version": str(torch.__version__), "csv_files": files,
        "training": {"normal_rows": len(selected["train"]), "ae_epochs": args.epochs,
                     "ae_batch_size": args.batch_size, "dae_max_epochs": args.dae_epochs,
                     "dae_history": dae_history, "max_train_rows": args.max_train_rows,
                     "dae_early_stopping": "V1 true Normal, original R2D0 architecture and hyperparameters"},
        "validation_partitions": {part: {name: int((mask & (val_y == i)).sum())
                                         for i, name in enumerate(class_names)}
                                  for part, mask in (("V1", v1), ("V2", v2), ("V2_routed", calib))},
        "validation_stage_one": pipeline_known(val_y[v2] == normal, val_accepted[v2], val_pred[v2] == normal, 0, 0),
        "routed_test_counts": dict(zip(("Normal", "DoS", "known_attack"), routed_counts)),
        "matched_rows_with_nonfinite_features": affected,
        "rows_matching_training_79d_vector": hash_overlap,
        "groups": group_details, "zhou_selected": selected_zhou, "zhou_weights": zhou_weights,
        "fixed_weights": fixed_weights, "primary_budget": main,
        "thresholds": thresholds, "validation": validation,
    }
    checkpoint = {
        "models": {name: part.model.cpu().state_dict() for name, part in groups.items()},
        "normal_dae": dae.cpu().state_dict(),
        "normal_training_references": {name: torch.from_numpy(part.reference) for name, part in groups.items()},
        "features_79": list(BASELINE_COLUMNS), "train_medians": medians.tolist(),
        "minmax_scale": scaler.scale_.tolist(), "minmax_offset": scaler.min_.tolist(),
        "report": overview,
    }
    trace = {
        **selected, "validation_v1_mask": v1, "validation_calibration_mask": calib,
        "validation_labels": val_y, "validation_predictions": val_pred, "validation_accepted": val_accepted,
        "test_labels": test_labels, "test_population": populations,
        **{f"test_score_{name}": values for name, values in test_scores.items()},
        **{f"validation_score_{name}": values for name, values in validation_scores.items()},
        **{f"test_iat_{'+'.join(iat) or 'neither'}": mask for iat, mask in patterns.items()},
    }
    overall = pd.DataFrame(totals)
    save_results(args.output, pd.DataFrame(strata), overall, overview, checkpoint, trace)
    print(overall.loc[overall["budget"] == (main if main is not None else 0.005), [
        "method", "recovered_unknown", "unknown_recovery_rate", "added_normal_false_positives",
        "added_normal_fpr", "normal_rejected_rate", "known_retention_rate",
    ]].to_string(index=False), flush=True)
    print(f"Results: {args.output / 'overall.csv'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate1-root", type=Path, default=Path("data/research_1/dos_seed42/G1/formal/dos_seed42"))
    parser.add_argument("--gpu-root", type=Path, default=Path("outputs/research_1/dos_seed42_a100/GPU版本"))
    parser.add_argument("--csv-dir", type=Path, default=Path("data/cicids2017_85/csv"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-inputs", action="store_true", help="Check input files without training.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--dae-epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--max-train-rows", type=int, help="Only for a reduced-size check.")
    args = parser.parse_args()
    if not args.check_inputs and args.output is None:
        parser.error("--output is required when running training.")
    if min(args.epochs, args.dae_epochs, args.batch_size) < 1 or (
        args.max_train_rows is not None and args.max_train_rows < 1
    ):
        parser.error("Training epochs, batch size and the optional training cap must be positive.")
    run(args)


if __name__ == "__main__":
    main()
