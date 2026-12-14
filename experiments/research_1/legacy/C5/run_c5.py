"""Preflight and run the frozen GPU-C5 support-domain experiment."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import time
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import torch
import yaml

from C5.inference import infer_logits_embeddings
from C5.metrics import known_open_set_metrics, unknown_open_set_metrics
from C5.support_domain import (
    calibrate_class_radii,
    calibrate_global_radii,
    compute_class_centers,
    nearest_center_labels,
    support_decisions,
)
from common.data import (
    load_preprocessor,
    load_selected_cache,
    transform_with_preprocessor,
)
from common.model import BaselineMLP
from common.runtime import require_cuda, validate_cuda_device


FROZEN_PROTOCOL = {
    "outer_unknown_family": "DoS",
    "seed": 42,
    "split_column": "DoS|seed=42",
    "known_families": ["Normal", "DDoS", "PortScan", "Brute Force"],
    "set_caps_per_family": None,
    "unknown_probe_cap": None,
}
FROZEN_DEVICE = {
    "required": "cuda",
    "expected_name_contains": "RTX 4060 or A100",
    "mixed_precision": False,
}
FROZEN_SUPPORT_DOMAIN = {
    "distance": "euclidean",
    "center_normalization": "l2",
    "quantile_method": "higher",
    "working_points": [0.95, 0.97, 0.99],
    "primary_working_point": 0.97,
    "candidate_class": "classifier_argmax",
}
FROZEN_BASELINES = {
    "class_adaptive_radius": True,
    "global_radius": True,
}
FROZEN_INFERENCE = {"batch_size": 512}
FROZEN_COUNTS = {
    "train_rows": 1_801_722,
    "validation_rows": 386_086,
    "test_rows": 386_081,
    "unknown_probe_rows": 252_661,
    "feature_count": 78,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _load_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def validate_experiment_config(config: dict[str, Any]) -> None:
    """Reject any deviation from the approved GPU-C5 protocol."""
    if config.get("mode") != "formal_gpu":
        raise ValueError("formal_gpu mode is required")
    for section, expected in [
        ("protocol", FROZEN_PROTOCOL),
        ("device", FROZEN_DEVICE),
        ("support_domain", FROZEN_SUPPORT_DOMAIN),
        ("baselines", FROZEN_BASELINES),
        ("inference", FROZEN_INFERENCE),
        ("expected", FROZEN_COUNTS),
    ]:
        if config.get(section) != expected:
            raise ValueError(f"formal_gpu requires the frozen {section} settings")
    output = str(config["outputs"]["root"]).replace("\\", "/").lower()
    if "/gpu版本/c5/formal/dos_seed42" not in output:
        raise ValueError(
            "formal GPU C5 outputs must stay under GPU版本/C5/formal/dos_seed42"
        )


def _actual_device_info() -> dict[str, Any]:
    available = torch.cuda.is_available()
    return {
        "cuda_available": available,
        "device_name": torch.cuda.get_device_name(0) if available else "",
    }


def _verify_hash(path: Path, expected: str, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    actual = _sha256(path)
    if actual.lower() != str(expected).lower():
        raise ValueError(f"{label} SHA256 mismatch: {actual}")


def preflight(
    config_path: Path,
    *,
    device_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate CUDA, frozen inputs, and outer-unknown isolation."""
    config = _load_config(config_path)
    validate_experiment_config(config)
    info = device_info or _actual_device_info()
    validate_cuda_device(
        cuda_available=bool(info["cuda_available"]),
        device_name=str(info["device_name"]),
    )
    inputs = config["inputs"]
    names = [
        "cache_file",
        "preprocessor",
        "gpu_c4_metrics",
        "gpu_c4_state_dict",
    ]
    for name in names:
        _verify_hash(Path(inputs[name]), inputs[f"{name}_sha256"], name)

    c4 = json.loads(Path(inputs["gpu_c4_metrics"]).read_text(encoding="utf-8"))
    if c4.get("run_status") != "COMPLETE":
        raise ValueError("GPU-C4 must be complete")
    if c4.get("gate2_status") != "NOT_TESTED":
        raise ValueError("GPU-C4 must not contain a prior Gate 2 decision")
    if c4.get("protocol") != FROZEN_PROTOCOL:
        raise ValueError("GPU-C4 protocol does not match GPU-C5")
    data = c4.get("data", {})
    for field, expected in FROZEN_COUNTS.items():
        if data.get(field) != expected:
            raise ValueError(f"GPU-C4 {field} does not match GPU-C5")
    fingerprint = c4.get("input_fingerprint", {})
    for field in ["cache_file_sha256", "preprocessor_sha256"]:
        if fingerprint.get(field) != inputs[field]:
            raise ValueError(f"GPU-C4 {field} does not match GPU-C5")

    result = {
        "status": "PASS",
        "training_performed": False,
        "outer_unknown_used_for_calibration": False,
        "config_path": str(config_path.resolve()),
        "device_name": str(info["device_name"]),
        "primary_working_point": float(
            config["support_domain"]["primary_working_point"]
        ),
    }
    for name in names:
        result[f"{name}_sha256"] = inputs[f"{name}_sha256"]
    return result


def calibrate_support_domain(
    train_embeddings: np.ndarray,
    train_labels: np.ndarray,
    validation_embeddings: np.ndarray,
    validation_labels: np.ndarray,
    *,
    num_classes: int,
    quantiles: tuple[float, ...],
    method: str,
) -> dict[str, Any]:
    """Fit centers on training and radii on validation, never on unknowns."""
    centers = compute_class_centers(
        train_embeddings,
        train_labels,
        num_classes=num_classes,
    )
    return {
        "centers": centers,
        "class_radii": calibrate_class_radii(
            validation_embeddings,
            validation_labels,
            centers,
            quantiles=quantiles,
            method=method,
        ),
        "global_radii": calibrate_global_radii(
            validation_embeddings,
            validation_labels,
            centers,
            quantiles=quantiles,
            method=method,
        ),
    }


def gate2_verdict(
    adaptive: dict[str, float],
    global_baseline: dict[str, float],
) -> str:
    """Apply the frozen primary-working-point Gate 2 decision rule."""
    retention = float(adaptive["known_retention_rate"])
    normal_frr = float(adaptive["normal_false_rejection_rate"])
    adaptive_urr = float(adaptive["unknown_rejection_rate"])
    global_urr = float(global_baseline["unknown_rejection_rate"])
    improves_unknown = adaptive_urr > global_urr
    budgets_met = retention >= 0.95 and normal_frr <= 0.03
    if budgets_met and improves_unknown:
        return "PASS"
    within_tolerance = retention >= 0.945 and normal_frr <= 0.035
    if budgets_met or (within_tolerance and improves_unknown):
        return "CONDITIONAL_PASS"
    return "FAIL"


def _load_and_transform(
    cache_path: Path,
    array_name: str,
    preprocessor: dict[str, Any],
) -> np.ndarray:
    raw = load_selected_cache(cache_path, [array_name])[array_name]
    return transform_with_preprocessor(preprocessor, raw)


def _load_model(path: Path, *, device: torch.device) -> BaselineMLP:
    model = BaselineMLP(FROZEN_COUNTS["feature_count"], 4).to(device)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def _working_point_key(point: float) -> str:
    return f"{point:.2f}"


def _accepted_masks(
    distances: np.ndarray,
    predictions: np.ndarray,
    *,
    class_radii: dict[float, np.ndarray],
    global_radii: dict[float, float],
) -> tuple[dict[float, np.ndarray], dict[float, np.ndarray]]:
    adaptive = {
        point: distances <= radii[predictions]
        for point, radii in class_radii.items()
    }
    global_masks = {
        point: distances <= radius for point, radius in global_radii.items()
    }
    return adaptive, global_masks


def _method_metrics(
    *,
    known_truth: np.ndarray,
    known_predictions: np.ndarray,
    known_masks: dict[float, np.ndarray],
    unknown_predictions: np.ndarray,
    unknown_confidence: np.ndarray,
    unknown_nearest: np.ndarray,
    unknown_masks: dict[float, np.ndarray],
    class_names: list[str],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for point in sorted(known_masks):
        result[_working_point_key(point)] = {
            "known": known_open_set_metrics(
                known_truth,
                known_predictions,
                known_masks[point],
                class_names=class_names,
            ),
            "unknown": unknown_open_set_metrics(
                predicted_labels=unknown_predictions,
                accepted=unknown_masks[point],
                max_softmax=unknown_confidence,
                nearest_labels=unknown_nearest,
                class_names=class_names,
            ),
        }
    return result


def _write_markdown(report: dict[str, Any], path: Path) -> None:
    primary = _working_point_key(
        float(report["support_domain"]["primary_working_point"])
    )
    adaptive = report["results"]["class_adaptive"][primary]
    global_result = report["results"]["global"][primary]
    lines = [
        "# GPU-C5 类别自适应支持域实验",
        "",
        f"**运行状态：`COMPLETE`；Gate 2：`{report['gate2_status']}`。**",
        "",
        "C5 没有重新训练模型。它冻结 C4，用训练集确定各类中心，"
        "用验证集确定半径，最后才用 DoS 检查未知攻击拒识效果。",
        "",
        f"## 主工作点 q={primary}",
        "",
        "| 方法 | 已知保留率 | Normal 误拒率 | DoS 拒识率 | DoS 误接收率 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for label, values in [
        ("类别自适应半径", adaptive),
        ("全局统一半径", global_result),
    ]:
        known = values["known"]
        unknown = values["unknown"]
        lines.append(
            f"| {label} | {known['known_retention_rate']:.4%} | "
            f"{known['normal_false_rejection_rate']:.4%} | "
            f"{unknown['unknown_rejection_rate']:.4%} | "
            f"{unknown['unknown_misacceptance_rate']:.4%} |"
        )
    lines.extend(
        [
            "",
            "## Gate 2 规则",
            "",
            "主工作点同时满足：已知保留率不低于 95%、Normal 误拒率不高于 3%、"
            "类别自适应方法的 DoS 拒识率高于全局半径，则为 PASS。",
            "",
            f"本次结论：**{report['gate2_status']}**。",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(config_path: Path) -> dict[str, Any]:
    """Run frozen C4 inference and evaluate the approved C5 support domain."""
    checked = preflight(config_path)
    config = _load_config(config_path)
    device = require_cuda()
    inputs = config["inputs"]
    cache_path = Path(inputs["cache_file"])
    preprocessor = load_preprocessor(Path(inputs["preprocessor"]))
    model = _load_model(Path(inputs["gpu_c4_state_dict"]), device=device)
    batch_size = int(config["inference"]["batch_size"])
    class_names = load_selected_cache(cache_path, ["class_names"])[
        "class_names"
    ].astype(str).tolist()
    if class_names != FROZEN_PROTOCOL["known_families"]:
        raise ValueError(f"cache class order changed: {class_names}")

    logs: list[str] = []
    started = time.perf_counter()
    print("[1/4] Building class centers from frozen training embeddings...", flush=True)
    logs.append("training: centers only; no parameter updates")
    train = load_selected_cache(cache_path, ["X_train", "y_train"])
    X_train = transform_with_preprocessor(preprocessor, train["X_train"])
    y_train = train["y_train"].astype(np.int64, copy=False)
    train_predictions, train_confidence, train_embeddings = infer_logits_embeddings(
        model, X_train, batch_size=batch_size, device=device
    )
    del X_train, train_predictions, train_confidence, train
    centers = compute_class_centers(
        train_embeddings, y_train, num_classes=len(class_names)
    )
    del train_embeddings, y_train

    print("[2/4] Calibrating radii on validation only...", flush=True)
    logs.append("validation: class-adaptive and global radii calibrated")
    validation = load_selected_cache(
        cache_path, ["X_validation", "y_validation"]
    )
    X_validation = transform_with_preprocessor(
        preprocessor, validation["X_validation"]
    )
    y_validation = validation["y_validation"].astype(np.int64, copy=False)
    validation_predictions, validation_confidence, validation_embeddings = (
        infer_logits_embeddings(
            model, X_validation, batch_size=batch_size, device=device
        )
    )
    del X_validation, validation_predictions, validation_confidence, validation
    support = config["support_domain"]
    quantiles = tuple(float(value) for value in support["working_points"])
    class_radii = calibrate_class_radii(
        validation_embeddings,
        y_validation,
        centers,
        quantiles=quantiles,
        method=str(support["quantile_method"]),
    )
    global_radii = calibrate_global_radii(
        validation_embeddings,
        y_validation,
        centers,
        quantiles=quantiles,
        method=str(support["quantile_method"]),
    )
    del validation_embeddings, y_validation

    print("[3/4] Evaluating known test retention and false rejection...", flush=True)
    logs.append("known test: retention and false rejection evaluated")
    known = load_selected_cache(
        cache_path, ["X_test", "y_test", "sample_ids_test"]
    )
    X_test = transform_with_preprocessor(preprocessor, known["X_test"])
    y_test = known["y_test"].astype(np.int64, copy=False)
    known_ids = known["sample_ids_test"]
    known_predictions, known_confidence, known_embeddings = infer_logits_embeddings(
        model, X_test, batch_size=batch_size, device=device
    )
    del X_test, known
    known_distances, _ = support_decisions(
        known_embeddings,
        known_predictions,
        centers,
        class_radii[quantiles[0]],
    )
    known_nearest = nearest_center_labels(known_embeddings, centers)
    known_adaptive, known_global = _accepted_masks(
        known_distances,
        known_predictions,
        class_radii=class_radii,
        global_radii=global_radii,
    )
    del known_embeddings

    print("[4/4] Evaluating held-out DoS after calibration is fixed...", flush=True)
    logs.append("unknown DoS: read only after all radii were fixed")
    unknown = load_selected_cache(
        cache_path, ["X_unknown_probe", "unknown_sample_ids"]
    )
    X_unknown = transform_with_preprocessor(
        preprocessor, unknown["X_unknown_probe"]
    )
    unknown_ids = unknown["unknown_sample_ids"]
    unknown_predictions, unknown_confidence, unknown_embeddings = (
        infer_logits_embeddings(
            model, X_unknown, batch_size=batch_size, device=device
        )
    )
    del X_unknown, unknown
    unknown_distances, _ = support_decisions(
        unknown_embeddings,
        unknown_predictions,
        centers,
        class_radii[quantiles[0]],
    )
    unknown_nearest = nearest_center_labels(unknown_embeddings, centers)
    unknown_adaptive, unknown_global = _accepted_masks(
        unknown_distances,
        unknown_predictions,
        class_radii=class_radii,
        global_radii=global_radii,
    )
    del unknown_embeddings

    results = {
        "class_adaptive": _method_metrics(
            known_truth=y_test,
            known_predictions=known_predictions,
            known_masks=known_adaptive,
            unknown_predictions=unknown_predictions,
            unknown_confidence=unknown_confidence,
            unknown_nearest=unknown_nearest,
            unknown_masks=unknown_adaptive,
            class_names=class_names,
        ),
        "global": _method_metrics(
            known_truth=y_test,
            known_predictions=known_predictions,
            known_masks=known_global,
            unknown_predictions=unknown_predictions,
            unknown_confidence=unknown_confidence,
            unknown_nearest=unknown_nearest,
            unknown_masks=unknown_global,
            class_names=class_names,
        ),
    }
    primary = _working_point_key(float(support["primary_working_point"]))
    adaptive_primary = {
        **results["class_adaptive"][primary]["known"],
        **results["class_adaptive"][primary]["unknown"],
    }
    global_primary = {
        **results["global"][primary]["known"],
        **results["global"][primary]["unknown"],
    }
    verdict = gate2_verdict(adaptive_primary, global_primary)
    elapsed = time.perf_counter() - started
    properties = torch.cuda.get_device_properties(0)
    fingerprint = {"config_sha256": _sha256(config_path)}
    for name in [
        "cache_file",
        "preprocessor",
        "gpu_c4_metrics",
        "gpu_c4_state_dict",
    ]:
        fingerprint[f"{name}_sha256"] = checked[f"{name}_sha256"]
    report: dict[str, Any] = {
        "experiment": config["experiment"],
        "run_status": "COMPLETE",
        "gate2_status": verdict,
        "training_performed": False,
        "outer_unknown_used_for_calibration": False,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": config["protocol"],
        "input_fingerprint": fingerprint,
        "data": {**FROZEN_COUNTS, "class_names": class_names},
        "support_domain": config["support_domain"],
        "gate2_rule": {
            "primary_working_point": float(support["primary_working_point"]),
            "minimum_known_retention_rate": 0.95,
            "maximum_normal_false_rejection_rate": 0.03,
            "requires_adaptive_urr_above_global": True,
            "conditional_absolute_tolerance": 0.005,
        },
        "radii": {
            "class_adaptive": {
                _working_point_key(point): values.tolist()
                for point, values in class_radii.items()
            },
            "global": {
                _working_point_key(point): float(value)
                for point, value in global_radii.items()
            },
        },
        "results": results,
        "runtime": {
            "seconds": elapsed,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
            "device_name": checked["device_name"],
            "device_total_memory_bytes": int(properties.total_memory),
        },
    }

    output_root = Path(config["outputs"]["root"])
    artifacts = output_root / "artifacts"
    _atomic_json(artifacts / "gpu_c5_metrics.json", report)
    artifacts.mkdir(parents=True, exist_ok=True)
    _write_markdown(report, artifacts / "gpu_c5_report.md")
    _atomic_npz(
        artifacts / "gpu_c5_support_domain.npz",
        centers=centers,
        working_points=np.asarray(quantiles, dtype=np.float32),
        class_radii=np.stack([class_radii[point] for point in quantiles]),
        global_radii=np.asarray(
            [global_radii[point] for point in quantiles], dtype=np.float32
        ),
    )
    decision_arrays: dict[str, np.ndarray] = {
        "known_sample_ids": known_ids,
        "known_true_labels": y_test,
        "known_predictions": known_predictions,
        "known_nearest_labels": known_nearest,
        "known_predicted_center_distances": known_distances,
        "known_max_softmax": known_confidence,
        "unknown_sample_ids": unknown_ids,
        "unknown_predictions": unknown_predictions,
        "unknown_nearest_labels": unknown_nearest,
        "unknown_predicted_center_distances": unknown_distances,
        "unknown_max_softmax": unknown_confidence,
    }
    for point in quantiles:
        suffix = str(int(round(point * 100)))
        decision_arrays[f"known_adaptive_q{suffix}"] = known_adaptive[point]
        decision_arrays[f"known_global_q{suffix}"] = known_global[point]
        decision_arrays[f"unknown_adaptive_q{suffix}"] = unknown_adaptive[point]
        decision_arrays[f"unknown_global_q{suffix}"] = unknown_global[point]
    _atomic_npz(artifacts / "gpu_c5_decisions.npz", **decision_arrays)
    (artifacts / "run.log").write_text(
        "\n".join([*logs, f"gate2_status: {verdict}"]) + "\n",
        encoding="utf-8",
    )
    print("GPU_C5_RUN_STATUS=COMPLETE", flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.preflight_only:
        preflight(args.config)
        print("GPU_C5_PREFLIGHT_STATUS=PASS", flush=True)
        return 0
    run(args.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
