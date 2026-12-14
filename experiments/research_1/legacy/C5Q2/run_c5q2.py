"""Run GPU-C5Q2 with five-candidate validation-only q selection."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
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
from C5.metrics import known_open_set_metrics
from C5.run_c5 import (
    FROZEN_BASELINES,
    FROZEN_COUNTS,
    FROZEN_DEVICE,
    FROZEN_INFERENCE,
    FROZEN_PROTOCOL,
    _accepted_masks,
    _actual_device_info,
    _atomic_json,
    _atomic_npz,
    _load_model,
    _method_metrics,
    _sha256,
    _verify_hash,
    _working_point_key,
    gate2_verdict,
)
from C5Q2.support_domain import (
    calibrate_class_radii,
    calibrate_global_radii,
    compute_class_centers,
    nearest_center_labels,
    support_decisions,
)
from C5Q2.selection import select_working_point
from common.data import (
    load_preprocessor,
    load_selected_cache,
    transform_with_preprocessor,
)
from common.runtime import require_cuda, validate_cuda_device


FROZEN_SUPPORT_DOMAIN = {
    "distance": "euclidean",
    "center_normalization": "l2",
    "quantile_method": "higher",
    "working_points": [0.95, 0.96, 0.97, 0.98, 0.99],
    "candidate_class": "classifier_argmax",
}
FROZEN_SELECTION = {
    "rule": "minimum_feasible_working_point",
    "minimum_known_retention_rate": 0.95,
    "maximum_normal_false_rejection_rate": 0.03,
}


def _load_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def validate_experiment_config(config: dict[str, Any]) -> None:
    """Reject deviations from the approved C5Q2 q-selection protocol."""
    if config.get("mode") != "formal_gpu":
        raise ValueError("formal_gpu mode is required")
    for section, expected in [
        ("protocol", FROZEN_PROTOCOL),
        ("device", FROZEN_DEVICE),
        ("support_domain", FROZEN_SUPPORT_DOMAIN),
        ("selection", FROZEN_SELECTION),
        ("baselines", FROZEN_BASELINES),
        ("inference", FROZEN_INFERENCE),
        ("expected", FROZEN_COUNTS),
    ]:
        if config.get(section) != expected:
            raise ValueError(f"formal_gpu requires the frozen {section} settings")
    output_parts = tuple(
        part.casefold() for part in Path(config["outputs"]["root"]).parts
    )
    if output_parts[-3:] != ("c5q2", "formal", "dos_seed42"):
        raise ValueError(
            "formal GPU C5Q2 outputs must end with C5Q2/formal/dos_seed42"
        )


def preflight(
    config_path: Path,
    *,
    device_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate CUDA, frozen inputs, protocol, and candidate-selection rules."""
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
        raise ValueError("GPU-C4 protocol does not match GPU-C5Q2")
    data = c4.get("data", {})
    for field, expected in FROZEN_COUNTS.items():
        if data.get(field) != expected:
            raise ValueError(f"GPU-C4 {field} does not match GPU-C5Q2")
    fingerprint = c4.get("input_fingerprint", {})
    for field in ["cache_file_sha256", "preprocessor_sha256"]:
        if fingerprint.get(field) != inputs[field]:
            raise ValueError(f"GPU-C4 {field} does not match GPU-C5Q2")

    result = {
        "status": "PASS",
        "training_performed": False,
        "outer_unknown_used_for_calibration": False,
        "outer_unknown_used_for_selection": False,
        "config_path": str(config_path.resolve()),
        "device_name": str(info["device_name"]),
        "candidate_working_points": config["support_domain"]["working_points"],
        "selection_rule": config["selection"]["rule"],
    }
    for name in names:
        result[f"{name}_sha256"] = inputs[f"{name}_sha256"]
    return result


def _atomic_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    pd.DataFrame(rows).to_csv(temporary, index=False, encoding="utf-8-sig")
    temporary.replace(path)


def _write_markdown(report: dict[str, Any], path: Path) -> None:
    selected = float(report["selection"]["selected_working_point"])
    primary = _working_point_key(selected)
    adaptive = report["results"]["class_adaptive"][primary]
    global_result = report["results"]["global"][primary]
    lines = [
        "# GPU-C5Q2 五候选分位数选择与支持域实验",
        "",
        f"**运行状态：`COMPLETE`；Gate 2：`{report['gate2_status']}`。**",
        "",
        "本实验冻结 C4 模型，用训练集确定类别中心，用已知验证集校准半径并选择 q。",
        "已知测试集和未知 DoS 均在 q 锁定后才读取；未知 DoS 不参与选择。",
        "",
        "## 验证集候选点",
        "",
        "| q | 已知保留率 | Normal 误拒率 | 满足约束 |",
        "| ---: | ---: | ---: | :---: |",
    ]
    for row in report["selection"]["candidates"]:
        lines.append(
            f"| {row['working_point']:.2f} | "
            f"{row['known_retention_rate']:.4%} | "
            f"{row['normal_false_rejection_rate']:.4%} | "
            f"{'是' if row['feasible'] else '否'} |"
        )
    lines.extend(
        [
            "",
            "选择规则：在已知保留率不低于 95%、Normal 误拒率不高于 3% 的候选点中，",
            f"选择最小分位数，因此本次选定 **q={primary}**。",
            "",
            f"## 锁定工作点 q={primary} 的最终测试结果",
            "",
            "| 方法 | 已知保留率 | Normal 误拒率 | DoS 拒识率 | DoS 误接收率 |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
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
    lines.extend(["", f"最终结论：**{report['gate2_status']}**。"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(config_path: Path) -> dict[str, Any]:
    """Run C5Q2 without using test or unknown rows to select q."""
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

    output_root = Path(config["outputs"]["root"])
    artifacts = output_root / "artifacts"
    logs: list[str] = []
    started = time.perf_counter()

    print("[1/5] Building class centers from frozen training embeddings...", flush=True)
    logs.append("training: centers only; no parameter updates")
    train = load_selected_cache(cache_path, ["X_train", "y_train"])
    X_train = transform_with_preprocessor(preprocessor, train["X_train"])
    y_train = train["y_train"].astype(np.int64, copy=False)
    _, _, train_embeddings = infer_logits_embeddings(
        model, X_train, batch_size=batch_size, device=device
    )
    del X_train, train
    centers = compute_class_centers(
        train_embeddings, y_train, num_classes=len(class_names)
    )
    del train_embeddings, y_train

    print("[2/5] Calibrating radii and selecting q on validation only...", flush=True)
    validation = load_selected_cache(
        cache_path, ["X_validation", "y_validation"]
    )
    X_validation = transform_with_preprocessor(
        preprocessor, validation["X_validation"]
    )
    y_validation = validation["y_validation"].astype(np.int64, copy=False)
    validation_predictions, _, validation_embeddings = infer_logits_embeddings(
        model, X_validation, batch_size=batch_size, device=device
    )
    del X_validation, validation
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
    validation_distances, _ = support_decisions(
        validation_embeddings,
        validation_predictions,
        centers,
        class_radii[quantiles[0]],
    )
    validation_adaptive, _ = _accepted_masks(
        validation_distances,
        validation_predictions,
        class_radii=class_radii,
        global_radii=global_radii,
    )
    validation_metrics = {
        point: known_open_set_metrics(
            y_validation,
            validation_predictions,
            validation_adaptive[point],
            class_names=class_names,
        )
        for point in quantiles
    }
    selection_cfg = config["selection"]
    selection = select_working_point(
        validation_metrics,
        minimum_known_retention_rate=float(
            selection_cfg["minimum_known_retention_rate"]
        ),
        maximum_normal_false_rejection_rate=float(
            selection_cfg["maximum_normal_false_rejection_rate"]
        ),
    )
    selection["selected_at_utc"] = datetime.now(timezone.utc).isoformat()
    selection["selection_completed_before_test_and_unknown_load"] = True
    selected = float(selection["selected_working_point"])
    for row in selection["candidates"]:
        logs.append(
            "validation: q={working_point:.2f}; known_retention={known_retention_rate:.6f}; "
            "normal_frr={normal_false_rejection_rate:.6f}; feasible={feasible}".format(
                **row
            )
        )
    logs.append(f"selected_q: {selected:.2f}")
    _atomic_json(artifacts / "gpu_c5q2_q_selection.json", selection)
    _atomic_csv(artifacts / "gpu_c5q2_q_selection.csv", selection["candidates"])
    del (
        validation_embeddings,
        validation_predictions,
        validation_distances,
        validation_adaptive,
        validation_metrics,
        y_validation,
    )

    print(f"[3/5] q={selected:.2f} locked before loading known test...", flush=True)
    logs.append("known test: loaded only after q was locked")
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

    print("[4/5] Loading held-out DoS after q is locked...", flush=True)
    logs.append("unknown DoS: loaded only after q was locked; never used for selection")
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

    print("[5/5] Writing final artifacts...", flush=True)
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
    primary = _working_point_key(selected)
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
        "outer_unknown_used_for_selection": False,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": config["protocol"],
        "input_fingerprint": fingerprint,
        "data": {**FROZEN_COUNTS, "class_names": class_names},
        "support_domain": config["support_domain"],
        "selection": selection,
        "gate2_rule": {
            "selected_working_point": selected,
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

    _atomic_json(artifacts / "gpu_c5q2_metrics.json", report)
    _write_markdown(report, artifacts / "gpu_c5q2_report.md")
    _atomic_npz(
        artifacts / "gpu_c5q2_support_domain.npz",
        centers=centers,
        working_points=np.asarray(quantiles, dtype=np.float32),
        selected_working_point=np.asarray([selected], dtype=np.float32),
        class_radii=np.stack([class_radii[point] for point in quantiles]),
        global_radii=np.asarray(
            [global_radii[point] for point in quantiles], dtype=np.float32
        ),
    )
    decision_arrays: dict[str, np.ndarray] = {
        "selected_working_point": np.asarray([selected], dtype=np.float32),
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
    _atomic_npz(artifacts / "gpu_c5q2_decisions.npz", **decision_arrays)
    (artifacts / "run.log").write_text(
        "\n".join([*logs, f"gate2_status: {verdict}"]) + "\n",
        encoding="utf-8",
    )
    print("GPU_C5Q2_RUN_STATUS=COMPLETE", flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.preflight_only:
        preflight(args.config)
        print("GPU_C5Q2_PREFLIGHT_STATUS=PASS", flush=True)
        return 0
    run(args.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
