"""Preflight and run the formal GPU-C4 joint-loss experiment."""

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

from C3.representation import extract_embeddings, representation_metrics
from C4.evaluation import compare_c4_with_baselines
from C4.training import train_joint_balanced_mlp
from common.data import (
    load_preprocessor,
    load_selected_cache,
    transform_with_preprocessor,
)
from common.metrics import classification_metrics
from common.model import BaselineMLP
from common.runtime import cpu_state_dict, require_cuda, validate_cuda_device
from common.training import predict_mlp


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
FROZEN_CLASS_BALANCED = {
    "beta": 0.9999,
    "formula": "effective_number",
    "normalization": "arithmetic_mean_one",
}
FROZEN_LOSS = {
    "class_balanced_ce_weight": 1.0,
    "supcon_weight": 0.1,
    "temperature": 0.07,
    "views": 2,
}
FROZEN_TRAINING = {
    "batch_size": 512,
    "epochs": 20,
    "early_stopping_patience": 3,
    "learning_rate": 0.001,
    "weight_decay": 0.0001,
}
FROZEN_REPRESENTATION = {
    "embedding_dim": 64,
    "silhouette_cap_per_class": 2500,
}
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
    """Reject any deviation from the approved formal GPU-C4 design."""
    if config.get("mode") != "formal_gpu":
        raise ValueError("formal_gpu mode is required")
    for section, expected in [
        ("protocol", FROZEN_PROTOCOL),
        ("device", FROZEN_DEVICE),
        ("class_balanced", FROZEN_CLASS_BALANCED),
        ("loss", FROZEN_LOSS),
        ("training", FROZEN_TRAINING),
        ("representation", FROZEN_REPRESENTATION),
        ("expected", FROZEN_COUNTS),
    ]:
        if config.get(section) != expected:
            raise ValueError(f"formal_gpu requires the frozen {section} settings")
    output = str(config["outputs"]["root"]).replace("\\", "/").lower()
    if "/gpu版本/c4/formal/dos_seed42" not in output:
        raise ValueError(
            "formal GPU C4 outputs must stay under GPU版本/C4/formal/dos_seed42"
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


def _validate_baseline_report(
    report: dict[str, Any],
    *,
    label: str,
    cache_sha256: str,
    preprocessor_sha256: str,
) -> None:
    if report.get("protocol") != FROZEN_PROTOCOL:
        raise ValueError(f"{label} protocol does not match GPU-C4")
    data = report.get("data", {})
    for field, expected in FROZEN_COUNTS.items():
        if data.get(field) != expected:
            raise ValueError(f"{label} {field} does not match GPU-C4")
    fingerprint = report.get("input_fingerprint", report.get("sources", {}))
    if fingerprint.get("cache_sha256") != cache_sha256:
        raise ValueError(f"{label} cache_sha256 does not match GPU-C4")
    if fingerprint.get("preprocessor_sha256") != preprocessor_sha256:
        raise ValueError(f"{label} preprocessor_sha256 does not match GPU-C4")


def preflight(
    config_path: Path,
    *,
    device_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate CUDA and all immutable inputs without creating outputs."""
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
        "gpu_c1_metrics",
        "gpu_c1_state_dict",
        "gpu_c2_metrics",
        "gpu_c2_state_dict",
        "gpu_c3_metrics",
        "gpu_c3_state_dict",
    ]
    for name in names:
        _verify_hash(Path(inputs[name]), inputs[f"{name}_sha256"], name)

    c1 = json.loads(Path(inputs["gpu_c1_metrics"]).read_text(encoding="utf-8"))
    c2 = json.loads(Path(inputs["gpu_c2_metrics"]).read_text(encoding="utf-8"))
    c3 = json.loads(Path(inputs["gpu_c3_metrics"]).read_text(encoding="utf-8"))
    if c1.get("formal_full_data_result") is not True:
        raise ValueError("GPU-C1 must be a formal full-data result")
    if c2.get("run_status") != "COMPLETE":
        raise ValueError("GPU-C2 must be complete")
    if c3.get("run_status") != "COMPLETE":
        raise ValueError("GPU-C3 must be complete")
    for label, report in [("GPU-C1", c1), ("GPU-C2", c2), ("GPU-C3", c3)]:
        _validate_baseline_report(
            report,
            label=label,
            cache_sha256=inputs["cache_file_sha256"],
            preprocessor_sha256=inputs["preprocessor_sha256"],
        )

    result = {
        "status": "PASS",
        "training_performed": False,
        "config_path": str(config_path.resolve()),
        "device_name": str(info["device_name"]),
        "beta": float(config["class_balanced"]["beta"]),
        "supcon_weight": float(config["loss"]["supcon_weight"]),
        "temperature": float(config["loss"]["temperature"]),
    }
    for name in names:
        result[f"{name}_sha256"] = inputs[f"{name}_sha256"]
    return result


def build_flat_summary(
    classification: dict[str, Any],
    representation: dict[str, Any],
) -> dict[str, float]:
    """Join frozen classification and representation summary fields."""
    attacks = ["DDoS", "PortScan", "Brute Force"]
    return {
        "macro_f1": float(classification["macro_f1"]),
        "balanced_accuracy": float(classification["balanced_accuracy"]),
        "attack_average_recall": float(
            np.mean(
                [
                    classification["per_class"][name]["recall"]
                    for name in attacks
                ]
            )
        ),
        "separation_ratio": float(representation["separation_ratio"]),
        "silhouette_score": float(representation["silhouette_score"]),
        "macro_intra_distance": float(
            representation["macro_intra_distance"]
        ),
    }


def _load_and_transform(
    cache_path: Path,
    array_name: str,
    preprocessor: dict[str, Any],
) -> np.ndarray:
    raw = load_selected_cache(cache_path, [array_name])[array_name]
    return transform_with_preprocessor(preprocessor, raw)


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _normal_fpr(metrics: dict[str, Any]) -> float:
    normal_row = metrics["confusion_matrix"][0]
    return float(sum(normal_row[1:]) / max(sum(normal_row), 1))


def _load_model(path: Path, *, device: torch.device) -> BaselineMLP:
    model = BaselineMLP(FROZEN_COUNTS["feature_count"], 4).to(device)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model


def _write_markdown(report: dict[str, Any], path: Path) -> None:
    classification = report["classification_metrics"]
    representations = report["representation_metrics"]
    comparison = report["comparison"]
    lines = [
        "# GPU-C4 类别平衡与监督对比联合实验",
        "",
        "**运行状态：`COMPLETE`；Gate 2状态：`NOT_TESTED`。**",
        "",
        "GPU-C4把GPU-C2的类别平衡交叉熵与GPU-C3的监督对比损失"
        "放入同一次训练，用于检查两个机制能否互补。",
        "",
        "## 已知类别分类结果",
        "",
        "| 模型 | Macro-F1 | Balanced Accuracy | MCC | Normal FPR |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key in ["gpu_c1", "gpu_c2", "gpu_c3", "gpu_c4"]:
        metrics = classification[key]
        lines.append(
            f"| {key.upper().replace('_', '-')} | {metrics['macro_f1']:.6f} | "
            f"{metrics['balanced_accuracy']:.6f} | {metrics['mcc']:.6f} | "
            f"{_normal_fpr(metrics):.4%} |"
        )
    lines.extend(
        [
            "",
            "## 特征空间结果",
            "",
            "| 模型 | 类内距离（越小越好） | 分离比（越大越好） | "
            "Silhouette（越大越好） |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for key in ["gpu_c1", "gpu_c2", "gpu_c3", "gpu_c4"]:
        metrics = representations[key]
        lines.append(
            f"| {key.upper().replace('_', '-')} | "
            f"{metrics['macro_intra_distance']:.6f} | "
            f"{metrics['separation_ratio']:.6f} | "
            f"{metrics['silhouette_score']:.6f} |"
        )
    c4_c2 = comparison["c4_minus_c2"]
    c4_c3 = comparison["c4_minus_c3"]
    lines.extend(
        [
            "",
            "## 两个核心比较",
            "",
            f"- C4-C2 Macro-F1：{c4_c2['macro_f1']:+.6f}；"
            f"分离比：{c4_c2['separation_ratio']:+.6f}。",
            f"- C4-C3 Balanced Accuracy："
            f"{c4_c3['balanced_accuracy']:+.6f}；攻击平均Recall："
            f"{c4_c3['attack_average_recall']:+.6f}。",
            "",
            "本实验没有建立支持域，也没有执行DoS未知攻击拒识。"
            "因此这些结果不能作为Gate 2通过的证据。",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(config_path: Path) -> dict[str, Any]:
    """Run the approved full-data GPU-C4 joint-loss experiment."""
    checked = preflight(config_path)
    config = _load_config(config_path)
    device = require_cuda()
    inputs = config["inputs"]
    cache_path = Path(inputs["cache_file"])
    preprocessor = load_preprocessor(Path(inputs["preprocessor"]))

    print("Loading and transforming frozen training/validation arrays...", flush=True)
    X_train = _load_and_transform(cache_path, "X_train", preprocessor)
    X_validation = _load_and_transform(cache_path, "X_validation", preprocessor)
    arrays = load_selected_cache(
        cache_path,
        ["y_train", "y_validation", "y_test", "class_names"],
    )
    y_train = arrays["y_train"].astype(np.int64, copy=False)
    y_validation = arrays["y_validation"].astype(np.int64, copy=False)
    y_test = arrays["y_test"].astype(np.int64, copy=False)
    class_names = arrays["class_names"].astype(str).tolist()
    if class_names != FROZEN_PROTOCOL["known_families"]:
        raise ValueError(f"cache class order changed: {class_names}")
    expected_shapes = {
        "X_train": (FROZEN_COUNTS["train_rows"], FROZEN_COUNTS["feature_count"]),
        "X_validation": (
            FROZEN_COUNTS["validation_rows"],
            FROZEN_COUNTS["feature_count"],
        ),
    }
    for name, values in [
        ("X_train", X_train),
        ("X_validation", X_validation),
    ]:
        if values.shape != expected_shapes[name]:
            raise ValueError(f"unexpected {name} shape: {values.shape}")
    if len(y_test) != FROZEN_COUNTS["test_rows"]:
        raise ValueError(f"unexpected y_test rows: {len(y_test)}")

    training = config["training"]
    loss = config["loss"]
    print("Training GPU-C4 with class-balanced CE + 0.1 x SupCon...", flush=True)
    torch.cuda.synchronize()
    started = time.perf_counter()
    model, history, weights = train_joint_balanced_mlp(
        X_train,
        y_train,
        X_validation,
        y_validation,
        device=device,
        seed=int(config["protocol"]["seed"]),
        batch_size=int(training["batch_size"]),
        epochs=int(training["epochs"]),
        patience=int(training["early_stopping_patience"]),
        learning_rate=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
        beta=float(config["class_balanced"]["beta"]),
        contrastive_weight=float(loss["supcon_weight"]),
        temperature=float(loss["temperature"]),
    )
    torch.cuda.synchronize()
    training_seconds = time.perf_counter() - started

    validation_predictions = predict_mlp(
        model,
        X_validation,
        batch_size=int(training["batch_size"]),
        device=device,
    )
    validation_metrics = classification_metrics(
        y_validation,
        validation_predictions,
        labels=list(range(len(class_names))),
        class_names=class_names,
    )
    class_counts = np.bincount(y_train, minlength=len(class_names))
    del X_train, X_validation, validation_predictions

    print("Evaluating classification on the frozen known test set...", flush=True)
    X_test = _load_and_transform(cache_path, "X_test", preprocessor)
    if X_test.shape != (
        FROZEN_COUNTS["test_rows"],
        FROZEN_COUNTS["feature_count"],
    ):
        raise ValueError(f"unexpected X_test shape: {X_test.shape}")
    c4_predictions = predict_mlp(
        model,
        X_test,
        batch_size=int(training["batch_size"]),
        device=device,
    )
    c4_classification = classification_metrics(
        y_test,
        c4_predictions,
        labels=list(range(len(class_names))),
        class_names=class_names,
    )
    c1_report = json.loads(
        Path(inputs["gpu_c1_metrics"]).read_text(encoding="utf-8")
    )
    c2_report = json.loads(
        Path(inputs["gpu_c2_metrics"]).read_text(encoding="utf-8")
    )
    c3_report = json.loads(
        Path(inputs["gpu_c3_metrics"]).read_text(encoding="utf-8")
    )
    classifications = {
        "gpu_c1": c1_report["model"]["test_metrics"],
        "gpu_c2": c2_report["gpu_c2_test_metrics"],
        "gpu_c3": c3_report["gpu_c3_test_metrics"],
        "gpu_c4": c4_classification,
    }

    print("Comparing C1-C4 feature distributions...", flush=True)
    baseline_models = {
        key: _load_model(Path(inputs[f"{key}_state_dict"]), device=device)
        for key in ["gpu_c1", "gpu_c2", "gpu_c3"]
    }
    embeddings = {
        key: extract_embeddings(
            baseline_model,
            X_test,
            batch_size=int(training["batch_size"]),
            device=device,
        )
        for key, baseline_model in baseline_models.items()
    }
    embeddings["gpu_c4"] = extract_embeddings(
        model,
        X_test,
        batch_size=int(training["batch_size"]),
        device=device,
    )
    representation_config = config["representation"]
    representations = {
        key: representation_metrics(
            values,
            y_test,
            class_names=class_names,
            silhouette_cap_per_class=int(
                representation_config["silhouette_cap_per_class"]
            ),
            seed=int(config["protocol"]["seed"]),
        )
        for key, values in embeddings.items()
    }
    summaries = {
        key: build_flat_summary(classifications[key], representations[key])
        for key in ["gpu_c1", "gpu_c2", "gpu_c3", "gpu_c4"]
    }
    comparison = compare_c4_with_baselines(
        c1=summaries["gpu_c1"],
        c2=summaries["gpu_c2"],
        c3=summaries["gpu_c3"],
        c4=summaries["gpu_c4"],
    )

    properties = torch.cuda.get_device_properties(0)
    fingerprint = {"config_sha256": _sha256(config_path)}
    for name in [
        "cache_file",
        "preprocessor",
        "gpu_c1_metrics",
        "gpu_c1_state_dict",
        "gpu_c2_metrics",
        "gpu_c2_state_dict",
        "gpu_c3_metrics",
        "gpu_c3_state_dict",
    ]:
        fingerprint[f"{name}_sha256"] = checked[f"{name}_sha256"]
    report: dict[str, Any] = {
        "experiment": config["experiment"],
        "run_status": "COMPLETE",
        "gate2_status": "NOT_TESTED",
        "training_performed": True,
        "unknown_rejection_evaluated": False,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": config["protocol"],
        "input_fingerprint": fingerprint,
        "data": {
            **FROZEN_COUNTS,
            "class_names": class_names,
            "class_counts_train": class_counts.astype(int).tolist(),
        },
        "class_balanced": config["class_balanced"],
        "loss": config["loss"],
        "class_weights": weights.tolist(),
        "model": {
            "name": "class-balanced CE + supervised-contrastive MLP",
            "device": "cuda",
            "device_name": checked["device_name"],
            "mixed_precision": False,
            "runtime_seconds": training_seconds,
            "epochs_ran": len(history),
            "history": history,
            "validation_metrics": validation_metrics,
        },
        "classification_metrics": classifications,
        "representation_metrics": representations,
        "summaries": summaries,
        "comparison": comparison,
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "device_name": checked["device_name"],
            "device_total_memory_bytes": int(properties.total_memory),
        },
    }
    output_root = Path(config["outputs"]["root"])
    artifacts = output_root / "artifacts"
    _atomic_json(artifacts / "gpu_c4_metrics.json", report)
    _write_markdown(report, artifacts / "gpu_c4_report.md")
    torch.save(cpu_state_dict(model), artifacts / "gpu_c4_state_dict.pt")
    print("GPU_C4_RUN_STATUS=COMPLETE", flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.preflight_only:
        preflight(args.config)
        print("GPU_C4_PREFLIGHT_STATUS=PASS", flush=True)
        return 0
    run(args.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
