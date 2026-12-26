"""Prepare E0 on CPU. Run from the paper repository root."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
from itertools import combinations
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from common.checksums import sha256
from .processing import KNOWN, RATIOS, fit, split_groups, transform
from .source import (BEHAVIOR, COLUMNS, EXTRA, FAMILIES, FEATURES, INPUT_COLUMNS, LABELS, Dataset,
                     fingerprints, load, write_json)

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CSV = Path("/data/zr/paper/data/cicids2017_85/csv")
SEEDS = (42, 17, 2026)
SLUGS = {name.lower().replace(" ", "_"): name for name in FAMILIES[1:]}


def normalized(text):
    return text.lower().replace("-", "_").replace(" ", "_")


def inventory(path):
    return {p.name: sha256(p) for p in sorted(path.iterdir())
            if p.is_file() and p.name != "complete.json"}


def finish(path, key):
    write_json(path / "complete.json", {"key": key, "sha256": inventory(path)})


def check(path, key):
    marker = path / "complete.json"
    if not marker.is_file():
        raise ValueError(f"Incomplete output: {path}. Inspect it or use a new --output.")
    saved = json.loads(marker.read_text(encoding="utf-8"))
    if saved["key"] != key or saved["sha256"] != inventory(path):
        raise ValueError(f"Input, program or output mismatch at {path}. Use a new --output.")


def prepare_source(directory, dest):
    # Regenerate the in-memory arrays once per invocation, including resume.
    with TemporaryDirectory(dir=dest, prefix=".source-") as scratch:
        stage = Path(scratch)
        ds = load(directory, stage)
        inputs = {item["file"]: item["sha256"] for item in ds.audit["files"]}
        program = {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
        signature = dict(inputs=inputs, code=program, numpy=np.__version__, pandas=pd.__version__,
                         python=platform.python_version())
        key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
        path = dest / "source"
        if path.exists():
            check(path, key)
        else:
            write_json(stage / "provenance.json", signature)
            write_json(stage / "feature_names.json", FEATURES)
            write_json(stage / "label_mapping.json", dict(
                subtypes=list(LABELS), family_by_subtype={k: v[0] for k, v in LABELS.items()},
                family_order=FAMILIES, extra=EXTRA))
            finish(stage, key)
            stage.rename(path)
    print(f"Source OK: {ds.audit['rows']:,} rows; empty={ds.audit['empty']:,}; "
          f"unrecognized protocol={ds.audit['numeric']['6']['missing_after']}", flush=True)
    return ds, key


def make_splits(ds, holdout, seed):
    omitted = FAMILIES.index(holdout)
    classes = [name for name in FAMILIES if name != holdout]
    known = np.flatnonzero((ds.family < len(FAMILIES)) & (ds.family != omitted))
    y = np.full(len(ds.family), -1, dtype=np.int8)
    for idx, name in enumerate(classes):
        y[ds.family == FAMILIES.index(name)] = idx
    assignment, summary = split_groups(ds.groups[known], y[known], seed)
    summary["raw_duplicate_rows"] = len(known) - pd.Series(ds.raw_rows[known]).nunique()
    partitions = {name: known[assignment == i] for i, name in enumerate(KNOWN)}
    partitions["unknown_test"] = np.flatnonzero(ds.family == omitted)
    partitions["extra_test"] = np.flatnonzero(ds.family >= len(FAMILIES))
    if sum(map(len, partitions.values())) != len(ds.family):
        raise RuntimeError("Incomplete partition")
    return partitions, classes, y, summary


def export_split(path, name, idx, ds, y, params, projected, splits):
    x = np.empty((len(idx), len(FEATURES)), dtype="<f4")
    missing = np.zeros(len(INPUT_COLUMNS), dtype=np.int64)
    for start in range(0, len(idx), 50000):
        subset = idx[start:start+50000]
        raw = ds.values[subset]
        missing += np.isnan(raw).sum(axis=0)
        z = transform(raw, params)
        if start == 0 and not np.array_equal(z[:1], transform(raw[:1], params)):
            raise RuntimeError("Single-record and batch transforms disagree")
        x[start:start+len(z)] = z
        projected[subset] = fingerprints(z)
    arrays = dict(X=x, y=y[idx], file_id=ds.source[idx], source_row=ds.row[idx],
                  subtype_id=ds.subtype[idx], group=ds.groups[idx].view("V16"),
                  transformed_group=projected[idx].view("V16"))
    # Keep the original population intact. A transform can collapse distinct
    # inputs (e.g. default imputation, a zeroed column or float32 rounding).
    collisions = {}
    if name != "train":
        for flag, values in (("overlap_train", ds.groups), ("overlap_train_after", projected)):
            mask = pd.Series(values[idx]).isin(values[splits["train"]]).to_numpy()
            arrays[flag] = mask
            collisions[flag] = {k: int(n) for k, n in zip(FAMILIES + EXTRA,
                np.bincount(ds.family[idx[mask]], minlength=len(FAMILIES + EXTRA))) if n}
    if name == "known_test":
        arrays["overlap_validation_after"] = pd.Series(projected[idx]).isin(
            projected[splits["validation"]]).to_numpy()
    np.savez(path / (name + ".npz"), **arrays)
    return dict(rows=len(idx), families={k: int(n) for k, n in zip(FAMILIES + EXTRA,
                np.bincount(ds.family[idx], minlength=len(FAMILIES + EXTRA))) if n},
                missing_inputs=dict(zip((COLUMNS[i-1] for i in INPUT_COLUMNS), missing.tolist())),
                overlap_by_family=collisions)


def group_audit(ds, projected, splits):
    result = {}
    for field, values in dict(before=ds.groups, after=projected, **ds.meta).items():
        unique = {name: pd.unique(values[idx]) for name, idx in splits.items()}
        for a, b in combinations(KNOWN, 2):
            overlap = int(pd.Series(unique[b]).isin(unique[a]).sum())
            result.setdefault(f"{a}/{b}", {})[field] = overlap
            if field == "before" and overlap:
                raise RuntimeError("Cleaned duplicate group crossed a known split")
    return result


def run_fold(ds: Dataset, path: Path, holdout: str, seed: int, key: str):
    path.mkdir(parents=True, exist_ok=True)
    splits, classes, y, summary = make_splits(ds, holdout, seed)
    print(f"  Groups: {summary}", flush=True)
    params = fit(ds.values, splits["train"])
    write_json(path / "preprocessor.json", params)
    write_json(path / "feature_names.json", FEATURES)
    write_json(path / "label_mapping.json", dict(known=classes, unknown=-1,
               holdout=holdout, subtypes=list(LABELS), extra=EXTRA))
    projected = np.empty(len(y), dtype="S16")
    details = {}
    for name, idx in splits.items():
        print(f"  {name}: {len(idx):,}", flush=True)
        details[name] = export_split(path, name, idx, ds, y, params, projected, splits)
    overlaps = group_audit(ds, projected, splits)
    table = ["# E0 数据验收", "", f"留出 {holdout}，seed {seed}，输入 {len(FEATURES)} 维。", "",
             "目的端口和五个派生字段均已保留。按 66 个清洗字段重新分组，协议编码为三列。", "",
             "| 集合 | 类别 | 样本数 | 独立输入组 | 实际比例 | 偏差（百分点） |",
             "|---|---|---:|---:|---:|---:|"]
    for i, label in enumerate(classes):
        total = int((y == i).sum())
        for name, target in zip(KNOWN, RATIOS):
            idx = splits[name]
            members = idx[y[idx] == i]
            n = len(members)
            entry = dict(rows=n, groups=len(pd.unique(ds.groups[members])),
                         ratio=n/total, deviation_pp=float(100*(n/total-target)))
            details[name].setdefault("strata", {})[label] = entry
            table.append(f"| {name} | {label} | {n} | {entry['groups']} | "
                         f"{n/total:.2%} | {entry['deviation_pp']:+.2f} |")
    table += ["", "已知集合间共享的不同取值或输入组数。预处理前的输入组必须互斥。", "",
              "| 集合对 | 原输入 | 变换后 | Flow ID | 源 IP | 目标 IP | 日期 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for pair, item in overlaps.items():
        table.append("| " + pair + " | " + " | ".join(map(str, item.values())) + " |")
    table += ["", "### 与训练集重合的记录数", "",
              "保留全量划分。下表统计行数，与上面的组数不同。变换后重合的样本可用 "
              "overlap_train_after 单独筛查，建议同时报告去重合子集上的效果。", "",
              "| 集合 | 家族 | 原输入重合 | 变换后重合 | 变换后不重合 |",
              "|---|---|---:|---:|---:|"]
    for name in ("validation", "known_test", "unknown_test", "extra_test"):
        masks = details[name]["overlap_by_family"]
        for family, count in details[name]["families"].items():
            before = masks["overlap_train"].get(family, 0)
            after = masks["overlap_train_after"].get(family, 0)
            table.append(f"| {name} | {family} | {before} | {after} | {count-after} |")
    table += ["", f"未知测试 {len(splits['unknown_test'])} 条，补充测试 "
              f"{len(splits['extra_test'])} 条。未知重叠统计仅用于锁定模型后的分析。",
              "", "各列缺失计数、标签冲突组和样本划分详见 split_manifest.json。"]
    (path / "data_audit_report.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    write_json(path / "split_manifest.json", dict(
        holdout=holdout, seed=seed, source_key=key, feature_count=len(FEATURES),
        files=[v["file"] for v in ds.audit["files"]], behavior_columns=BEHAVIOR,
        input_columns=INPUT_COLUMNS,
        groups=summary, shared_unique_values=overlaps, splits=details))
    finish(path, f"{key}:{holdout}:{seed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv-dir", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--output", type=Path, default=ROOT / "data/research_1/e0_85_68d")
    parser.add_argument("--family", type=normalized, choices=SLUGS, default="dos")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=42)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--all", action="store_true", help="All six holdouts x three seeds")
    mode.add_argument("--audit-only", action="store_true", help="Validate CSVs and metadata only")
    args = parser.parse_args()
    if args.all and (args.family != "dos" or args.seed != 42):
        parser.error("Use --all without a single fold selection")
    os.umask(0o077)
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    ds, key = prepare_source(args.csv_dir, dest)
    print(f"Output: {dest}", flush=True)
    if args.audit_only:
        return
    for seed in SEEDS if args.all else [args.seed]:
        for slug in SLUGS if args.all else [args.family]:
            holdout = SLUGS[slug]
            path = dest / slug / f"seed_{seed}"
            if path.exists():
                check(path, f"{key}:{holdout}:{seed}")
                print(f"Verified, skipping {path}", flush=True)
                continue
            path.parent.mkdir(exist_ok=True)
            with TemporaryDirectory(dir=path.parent, prefix=".work-") as scratch:
                print(f"Preparing {path}", flush=True)
                run_fold(ds, Path(scratch), holdout, seed, key)
                Path(scratch).rename(path)
            print(f"Complete {path}", flush=True)
