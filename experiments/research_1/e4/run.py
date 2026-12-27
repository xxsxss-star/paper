"""Diagnose the original C4 known-class geometry, using train and validation only."""
import argparse
from importlib.metadata import version
import os
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from common.checksums import sha256
from ..e1.metrics import CLASSES
from ..e1.run import DATA, OUTPUT as E1, ROOT
from ..e1.storage import Fold, read, stage, table, write
from . import charts
from .geometry import K, Q, SEED, analyze, clustering, kth

C4 = E1/"fit/C4"
OUTPUT = ROOT/"outputs/research_1/e4_known_68d/dos/seed_42"


def load(fold, c4):
    marker = read(c4/"complete.json")
    key = marker["key"]
    if (key["arm"] != "C4" or key["seed"] != SEED or key["e0"] != fold.identity
            or key["classes"] != list(CLASSES) or key["features"] != fold.names):
        raise ValueError("Expected original C4 on this E0 DoS/42 fold")
    batches = []
    for split in ("train", "validation"):
        path = c4/(split+"_features.npz")
        if sha256(path) != marker["files"][path.name]:
            raise ValueError(f"Bad C4 checksum: {path}")
        with np.load(path, allow_pickle=False) as saved, np.load(fold.verified(split+".npz"),
                                                               allow_pickle=False) as original:
            for field in ("file_id", "source_row", "y"):
                if not np.array_equal(saved[field], original[field]):
                    raise ValueError(f"{split}: misaligned {field}")
            batch = {name: saved[name] for name in ("z", "y", "pred", "source_row", "file_id")}
            if split == "validation":
                batch["overlap_train_after"] = original["overlap_train_after"]
        z, y = batch["z"], batch["y"]
        if (z.shape != (len(y), 64) or not np.allclose(np.linalg.norm(z, axis=1), 1, atol=1e-5)
                or not np.array_equal(np.unique(y), np.arange(len(CLASSES)))):
            raise ValueError(f"Invalid {split} embeddings or labels")
        batches.append(batch)
        print(f"Verified C4 {split}: {len(y):,} x 64", flush=True)
    return batches


def diagnose(path, label, train, val, ids, batch, device, seed):
    rng = np.random.default_rng(seed)
    summary, arrays = analyze(train, val, device, rng)
    summary["label"] = label
    clusters = list(clustering(train, val, arrays["center"], rng))
    write(path/"clusters.json", clusters)
    overlap = batch["overlap_train_after"][ids]
    summary["overlap_n"] = int(overlap.sum())
    mask = ~overlap
    summary["no_overlap_local_median"] = float(np.median(arrays["local"][mask])) if mask.any() else None
    write(path/"stats.json", summary)
    np.savez(path/"distances.npz", **arrays, **{k: batch[k][ids] for k in
             ("file_id", "source_row", "pred", "overlap_train_after")})
    charts.distances(path/"geometry.png", label, summary, arrays)
    charts.projection(path/"projection.png", [(label, train, val, arrays["center"])], rng)


def bands(stats, data):
    d, local = data["distance"], data["local"]
    lower = -1
    for p in (95, 96, 97, 98, 99, 100):
        upper = stats[f"validation_p{p}"] if p < 100 else float("inf")
        mask = (d > lower) & (d <= upper)
        values = local[mask]
        row = dict(label=stats["label"], band="<=95" if p == 95 else f"({p-1},{p}]",
                   n=len(values), overlap=int(data["overlap_train_after"][mask].sum()))
        if len(values):
            row.update(median_knn=float(np.median(values)),
                       sparse_fraction=float((values > stats["local_p95"]).mean()))
        yield row
        lower = upper


def summarize(path, out, train, val):
    rows, clusters, groups, distribution = [], [], [], []
    lines = ["# E4 · 原始 C4 已知类结构诊断 · DoS 留出 / seed 42", "",
             "按真实类别统计全部已知验证样本。中心与近邻只用同类训练特征。以下均为 64 维结果。", "",
             "| 类别 | 验证数 | B1 半径 q97 | 中心近邻距离百分位 | 前两主成分解释率 | 域内稀疏数 / 域内 | 域外不稀疏数 / 域外 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for i, label in enumerate(CLASSES):
        folder = out/label.replace(" ", "_")
        s = read(folder/"stats.json")
        rows.append(s)
        clusters.extend(dict(label=label, **r) for r in read(folder/"clusters.json"))
        with np.load(folder/"distances.npz") as data:
            distribution.extend(bands(s, data))
            groups.append((label, train["z"][train["y"] == i], val["z"][val["y"] == i], data["center"]))
        lines.append(f"| {label} | {s['val_n']} | {s['radius97']:.6f} | {s['center_percentile']:.2%} | "
                     f"{s['pc2_total']:.2%} | {s['inside_sparse_n']} / {s['inside_n']} | "
                     f"{s['outside_dense_n']} / {s['outside_n']} |")
    lines += ["", "中心百分位为第 10 近邻距离小于中心对应距离的验证样本比例。越高表示中心周围相对稀疏。"
              "稀疏指第 10 近邻距离超过本类验证集第 95 百分位。域内外按真实类半径划分，不含分类器判定。", "",
              "## 多中心诊断", "", "| 类别 | 中心数 | 验证平均距离 | 相对单中心降幅 | 两次分群一致性 ARI | 最小群占比 |",
              "|---|---:|---:|---:|---:|---:|"]
    for r in clusters:
        cells = [r["label"], str(r["k"])]
        cells.extend("—" if r.get(k) is None else f"{r[k]:.5f}" for k in
                     ("mean_distance", "reduction", "ari", "min_share"))
        lines.append("| "+" | ".join(cells)+" |")
    lines += ["", "## 同距随机方向探测", "", "| 类别 | 配对数 | 真实样本稀疏率 | 探测点稀疏率 |",
              "|---|---:|---:|---:|"]
    for s in rows:
        lines.append(f"| {s['label']} | {s['probes']} | {s['matched_sparse']:.2%} | {s['probe_sparse']:.2%} |")
    lines += ["", "探测点仅反映随机方向的几何覆盖。高维随机方向可能远离真实流量分布，不能据此估计未知误接纳率。"
              "增设中心通常会缩短距离，还要结合分群稳定性和规模判断。"]
    table(path/"geometry.csv", rows)
    table(path/"bands.csv", distribution)
    table(path/"clusters.csv", clusters)
    charts.projection(path/"overview.png", groups, np.random.default_rng(SEED))
    (path/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def execute(fold, c4, out, device, check=False):
    train, val = load(fold, c4)
    if check:
        result = kth(train["z"][:128], val["z"][:16], device)
        if not np.isfinite(result).all():
            raise ValueError("kNN failed")
        print("Preflight OK. No test data accessed.")
        return
    for root in (fold.path, c4, E1):
        if out.resolve().is_relative_to(root.resolve()):
            raise ValueError("Use an independent --output")
    here = Path(__file__).parent
    key = dict(c4=sha256(c4/"complete.json"), e0=fold.identity, seed=SEED, k=K, q=Q,
               device=str(device), code={p.name: sha256(p) for p in here.glob("*.py") if not p.name.startswith("test")},
               packages={p: version(p) for p in ("numpy", "torch", "scikit-learn", "umap-learn", "matplotlib")})
    hashes = {}
    with threadpool_limits(limits=1):
        for i, label in enumerate(CLASSES):
            print("Diagnosing", label, flush=True)
            folder = out/label.replace(" ", "_")
            ids = np.flatnonzero(val["y"] == i)
            stage(folder, dict(key, label=label), lambda p: diagnose(
                p, label, train["z"][train["y"] == i], val["z"][ids], ids, val, device, SEED+i))
            hashes[label] = sha256(folder/"complete.json")
        stage(out/"summary", hashes, lambda p: summarize(p, out, train, val))
    print("E4 complete:", out/"summary/report.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--c4", type=Path, default=C4)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    if not torch.cuda.is_available():
        raise SystemExit("Expected CUDA for exhaustive kNN. Check .venv and nvidia-smi.")
    execute(Fold(args.data), args.c4, args.output, torch.device("cuda"), args.check)
