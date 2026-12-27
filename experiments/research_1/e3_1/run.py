"""E3-1: evaluate every B1/B4 quantile without selecting a working point."""
import argparse
import os
from pathlib import Path

import numpy as np
import torch

from common.checksums import sha256
from ..e1 import fixed95 as fixed
from ..e1 import run as e1
from ..e1.metrics import CLASSES, QS, classification, decide, distance
from ..e1.storage import Fold, read, stage, table, write
from ..e2 import run as e2

OUTPUT = e1.ROOT/"outputs/research_1/e3_1_q95_99_68d/dos/seed_42"
RULES = ("B1", "B4")


def sweep(train, val, rule):
    # Replay E2 once per rule. Keep centers fixed and change only the percentile.
    base = e2.estimate(train, val, rule)
    if base["status"] != "fixed":
        return [dict(base, q=q) for q in QS]
    pred = val["pred"]
    centers = np.asarray(base["centers"])
    predicted_distance = distance(val["z"], centers[pred])
    radii = []
    for i, center in enumerate(centers):
        mask = val["y"] == i
        if e2.RULES[rule][1]:
            mask &= pred == i
        d = distance(val["z"][mask], center)
        radii.append(np.quantile(d, QS, method="higher"))
    grid = np.asarray(radii).T
    if not np.array_equal(grid[QS.index(fixed.Q)], base["radii"]):
        raise ValueError(f"{rule}: inconsistent E2 radii at q={fixed.Q}")
    boundaries = []
    for q, radius in zip(QS, grid):
        out = decide(pred, predicted_distance, radius)
        boundaries.append(dict(base, q=q, radii=radius.tolist(),
                               validation=fixed.acceptance(val["y"], out)))
    return boundaries


def freeze(fold, model, best, device):
    train, val = [e2.embed(fold, split, model, device) for split in ("train", "validation")]
    if classification(val["y"], val["pred"])["macro_f1"] != best["macro_f1"]:
        raise ValueError("Validation Macro-F1 differs from original E1 C4")
    locked = {}
    for rule in RULES:
        for b in sweep(train, val, rule):
            tag = f"{rule}_q{round(100*b['q'])}"
            locked[tag] = dict(b, rule=rule)
            print(f"C4 {tag} {b['status']} {b['reason']}", flush=True)
    return locked


def evaluate(path, fold, model, best, locked, device):
    # E2 uses the mapping key as the per-record array prefix. Keep unique
    # prefixes in NPZ, but store the method and quantile separately in tables.
    e2.evaluate(path, fold, model, best, locked, device)
    result = read(path/"results.json")
    for row in result["rows"]:
        row["rule"] = locked[row["rule"]]["rule"]
    write(path/"results.json", result)


def summarize(path, locked, result):
    rows = result["rows"]
    validation = [dict(rule=b["rule"], q=b["q"], status=b["status"], reason=b["reason"],
                       **b.get("validation", {})) for b in locked.values()]
    support = []
    for q in QS:
        group = {b["rule"]: b for b in locked.values() if b["q"] == q}
        support.extend(e2.diagnostics(group))
    table(path/"support.csv", support)
    table(path/"validation.csv", validation)
    table(path/"classification.csv", result["classifications"])
    table(path/"metrics.csv", rows)
    lines = ["# E3-1 · C4 · DoS / seed 42 · 分位数敏感性", "",
             "B1 使用全部样本，B4 仅使用分类正确的样本估计中心和半径。各组按预测类别判定。"
             "比例用 0 至 1 表示。测试结果仅用于评价，未用于选点。"]
    common = {"已知保留": "krr", "正确接纳": "correct_accept", "正常总误报": "far",
              "Web Attack 正确接纳": "car_Web Attack", "Bot 正确接纳": "car_Bot"}
    test = dict(common, **{"DoS 拒识": "urr", "DoS 误认攻击": "unknown_as_attack",
                           "DoS 正常放行": "unknown_pass", "AUROC": "auroc", "OSCR": "oscr"})
    for title, records, columns in (
        ("已知验证集", validation, common),
        ("全量测试", [r for r in rows if r["subset"] == "all"], test),
        ("排除与训练集变换后重合的样本", [r for r in rows if r["subset"] == "no_train_overlap"], test),
    ):
        lines += ["", "## "+title, "", "| 组 | q | "+" | ".join(columns)+" |",
                  "|---|---:|"+"---:|"*len(columns)]
        for row in records:
            cells = [row["rule"], f"{row['q']:.2f}"]
            cells += ["—" if row.get(k) is None else f"{row[k]:.6f}" for k in columns.values()]
            lines.append("| "+" | ".join(cells)+" |")
    for rule, reason in sorted({(r["rule"], r["reason"]) for r in validation if r["reason"]}):
        lines.append(f"\n{rule} 无法估计，{reason}")
    (path/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def execute(fold, c4, out, device, check=False):
    cfg = e1.configuration(fold, device)
    model, best = fixed.restore(c4, "C4", cfg, device)
    print(f"Verified {c4/'best.pt'}, epoch {best['epoch']}, {cfg['device']}", flush=True)
    if check:
        freeze(fold, model, best, device)
        print("Preflight OK. Test sets unopened. No results written.")
        return
    for root in (fold.path, c4, e1.OUTPUT, fixed.OUTPUT, e2.OUTPUT):
        if out.resolve().is_relative_to(root.resolve()):
            raise ValueError("Use an independent --output outside E0, E1 and E2")
    lock = out/"locked"
    if out.exists() and any(out.iterdir()) and not (lock/"complete.json").is_file():
        raise ValueError("Unrecognized output directory. Use a new --output.")
    key = dict(e0=fold.identity, c4=sha256(c4/"complete.json"), quantiles=list(QS), rules=list(RULES),
               code=sha256(Path(__file__)), e2=sha256(Path(e2.__file__)),
               fixed95=sha256(Path(fixed.__file__)), source=cfg["source"],
               **{k: cfg[k] for k in ("python", "torch", "numpy", "cuda", "device")})
    stage(lock, key, lambda p: write(p/"boundaries.json", freeze(fold, model, best, device)))
    locked = read(lock/"boundaries.json")
    evaluation = out/"evaluation"
    stage(evaluation, sha256(lock/"complete.json"),
          lambda p: evaluate(p, fold, model, best, locked, device))
    stage(out/"summary", sha256(evaluation/"complete.json"),
          lambda p: summarize(p, locked, read(evaluation/"results.json")))
    print("E3-1 complete:", out/"summary/report.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=e1.DATA)
    parser.add_argument("--c4", type=Path, default=e2.C4)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check nvidia-smi and .venv.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    execute(Fold(args.data), args.c4, args.output, torch.device("cuda"), args.check)


if __name__ == "__main__":
    main()
