"""E2: vary only the samples used for C4 centers and 95th-percentile radii."""
import argparse
import os
from pathlib import Path

import numpy as np
import torch

from common.checksums import sha256
from ..e1 import fixed95 as fixed
from ..e1 import run as e1
from ..e1.metrics import CLASSES, center_of, classification, distance, representation, unknown_rates
from ..e1.storage import Fold, read, stage, table, write

C4 = e1.OUTPUT/"fit/C4"
OUTPUT = e1.ROOT/"outputs/research_1/e2_q95_68d/dos/seed_42"
# Correct-only filters for (training center, validation radius).
RULES = {"B1": (False, False), "B2": (True, False),
         "B3": (False, True), "B4": (True, True)}


def estimate(train, val, rule):
    centers, radii, counts, errors = [], [], {}, []
    for i, label in enumerate(CLASSES):
        samples = []
        for split, batch, correct_only in zip(("train", "validation"), (train, val), RULES[rule]):
            mask = batch["y"] == i
            counts[f"{split}_total_{label}"] = int(mask.sum())
            if correct_only:
                mask &= batch["pred"] == i
            counts[f"{split}_used_{label}"] = int(mask.sum())
            if not mask.any():
                errors.append(f"{split}/{label}: no eligible samples")
            samples.append(batch["z"][mask])
        tr, va = samples
        if not len(tr) or not len(va):
            continue
        center = center_of(tr)
        if center is None:
            errors.append(f"{label}: no valid center")
            continue
        centers.append(center.tolist())
        radii.append(float(np.quantile(distance(va, center), fixed.Q, method="higher")))
    if errors:
        return dict(status="unavailable", reason="; ".join(errors), counts=counts, q=fixed.Q)
    return dict(status="fixed", reason="", counts=counts, q=fixed.Q, centers=centers, radii=radii)


def embed(fold, split, model, device):
    data = fold.load(split)
    return e1.embed(model, torch.as_tensor(data.pop("X"), device=device), data)


def freeze(fold, model, best, device):
    train = embed(fold, "train", model, device)
    val = embed(fold, "validation", model, device)
    if classification(val["y"], val["pred"])["macro_f1"] != best["macro_f1"]:
        raise ValueError("Validation Macro-F1 differs from original E1 C4")
    locked = {}
    for rule in RULES:
        b = estimate(train, val, rule)
        if b["status"] == "fixed":
            b["validation"] = fixed.acceptance(val["y"], fixed.apply_boundary(val, b)["out"])
        locked[rule] = b
        print(f"C4 {rule} q={fixed.Q} {b['status']} {b['reason']}", flush=True)
    return locked


def evaluate(path, fold, model, best, locked, device):
    known, unknown = [embed(fold, s, model, device) for s in ("known_test", "unknown_test")]
    for split, data in (("known_test", known), ("unknown_test", unknown)):
        for rule, b in locked.items():
            if b["status"] == "fixed":
                data.update({rule+"_"+k: v for k, v in fixed.apply_boundary(data, b).items()})
        np.savez(path/(split+"_decisions.npz"), **data)
    rows, clf = [], []
    for subset in fixed.SUBSETS:
        km, um = (slice(None), slice(None)) if subset == "all" else (
            ~known["overlap_train_after"], ~unknown["overlap_train_after"])
        y, pred = known["y"][km], known["pred"][km]
        clf.append(dict(arm="C4", subset=subset, n=len(y), best_epoch=best["epoch"],
                        val_macro_f1=best["macro_f1"], **classification(y, pred),
                        **representation(y, known["z"][km])))
        for rule, b in locked.items():
            row = dict(arm="C4", subset=subset, rule=rule, q=b["q"],
                       status=b["status"], reason=b["reason"])
            if b["status"] == "fixed":
                row.update(fixed.acceptance(y, known[rule+"_out"][km]))
                row.update(unknown_rates(unknown[rule+"_out"][um]))
                row.update(fixed.ranking(known[rule+"_score"][km], unknown[rule+"_score"][um], pred == y))
            rows.append(row)
    write(path/"results.json", dict(classifications=clf, rows=rows))


def diagnostics(locked):
    baseline = locked["B1"].get("centers")
    for rule, b in locked.items():
        for i, label in enumerate(CLASSES):
            row = dict(rule=rule, label=label, status=b["status"], q=b["q"])
            for split in ("train", "validation"):
                total = b["counts"][f"{split}_total_{label}"]
                used = b["counts"][f"{split}_used_{label}"]
                row.update({split+"_total": total, split+"_used": used, split+"_fraction": used/total})
            if b["status"] == "fixed":
                row["radius"] = b["radii"][i]
                if baseline is not None:
                    row["shift_from_B1"] = float(np.linalg.norm(np.asarray(b["centers"][i])-baseline[i]))
            yield row


def summarize(path, locked, result):
    rows = result["rows"]
    table(path/"metrics.csv", rows)
    table(path/"classification.csv", result["classifications"])
    table(path/"support.csv", list(diagnostics(locked)))
    table(path/"validation.csv", [dict(rule=r, q=b["q"], status=b["status"], reason=b["reason"],
                                       **b.get("validation", {})) for r, b in locked.items()])
    lines = ["# E2 · 原始 C4 · DoS / seed 42 · q = 0.95", "",
             "训练集估计中心，验证集估计半径。全部和正确均按真实类别分组，推理按分类器预测类别判定。"]
    for subset, title in zip(fixed.SUBSETS, ("全量测试", "排除与训练集变换后重合的样本")):
        lines += ["", "## "+title, "",
                  "| 组 | 中心 | 半径 | 已知保留 | 正确接纳 | 正常总误报 | Bot 正确接纳 | DoS 拒识 | DoS 误认攻击 | DoS 正常放行 | AUROC | OSCR |",
                  "|---|---|---|"+"---:|"*9]
        for row in rows:
            if row["subset"] != subset:
                continue
            rule = row["rule"]
            cells = [rule] + ["正确" if flag else "全部" for flag in RULES[rule]]
            for key in ("krr", "correct_accept", "far", "car_Bot", "urr", "unknown_as_attack",
                        "unknown_pass", "auroc", "oscr"):
                cells.append("—" if row.get(key) is None else f"{row[key]:.6f}")
            lines.append("| "+" | ".join(cells)+" |")
    for title, field in (("各类接纳半径", "radii"), ("各类正确接纳率（全量测试）", "car")):
        lines += ["", "## "+title, "", "| 组 | "+" | ".join(CLASSES)+" |",
                  "|---|"+"---:|"*len(CLASSES)]
        for row in rows:
            if row["subset"] != "all" or row["status"] != "fixed":
                continue
            rule = row["rule"]
            values = (locked[rule]["radii"] if field == "radii" else
                      [row["car_"+c] for c in CLASSES])
            lines.append("| "+rule+" | "+" | ".join(f"{v:.6f}" for v in values)+" |")
    for rule, b in locked.items():
        if b["reason"]:
            lines.append(f"\n{rule} 无法估计，{b['reason']}")
    (path/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def execute(fold, c4, out, device, check=False):
    cfg = e1.configuration(fold, device)
    model, best = fixed.restore(c4, "C4", cfg, device)
    print(f"Verified {c4/'best.pt'}, epoch {best['epoch']}, {cfg['device']}", flush=True)
    if check:
        freeze(fold, model, best, device)
        print("Preflight OK. Test sets unopened. No results written.")
        return
    for root in (fold.path, c4, e1.OUTPUT, fixed.OUTPUT):
        if out.resolve().is_relative_to(root.resolve()):
            raise ValueError("Use an independent --output outside E0 and E1")
    lock = out/"locked"
    if out.exists() and any(out.iterdir()) and not (lock/"complete.json").is_file():
        raise ValueError("Unrecognized output directory. Use a new --output.")
    key = dict(e0=fold.identity, c4=sha256(c4/"complete.json"), q=fixed.Q,
               code=sha256(Path(__file__)), fixed95=sha256(Path(fixed.__file__)), source=cfg["source"],
               **{k: cfg[k] for k in ("python", "torch", "numpy", "cuda", "device")})
    stage(lock, key, lambda p: write(p/"boundaries.json", freeze(fold, model, best, device)))
    locked = read(lock/"boundaries.json")
    evaluation = out/"evaluation"
    stage(evaluation, sha256(lock/"complete.json"),
          lambda p: evaluate(p, fold, model, best, locked, device))
    stage(out/"summary", sha256(evaluation/"complete.json"),
          lambda p: summarize(p, locked, read(evaluation/"results.json")))
    print("E2 complete:", out/"summary/report.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=e1.DATA)
    parser.add_argument("--c4", type=Path, default=C4)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check nvidia-smi and .venv.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    execute(Fold(args.data), args.c4, args.output, torch.device("cuda"), args.check)
