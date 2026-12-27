"""Evaluate the original DoS/42 E1 checkpoints with B4 and a fixed 95th percentile."""
import argparse
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from common.checksums import sha256
from . import run as e1
from . import training as t
from .metrics import (CLASSES, N, center_of, classification, decide, distance,
                      known_rates, ratio, representation, unknown_rates)
from .storage import Fold, read, stage, table, write

Q = .95
OUTPUT = e1.ROOT / "outputs/research_1/e1_b4_q95_68d/dos/seed_42"
SUBSETS = ("all", "no_train_overlap")


def restore(folder, arm, cfg, device):
    """Read only the checkpoint and its metadata, never historical decision rules."""
    marker = read(folder/"complete.json")
    key = marker["key"]
    for field in ("e0", "features", "classes", "source", "seed", "epochs", "patience",
                  "batch", "lr", "decay", "beta", "temperature", "alpha", "views"):
        if key.get(field) != cfg[field]:
            raise ValueError(f"{arm}: E1 input or training protocol mismatch: {field}")
    if key.get("arm") != arm:
        raise ValueError(f"Expected original E1 {arm}, got {key.get('arm')}")
    for name in ("best.pt", "frozen.json"):
        if sha256(folder/name) != marker["files"][name]:
            raise ValueError(f"{arm}: checksum mismatch: {name}")
    best = read(folder/"frozen.json")["best"]
    model = t.BaselineMLP(68, N).to(device)
    model.load_state_dict(torch.load(folder/"best.pt", map_location=device, weights_only=True))
    return model, best


def fixed_b4(train, validation):
    """Only correctly classified examples can contribute to a center or radius."""
    counts, errors, centers, radii = {}, [], [], []
    for i, label in enumerate(CLASSES):
        eligible = []
        for name, data in (("train", train), ("validation", validation)):
            mask = data["y"] == i
            counts[f"{name}_total_{label}"] = int(mask.sum())
            mask &= data["pred"] == i
            counts[f"{name}_used_{label}"] = int(mask.sum())
            if not mask.any():
                errors.append(f"{name}/{label}: no correct samples")
            eligible.append(data["z"][mask])
        tr, va = eligible
        if not len(tr) or not len(va):
            continue
        center = center_of(tr)
        if center is None:
            errors.append(f"{label}: no valid center")
            continue
        centers.append(center.tolist())
        radii.append(float(np.quantile(distance(va, center), Q, method="higher")))
    if errors:
        return dict(status="unavailable", reason="; ".join(errors), counts=counts, q=Q)
    return dict(status="fixed", reason="", counts=counts, q=Q, centers=centers, radii=radii)


def apply_boundary(data, boundary):
    pred = data["pred"]
    d = distance(data["z"], np.asarray(boundary["centers"])[pred])
    radius = np.asarray(boundary["radii"])[pred]
    # Signed distance to the predicted class boundary. Works even for zero radii.
    return dict(distance=d, radius=radius, score=d-radius, out=decide(pred, d, boundary["radii"]))


def ranking(known, unknown, correct):
    """Pairwise areas, with half credit for ties and ALL known rows as denominator."""
    if not len(known) or not len(unknown):
        return dict(auroc=None, oscr=None)
    # Each unknown contributes to the area for known rows with smaller scores.
    u = np.sort(unknown)
    left = np.searchsorted(u, known, side="left")
    right = np.searchsorted(u, known, side="right")
    wins = len(u) - (left + right) / 2
    pairs = len(known) * len(u)
    return dict(auroc=float(wins.sum() / pairs), oscr=float(wins[correct].sum() / pairs))


def acceptance(y, out):
    normal = y == 0
    return dict(**known_rates(y, out), car_Normal=ratio((out[normal] == 0).sum(), normal.sum()),
                normal_as_attack=ratio((out[normal] > 0).sum(), normal.sum()))


def freeze(fold, models, best, device):
    train, val = fold.load("train"), fold.load("validation")
    x, xv = [torch.as_tensor(d.pop("X"), device=device) for d in (train, val)]
    locked = {}
    for arm, model in models.items():
        va = e1.embed(model, xv, val)
        if classification(va["y"], va["pred"])["macro_f1"] != best[arm]["macro_f1"]:
            raise ValueError(f"{arm}: validation Macro-F1 differs from the original checkpoint")
        boundary = fixed_b4(e1.embed(model, x, train), va)
        if boundary["status"] == "fixed":
            boundary["validation"] = acceptance(va["y"], apply_boundary(va, boundary)["out"])
        locked[arm] = dict(best=best[arm], **boundary)
        print(f"{arm} B4 q={Q} {boundary['status']} {boundary['reason']}", flush=True)
    return locked


def evaluate(path, arm, model, boundary, inputs):
    known, unknown = [e1.embed(model, x, data) for x, data in inputs]
    available = boundary["status"] == "fixed"
    for name, data in (("known_test", known), ("unknown_test", unknown)):
        if available:
            data.update(apply_boundary(data, boundary))
        np.savez(path/(name+"_decisions.npz"), **data)
    clf, rows = [], []
    for subset in SUBSETS:
        km, um = (slice(None), slice(None)) if subset == "all" else (
            ~known["overlap_train_after"], ~unknown["overlap_train_after"])
        y, pred = known["y"][km], known["pred"][km]
        clf.append(dict(arm=arm, subset=subset, n=len(y), best_epoch=boundary["best"]["epoch"],
                        val_macro_f1=boundary["best"]["macro_f1"], **classification(y, pred),
                        **representation(y, known["z"][km])))
        row = dict(arm=arm, subset=subset, rule="B4", q=Q,
                   status=boundary["status"], reason=boundary["reason"])
        if available:
            row.update(acceptance(y, known["out"][km]))
            row.update(unknown_rates(unknown["out"][um]))
            row.update(ranking(known["score"][km], unknown["score"][um], pred == y))
        rows.append(row)
    write(path/"results.json", dict(classifications=clf, rows=rows))


def summarize(path, out, locked):
    validation, clf, rows = [], [], []
    for arm, boundary in locked.items():
        result = read(out/"evaluation"/arm/"results.json")
        clf.extend(result["classifications"])
        rows.extend(result["rows"])
        validation.append(dict(arm=arm, rule="B4", q=Q, status=boundary["status"],
                               reason=boundary["reason"], **boundary["counts"],
                               **{"radius_"+c: r for c, r in zip(CLASSES, boundary.get("radii", []))},
                               **boundary.get("validation", {})))
    table(path/"validation.csv", validation)
    table(path/"classification.csv", clf)
    table(path/"metrics.csv", rows)
    lines = ["# E1 · DoS / seed 42 · B4 · q = 0.95", "",
             "原始 C1–C4，按分类器预测类别检查半径。异常分数为预测类距离减去该类半径，越大越异常。", ""]

    def section(title, records, columns):
        lines.extend(["## "+title, "", "| 模型 | "+" | ".join(columns)+" |",
                      "|---|"+"---:|"*len(columns)])
        for row in records:
            values = [row.get(key) for key in columns.values()]
            cells = ["—" if v is None else f"{v:.6f}" for v in values]
            lines.append("| "+row["arm"]+" | "+" | ".join(cells)+" |")
        lines.append("")

    full = [r for r in clf if r["subset"] == "all"]
    section("闭集分类与表征（全量已知测试）", full,
            {"准确率": "accuracy", "Macro-F1": "macro_f1", "类内距离": "macro_intra",
             "类间距离": "mean_inter", "分离比": "separation_ratio"})
    section("各类召回率（拒识前）", full, {c: "recall_"+c for c in CLASSES})
    section("各类正确接纳率（全量已知测试）", [r for r in rows if r["subset"] == "all"],
            {c: "car_"+c for c in CLASSES})
    for subset, title in zip(SUBSETS, ("全量测试", "排除与训练集变换后重合的样本")):
        section(title, [r for r in rows if r["subset"] == subset],
                {"已知保留": "krr", "正确接纳": "correct_accept", "正常总误报": "far",
                 "DoS 拒识": "urr", "DoS 误认攻击": "unknown_as_attack",
                 "DoS 正常放行": "unknown_pass", "AUROC": "auroc", "OSCR": "oscr"})
    for row in validation:
        if row["reason"]:
            lines.append(f"- {row['arm']} 无法估计 B4，保留闭集结果。{row['reason']}")
    (path/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def execute(fold, fit, out, device, check=False):
    cfg = e1.configuration(fold, device)
    print(f"Device: {cfg['device']}, torch {cfg['torch']}, CUDA {cfg['cuda']}", flush=True)
    if not check:
        for root in (fold.path.resolve(), fit.resolve(), e1.OUTPUT.resolve()):
            if root == out.resolve() or root in out.resolve().parents:
                raise ValueError("Use an independent --output outside E0 and the original E1 run")
        if out.exists() and any(out.iterdir()) and not (out/"locked/complete.json").is_file():
            raise ValueError("Unrecognized output directory. Use a new --output.")
    models, best, sources = {}, {}, {}
    for arm in t.ARMS:
        folder = fit/arm
        sources[arm] = sha256(folder/"complete.json")
        models[arm], best[arm] = restore(folder, arm, cfg, device)
        print(f"Verified {arm} {folder/'best.pt'} (epoch {best[arm]['epoch']})", flush=True)
    if check:
        freeze(fold, models, best, device)
        print("Preflight OK. Test sets unopened. No results written.")
        return
    key = dict(e0=fold.identity, checkpoints=sources, rule="B4", q=Q,
               code=sha256(Path(__file__)), source=cfg["source"],
               **{k: cfg[k] for k in ("python", "torch", "numpy", "cuda", "device")})
    lock = out/"locked"
    stage(lock, key, lambda p: write(p/"boundaries.json", freeze(fold, models, best, device)))
    locked = read(lock/"boundaries.json")
    inputs = []
    for name in ("known_test", "unknown_test"):
        batch = fold.load(name)
        inputs.append((torch.as_tensor(batch.pop("X"), device=device), batch))
    results = {}
    for arm, model in models.items():
        path = out/"evaluation"/arm
        stage(path, dict(arm=arm, locked=sha256(lock/"complete.json")),
              lambda p: evaluate(p, arm, model, locked[arm], inputs))
        results[arm] = sha256(path/"complete.json")
    stage(out/"summary", results, lambda p: summarize(p, out, locked))
    print("E1 fixed95 complete:", out/"summary/report.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=e1.DATA)
    parser.add_argument("--fit", type=Path, default=e1.OUTPUT/"fit",
                        help="Original E1 fit directory containing C1 through C4")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--check", action="store_true", help="Check weights and B4 without test access")
    args = parser.parse_args()
    os.umask(0o077)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check nvidia-smi and the CUDA PyTorch build in .venv.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    execute(Fold(args.data), args.fit, args.output, torch.device("cuda"), args.check)


if __name__ == "__main__":
    main()
