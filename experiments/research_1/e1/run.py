"""E1 runner. Finish all four validation-only selections before loading tests."""
import argparse
import os
import platform
from pathlib import Path

import numpy as np
import torch

from common.checksums import sha256
from . import training as t
from .metrics import (CLASSES, N, QS, RULES, calibrate, classification, decide, distance,
                      known_rates, representation, unknown_rates)
from .storage import Fold, read, stage, table, write

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / "data/research_1/e0_85_68d/dos/seed_42"
OUTPUT = ROOT / "outputs/research_1/e1_68d/dos/seed_42"


def configuration(fold, device):
    legacy = HERE.parent/"legacy"
    files = [HERE/name for name in ("__main__.py", "metrics.py", "storage.py", "training.py", "run.py")]
    files += [legacy/name for name in ("C2/weights.py", "C3/losses.py", "common/model.py")]
    return dict(e0=fold.identity, features=fold.names, classes=list(CLASSES),
                source={p.name: sha256(p) for p in files}, python=platform.python_version(),
                torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
                device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
                seed=t.SEED, epochs=t.EPOCHS, patience=t.PATIENCE, batch=t.BATCH, lr=t.LR,
                decay=t.DECAY, beta=t.BETA, temperature=t.TEMP, alpha=t.ALPHA, views=2,
                quantiles=list(QS), rules=list(RULES))


def embed(model, x, data):
    return dict(**t.infer(model, x), **{k: v for k, v in data.items() if k != "X"})


def fit_arm(path, arm, train, val, x, xv):
    model, history, best = t.train(arm, x, train["y"], xv, val["y"])
    table(path/"history.csv", history)
    torch.save(model.state_dict(), path/"best.pt")
    tr, va = embed(model, x, train), embed(model, xv, val)
    for name, data in (("train", tr), ("validation", va)):
        np.savez(path/(name+"_features.npz"), **data)
    selections, candidates, frozen = [], [], {}
    for rule in RULES:
        row, options, boundary = calibrate(tr, va, rule)
        selections.append(row)
        candidates.extend(options)
        if boundary is not None:
            frozen[rule] = boundary
        print(f"{arm} {rule} {row['status']} q={row['q']} {row['reason']}", flush=True)
    table(path/"selection.csv", selections)
    table(path/"candidates.csv", candidates)
    write(path/"frozen.json", dict(best=best, selections=selections, boundaries=frozen))


def test_arm(path, arm, source, inputs, device):
    saved = read(source/"frozen.json")
    model = t.BaselineMLP(68, N).to(device)
    model.load_state_dict(torch.load(source/"best.pt", map_location=device, weights_only=True))
    known, unknown = [embed(model, x, data) for x, data in inputs]
    for rule, params in saved["boundaries"].items():
        tag = rule.replace("+", "_")
        for data in (known, unknown):
            pred = data["pred"]
            d = distance(data["z"], np.asarray(params["centers"])[pred])
            data["distance_"+tag] = d
            data["out_"+tag] = decide(pred, d, params["radii"])
    rows, classifications = [], []
    for subset in ("all", "no_train_overlap"):
        def mask(data):
            return (np.ones(len(data["y"]), dtype=bool) if subset == "all"
                    else ~data["overlap_train_after"])
        km, um = mask(known), mask(unknown)
        y = known["y"][km]
        classifications.append(dict(arm=arm, subset=subset, n=len(y),
                                    best_epoch=saved["best"]["epoch"],
                                    val_macro_f1=saved["best"]["macro_f1"],
                                    **classification(y, known["pred"][km]),
                                    **representation(y, known["z"][km])))
        for sel in saved["selections"]:
            rule = sel["rule"]
            row = dict(arm=arm, subset=subset, **{k: sel[k] for k in ("rule", "q", "status", "reason")})
            if rule in saved["boundaries"]:
                tag = rule.replace("+", "_")
                row.update(known_rates(y, known["out_"+tag][km]))
                row.update(unknown_rates(unknown["out_"+tag][um]))
            rows.append(row)
    for name, data in (("known_test", known), ("unknown_test", unknown)):
        np.savez(path/(name+"_decisions.npz"), **data)
    write(path/"results.json", dict(classifications=classifications, rows=rows))


def report(path, out):
    clf, rows = [], []
    for arm in t.ARMS:
        results = read(out/"evaluation"/arm/"results.json")
        clf.extend(results["classifications"])
        rows.extend(results["rows"])
    table(path/"classification.csv", clf)
    table(path/"metrics.csv", rows)
    lines = ["# E1 · DoS / seed 42 · 68 维", "",
             "已知测试集的分类与表征统计取自拒识前。各类等权计算类内距离。", "",
             "| 模型 | 最佳轮 | 验证 Macro-F1 | 测试 Macro-F1 | 类内距离 | 分离比 |",
             "|---|---:|---:|---:|---:|---:|"]
    def number(value):
        return f"{value:.4f}" if value is not None else "—"

    for r in clf:
        if r["subset"] == "all":
            lines.append(f"| {r['arm']} | {r['best_epoch']} | {r['val_macro_f1']:.4f} | "
                         f"{r['macro_f1']:.4f} | {number(r['macro_intra'])} | "
                         f"{number(r['separation_ratio'])} |")

    def pct(value):
        return f"{value:.2%}" if value is not None else "—"
    for subset, title in (("all", "全量测试"), ("no_train_overlap", "排除变换后与训练集重合的测试样本")):
        lines += ["", "## "+title, "",
                  "| 模型 | 规则 | q | 已知保留 | 正常总误报 | 最低攻击正确接纳 | DoS 拒识 | DoS 误认攻击 | DoS 正常放行 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for r in rows:
            if r["subset"] == subset:
                cells = [r["arm"], r["rule"], str(r["q"] or r["status"])]
                cells += [pct(r.get(k)) for k in ("krr", "far", "min_car", "urr",
                                                   "unknown_as_attack", "unknown_pass")]
                lines.append("| "+" | ".join(cells)+" |")
    lines += ["", "## 校准记录", "", "B4+K5 为主比较，B1+K2 为共同对照。未选出 q 时不计算该规则的测试指标。", ""]
    for r in rows:
        if r["subset"] == "all" and r["reason"]:
            lines.append(f"- {r['arm']} {r['rule']} {r['status']} — {r['reason']}")
    lines += ["", "各类召回、分母和正确接纳率见 classification.csv 与 metrics.csv。"]
    (path/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def execute(fold, out, device, check_only=False, fit_only=False):
    cfg = configuration(fold, device)
    print(f"Device: {cfg['device']}, torch {cfg['torch']}, CUDA {cfg['cuda']}", flush=True)
    train, val = fold.load("train"), fold.load("validation")
    x, xv = [torch.as_tensor(d.pop("X"), device=device) for d in (train, val)]
    if check_only:
        model = t.BaselineMLP(68, N).to(device)
        y = torch.as_tensor(train["y"][:t.BATCH], dtype=torch.long, device=device)
        weights = t.class_balanced_weights(np.bincount(train["y"]), beta=t.BETA)
        w = torch.as_tensor(weights, dtype=torch.float32, device=device)
        loss, _, _ = t.batch_loss(model, x[:t.BATCH], y, w, True)
        loss.backward()
        if not torch.isfinite(loss) or not all(torch.isfinite(p.grad).all() for p in model.parameters()):
            raise FloatingPointError("Nonfinite loss or gradient")
        print("Preflight OK. Test sets unopened. No results written.")
        return
    for arm in t.ARMS:
        stage(out/"fit"/arm, dict(**cfg, arm=arm),
              lambda p: fit_arm(p, arm, train, val, x, xv))
    del train, val, x, xv
    if fit_only:
        return
    inputs = []
    for name in ("known_test", "unknown_test"):
        data = fold.load(name)
        inputs.append((torch.as_tensor(data.pop("X"), device=device), data))
    for arm in t.ARMS:
        source = out/"fit"/arm
        stage(out/"evaluation"/arm, dict(arm=arm, fit=sha256(source/"complete.json")),
              lambda p: test_arm(p, arm, source, inputs, device))
    key = {arm: sha256(out/"evaluation"/arm/"complete.json") for arm in t.ARMS}
    stage(out/"summary", key, lambda p: report(p, out))
    print("E1 complete:", out/"summary/report.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify inputs and run one CUDA backward pass")
    mode.add_argument("--fit-only", action="store_true", help="Stop before reading any test arrays")
    args = parser.parse_args()
    os.umask(0o077)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check nvidia-smi and the CUDA PyTorch build in .venv.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    execute(Fold(args.data), args.output, torch.device("cuda"), args.check, args.fit_only)
