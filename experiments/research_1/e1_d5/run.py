"""Compare seven sampling budgets using only training and known validation data."""
import argparse
import os
from pathlib import Path

import numpy as np
import torch

from common.checksums import sha256
from ..e1 import training as t
from ..e1.metrics import N, calibrate
from ..e1.run import configuration
from ..e1.storage import Fold, read, stage, table, write
from ..e1_d2.diagnostics import measure
from ..e1_d2.run import C4, DATA, FOLD, ROOT, load_inputs
from ..e1_d4.run import OUTPUT as D4, inputs_for_training, verify_baseline
from .training import ARMS, draw, fit, make_plan

OUTPUT = ROOT/"outputs/research_1/e1_d5_68d"/FOLD


def endpoints(c4, s2, cfg):
    original = verify_baseline(c4, cfg)
    marker = read(s2/"complete.json")
    key = marker["key"]
    if (key["arm"] != "S2" or key["c4"] != sha256(c4/"complete.json")
            or key["weights"] != original["weights"]
            or any(key[k] != cfg[k] for k in ("e0", "seed", "epochs", "batch", "patience",
                                               "lr", "decay", "alpha", "beta", "temperature", "views"))):
        raise ValueError("Expected D4 S2 trained with this E0 and E1 C4 protocol")
    for name in ("best.pt", "results.json", "train_predictions.npz", "validation_predictions.npz"):
        if sha256(s2/name) != marker["files"][name]:
            raise ValueError(f"S2 checksum mismatch: {name}")
    return {"A0": (c4, original), "A6": (s2, read(s2/"results.json")["best"])}


def restore(endpoint, data, device, arm):
    folder, _ = endpoint
    model = t.BaselineMLP(68, N).to(device)
    model.load_state_dict(torch.load(folder/"best.pt", map_location=device, weights_only=True))
    for split, batch in data.items():
        expected = batch["C4"]
        if arm == "A6":
            with np.load(folder/(split+"_predictions.npz"), allow_pickle=False) as saved:
                for field in ("file_id", "source_row", "y"):
                    if not np.array_equal(saved[field], batch[field]):
                        raise ValueError(f"S2 {split} {field} mismatch")
                expected = saved["pred"]
        actual = t.infer(model, batch["X"], embeddings=False)["pred"]
        if not np.array_equal(actual, expected):
            raise ValueError(f"{arm} {split}: saved predictions differ from checkpoint")
    return model


def evaluate(path, arm, model, data, best, audit):
    # Re-infer the unresampled datasets, in E0 order, once per original record.
    rows, matrices, embedded = [], [], {}
    for split, batch in data.items():
        features = t.infer(model, batch["X"])
        embedded[split] = dict(y=batch["y"], **features)
        summary, counts = measure(batch["y"], features["pred"], batch["C4"],
                                  batch["masks"], split, arm)
        rows.extend(summary)
        matrices.extend(counts)
        np.savez(path/(split+"_predictions.npz"), pred=features["pred"], y=batch["y"],
                 source_row=batch["source_row"], file_id=batch["file_id"])
    selection, candidates, boundary = calibrate(embedded["train"], embedded["validation"], "B4+K5")
    write(path/"results.json", dict(best=best, audit=audit, metrics=rows, confusion=matrices,
                                   selection=selection, candidates=candidates, boundary=boundary))
    print(f"{arm} B4+K5: {selection['status']} q={selection['q']} {selection['reason']}", flush=True)


def summarize(path, out):
    results = {arm: read(out/arm/"results.json") for arm in ARMS}
    for field in ("metrics", "confusion"):
        table(path/(field+".csv"), [r for item in results.values() for r in item[field]])
    table(path/"sampling_epoch1.csv", [dict(arm=a, **r["audit"]) for a, r in results.items()])
    table(path/"selection.csv", [dict(arm=a, **r["selection"]) for a, r in results.items()])
    table(path/"candidates.csv", [dict(arm=a, **row) for a, r in results.items()
                                  for row in r["candidates"]])
    def pct(x):
        return "—" if x is None else f"{x:.2%}"

    lines = ["# E1-D5 · DoS / seed 42 · 短流 Bot 采样强度", "",
             "A0 复用 C4，A6 复用 D4 的 S2。倍数含原始样本。仅使用已知训练集与验证集。",
             "", "## 验证集分类（拒识前）", "",
             "| 组 | 倍数 | 每轮短流 Bot | 最佳轮 | 短流命中 | 其他 Bot 命中 | Bot 召回 | Bot 精确率 | Bot F1 | Macro-F1 | Normal → Bot | Normal → 任意攻击 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, result in results.items():
        groups = {r["group"]: r for r in result["metrics"] if r["split"] == "validation"}
        r, audit = groups["all"], result["audit"]
        cells = [arm, f"{audit['factor']:.2f}", str(audit["short_bot_draws"]), str(result["best"]["epoch"])]
        for group in ("short", "other"):
            g = groups[group]
            cells.append(f"{g['bot_correct']}/{g['bot_n']} ({pct(g['bot_recall'])})")
        cells.extend(pct(r[k]) for k in ("bot_recall", "bot_precision", "bot_f1", "macro_f1"))
        cells.extend([str(r["normal_to_bot"]), f"{r['normal_as_attack']}/{r['normal_n']}"])
        lines.append("| "+" | ".join(cells)+" |")
    lines += ["", "## B4+K5 已知验证集校准", "",
              "| 组 | 选中 q | 已知保留 | 正常总误报 | Bot 正确接纳 | 最低攻击正确接纳 | 限制类别 | 未通过原因 |",
              "|---|---|---:|---:|---:|---:|---|---|"]
    for arm, result in results.items():
        sel = result["selection"]
        row = next((c for c in result["candidates"] if c["q"] == sel["q"]), {})
        cells = [arm, str(sel["q"] or sel["status"])]
        cells.extend(pct(row.get(k)) for k in ("krr", "far", "car_Bot", "min_car"))
        cells.extend([row.get("limiting_class", "—"), sel["reason"] or "—"])
        lines.append("| "+" | ".join(cells)+" |")
    lines += ["", "仅在各组内部取最小可行 q。未通过时不降低约束。验证结果用于选方案，不能证明未知攻击拒识效果。"]
    (path/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def execute(folder, c4, s2, out, device, check=False):
    fold = Fold(folder)
    cfg = configuration(fold, device)
    saved = endpoints(c4, s2, cfg)
    data = load_inputs(fold, c4)
    labels, weights = inputs_for_training(data, device)
    if not np.allclose(weights.cpu().numpy(), saved["A0"][1]["weights"]):
        raise ValueError("E1 weights mismatch")
    for batch in data.values():
        batch["X"] = torch.as_tensor(batch["X"], device=device)
    models = {arm: restore(item, data, device, arm) for arm, item in saved.items()}
    audits = {}
    for arm in ARMS:
        plan = make_plan(data["train"], arm)
        ids, audit = draw(plan, arm, 1)
        audits[arm] = dict(factor=audit["short_bot_draws"]/len(plan.short_ids), **audit)
        print(f"{arm} short Bot draws={audit['short_bot_draws']}, steps={audit['batches']}", flush=True)
        if check and arm == "A1":
            model = t.BaselineMLP(68, N).to(device)
            idx = torch.as_tensor(ids[:t.BATCH], device=device)
            loss, _, _ = t.batch_loss(model, data["train"]["X"][idx], labels[idx], weights, True)
            loss.backward()
            if not torch.isfinite(loss) or not all(torch.isfinite(p.grad).all() for p in model.parameters()):
                raise FloatingPointError("Nonfinite loss or gradient")
    if check:
        print("Preflight OK. C4 and S2 verified. No test data or output files.")
        return
    here = Path(__file__).resolve().parent
    files = [here/name for name in ("__main__.py", "run.py", "training.py")]
    files += [here.parent/name for name in ("e1_d4/run.py", "e1_d4/sampling.py", "e1_d2/run.py",
                                             "e1_d2/diagnostics.py", "e1_d2/models.py")]
    cfg.update(c4=sha256(c4/"complete.json"), s2=sha256(s2/"complete.json"),
               weights=saved["A0"][1]["weights"], rules=["B4+K5"],
               diagnostic_code={str(f.relative_to(here.parent)): sha256(f) for f in files})

    def run_arm(path, arm):
        if arm in saved:
            model, best = models[arm], saved[arm][1]
        else:
            torch.manual_seed(t.SEED)
            model = t.BaselineMLP(68, N).to(device)
            plan = make_plan(data["train"], arm)
            best = fit(path, arm, plan, model, data, labels, weights)
        evaluate(path, arm, model, data, best, audits[arm])

    keys = {}
    for arm in ("A0", "A6", *ARMS[1:-1]):
        stage(out/arm, dict(**cfg, arm=arm, audit=audits[arm]), lambda path: run_arm(path, arm))
        keys[arm] = sha256(out/arm/"complete.json")
    stage(out/"summary", keys, lambda path: summarize(path, out))
    print("E1-D5 complete:", out/"summary/report.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--c4", type=Path, default=C4)
    parser.add_argument("--s2", type=Path, default=D4/"S2")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check nvidia-smi and your CUDA PyTorch environment.")
    os.umask(0o077)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    execute(args.data, args.c4, args.s2, args.output, torch.device("cuda"), args.check)
