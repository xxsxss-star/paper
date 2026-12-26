"""Run S0 (frozen E1 C4) and S1-S3, without reading either test set."""
import argparse
import copy
import os
from pathlib import Path

import numpy as np
import torch

from common.checksums import sha256
from ..e1 import training as t
from ..e1.metrics import N, classification
from ..e1.run import configuration
from ..e1.storage import Fold, read, stage, table, write
from ..e1_d2.diagnostics import BOT, NORMAL, measure
from ..e1_d2.run import C4, DATA, FOLD, ROOT, load_inputs
from .sampling import ARMS, Schedule

OUTPUT = ROOT/"outputs/research_1/e1_d4_68d"/FOLD


@torch.inference_mode()
def predict(model, x):
    model.eval()
    probs, preds = [], []
    for batch in x.split(8192):
        logits, _ = model(batch)
        preds.append(logits.argmax(1).cpu().numpy().astype(np.int8))
        probs.append(logits.softmax(1).cpu().numpy())
    scores = np.concatenate(probs)
    if not np.isfinite(scores).all():
        raise FloatingPointError("Invalid probabilities")
    return np.concatenate(preds), scores


def inputs_for_training(data, device):
    y = data["train"]["y"]
    counts = np.bincount(y, minlength=N)
    weights = t.class_balanced_weights(counts, beta=t.BETA)
    return (torch.as_tensor(y, device=device, dtype=torch.long),
            torch.as_tensor(weights, device=device, dtype=torch.float32))


def schedule(train):
    return Schedule(train["y"], train["masks"]["short"], t.BATCH, t.SEED)


def fit(path, arm, model, data, labels, weights):
    train, val = data["train"], data["validation"]
    x = train["X"]
    plan = schedule(train)
    optimizer = torch.optim.Adam(model.parameters(), lr=t.LR, weight_decay=t.DECAY)
    history = []
    best = None
    target = val["masks"]["short"] & (val["y"] == BOT)
    for epoch in range(1, t.EPOCHS+1):
        model.train()
        ids = plan.order(arm, epoch)
        audit = plan.audit(ids)
        batches = list(torch.as_tensor(ids, device=x.device).split(t.BATCH))
        if len(batches[-1]) == 1:
            batches[-2:] = [torch.cat(batches[-2:])]
        sums = torch.zeros(3, device=x.device, dtype=torch.float64)
        for idx in batches:
            optimizer.zero_grad(set_to_none=True)
            loss, ce, sup = t.batch_loss(model, x[idx], labels[idx], weights, True)
            loss.backward()
            optimizer.step()
            sums += torch.stack((loss.detach(), ce, sup)) * len(idx)
        total, ce, sup = (sums / len(x)).tolist()
        if not np.isfinite(total):
            raise FloatingPointError(f"{arm} epoch {epoch}: invalid training loss")
        pred, scores = predict(model, val["X"])
        metrics = classification(val["y"], pred)
        score = metrics["macro_f1"]
        hit = int((pred[target] == BOT).sum())
        fp = int(((val["y"] == NORMAL) & (pred == BOT)).sum())
        history.append(dict(epoch=epoch, loss=total, ce=ce, supcon=sup, **audit, **metrics,
                            short_hits=hit, normal_to_bot=fp,
                            short_mean_p_bot=float(scores[target, BOT].mean())))
        print(f"{arm} epoch={epoch} macro_f1={score:.6f} short Bot={hit}/{target.sum()} "
              f"Normal->Bot={fp} empty_batches={audit['empty_batches']}", flush=True)
        if best is None or score > best["macro_f1"]:
            best = dict(epoch=epoch, macro_f1=score)
            state = copy.deepcopy(model.state_dict())
        if epoch - best["epoch"] >= t.PATIENCE:
            break
    model.load_state_dict(state)
    torch.save(state, path/"best.pt")
    table(path/"history.csv", history)
    return best


def evaluate(path, arm, model, data, best):
    rows, matrices, confidence = [], [], []
    for split, batch in data.items():
        pred, scores = predict(model, batch["X"])
        if arm == "S0" and not np.array_equal(pred, batch["C4"]):
            raise ValueError(f"{split}: C4 checkpoint predictions differ from E1. Check environment.")
        y = batch["y"]
        metrics, counts = measure(y, pred, batch["C4"], batch["masks"], split, arm)
        rows.extend(metrics)
        matrices.extend(counts)
        target = batch["masks"]["short"] & (y == BOT)
        confidence.append(dict(model=arm, split=split, n=int(target.sum()),
                               mean_p_bot=float(scores[target, BOT].mean()),
                               mean_p_normal=float(scores[target, NORMAL].mean()),
                               bot_second=int((np.argsort(scores[target], axis=1)[:, -2] == BOT).sum())))
        np.savez(path/(split+"_predictions.npz"), y=y, pred=pred, p_bot=scores[:, BOT],
                 p_normal=scores[:, NORMAL], short=batch["masks"]["short"],
                 source_row=batch["source_row"], file_id=batch["file_id"])
    write(path/"results.json", dict(best=best, metrics=rows, confusion=matrices,
                                   confidence=confidence))


def summarize(path, out):
    results = {arm: read(out/arm/"results.json") for arm in ARMS}
    for key in ("metrics", "confusion", "confidence"):
        table(path/(key+".csv"), [r for item in results.values() for r in item[key]])
    lines = ["# E1-D4 · C4 采样对照 · DoS / seed 42", "",
             "S0 复用原 C4，S1 增加全部 Bot，S2 增加短流 Bot，S3 将同一批短流均匀分到每个批次。",
             "短流为双向各 1 包。按验证集六类 Macro-F1 选轮次，所有指标均在拒识前计算。"]
    def pct(value):
        return f"{value:.2%}" if value is not None else "—"
    for split, title in (("validation", "验证集"), ("train", "原始训练集")):
        lines += ["", "## "+title, "",
                  "| 方案 | 最佳轮 | 短流 Bot 命中 | 其他 Bot 命中 | Bot 召回 | 精确率 | Bot F1 | Macro-F1 | Normal → Bot | Normal → 任意攻击 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for arm, result in results.items():
            groups = {r["group"]: r for r in result["metrics"] if r["split"] == split}
            r = groups["all"]
            cells = [arm, str(result["best"]["epoch"])]
            for key in ("short", "other"):
                g = groups[key]
                cells.append(f"{g['bot_correct']}/{g['bot_n']} ({pct(g['bot_recall'])})")
            cells += [pct(r[k]) for k in ("bot_recall", "bot_precision", "bot_f1", "macro_f1")]
            cells += [str(r["normal_to_bot"]), f"{r['normal_as_attack']}/{r['normal_n']}"]
            lines.append("| "+" | ".join(cells)+" |")
    lines += ["", "## 短流 Bot 在验证集上的平均预测概率", "",
              "| 方案 | Bot | Normal | Bot 排第二的条数 |", "|---|---:|---:|---:|"]
    for arm, result in results.items():
        r = next(c for c in result["confidence"] if c["split"] == "validation")
        lines.append(f"| {arm} | {pct(r['mean_p_bot'])} | {pct(r['mean_p_normal'])} | {r['bot_second']} |")
    lines += ["", "Softmax 概率仅作诊断。Bot 召回率达到 90% 也不能保证后续拒识校准可行。"]
    (path/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def verify_baseline(source, cfg):
    marker = read(source/"complete.json")
    for k in ("seed", "epochs", "patience", "batch", "lr", "decay", "beta", "temperature", "alpha", "views"):
        if marker["key"][k] != cfg[k]:
            raise ValueError(f"C4 protocol mismatch: {k}")
    for file in ("best.pt", "frozen.json"):
        if sha256(source/file) != marker["files"][file]:
            raise ValueError(f"E1 C4 checksum mismatch: {file}")
    return read(source/"frozen.json")["best"]


def execute(folder, source, out, device, check=False):
    fold = Fold(folder)
    cfg = configuration(fold, device)
    best = verify_baseline(source, cfg)
    data = load_inputs(fold, source)
    labels, weights = inputs_for_training(data, device)
    if not np.allclose(weights.cpu().numpy(), best["weights"]):
        raise ValueError("E1 class weights differ")
    for batch in data.values():
        batch["X"] = torch.as_tensor(batch["X"], device=device)
    plan = schedule(data["train"])
    audits = []
    for arm in ARMS:
        ids = plan.order(arm, 1)
        audit = plan.audit(ids)
        audits.append(dict(arm=arm, **audit))
        print(f"{arm} epoch 1: {audit}", flush=True)
    if check:
        model = t.BaselineMLP(68, N).to(device)
        model.load_state_dict(torch.load(source/"best.pt", map_location=device, weights_only=True))
        for name, batch in data.items():
            if not np.array_equal(predict(model, batch["X"])[0], batch["C4"]):
                raise ValueError(f"C4 {name} predictions differ from saved predictions")
        model.train()
        idx = torch.as_tensor(ids[:t.BATCH], device=device)
        loss, _, _ = t.batch_loss(model, data["train"]["X"][idx], labels[idx], weights, True)
        loss.backward()
        if not torch.isfinite(loss) or not all(torch.isfinite(p.grad).all() for p in model.parameters()):
            raise FloatingPointError("Nonfinite loss or gradient")
        print("Preflight OK. No test data or output files.")
        return
    here = Path(__file__).resolve().parent
    files = [here/name for name in ("__main__.py", "run.py", "sampling.py")]
    files += [here.parent/"e1_d2"/name for name in ("diagnostics.py", "run.py", "models.py")]
    cfg.update(c4=sha256(source/"complete.json"), weights=best["weights"],
               sampling_code={str(p.relative_to(here.parent)): sha256(p) for p in files})
    def run_arm(path, arm):
        torch.manual_seed(t.SEED)
        model = t.BaselineMLP(68, N).to(device)
        if arm == "S0":
            model.load_state_dict(torch.load(source/"best.pt", map_location=device, weights_only=True))
            selected = best
        else:
            selected = fit(path, arm, model, data, labels, weights)
        evaluate(path, arm, model, data, selected)
    keys = {}
    for arm in ARMS:
        stage(out/arm, dict(**cfg, arm=arm), lambda path: run_arm(path, arm))
        keys[arm] = sha256(out/arm/"complete.json")
    def finish(path):
        table(path/"sampling_epoch1.csv", audits)
        summarize(path, out)
    stage(out/"summary", keys, finish)
    print("E1-D4 complete:", out/"summary/report.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--c4", type=Path, default=C4)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check nvidia-smi and the CUDA PyTorch build in .venv.")
    os.umask(0o077)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    execute(args.data, args.c4, args.output, torch.device("cuda"), args.check)
