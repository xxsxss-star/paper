"""E6: exam the frozen E5 boundaries on never-used unknown families.

The DoS/42 fold already ships an extra_test split (Infiltration, Heartbleed) that was
excluded from every known split, from calibration and from all earlier evaluations.
E6 re-derives the M0/M2 boundaries on known data only, refuses to proceed unless they
match E5's locked values exactly, and only then scores the exam set. No retraining.
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from common.checksums import sha256
from ..e1 import fixed95 as fixed
from ..e1 import run as e1
from ..e1.metrics import CLASSES, classification, ratio
from ..e1.storage import Fold, read, stage, table, write
from ..e5 import run as e5

C4 = e5.C4
E5 = e5.OUTPUT
OUTPUT = e1.ROOT/"outputs/research_1/e6_extra_68d/dos/seed_42"
METHODS = ("M0", "M2")
TOL = 1e-12


def verified(path, marker):
    """Refuse E5 artefacts that changed after E5 published them."""
    if sha256(path) != read(marker)["files"][path.name]:
        raise ValueError(f"Modified E5 outputs: {path.name}")
    return path


def load_extra(fold):
    """Read extra_test with the fold's own checksums; nothing else touches the exam set."""
    mapping = read(fold.verified("label_mapping.json"))
    names, extra = mapping["subtypes"], mapping["extra"]
    keys = ("X", "y", "file_id", "source_row", "subtype_id", "overlap_train_after")
    with np.load(fold.verified("extra_test.npz"), allow_pickle=False) as batch:
        data = {k: batch[k] for k in keys if k in batch}
    split = fold.manifest["splits"]["extra_test"]
    x, y, sub = data["X"], data["y"], data["subtype_id"]
    n = len(y)
    if (x.shape != (n, 68) or x.dtype != np.float32 or not np.isfinite(x).all()
            or y.dtype.kind != "i" or not (y == -1).all() or not n
            or n != split["rows"]):
        raise ValueError("Malformed E0 extra_test input")
    labels = [names[int(s)] for s in sub]
    if any(name not in extra for name in labels):
        raise ValueError("extra_test contains rows outside the extra families")
    counts = {name: labels.count(name) for name in extra if labels.count(name)}
    if counts != split["families"]:
        raise ValueError(f"extra_test families disagree with manifest: {counts}")
    data["family"] = np.asarray(labels)
    print(f"Verified E0 extra_test: {n:,} x 68, families {counts}", flush=True)
    return data


def check_boundaries(fold, model, device, locked):
    """Rebuild M0/M2 from known splits only and require the exact E5 radii back."""
    train, val = e5.embed(fold, "train", model, device), e5.embed(fold, "validation", model, device)
    groups, counts, errors = e5.train_groups(train)
    if errors:
        raise ValueError("; ".join(errors))
    domains, problems = {}, []
    domains["M0"], err = e5.fit_m0(groups)
    problems.append(err)
    domains["M2"], err = e5.fit_m2(groups, device)
    problems.append(err)
    problems = [p for p in problems if p]
    if problems:
        raise ValueError("; ".join(problems))
    for name in METHODS:
        fresh, saved = e5.calibrate(name, domains[name], val, counts), locked[name]
        same = (fresh["status"] == "fixed" == saved["status"] and fresh["q"] == saved["q"]
                and np.allclose(fresh["radii"], saved["radii"], rtol=0, atol=TOL))
        if not same:
            raise ValueError(f"{name}: E5 boundary does not reproduce, rerun E5 first")
    return domains


def evaluate(path, fold, model, locked, e5out, device):
    if any(locked.get(name, {}).get("status") != "fixed" for name in METHODS):
        raise ValueError("E5 did not lock both M0 and M2")
    domains = check_boundaries(fold, model, device, locked)
    extra = load_extra(fold)
    data = e1.embed(model, torch.as_tensor(extra.pop("X"), device=device), extra)
    for name in METHODS:
        d, radius, score, out = e5.apply_locked(domains[name], locked[name], data)
        data.update({name+"_distance": d, name+"_radius": radius,
                     name+"_score": score, name+"_out": out})
    np.savez(path/"extra_test_decisions.npz", **data)
    with np.load(verified(e5out/"evaluation/known_test_decisions.npz",
                          e5out/"evaluation/complete.json")) as z:
        known = {k: z[k] for k in z.files}
    correct = known["pred"] == known["y"]
    families = list(np.unique(data["family"]))
    rows, dests = [], []
    for name in METHODS:
        for scope in ("combined",)+tuple(families):
            mask = np.ones(len(data["y"]), bool) if scope == "combined" else data["family"] == scope
            out = data[name+"_out"][mask]
            row = dict(method=name, family=scope, n=int(mask.sum()),
                       rejected=int((out == -1).sum()),
                       urr=ratio((out == -1).sum(), mask.sum()),
                       unknown_pass=ratio((out == 0).sum(), mask.sum()),
                       unknown_as_attack=ratio((out > 0).sum(), mask.sum()))
            row.update(fixed.ranking(known[name+"_score"], data[name+"_score"][mask], correct))
            rows.append(row)
            for value in np.unique(out):
                dests.append(dict(method=name, family=scope,
                                  verdict=CLASSES[int(value)] if value >= 0 else "Unknown",
                                  count=int((out == value).sum())))
    write(path/"results.json", dict(rows=rows, dests=dests,
                                    known=classification(known["y"], known["pred"])))
    return dict(rows=rows, dests=dests)


def summarize(path, result, locked):
    rows, dests = result["rows"], result["dests"]
    table(path/"metrics.csv", rows)
    table(path/"destinations.csv", dests)
    fmt = lambda v: "—" if v is None else (f"{v:.6f}" if isinstance(v, float) else str(v))
    q = "，".join(f"{name} q={locked[name]['q']}" for name in METHODS)
    lines = ["# E6 · 冻结边界考试 · Infiltration / Heartbleed", "",
             "E5 锁定 M0 与 M2 后，本实验仅用已知训练/验证数据重建边界，逐值校验与 E5 一致"
             f"（半径差 < {TOL:g}）后才读取 extra_test。边界不做任何调整：{q}。"
             "extra_test 在 E0 阶段即被整体排除，从未参与训练、校准或任何先前评价。", "",
             "| 方法 | 家族 | n | 拒识数 | 拒识率 ↑ | 正常放行 ↓ | 误认攻击 ↓ | AUROC | OSCR |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['method']} | {row['family']} | {row['n']} | {row['rejected']} | "
                     + " | ".join(fmt(row[key]) for key in
                                  ("urr", "unknown_pass", "unknown_as_attack", "auroc", "oscr"))+" |")
    lines += ["", "AUROC/OSCR 的分母为全部已知测试样本与该家族样本的配对。DoS 参照见 E5 "
              "summary/metrics.csv（全量测试，M0 拒识 83.01%，M2 拒识 93.26%）。",
              "两个家族样本量小（E0 导出 36 / 11 条），比例为方向性证据，请结合拒识数阅读。",
              "", "各方法在 extra_test（合并）上的判决去向：", ""]
    for name in METHODS:
        cells = [f"{d['verdict']}: {d['count']}"
                 for d in dests if d["method"] == name and d["family"] == "combined"]
        lines.append(f"- {name}：" + "，".join(cells))
    (path/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def execute(fold, c4, e5out, out, device, check=False):
    cfg = e1.configuration(fold, device)
    model, best = fixed.restore(c4, "C4", cfg, device)
    print(f"Verified {c4/'best.pt'}, epoch {best['epoch']}, {cfg['device']}", flush=True)
    locked = read(verified(e5out/"locked/boundaries.json", e5out/"locked/complete.json"))
    if check:
        check_boundaries(fold, model, device, locked)
        print("Preflight OK. extra_test unopened. No results written.")
        return
    for root in (fold.path, c4, e1.OUTPUT, e5out):
        if out.resolve().is_relative_to(Path(root).resolve()):
            raise ValueError("Use an independent --output outside E0, E1 and E5")
    if out.exists() and any(out.iterdir()) and not (out/"evaluation"/"complete.json").is_file():
        raise ValueError("Unrecognized output directory. Use a new --output.")
    key = dict(e0=fold.identity, c4=sha256(c4/"complete.json"),
               e5=sha256(e5out/"locked/complete.json"),
               e5eval=sha256(e5out/"evaluation"/"complete.json"),
               methods=list(METHODS), code=sha256(Path(__file__)),
               e5code=sha256(Path(e5.__file__)), fixed95=sha256(Path(fixed.__file__)),
               source=cfg["source"],
               **{k: cfg[k] for k in ("python", "torch", "numpy", "cuda", "device")})
    evaluation = out/"evaluation"
    stage(evaluation, key, lambda p: evaluate(p, fold, model, locked, e5out, device))
    stage(out/"summary", sha256(evaluation/"complete.json"),
          lambda p: summarize(p, read(evaluation/"results.json"), locked))
    print("E6 complete:", out/"summary/report.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=e1.DATA)
    parser.add_argument("--c4", type=Path, default=C4)
    parser.add_argument("--e5", type=Path, default=E5)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check nvidia-smi and .venv.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    execute(Fold(args.data), args.c4, args.e5, args.output, torch.device("cuda"), args.check)


if __name__ == "__main__":
    main()
