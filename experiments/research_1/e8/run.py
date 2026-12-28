"""E8 family holdout, any split seed. Train C4 from scratch and freeze all comparisons."""
import argparse
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from common.checksums import sha256
from ..e0 import source
from ..e1 import metrics, storage, training
from ..e1 import run as e1
from ..e1.storage import read, stage, table, write
from ..e5 import run as e5
from ..e7 import run as e7
from ..e7_4 import run as fine
from . import fold, protocol as p, regression, report


def fold_paths(seed, slug="portscan"):
    return (e1.ROOT/f"data/research_1/e0_85_68d/{slug}/seed_{seed}",
            e1.ROOT/f"outputs/research_1/e8_68d/{slug}/seed_{seed}")


DATA, OUTPUT = fold_paths(fold.SEED)


def fit(path, train, val, classes, device):
    x, xv = [torch.as_tensor(batch["X"], device=device) for batch in (train, val)]
    model, history, best = training.train("C4", x, train["y"], xv, val["y"])
    # The unchanged E1 trainer computes six numeric recalls but uses DoS-fold names.
    # Map by output index in a fresh dict to avoid overwriting class names in place.
    names = {"recall_"+old: "recall_"+new for old, new in zip(metrics.CLASSES, classes)}
    table(path/"history.csv", [{names.get(k, k): v for k, v in row.items()} for row in history])
    write(path/"best.json", dict(best, classes=list(classes)))
    torch.save(model.state_dict(), path/"best.pt")


def banks(train, model, device, classes):
    z = training.infer(model, torch.as_tensor(train["X"], device=device))["z"]
    groups = {i: z[train["y"] == i] for i in range(len(classes))}
    domain, error = e5.fit_m2(groups, device)
    e7.require(not error, error)
    centers = [metrics.center_of(g) for g in groups.values()]
    e7.require(all(c is not None for c in centers), "Undefined M0 center")
    return z, domain, np.stack(centers)


def distances(path, data, split, model, device, bank):
    z, domain, centers = bank
    batch = e7.forward(data, split, model, device)
    e7.require(np.allclose(np.linalg.norm(batch["z"], axis=1), 1, atol=1e-5), "Invalid embeddings")
    for label, suffix in ([("y", "_true"), ("pred", "")] if split == "validation" else [("pred", "")]):
        print(f"{split} class bank by {label}", flush=True)
        batch["center"+suffix] = metrics.distance(batch["z"], centers[batch[label]])
        batch["local"+suffix] = domain["score"](batch, label)[1]
    print(f"{split} full bank", flush=True)
    batch["all"] = e5.kth(z, batch.pop("z"), device)
    e7.require(all(np.isfinite(v).all() for v in batch.values()), "Nonfinite distance")
    np.savez(path/(split+".npz"), **batch)
    if split == "validation":
        np.save(path/"centers.npy", centers)


def freeze(path, data, model, best, device, bank):
    distances(path, data, "validation", model, device, bank)
    with np.load(path/"validation.npz", allow_pickle=False) as z:
        val = dict(z)
    e7.require(metrics.classification(val["y"], val["pred"])["macro_f1"] == best["macro_f1"],
               "Restored C4 validation score mismatch")
    locked, dense = p.calibrate(val, data.classes)
    write(path/"boundaries.json", dict(locked, classes=list(data.classes)))
    for name, grids in (("main_candidates", locked["grids"]), ("budget_candidates", dense)):
        table(path/(name+".csv"), [p.flat(r, data.classes) for rows in grids.values() for r in rows])
    print("Locked all methods and budgets before test access.", flush=True)


def evaluate(path, out, classes, subtypes=None):
    locked = read(out/"locked/boundaries.json")
    batches = []
    for s in e7.SPLITS:
        with np.load(out/s/(s+".npz"), allow_pickle=False) as z:
            batches.append(dict(z))
    known, unknown = batches
    decisions = [{k: batch[k] for k in ("y", "pred", "file_id", "source_row", "subtype_id",
                                        "overlap_train_after")} for batch in batches]
    results = {}

    def block(choices, prefix, budget=None):
        rows, outputs = [], {}
        for choice in choices:
            row, ko, uo = p.measure(known, unknown, choice, classes)
            rows.append(row)
            if ko is not None:
                m = row["method"]
                outputs[m] = uo
                if subtypes:
                    setting = (f"{budget:.1%}" if budget is not None else
                               row["rule"] if prefix else "main")
                    parts = []
                    for name, index in subtypes.items():
                        part = uo[unknown["subtype_id"] == index]
                        parts.append(dict(
                            setting=setting, method=m, subtype=name, n=len(part), q=row["q"],
                            reject_n=int((part < 0).sum()), pass_n=int((part == 0).sum()),
                            as_attack_n=int((part > 0).sum()), **metrics.unknown_rates(part)))
                    for field in ("unknown_n", "reject_n", "pass_n", "as_attack_n"):
                        e7.require(sum(r[field] for r in parts) == row[field], "Subtype mismatch: "+field)
                    results.setdefault("subtypes", []).extend(parts)
                tag = prefix + m + ("_"+row["rule"] if prefix == "policy_" else "") + "_out"
                for d, arr in zip(decisions, (ko, uo)):
                    d[tag] = arr
        pairs = [] if prefix == "policy_" else list(p.compare(rows, outputs, classes, budget))
        return rows, pairs

    results["metrics"], results["pairs"] = block(locked["main"], "")
    results["calibration"], _ = block(locked["calibration"], "policy_")
    results["budgets"], results["budget_pairs"] = [], []
    for b in fine.BUDGETS:
        choices = [r for r in locked["budgets"] if r["budget"] == b]
        rows, pairs = block(choices, f"budget_{round(b*1000)}_", b)
        results["budgets"].extend(rows)
        results["budget_pairs"].extend(pairs)
    for s, d in zip(e7.SPLITS, decisions):
        np.savez(path/(s+"_decisions.npz"), **d)
    # Sensitivity subset: keep original main thresholds, including AcceptAll.
    clean = [{k: v[~batch["overlap_train_after"]] for k, v in batch.items()} for batch in batches]
    if all(len(d["y"]) for d in clean) and np.any(clean[0]["y"] == 0) and np.any(clean[0]["y"] > 0):
        results["no_train_overlap"] = [p.measure(*clean, r, classes)[0] for r in locked["main"]]
    write(path/"results.json", results)


def execute(data, out, device, check=False, fit_only=False):
    e7.require(len(data.classes) == metrics.N and e5.M == 10, "Expected six classes and k=10")
    e7.require(not out.resolve().is_relative_to(data.path.resolve()), "Use separate output")
    cfg = e1.configuration(data, device)
    cfg.update(classes=list(data.classes), holdout=data.holdout, split_seed=data.seed, arm="C4")
    subtypes = None
    if data.holdout in ("Brute Force", "DDoS"):
        subtypes = {name: data.subtypes.index(name) for name in data.omitted}
        cfg.update(subtypes=subtypes, omitted=data.omitted,
                   test_sizes=[data.manifest["splits"][s]["rows"] for s in e7.SPLITS])
    cfg["extra_sources"] = {str(s.relative_to(e1.ROOT)): sha256(s) for s in
                            [Path(mod.__file__) for mod in (source, metrics, storage, e5, e7, fine,
                                                             e7.fixed, fold, p, regression, report)]
                            + [Path(__file__)]}
    print("Known classes:", data.classes, flush=True)
    train, val = data.load("train"), data.load("validation")
    if check:
        print(f"{data.holdout}/{data.seed} preflight OK. No holdout test arrays opened.")
        return
    fitdir, lock = out/"fit/C4", out/"locked"
    if out.exists() and any(out.iterdir()) and not (fitdir/"complete.json").is_file():
        raise ValueError("Unrecognized output. Use a new --output.")
    stage(fitdir, cfg, lambda path: fit(path, train, val, data.classes, device))
    if fit_only:
        return
    del val
    model = training.BaselineMLP(68, len(data.classes)).to(device)
    model.load_state_dict(torch.load(fitdir/"best.pt", map_location=device, weights_only=True))
    best = read(fitdir/"best.json")
    print("C4 best epoch", best["epoch"], "validation Macro-F1", best["macro_f1"], flush=True)
    bank = banks(train, model, device, data.classes)
    del train
    stage(lock, sha256(fitdir/"complete.json"),
          lambda path: freeze(path, data, model, best, device, bank))
    # Recheck source isolation even when validation or known-test stages are resumed.
    key = sha256(lock/"complete.json")
    for split in e7.SPLITS:
        folder = out/split
        stage(folder, key, lambda path: distances(path, data, split, model, device, bank))
        if split == "known_test" and split not in data.ids:
            data.load(split)
    del bank
    ev = out/"evaluation"
    stage(ev, {s: sha256(out/s/"complete.json") for s in ("locked", *e7.SPLITS)},
          lambda path: evaluate(path, out, data.classes, subtypes))
    stage(out/"summary", sha256(ev/"complete.json"),
          lambda path: report.publish(path, read(ev/"results.json"), best, data.classes, data.seed, data.holdout))
    print("E8 complete:", out/"summary/report.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("portscan", "brute_force", "ddos"), default="portscan")
    parser.add_argument("--port-e8", type=Path, default=OUTPUT)
    parser.add_argument("--port-cross", type=Path, default=e1.ROOT/"outputs/research_1/e8_a_68d/portscan_cross")
    parser.add_argument("--seed", type=int, choices=(42, 17, 2026), default=fold.SEED)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dos-e7", type=Path, default=e7.OUTPUT)
    parser.add_argument("--dos-budgets", type=Path, default=fine.OUTPUT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--fit-only", action="store_true")
    mode.add_argument("--regression-only", action="store_true")
    args = parser.parse_args()
    default_data, default_output = fold_paths(args.seed, args.family)
    family = {"brute_force": "Brute Force", "portscan": "PortScan", "ddos": "DDoS"}[args.family]
    os.umask(0o077)
    if family in ("Brute Force", "DDoS"):
        from .port_regression import verify
        verify(args.port_e8, args.port_cross)
    else:
        regression.verify(args.dos_e7, args.dos_budgets)
    if args.regression_only:
        return
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check nvidia-smi and .venv.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    execute(fold.HoldoutFold(args.data or default_data, args.seed, family),
            args.output or default_output, torch.device("cuda"), args.check, args.fit_only)
