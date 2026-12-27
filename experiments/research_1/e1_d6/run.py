"""Freeze both known-only rules for the original and A6 models before test access."""
import argparse
import os
from pathlib import Path
import shutil

import numpy as np
import torch

from common.checksums import sha256
from ..e1 import run as e1
from ..e1.metrics import calibrate
from ..e1.storage import Fold, read, stage, write
from ..e1_d5 import run as d5
from .summary import GROUP, summarize

OUTPUT = d5.ROOT/"outputs/research_1/e1_d6_68d"/d5.FOLD


def read_d5(folder, arm, cfg):
    path = folder/arm
    marker = read(path/"complete.json")
    key = marker["key"]
    if (key["arm"] != arm or any(key[k] != cfg[k] for k in ("e0", "c4", "s2", "quantiles"))
            or sha256(path/"results.json") != marker["files"]["results.json"]):
        raise ValueError(f"D5 {arm} does not match the locked checkpoints or fold")
    result = read(path/"results.json")
    audit = result["audit"]
    if audit != key["audit"] or (arm == "A6" and audit["short_bot_draws"] != audit["batches"]):
        raise ValueError(f"Unexpected sampling budget for {arm}")
    return result


def verify_selection(selected, params, old, old_params):
    for key in ("rule", "status", "q"):
        if selected[key] != old[key]:
            raise ValueError(f"Calibration mismatch: {key} for {old['rule']}")
    if params is None:
        if old_params is not None:
            raise ValueError("Unexpected saved boundary")
        return
    if old_params is None or old_params["q"] != params["q"]:
        raise ValueError("Missing or mismatched saved boundary")
    for field in ("centers", "radii"):
        if not np.allclose(params[field], old_params[field], atol=1e-7, rtol=1e-6):
            raise ValueError(f"Calibration mismatch: {field} for {old['rule']}")


def freeze(arm, endpoint, data, device, previous):
    model = d5.restore(endpoint, data, device, arm)
    embedded = {split: dict(y=batch["y"], **e1.t.infer(model, batch["X"]))
                for split, batch in data.items()}
    selections, candidates, boundaries = [], [], {}
    original = read(endpoint[0]/"frozen.json") if arm == "A0" else None
    for rule in ("B1+K2", "B4+K5"):
        row, options, boundary = calibrate(embedded["train"], embedded["validation"], rule)
        if original:
            old = next(r for r in original["selections"] if r["rule"] == rule)
            reference = original["boundaries"].get(rule)
            verify_selection(row, boundary, old, reference)
            boundary = reference
        if rule == "B4+K5":
            verify_selection(row, boundary, previous["selection"], previous["boundary"])
            boundary = previous["boundary"]
        selections.append(row)
        if boundary is not None:
            boundaries[rule] = boundary
        candidates.extend(options)
        print(f"{GROUP[arm, rule]} {arm} {rule} {row['status']} q={row['q']} {row['reason']}", flush=True)
    return dict(best=endpoint[1], selections=selections, boundaries=boundaries), candidates


def save_lock(path, source, frozen, candidates):
    shutil.copyfile(source/"best.pt", path/"best.pt")
    write(path/"frozen.json", frozen)
    write(path/"candidates.json", candidates)


def prepare(fold, c4, s2, d5dir, out, device, check):
    cfg = e1.configuration(fold, device)
    saved = d5.endpoints(c4, s2, cfg)
    cfg.update(c4=sha256(c4/"complete.json"), s2=sha256(s2/"complete.json"))
    here = Path(__file__).resolve().parent
    files = [here/name for name in ("run.py", "summary.py", "__main__.py")]
    files += [here.parent/name for name in ("e1_d5/run.py", "e1_d4/run.py",
                                             "e1_d2/run.py", "e1_d2/diagnostics.py")]
    cfg["d6_code"] = {str(p.relative_to(here.parent)): sha256(p) for p in files}
    data = d5.load_inputs(fold, c4)
    for batch in data.values():
        batch["X"] = torch.as_tensor(batch["X"], device=device)
    keys = {}
    for arm, endpoint in saved.items():
        previous = read_d5(d5dir, arm, cfg)
        frozen, candidates = freeze(arm, endpoint, data, device, previous)
        if not check:
            path = out/"locked"/arm
            key = dict(**cfg, arm=arm, d5=sha256(d5dir/arm/"complete.json"))
            stage(path, key, lambda p: save_lock(p, endpoint[0], frozen, candidates))
            if frozen != read(path/"frozen.json"):
                raise ValueError("Frozen config changed, choose a new --output")
            keys[arm] = sha256(path/"complete.json")
    return keys


def execute(folder, c4, s2, d5dir, out, device, check=False):
    fold = Fold(folder)
    keys = prepare(fold, c4, s2, d5dir, out, device, check)
    if check:
        print("Preflight OK. No test arrays opened or output files written.")
        return
    inputs = []
    for name in ("known_test", "unknown_test"):
        batch = fold.load(name)
        inputs.append((torch.as_tensor(batch.pop("X"), device=device), batch))
    results = {}
    for arm in keys:
        path = out/"evaluation"/arm
        stage(path, keys[arm], lambda p: e1.test_arm(p, arm, out/"locked"/arm, inputs, device))
        results[arm] = sha256(path/"complete.json")
    stage(out/"summary", results, lambda p: summarize(p, out, fold, inputs[0][0].cpu().numpy()))
    print("E1-D6 complete:", out/"summary/report.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=d5.DATA)
    parser.add_argument("--c4", type=Path, default=d5.C4)
    parser.add_argument("--s2", type=Path, default=d5.D4/"S2")
    parser.add_argument("--d5", type=Path, default=d5.OUTPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check nvidia-smi and .venv.")
    os.umask(0o077)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    execute(args.data, args.c4, args.s2, args.d5, args.output, torch.device("cuda"), args.check)
