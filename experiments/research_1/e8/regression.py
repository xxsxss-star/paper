"""Replay only archived DoS outputs. No artifacts from here enter PortScan training."""
import numpy as np

from common.checksums import sha256
from ..e1 import metrics
from ..e1.storage import read
from ..e7 import run as e7
from ..e7_4 import run as fine
from . import protocol as p


def linked(folder, key):
    marker = folder/"complete.json"
    e7.require(read(marker)["key"] == key, f"Broken stage chain: {folder}")
    return sha256(marker)


def verify(source, budgets):
    marker = source/"locked/complete.json"
    cfg = read(marker)["key"]
    e7.require(cfg["classes"] == list(metrics.CLASSES) and cfg["m"] == 10, "Expected DoS E7")
    identity = sha256(marker)
    ev = linked(source/"evaluation", identity)
    frozen = budgets/"locked/complete.json"
    e7.require(read(frozen)["key"]["e7_lock"] == identity, "E7-4 lock mismatch")
    linked(budgets/"evaluation", dict(lock=sha256(frozen), e7_eval=ev))
    old = read(fine.checked(source/"locked", "boundaries.json"))
    val = fine.load(source/"locked", "validation", old)
    known, unknown = [fine.test_data(source, s, old) for s in e7.SPLITS]
    # fine.load intentionally reads only kNN fields. Use the same verified archives for MSP.
    with np.load(source/"locked/validation.npz", allow_pickle=False) as z:
        val["msp"] = z["msp"]
    for s, batch in zip(e7.SPLITS, (known, unknown)):
        with np.load(source/"evaluation"/(s+"_decisions.npz"), allow_pickle=False) as z:
            batch["msp"] = z["msp"]
            q = old["policies"]["MSP"]["q"]
            if q is not None:
                anchor = next(r for r in old["grids"]["MSP"] if r["q"] == q)
                e7.require(np.array_equal(p.verdict(batch, anchor)[0], z["MSP_out"]), "MSP mismatch")
    prior = read(fine.checked(source/"evaluation", "results.json"))["sweep"]
    records = read(fine.checked(budgets/"evaluation", "results.json"))
    classes = metrics.CLASSES

    def compare(row, saved):
        ko, _ = p.verdict(known, row)
        uo, _ = p.verdict(unknown, row)
        got = p.rates(known["y"], ko, classes)
        got.update(pass_n=int((uo == 0).sum()), reject_n=int((uo == -1).sum()),
                   as_attack_n=int((uo > 0).sum()))
        for k in ("false_alarms", "retained", "correct_n", "pass_n", "reject_n", "as_attack_n",
                  *("correct_n_"+c for c in classes)):
            e7.require(got[k] == saved[k], f"DoS count mismatch {row['method']} {row['q']} {k}")

    for m in e7.METHODS:
        grid = p.coarse(val, m, classes)
        for row in grid:
            saved, = [r for r in prior if r["method"] == m and r["q"] == row["q"]]
            anchor, = [r for r in old["grids"][m] if r["q"] == row["q"]]
            e7.require(row["radii"] == anchor["radii"] and row["val_far"] == saved["val_far"]
                       and row["val_krr"] == saved["val_krr"], "DoS validation disagreement")
            compare(row, saved)
        for rule in (("K1", "K2") if m == "M2" else ("K2",)):
            saved = old["policies"]["M2_K1" if rule == "K1" else m]
            e7.require(p.pick(grid, rule)["q"] == saved["q"], "DoS selection mismatch")
    for m in fine.METHODS:
        grid = fine.validation_grid(val, m)
        for b in fine.BUDGETS:
            row = fine.select(grid, b)
            saved, = [r for r in records if r["method"] == m and r["budget"] == b]
            e7.require(row["q"] == saved["q"] and row["status"] == saved["status"],
                       "DoS budget selection mismatch")
            if row["q"] is not None:
                compare(row, saved)
    print("DoS regression OK: E7 selected decisions, 25 coarse and 20 budget cases.", flush=True)
