"""Read-only regression against the PortScan/42 E8 and E8-A cross archives."""
import csv

import numpy as np

from ..e1.storage import read
from ..e8_a import archive as ar
from ..e8_a.run import PAIRS, bridge
from . import protocol as p


def verify(root, cross):
    settings = list(ar.settings(root, "PortScan", seed=42))
    _, classes, known, unknown, *_ = settings[0]
    lock, ev = root/"locked", root/"evaluation"
    saved = read(ar.checked(lock, "boundaries.json"))
    with np.load(ar.checked(lock, "validation.npz"), allow_pickle=False) as z:
        replay, _ = p.calibrate(dict(z), classes)
    for key in ("main", "budgets", "calibration"):
        ar.require(replay[key] == saved[key], f"PortScan calibration mismatch: {key}")
    # ar.settings already checks all kNN decisions and class counts at all six settings.
    results = read(ar.checked(ev, "results.json"))
    for split in ar.SPLITS:
        with np.load(ar.checked(root/split, split+".npz"), allow_pickle=False) as z:
            batch = dict(z)
        with np.load(ar.checked(ev, split+"_decisions.npz"), allow_pickle=False) as z:
            for key, rows in (("main", results["metrics"]), ("calibration", results["calibration"])):
                ar.require(len(replay[key]) == len(rows), "Missing PortScan result")
                for choice, row in zip(replay[key], rows):
                    m = choice["method"]
                    ar.require((row["method"], row["q"]) == (m, choice["q"]), "PortScan choice")
                    if choice["status"] == "infeasible":
                        continue
                    tag = m+"_out" if key == "main" else "policy_M2_"+choice["rule"]+"_out"
                    out, _ = p.verdict(batch, choice)
                    ar.require(np.array_equal(out, z[tag]), f"PortScan mismatch: {tag}")
                    if split == "known_test":
                        counts = p.rates(batch["y"], out, classes)
                    else:
                        counts = dict(pass_n=(out == 0).sum(), reject_n=(out < 0).sum(),
                                      as_attack_n=(out > 0).sum())
                    ar.require(all(row[k] == v for k, v in counts.items()), "PortScan count mismatch")
    inputs = read(ar.checked(cross, "inputs.json"))["inputs"]
    ar.require(any(r["seed"] == 42 and r["evaluation"] == ar.digest(ev) for r in inputs),
               "Wrong PortScan cross archive")
    with ar.checked(cross, "transitions.csv").open(encoding="utf-8", newline="") as f:
        rows = {(r["setting"], r["contrast"], r["population"]): r
                for r in csv.DictReader(f) if r["seed"] == "42" and r["family"] == "PortScan"}
    count = 0
    for label, _, _, _, cfg, ko, uo in settings:
        for a, b in PAIRS[:2]:
            for pop, data, outs, mask in (
                ("unknown", unknown, uo, unknown["pred"] == 0),
                ("known_attack", known, ko, (known["pred"] == 0) & (known["y"] > 0)),
                ("normal", known, ko, (known["pred"] == 0) & (known["y"] == 0)),
            ):
                row = rows[label, b+"-"+a, pop]
                now = bridge(data, mask, a, b, cfg, outs)
                ar.require(all(int(row[k]) == v for k, v in now.items() if isinstance(v, int)),
                           f"PortScan bridge mismatch: {label}/{pop}/{a}/{b}")
                count += 1
    print(f"PortScan/42 regression OK: main, K1/K2, 20 budget points, {count} bridges.", flush=True)
