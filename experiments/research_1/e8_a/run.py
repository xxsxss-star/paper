"""E8-A: post-hoc distance and threshold diagnostics on frozen DoS/42 and PortScan/42."""
import argparse
import os
from pathlib import Path

import numpy as np

from common.checksums import sha256
from ..e1.metrics import ratio
from ..e1.storage import stage, table, write
from . import archive as ar
from . import report

ROOT = Path(__file__).resolve().parents[3]/"outputs/research_1"
E7 = ROOT/"e7_68d/dos/seed_42"
E74 = ROOT/"e7_4_68d/dos/seed_42"
E8 = ROOT/"e8_68d/portscan/seed_42"
OUTPUT = ROOT/"e8_a_68d/seed_42"
# Base -> comparator. The first two contrasts change the reference bank.
PAIRS = (("G1", "G2"), ("G3", "M2"), ("G1", "G3"), ("G2", "M2"), ("G1", "M2"))
TOL = 1e-12


def stats(d, mask):
    a, b = d["all"][mask], d["local"][mask]
    n = len(a)
    delta = b-a
    # cdist computes sqrt of a difference of inner products. Compare squared
    # distances as well as exact equality to expose near-zero roundoff.
    diff = b*b-a*a
    same = int((a == b).sum())
    close = int((np.abs(diff) <= TOL).sum())
    larger = int((diff > TOL).sum())
    smaller = n-close-larger
    row = dict(n=n, exact_n=same, exact_rate=ratio(same, n), close_n=close,
               close_rate=ratio(close, n), larger_n=larger, larger_rate=ratio(larger, n),
               smaller_n=smaller, both_zero=int(((a == 0) & (b == 0)).sum()))
    if n:
        row.update(all_mean=float(a.mean()), local_mean=float(b.mean()),
                   delta_mean=float(delta.mean()), delta_min=float(delta.min()),
                   delta_max=float(delta.max()), delta_median=float(np.median(delta)),
                   delta_p95=float(np.quantile(delta, .95)), delta_p99=float(np.quantile(delta, .99)),
                   positive_median=float(np.median(delta[diff > TOL])) if larger else None)
    return row


def populations(classes, known, unknown):
    for label, d in (("unknown", unknown), ("known", known)):
        yield label+"_all", d, np.ones(len(d["y"]), bool)
        yield label+"_pred_normal", d, d["pred"] == 0
    y, pred = known["y"], known["pred"]
    for i, c in enumerate(classes):
        yield c+"_as_normal", known, (y == i) & (pred == 0)
    yield "attack_as_normal", known, (y > 0) & (pred == 0)


def bridge(d, mask, base, target, cfg, outs):
    """Count normal passes for both thresholds crossed with both scores."""
    ar.require(np.all(d["pred"][mask] == 0), "Expected predicted Normal")
    t0, t1 = cfg[base][1][0], cfg[target][1][0]
    x, y = (d[ar.SCOPE[m]][mask] for m in (base, target))
    old, new = x <= t0, y <= t1
    ar.require(np.array_equal(old, outs[base][mask] == 0)
               and np.array_equal(new, outs[target][mask] == 0), "Normal replay mismatch")
    a, b, c, e = [int(v.sum()) for v in (old, y <= t0, x <= t1, new)]
    recovered = int((old & ~new).sum())
    added = int((~old & new).sum())
    ar.require(e-a == added-recovered, "Transfer imbalance")
    return dict(n=int(mask.sum()), base_q=cfg[base][0], target_q=cfg[target][0],
                base_radius=t0, target_radius=t1, radius_change=t1-t0,
                base_pass=a, score_only_pass=b, threshold_only_pass=c, target_pass=e,
                score_first_delta=b-a, threshold_second_delta=e-b,
                threshold_first_delta=c-a, score_second_delta=e-c,
                pass_to_reject=recovered, reject_to_pass=added, net_pass=e-a,
                both_pass=int((old & new).sum()), both_reject=int((~old & ~new).sum()))


def analyze(family, settings, tables):
    for label, classes, known, unknown, cfg, ko, uo in settings:
        context = dict(family=family, setting=label)
        y, pred = known["y"], known["pred"]
        if label == "main":
            for name, d, mask in populations(classes, known, unknown):
                tables["distances"].append(dict(family=family, population=name, **stats(d, mask)))
        for m in ar.METHODS:
            if m not in cfg:
                tables["unavailable"].append(dict(**context, method=m))
                continue
            q, radii = cfg[m]
            for i, c in enumerate(classes):
                truth = y == i
                n = int(truth.sum())
                hits = int((ko[m][truth] == i).sum())
                tables["thresholds"].append(dict(**context, method=m, q=q, label=c, radius=radii[i],
                    n=n, predicted_correct=int((pred[truth] == i).sum()), correct_n=hits, car=ratio(hits, n),
                    pass_n=int((ko[m][truth] == 0).sum()), rejected_n=int((ko[m][truth] < 0).sum())))
        if label == "main":
            for i, c in enumerate(classes[1:], 1):
                mask = (y == i) & (pred == 0)
                group = stats(known, mask)
                for m, out in ko.items():
                    group[m+"_pass"] = int((out[mask] == 0).sum())
                tables["attack_by_class"].append(dict(family=family, label=c, **group))
        for base, target in PAIRS:
            if base not in cfg or target not in cfg:
                continue
            info = dict(**context, contrast=target+"-"+base)
            for pop, d, mask, outs in (
                    ("unknown", unknown, unknown["pred"] == 0, uo),
                    ("known_attack", known, (y > 0) & (pred == 0), ko),
                    ("normal", known, (y == 0) & (pred == 0), ko)):
                row = bridge(d, mask, base, target, cfg, outs)
                tables["transitions"].append(dict(**info, population=pop, **row))
                if (base, target) in PAIRS[:2] and pop != "normal":
                    old_pass = outs[base] == 0
                    new_pass = outs[target] == 0
                    for direction, change in (("pass_to_reject", old_pass & ~new_pass),
                                              ("reject_to_pass", ~old_pass & new_pass)):
                        group = mask & change
                        rec = stats(d, group)
                        rec["crossed_base"] = int(((d["all"][group] <= row["base_radius"])
                                                   & (d["local"][group] > row["base_radius"])).sum())
                        tables["changed"].append(dict(**info, population=pop, direction=direction, **rec))
            if (base, target) in (("G1", "G3"), ("G2", "M2")):
                for i, c in enumerate(classes):
                    true = y == i
                    n = int(true.sum())
                    a, b = (int((ko[m][true] == i).sum()) for m in (base, target))
                    t0, t1 = cfg[base][1][i], cfg[target][1][i]
                    tables["class_effects"].append(dict(**info, label=c, n=n,
                        base_q=cfg[base][0], target_q=cfg[target][0], global_radius=t0, class_radius=t1,
                        radius_delta=t1-t0, correct_before=a, correct_after=b, correct_delta=b-a,
                        car_before=a/n, car_after=b/n, car_delta_pp=100*(b-a)/n))


def execute(e7, e74, e8, out, check=False):
    sources = (e7, e74, e8)
    for root in sources:
        ar.require(not out.resolve().is_relative_to(root.resolve()), "Use an independent output directory")
    tables = {name: [] for name in ("distances", "transitions", "changed", "thresholds",
                                    "class_effects", "attack_by_class", "unavailable")}
    for family, root, budget in (("DoS", e7, e74), ("PortScan", e8, None)):
        analyze(family, ar.settings(root, family, budget), tables)
        print(f"{family}/42 verified and analyzed.", flush=True)
    if check:
        print("Check OK. No files written.")
        return
    key = dict(inputs=[dict(path=str(p.resolve()), evaluation=ar.digest(p/"evaluation")) for p in sources],
               code={p.name: sha256(p) for p in (Path(__file__), Path(ar.__file__), Path(report.__file__))},
               numpy=np.__version__, squared_tolerance=TOL)

    def publish(path):
        for name, rows in tables.items():
            if rows:
                table(path/(name+".csv"), rows)
        write(path/"sources.json", key)
        report.publish(path, tables)

    stage(out, key, publish)
    print("E8-A complete:", out/"report.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag, path in (("e7", E7), ("e7-4", E74), ("e8", E8), ("output", OUTPUT)):
        parser.add_argument("--"+flag, type=Path, default=path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    execute(args.e7, args.e7_4, args.e8, args.output, args.check)
