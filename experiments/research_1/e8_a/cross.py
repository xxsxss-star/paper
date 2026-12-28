"""Replay frozen PortScan E8 archives, then match the same unknown flows across splits."""
import argparse
import os
from pathlib import Path

import numpy as np
import scipy
from scipy.spatial import cKDTree

from common.checksums import sha256
from ..e1.storage import read, stage, table, write
from . import archive as ar, run, cross_report
from .archive import require

SEEDS = (42, 17, 2026)
DATA = run.ROOT.parents[1]/"data/research_1"
OUT = run.OUTPUT.parent/"portscan_cross"
OUTCOMES = ("reject", "pass", "attack")
NAMES = ("distances", "transitions", "changed", "thresholds", "class_effects",
         "attack_by_class", "unavailable")


def locate(root, seed, data):
    fingerprint = read(root/"fit/C4/complete.json")["key"]["e0"]
    paths = [p/f"seed_{seed}" for p in data]
    for p in paths:
        if (p/"complete.json").exists() and ar.digest(p) == fingerprint:
            return p
    raise ValueError(f"No matching E0 for {seed}: {paths}. Pass --data-root <portscan directory>.")


def near_train(x, query, eps, workers):
    # A bounded exact query, with one extra ULP for scipy's strict upper bound.
    tree = cKDTree(x)
    unique, index = np.unique(query, axis=0, return_inverse=True)
    dist, _ = tree.query(unique, k=1, p=np.inf, workers=workers,
                         distance_upper_bound=np.nextafter(eps, np.inf))
    return dist[index.reshape(-1)]


def features(path, seed, unknown, eps, workers):
    hashes = read(path/"complete.json")["sha256"]

    def checked(name):
        require(sha256(path/name) == hashes[name], f"E0 mismatch: {path/name}")
        return path/name

    manifest = read(checked("split_manifest.json"))
    require((manifest["holdout"], manifest["seed"], manifest["feature_count"]) ==
            ("PortScan", seed, 68), "Incorrect E0 manifest")
    with np.load(checked("unknown_test.npz"), allow_pickle=False) as z:
        for k in ("y", "file_id", "source_row"):
            require(np.array_equal(z[k], unknown[k]), "E0/E8 mismatch: "+k)
        x, groups = z["X"], z["group"]
        before, after = z["overlap_train"], z["overlap_train_after"]
    with np.load(checked("train.npz"), allow_pickle=False) as z:
        train = z["X"]
        require(np.array_equal(np.isin(groups, z["group"]), before), "Raw overlap mismatch")
    require(x.shape == (len(groups), 68) and train.shape == (manifest["splits"]["train"]["rows"], 68),
            "Wrong feature shape")
    print(f"{seed}: checking 68-D train overlap", flush=True)
    distance = near_train(train, x, eps, workers)
    require(np.array_equal(distance == 0, after), "Transformed overlap mismatch")
    return manifest["files"], groups, before, distance


def boundaries(root, known, unknown, settings):
    lock = root/"locked"
    with np.load(ar.checked(lock, "validation.npz"), allow_pickle=False) as z:
        ref = np.sort(z["local_true"][z["y"] == 0])
    require(len(ref) and np.isfinite(ref).all() and ref[0] >= 0, "Invalid Normal reference")
    policies = read(ar.checked(lock, "boundaries.json"))["calibration"]
    points = {}
    for p in policies:
        rule = p["rule"]
        require(p["method"] == "M2" and p["q"] is not None, "Missing M2 calibration")
        radii = np.asarray(p["radii"])
        for data in (known, unknown):
            ar.replay(data, "M2", radii, "policy_M2_"+rule+"_out")
        points[rule] = (p["q"], radii[0])
    for label, _, _, _, cfg, _, _ in settings:
        require(set(cfg) == set(ar.METHODS), f"Incomplete E8 point {label}")
        q, radii = cfg["M2"]
        if label == "main":
            require((q, radii[0]) == points["K2"], "K2/main discrepancy")
        else:
            points[label] = (q, radii[0])
    for q, t in points.values():
        require(t == np.quantile(ref, q, method="higher"), "Normal quantile mismatch")
    return ref, points


def percentile(ref, values):
    return np.searchsorted(ref, values, side="right") / len(ref)


def distribution(tables, seed, name, values, ref, points):
    x = np.sort(values)
    ranks = percentile(ref, x)
    ctx = dict(seed=seed, population=name, n=len(x))
    edges = np.unique(np.r_[np.linspace(0, 1, 201), np.linspace(.95, 1, 501)])
    for edge, count in zip(edges, np.searchsorted(ranks, edges, side="right")):
        tables["cdf"].append(dict(**ctx, rank=edge, cumulative_n=count,
                                  fraction=count/len(x) if len(x) else None))
    prev, last = 0, "start"
    for label, (q, radius) in sorted(points.items(), key=lambda item: item[1][1]):
        count = int(np.searchsorted(x, radius, side="right"))
        tables["bands"].append(dict(**ctx, setting=label, q=q, radius=radius,
            rank=percentile(ref, radius), pass_n=count, previous=last, interval_n=count-prev,
            above_n=len(x)-count, k1_to_k2_n=int(((x > points["K1"][1]) &
                                                  (x <= points["K2"][1])).sum())))
        prev, last = count, label


def one(root, path, seed, tables, eps, workers):
    settings = list(ar.settings(root, "PortScan", seed=seed))
    _, _, known, u, _, _, outs = settings[0]
    ref, points = boundaries(root, known, u, settings)
    for label, (q, radius) in points.items():
        tag = ("policy_M2_"+label if label in ("K1", "K2")
               else f"budget_{round(float(label[:-1])*10)}_M2")+"_out"
        ko, uo = known["stored"][tag], u["stored"][tag]
        require(np.array_equal(uo == 0, (u["pred"] == 0) & (u["local"] <= radius)),
                "M2 pass mismatch")
        tables["operating"].append(dict(seed=seed, setting=label, q=q, radius=radius,
            far=float((ko[known["y"] == 0] != 0).mean()), krr=float((ko >= 0).mean()),
            reject_n=int((uo < 0).sum()), reject_rate=float((uo < 0).mean()),
            attack_n=int((uo > 0).sum()), pass_n=int((uo == 0).sum())))
    local = {name: [] for name in NAMES}
    run.analyze("PortScan", settings, local)
    for name, rows in local.items():
        tables[name].extend(dict(seed=seed, **r) for r in rows)
    files, groups, before, distance = features(path, seed, u, eps, workers)
    normal = (known["y"] == 0) & (known["pred"] == 0)
    distribution(tables, seed, "Normal", known["local"][normal], ref, points)
    distribution(tables, seed, "PortScan", u["local"][u["pred"] == 0], ref, points)
    idx = np.argsort(u["id"])
    d = dict(ids=u["id"], pred=u["pred"], group=groups, raw_overlap=before,
             exact=distance == 0, near=(distance > 0) & np.isfinite(distance),
             local=u["local"], rank=percentile(ref, u["local"]), out=outs["M2"],
             margin=u["local"]-points["K2"][1])
    for label, _, _, _, _, _, uo in settings:
        d[label] = uo["M2"]
    d["K1"] = u["stored"]["policy_M2_K1_out"]
    return dict(files=files, ref=ref, points=points, **{k: v[idx] for k, v in d.items()})


def compare(folds, tables):
    base = folds[42]
    ids = base["ids"]
    common = np.logical_and.reduce([d["pred"] == 0 for d in folds.values()])
    details = dict(file_id=ids >> 32, source_row=ids & 0xffffffff, common_normal=common)
    for seed, d in folds.items():
        require(len(np.unique(d["ids"])) == len(ids) and d["files"] == base["files"] and np.array_equal(ids, d["ids"])
                and np.array_equal(d["group"], base["group"]), "Cross-split source/feature mismatch")
        distribution(tables, seed, "common", d["local"][common], d["ref"], d["points"])
        for k in ("pred", "out", "raw_overlap", "exact", "near", "rank", "margin", "local"):
            v = d[k]
            if k in ("rank", "margin", "local"):
                v = np.where(d["pred"] == 0, v, np.nan)
            details[f"{k}_{seed}"] = v
        for label, mask in strata(d):
            tables["overlap"].append(dict(seed=seed, subset=label, n=int(mask.sum()),
                passed=int((mask & (d["out"] == 0)).sum()), rejected=int((mask & (d["out"] < 0)).sum())))
    for seed in (42, 17):
        a, b = folds[seed], folds[2026]
        changed = a["pred"] != b["pred"]
        for setting in ("main", "K1", *[f"{v:.1%}" for v in ar.BUDGETS]):
            x, y = a[setting], b[setting]
            for label, mask in (("all", np.ones(len(ids), bool)), ("prediction_changed", changed),
                                ("prediction_same", ~changed), ("common_normal", common)):
                counts = np.histogram2d(np.sign(x[mask]), np.sign(y[mask]),
                                        bins=([-2, -.5, .5, 2],)*2)[0].astype(int)
                require(counts.sum() == mask.sum(), "Transfer mismatch")
                for i, src in enumerate(OUTCOMES):
                    tables["matrix"].append(dict(seed=seed, target=2026, setting=setting, subset=label,
                        origin=src, **dict(zip(OUTCOMES, counts[i]))))
        lost = (a["out"] < 0) & (b["out"] == 0)
        recovered = (a["out"] == 0) & (b["out"] < 0)
        for direction, event in (("lost", lost), ("recovered", recovered)):
            _, counts = np.unique(base["group"][event], return_counts=True)
            counts = np.sort(counts)[::-1]
            tables["concentration"].append(dict(seed=seed, target=2026, direction=direction,
                n=int(event.sum()), unique_groups=len(counts), top1=int(counts[:1].sum()),
                top10=int(counts[:10].sum())))
        for label, mask in (("lost", lost), ("recovered", recovered), ("common", common)):
            m = mask & common
            shift = b["rank"][m]-a["rank"][m]
            tables["shifts"].append(dict(seed=seed, target=2026, subset=label, n=int(mask.sum()),
                changed_pred=int((changed & mask).sum()), common_n=len(shift),
                median_shift_pp=100*np.median(shift) if len(shift) else None,
                lower_rank=int((shift < 0).sum()), higher_rank=int((shift > 0).sum())))
        for s in (seed, 2026):
            for label, mask in strata(folds[s]):
                tables["by_overlap"].append(dict(seed=seed, target=2026, reference=s, subset=label,
                    n=int(mask.sum()), lost=int((mask & lost).sum()), recovered=int((mask & recovered).sum())))
        # Source-row blocks preserve the original CSV order even after filtering.
        file_id, row = details["file_id"], details["source_row"]
        for fi in np.unique(file_id):
            for block in np.unique((row[file_id == fi]-1)//10000):
                mask = (file_id == fi) & ((row-1)//10000 == block)
                tables["sources"].append(dict(seed=seed, target=2026, file=base["files"][int(fi)],
                    file_id=int(fi), first_row=int(block)*10000+1, n=int(mask.sum()),
                    lost=int((mask & lost).sum()), recovered=int((mask & recovered).sum())))
    return details


def strata(d):
    return (("all", np.ones(len(d["ids"]), bool)), ("raw", d["raw_overlap"]),
            ("exact", d["exact"]), ("near_only", d["near"]), ("neither", ~(d["near"] | d["exact"])))


def execute(e8, data, output, eps=1e-4, workers=4, check=False):
    require(0 < eps < 1 and workers > 0, "Expected 0 < epsilon < 1 and positive workers")
    tables = {k: [] for k in (*NAMES, "operating", "cdf", "bands", "matrix", "shifts", "overlap", "by_overlap", "sources", "concentration")}
    inputs = []
    folds = {}
    for seed in SEEDS:
        root = e8/f"seed_{seed}"
        path = locate(root, seed, data)
        for src in (root, path):
            require(not output.resolve().is_relative_to(src.resolve()), "Use separate output")
        inputs.append(dict(seed=seed, e8=str(root.resolve()), evaluation=ar.digest(root/"evaluation"),
                           e0=str(path.resolve()), fingerprint=ar.digest(path)))
        print(f"PortScan/{seed}: {path}", flush=True)
        folds[seed] = one(root, path, seed, tables, eps, workers)
    details = compare(folds, tables)
    if check:
        print("Verified all splits. No output written.")
        return
    key = dict(inputs=inputs, epsilon=eps, numpy=np.__version__, scipy=scipy.__version__,
               files=folds[42]["files"], code={Path(f).name: sha256(Path(f)) for f in
               (__file__, ar.__file__, run.__file__, cross_report.__file__)})

    def publish(folder):
        for name, rows in tables.items():
            if rows:
                table(folder/(name+".csv"), rows)
        np.savez_compressed(folder/"matched.npz", **details)
        write(folder/"inputs.json", key)
        cross_report.publish(folder, tables, eps)

    stage(output, key, publish)
    print("E8-A complete:", output/"report.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e8-root", type=Path, default=run.E8.parent)
    parser.add_argument("--data-root", action="append", type=Path, help="E0 portscan parent, repeatable")
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epsilon", type=float, default=1e-4)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    data = args.data_root or [DATA/name/"portscan" for name in ("e0_85_68d", "e0_85_68d_e8")]
    execute(args.e8_root, data, args.output, args.epsilon, args.workers, args.check)


if __name__ == "__main__":
    main()
