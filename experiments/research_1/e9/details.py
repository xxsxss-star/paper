"""Trace all known attacks originally predicted Normal to their source records."""
import numpy as np

from common.checksums import sha256
from ..e1.storage import read
from ..e8_a.archive import require
from ..e8_a.cross import near_train, percentile

EPS = 1e-4


def overlap(path, known, idx, workers):
    hashes = read(path/"complete.json")["sha256"]

    def checked(name):
        require(sha256(path/name) == hashes[name], "E0 checksum mismatch: "+name)
        return path/name

    files = read(checked("split_manifest.json"))["files"]
    with np.load(checked("known_test.npz"), allow_pickle=False) as z:
        for k in ("file_id", "source_row", "subtype_id", "y", "overlap_train_after"):
            require(np.array_equal(z[k], known[k]), "E0/E8 misalignment: "+k)
        x = z["X"][idx]
        before = z["overlap_train"][idx]
    if not len(idx):
        return files, before, np.empty(0)
    with np.load(checked("train.npz"), allow_pickle=False) as z:
        train = z["X"]
    require(x.shape[1] == train.shape[1] == 68, "Expected 68 features")
    dist = near_train(train, x, EPS, workers)
    require(np.array_equal(dist == 0, known["overlap_train_after"][idx]), "E0 overlap mismatch")
    return files, before, dist


def trace(path, workers, classes, val, choices, known, ko, tables):
    idx = np.flatnonzero((known["y"] > 0) & (known["pred"] == 0))
    if path:
        files, before, dist = overlap(path, known, idx, workers)
    details = []
    for pos, i in enumerate(idx):
        f = int(known["file_id"][i])
        row = dict(label=classes[known["y"][i]], file_id=f, source_row=int(known["source_row"][i]),
                   subtype_id=int(known["subtype_id"][i]), exact=bool(known["overlap_train_after"][i]))
        if path:
            row.update(file=files[f], raw_overlap=bool(before[pos]),
                       near=bool(0 < dist[pos] <= EPS),
                       linf_within_eps=float(dist[pos]) if np.isfinite(dist[pos]) else None)
        details.append(row)
    for m, score in (("M0", "center"), ("M2", "local")):
        ref = np.sort(val[score+"_true"][val["y"] == 0])
        values = known[score][idx]
        ranks = percentile(ref, values)
        for row, value, rank in zip(details, values, ranks):
            row[m+"_distance"] = float(value)
            row[m+"_percentile"] = float(rank)
    for (setting, m), choice in choices.items():
        if m != "M2" or (setting, "M0") not in ko or (setting, m) not in ko:
            continue
        groups = {}
        for i, raw in zip(idx, details):
            a, b = (ko[setting, method][i] == 0 for method in ("M0", "M2"))
            name = ("both_pass" if a else "m2_only") if b else ("m0_only" if a else "both_alert")
            row = dict(setting=setting, outcome=name, **raw)
            for method, passed in (("M0", a), ("M2", b)):
                t = choices[setting, method]["radii"][0]
                row[method+"_radius"] = t
                row[method+"_margin"] = raw[method+"_distance"]-t
                require((row[method+"_margin"] <= 0) == passed, "Normal boundary mismatch")
            tables["samples"].append(row)
            groups.setdefault(name, []).append(row)
        for name, group in groups.items():
            rec = dict(setting=setting, outcome=name, n=len(group), exact=sum(r["exact"] for r in group))
            if path:
                rec["near"] = sum(r["near"] for r in group)
                rec["clean"] = len(group)-rec["near"]-rec["exact"]
            for method in ("M0", "M2"):
                for col in ("distance", "margin", "percentile"):
                    key = method+"_"+col
                    rec[key+"_median"] = float(np.median([r[key] for r in group]))
            tables["profiles"].append(rec)
