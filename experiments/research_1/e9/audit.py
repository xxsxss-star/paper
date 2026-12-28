"""Use the E8 class order and operate on frozen distances, without inference."""
import numpy as np

from ..e1.storage import read
from ..e7_4 import run as fine
from ..e8 import protocol
from ..e8_a import archive as ar
from ..e8_a.archive import require

METHODS = ("M0", *fine.METHODS)
FAMILIES = {"portscan": "PortScan", "brute_force": "Brute Force", "ddos": "DDoS"}


def load_batch(root, split, classes):
    folder = "locked" if split == "validation" else split
    fields = ["y", "pred", "center", "local", "all", "file_id", "source_row"]
    fields += (["center_true", "local_true"] if split == "validation"
               else ["overlap_train_after", "subtype_id"])
    with np.load(ar.checked(root/folder, split+".npz"), allow_pickle=False) as z:
        d = {k: z[k] for k in fields}
    y, pred = d["y"], d["pred"]
    require(len(y) and all(v.shape == (len(y),) for v in d.values()), "Malformed "+split)
    require(y.dtype.kind == "i" and pred.dtype.kind in "iu" and
            np.all((pred >= 0) & (pred < len(classes))), "Invalid prediction")
    require(np.all(y == -1) if split == "unknown_test" else
            np.array_equal(np.unique(y), np.arange(len(classes))), "Incorrect split labels")
    for k in ("center", "local", "all", "center_true", "local_true"):
        if k in d:
            require(np.all(np.isfinite(d[k]) & (d[k] >= 0)), "Bad distance: "+k)
    f, r = d["file_id"], d["source_row"]
    require(np.all((f >= 0) & (f < 8) & (r > 0) & (r <= 4294967295)), "Bad source")
    d["id"] = (f.astype(np.uint64) << 32) | r.astype(np.uint64)
    require(len(np.unique(d["id"])) == len(y), "Duplicate sources")
    return d


def grid(val, method):
    if method != "M0":
        return fine.validation_grid(val, method)
    # Same classwise "higher" quantile and <= deployment rule, on center scores.
    center = dict(val, local_true=val["center_true"], local=val["center"])
    return [dict(row, method="M0") for row in fine.validation_grid(center, "M2")]


def calibrate(root, family, seed):
    classes, primary, results, budgets, measured = ar.inputs(root, family=family, seed=seed)
    require(classes == tuple(c for c in ar.FAMILIES if c != family), "Wrong class order")
    val = load_batch(root, "validation", classes)
    choices, original = {}, {}
    for m in METHODS:
        rows = grid(val, m)
        anchors = protocol.coarse(val, m, classes)
        indexed = {r["q"]: r for r in rows}
        for a in anchors:
            require(all(a[k] == indexed[a["q"]][k] for k in ("radii", "val_krr", "val_far")),
                    "Dense/coarse mismatch: "+m)
        main, = [r for r in primary if r["method"] == m]
        require(protocol.pick(anchors, "K2") == main, "E8 primary mismatch: "+m)
        choices["main", m] = main
        original["main", m], = [r for r in results if r["method"] == m]
        for b in fine.BUDGETS:
            selected = fine.select(rows, b)
            key = (f"{b:.1%}", m)
            choices[key] = selected
            if m != "M0":
                saved, = [r for r in budgets if r["method"] == m and r["budget"] == b]
                require(saved == selected, f"E8 budget mismatch: {key}")
                original[key], = [r for r in measured if r["method"] == m and r["budget"] == b]
        if m == "M0":
            candidates = rows
    return classes, val, choices, original, candidates


def replay(root, split, batch, choices, original):
    out = {}
    path = ar.checked(root/"evaluation", split+"_decisions.npz")
    with np.load(path, allow_pickle=False) as z:
        for k in ("file_id", "source_row", "subtype_id", "y", "pred", "overlap_train_after"):
            require(np.array_equal(batch[k], z[k]), f"Misaligned {split}/{k}")
        for key, row in choices.items():
            setting, m = key
            if row["q"] is None:
                continue
            decision, _ = protocol.verdict(batch, row)
            if key in original:
                prefix = "" if setting == "main" else f"budget_{round(1000*row['budget'])}_"
                require(np.array_equal(decision, z[prefix+m+"_out"]), f"Replay mismatch {key}")
                ref = original[key]
                if split == "known_test":
                    y = batch["y"]
                    checks = dict(attack_pass_n=((y > 0) & (decision == 0)).sum(),
                                  false_alarms=((y == 0) & (decision != 0)).sum(),
                                  retained=(decision >= 0).sum())
                else:
                    checks = dict(pass_n=(decision == 0).sum(), reject_n=(decision < 0).sum(),
                                  as_attack_n=(decision > 0).sum())
                require(all(ref[k] == v for k, v in checks.items()), f"Count mismatch {key}")
            out[key] = decision
    return out


def paired(y, pred, old, new, classes):
    """Four mutually exclusive outcomes, based on alerts rather than rejection alone."""
    a, b = old == 0, new == 0
    require(not np.any((a | b) & (pred != 0)), "Pass requires a Normal prediction")
    for i, c in enumerate(classes):
        mask = y == i if i else y > 0
        n, risk = int(mask.sum()), int((mask & (pred == 0)).sum())
        both, added, recovered, neither = [
            int((mask & part).sum()) for part in (a & b, ~a & b, a & ~b, ~a & ~b)]
        require(both+added+recovered+neither == n, "Incomplete partition")
        row = dict(label=c if i else "ALL", n=n, predicted_normal=risk, both_pass=both,
                   m2_only=added, m0_only=recovered, both_alert=neither, net=added-recovered)
        for method, count in (("M0", both+recovered), ("M2", both+added)):
            row[method+"_pass"] = count
            row[method+"_rate"] = count/n
            row[method+"_conditional"] = count/risk if risk else None
        yield row


def summarize(classes, choices, known, ko, uo, tables):
    for (setting, m), row in choices.items():
        rec = dict(setting=setting, **protocol.flat(row, classes))
        if row["q"] is not None:
            k, u = ko[setting, m], uo[setting, m]
            rec.update(protocol.rates(known["y"], k, classes),
                       unknown_n=len(u), unknown_pass=int((u == 0).sum()),
                       unknown_pass_rate=float((u == 0).mean()), reject_n=int((u < 0).sum()),
                       as_attack_n=int((u > 0).sum()))
        tables["metrics"].append(rec)
        if m == "M2" and (setting, "M0") in ko and (setting, m) in ko:
            rows = list(paired(known["y"], known["pred"], ko[setting, "M0"], ko[setting, m], classes))
            require(sum(r["net"] for r in rows[1:]) == rows[0]["net"], "Class sum mismatch")
            tables["pairs"].extend(dict(setting=setting, **r) for r in rows)
