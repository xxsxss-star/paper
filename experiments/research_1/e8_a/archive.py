"""Read and replay frozen scores only. Do not import CUDA or training modules."""
import numpy as np

from common.checksums import sha256
from ..e1.storage import read

METHODS = ("G1", "G2", "G3", "M2")
BUDGETS = (.01, .015, .02, .025, .03)
SPLITS = ("known_test", "unknown_test")
SIZES = {"DoS": (386706, 252661), "PortScan": (400765, 158930)}
FAMILIES = ("Normal", "DoS", "DDoS", "PortScan", "Brute Force", "Web Attack", "Bot")
SCOPE = dict(G1="all", G2="local", G3="all", M2="local")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(folder):
    return sha256(folder/"complete.json")


def linked(folder, key):
    require(read(folder/"complete.json")["key"] == key, f"Stage mismatch: {folder}")
    return digest(folder)


def checked(folder, name):
    path = folder/name
    require(sha256(path) == read(folder/"complete.json")["files"][name], f"Modified file: {path}")
    return path


def inputs(root, budget_root=None, seed=42, family="PortScan"):
    lock, ev = root/"locked", root/"evaluation"
    saved = read(checked(lock, "boundaries.json"))
    identity = digest(lock)
    if budget_root is not None:
        cfg = read(lock/"complete.json")["key"]
        require(cfg["m"] == 10 and cfg["seed"] == 42, "Expected E7 k=10, seed 42")
        upstream = linked(ev, identity)
        bl, be = budget_root/"locked", budget_root/"evaluation"
        require(read(bl/"complete.json")["key"]["e7_lock"] == identity, "E7-4 lock mismatch")
        linked(be, dict(lock=digest(bl), e7_eval=upstream))
        sweep = read(checked(ev, "results.json"))["sweep"]
        primary, results = [], []
        for m in METHODS:
            q = saved["policies"][m]["q"]
            if q is None:
                primary.append(dict(method=m, q=None))
                continue
            row, = [r for r in saved["grids"][m] if r["q"] == q]
            primary.append(row)
            result, = [r for r in sweep if r["method"] == m and r["q"] == q]
            results.append(result)
        return (tuple(cfg["classes"]), primary, results, read(checked(bl, "choices.json")),
                read(checked(be, "results.json")))
    fit = root/"fit/C4"
    cfg = read(fit/"complete.json")["key"]
    require((cfg["holdout"], cfg["split_seed"]) == (family, seed)
            and cfg["classes"] == saved["classes"], f"Expected E8 {family}/{seed}")
    linked(lock, digest(fit))
    chain = {s: linked(root/s, identity) for s in SPLITS}
    linked(ev, dict(chain, locked=identity))
    results = read(checked(ev, "results.json"))
    return (tuple(saved["classes"]), saved["main"], results["metrics"],
            saved["budgets"], results["budgets"])


def load(root, family, split, classes):
    e8 = family != "DoS"
    name = split+"_decisions.npz"
    decisions = checked(root/"evaluation", name)
    path = checked(root/split, split+".npz") if e8 else decisions
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in ("y", "pred", "file_id", "source_row", "local", "all")}
        if family in ("Brute Force", "DDoS"):
            d["subtype_id"] = z["subtype_id"]
    sizes = (read(root/"fit/C4/complete.json")["key"]["test_sizes"]
             if family in ("Brute Force", "DDoS") else SIZES[family])
    n = sizes[SPLITS.index(split)]
    require(all(v.shape == (n,) for v in d.values()), f"Wrong dimensions: {path}")
    y, pred = d["y"], d["pred"]
    require(y.dtype.kind == "i" and pred.dtype.kind in "iu" and np.all((pred >= 0) & (pred < len(classes)))
            and (np.all(y == -1) if split == "unknown_test" else
                 np.array_equal(np.unique(y), np.arange(len(classes)))), f"Bad labels: {path}")
    f, r = d["file_id"], d["source_row"]
    require(np.all((f >= 0) & (f < 8)) and np.all((r > 0) & (r <= 4294967295)),
            "Bad source IDs")
    d["id"] = (f.astype(np.uint64) << 32) | r.astype(np.uint64)
    require(len(np.unique(d["id"])) == n, f"Duplicate sources: {path}")
    for k in ("all", "local"):
        require(np.all(np.isfinite(d[k]) & (d[k] >= 0)), f"Bad distance: {path}/{k}")
    with np.load(decisions, allow_pickle=False) as z:
        if e8:
            keys = ["file_id", "source_row", "pred", "y"]
            if family in ("Brute Force", "DDoS"):
                keys.append("subtype_id")
            for k in keys:
                require(np.array_equal(z[k], d[k]), f"E8 misaligned: {k}")
        d["stored"] = {k: z[k] for k in z.files if k.endswith("_out")}
    return d


def replay(data, m, radii, tag):
    pred = data["pred"]
    out = np.where(data[SCOPE[m]] <= radii[pred], pred, -1)
    if tag:
        require(np.array_equal(out, data["stored"][tag]), f"Decision mismatch: {tag}")
    return out


def settings(root, family, budget_root=None, seed=42):
    classes, main, results, choices, budgets = inputs(root, budget_root, seed, family)
    require(classes == tuple(c for c in FAMILIES if c != family), f"Wrong classes: {family}")
    known, unknown = [load(root, family, s, classes) for s in SPLITS]
    require(not np.intersect1d(known["id"], unknown["id"], assume_unique=True).size, "Split overlap")
    for b in (None, *BUDGETS):
        label = "main" if b is None else f"{b:.1%}"
        configs, ko, uo = {}, {}, {}
        for m in METHODS:
            row, = [r for r in (main if b is None else choices)
                    if r["method"] == m and r.get("budget") == b]
            if row["q"] is None:
                continue
            result, = [r for r in (results if b is None else budgets)
                       if r["method"] == m and r.get("budget") == b]
            radii = np.asarray(row["radii"])
            require(result["q"] == row["q"] and radii.shape == (len(classes),)
                    and np.all(np.isfinite(radii) & (radii >= 0)), "Invalid threshold")
            if m in ("G1", "G2"):
                require(np.all(radii == radii[0]), "Expected global radius")
            tag = m+"_out" if b is None else (
                f"budget_{round(1000*b)}_{m}_out" if family != "DoS" else None)
            ko[m], uo[m] = [replay(d, m, radii, tag) for d in (known, unknown)]
            y = known["y"]
            counts = dict(pass_n=(uo[m] == 0).sum(), reject_n=(uo[m] < 0).sum(),
                          as_attack_n=(uo[m] > 0).sum(), retained=(ko[m] >= 0).sum(),
                          false_alarms=(ko[m][y == 0] != 0).sum(), correct_n=(ko[m] == y).sum())
            counts.update({"correct_n_"+c: ((ko[m] == i) & (y == i)).sum() for i, c in enumerate(classes)})
            for key, value in counts.items():
                require(result[key] == value, f"Count mismatch: {family}/{label}/{m}/{key}")
            require(np.isclose(result["attack_pass"], (ko[m][y > 0] == 0).mean(), rtol=0, atol=1e-12),
                    "Known attack pass mismatch")
            configs[m] = (row["q"], radii)
        yield label, classes, known, unknown, configs, ko, uo
