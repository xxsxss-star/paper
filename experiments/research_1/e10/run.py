"""E10: one exact classwise search, three independent K2 calibrations."""
import argparse
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from common.checksums import sha256
from ..e1 import metrics, training, storage
from ..e1.run import ROOT
from ..e1.storage import read, stage, table, write
from ..e7 import run as e7
from ..e8 import fold, protocol
from ..e8_a.archive import checked, digest, linked, require
from . import report

KS = (5, 10, 20)
SEEDS = (42, 17, 2026)
FAMILIES = {"dos": "DoS", "portscan": "PortScan", "brute_force": "Brute Force", "ddos": "DDoS"}


def resolve_dos(outputs, seed, matches):
    """Prefer the E7 replay anchor, then the recorded supplement B input."""
    marker = outputs/"e7_68d/dos/seed_42/locked/complete.json"
    if seed == 42 and marker.is_file():
        key = read(marker)["key"]
        for path, fit, archive in matches:
            summary = archive/"summary"
            if ((summary/"complete.json").is_file() and digest(summary) == key["e5_summary"]
                    and digest(path) == key["e0"] and digest(fit) == key["c4"]):
                linked(summary, digest(archive/"evaluation"))
                print("DoS/42 matched E7:", archive, flush=True)
                return path, fit, archive
    else:
        # Supplement A can point at another rerun. Only use the B seed entry.
        refs = set()
        for file in (outputs/"supplement_ab").glob("*/sources.json"):
            entry = read(file).get(str(seed), {})
            if entry.get("e5") and entry.get("e0"):
                refs.add((Path(entry["e5"]).resolve(), Path(entry["e0"]).resolve()))
        selected = [(p, f, a) for p, f, a in matches if (a.resolve(), p.resolve()) in refs]
        if len(selected) == 1:
            print(f"DoS/{seed} matched supplement B:", selected[0][2], flush=True)
            return selected[0]
    options = "\n".join(f"  {a}  (E0: {p}, C4: {f})" for p, f, a in matches)
    raise ValueError(f"dos/{seed}: ambiguous frozen archives. Select --e5-root from:\n{options}")


def locate(root, slug, seed, e5_root=None):
    """Match by marker hashes, including E5 reruns and alternative E0 roots."""
    outputs, data = [root/p/"research_1" for p in ("outputs", "data")]
    if slug == "dos":
        fits = {sha256(p): p.parent for p in sorted(outputs.rglob("fit/C4/complete.json"))
                if (p.parent/"best.pt").is_file()}
        choices = []
        markers = (e5_root.rglob("locked/complete.json") if e5_root else
                   outputs.glob("e5_68d*/**/locked/complete.json"))
        for marker in sorted(markers):
            if not (marker.parent.parent/"evaluation/complete.json").is_file():
                continue
            key = read(marker)["key"]
            if key["c4"] in fits and key["m"] == 10:
                choices.append((marker.parent.parent, fits[key["c4"]]))
    else:
        archive = outputs/"e8_68d"/slug/f"seed_{seed}"
        choices = [(archive, archive/"fit/C4")]
    paths = {sha256(p.parent/"complete.json"): p.parent for p in sorted(data.rglob("split_manifest.json"))
             if (p.parent/"complete.json").is_file()}
    matches = []
    for archive, fit in choices:
        cfg = read(fit/"complete.json")["key"]
        path = paths.get(cfg["e0"])
        if path is None:
            continue
        m = read(path/"split_manifest.json")
        if (m["holdout"], m["seed"]) != (FAMILIES[slug], seed):
            continue
        lock = archive/"locked"
        if slug == "dos":
            require(read(lock/"complete.json")["key"]["e0"] == digest(path), "E5/E0 mismatch")
            linked(archive/"evaluation", digest(lock))
        else:
            linked(lock, digest(fit))
            chain = {s: linked(archive/s, digest(lock)) for s in e7.SPLITS}
            linked(archive/"evaluation", dict(chain, locked=digest(lock)))
        matches.append((path, fit, archive))
    require(matches, f"{slug}/{seed}: missing matching E0, C4 and E5/E8 archive under {root}")
    if len({digest(a/"evaluation") for _, _, a in matches}) > 1:
        return resolve_dos(outputs, seed, matches)
    return matches[0]


def nearest(train, query, device, block=65536, batch=1024):
    """Keep the 20 smallest values across blocks, matching E5's FP64 cdist."""
    require(len(train) >= max(KS), "A training class has fewer than 20 rows")
    x = torch.as_tensor(train, device=device, dtype=torch.float64)
    out = np.empty((len(query), len(KS)))
    for start in range(0, len(query), batch):
        q = torch.as_tensor(query[start:start+batch], device=device, dtype=x.dtype)
        best = q.new_full((len(q), max(KS)), float("inf"))
        for part in x.split(block):
            dist = torch.cdist(q, part, compute_mode="use_mm_for_euclid_dist")
            top = dist.topk(min(len(part), max(KS)), largest=False, sorted=False).values
            del dist
            best = torch.cat((best, top), 1).topk(max(KS), largest=False, sorted=False).values
        out[start:start+len(q)] = best.sort(dim=1).values[:, [k-1 for k in KS]].cpu().numpy()
        if (start//batch+1) % 64 == 0:
            print(f"  {start+len(q):,}/{len(query):,}", flush=True)
    require(np.isfinite(out).all() and np.all(np.diff(out, axis=1) >= 0), "Invalid neighbour distances")
    return out


def scores(data, split, model, groups, device):
    print("Scoring", split, flush=True)
    d = data.load(split)
    d.update(training.infer(model, torch.as_tensor(d.pop("X"), device=device)))
    z = d.pop("z")
    for key, field in [("pred", "local"), ("y", "local_true")]:
        if key == "y" and split != "validation":
            continue
        require(np.all((d[key] >= 0) & (d[key] < len(groups))), "Invalid class index")
        distances = np.empty((len(z), len(KS)))
        for i, train in enumerate(groups):
            rows = np.flatnonzero(d[key] == i)
            if len(rows):
                distances[rows] = nearest(train, z[rows], device)
        for j, k in enumerate(KS):
            d[f"{field}_{k}"] = distances[:, j]
    return d


def view(data, k):
    batch = dict(data, local=data[f"local_{k}"])
    if "local_true_10" in data:
        batch["local_true"] = data[f"local_true_{k}"]
    return batch


def calibrate(val, classes):
    grids, choices = [], []
    for k in KS:
        rows = protocol.coarse(view(val, k), "M2", classes)
        grids.extend(dict(k=k, **protocol.flat(row, classes)) for row in rows)
        choices.append(dict(k=k, **protocol.pick(rows, "K2")))
    return grids, choices


def freeze(folder, val, classes, archive, dos):
    grids, choices = calibrate(val, classes)
    original = read(checked(archive/"locked", "boundaries.json"))
    anchor = original["M2"] if dos else next(r for r in original["main"] if r["method"] == "M2")
    point = next(r for r in choices if r["k"] == 10)
    require(point["q"] is not None and point["q"] == anchor["q"] and
            np.allclose(point["radii"], anchor["radii"], rtol=0, atol=1e-12),
            "k=10 calibration differs from frozen M2")
    write(folder/"boundaries.json", dict(classes=list(classes), choices=choices))
    table(folder/"candidates.csv", grids)
    np.savez(folder/"validation.npz", **val)


def verify(split, batch, archive, anchor):
    with np.load(checked(archive/"evaluation", split+"_decisions.npz")) as old:
        for key in ("file_id", "source_row", "y", "pred"):
            require(np.array_equal(batch[key], old[key]), f"{split}: mismatch in {key}")
        out, _ = protocol.verdict(view(batch, 10), anchor)
        require(np.array_equal(out, old["M2_out"]), f"{split}: k=10 decisions differ from M2")


def evaluate(folder, batches, choices, data):
    known, unknown = batches
    classes = data.classes
    rows, subtypes, comparisons = [], [], []
    outputs = {}
    for point in choices:
        k = point["k"]
        row, ko, uo = protocol.measure(view(known, k), view(unknown, k), point, classes)
        rows.append(row)
        if ko is None:
            continue
        require(row["reject_n"]+row["pass_n"]+row["as_attack_n"] == len(uo), "Unknown counts")
        outputs[k] = (ko, uo)
        known[f"out_{k}"], unknown[f"out_{k}"] = ko, uo
        bot = known["y"] == classes.index("Bot")
        row["bot_pass_n"] = int((bot & (ko == 0)).sum())
        for name in data.omitted:
            part = uo[unknown["subtype_id"] == data.subtypes.index(name)]
            subtypes.append(dict(k=k, subtype=name, pass_n=int((part == 0).sum()),
                                 reject_n=int((part < 0).sum()), as_attack_n=int((part > 0).sum()),
                                 **metrics.unknown_rates(part)))
    for k, (ko, uo) in outputs.items():
        if k == 10:
            continue
        for name, a, b in (("unknown", outputs[10][1], uo), ("known_attack", outputs[10][0], ko)):
            mask = known["y"] > 0 if name == "known_attack" else np.ones(len(a), bool)
            added = int((mask & (a != 0) & (b == 0)).sum())
            recovered = int((mask & (a == 0) & (b != 0)).sum())
            comparisons.append(dict(k=k, population=name, added=added, recovered=recovered,
                                    net=added-recovered))
    for split, d in zip(e7.SPLITS, batches):
        np.savez(folder/(split+".npz"), **d)
    write(folder/"results.json", dict(metrics=rows, subtypes=subtypes, comparisons=comparisons))


def execute(paths, slug, seed, out, device):
    path, fit, archive = paths
    family = FAMILIES[slug]
    data = fold.HoldoutFold(path, seed, family)
    cfg = read(fit/"complete.json")["key"]
    require(cfg["arm"] == "C4" and cfg["e0"] == data.identity and
            tuple(cfg["classes"]) == data.classes, "Wrong training inputs or class order")
    weights = checked(fit, "best.pt")
    key = dict(family=family, seed=seed, ks=list(KS), e0=data.identity, fit=digest(fit),
               original=digest(archive/"locked"), paths=[str(p.resolve()) for p in paths],
               numpy=np.__version__, torch=str(torch.__version__), device=str(device),
               code={str(Path(f).relative_to(ROOT)): sha256(Path(f)) for f in
                     (__file__, fold.__file__, protocol.__file__, training.__file__, metrics.__file__,
                      e7.__file__, storage.__file__, e7.fixed.__file__, e7.e5.__file__)})
    lock, ev = out/"locked", out/"evaluation"
    if not (ev/"complete.json").exists():
        model = training.BaselineMLP(68, len(data.classes)).to(device)
        model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
        train = data.load("train")
        z = training.infer(model, torch.as_tensor(train["X"], device=device))["z"]
        groups = [z[train["y"] == i] for i in range(len(data.classes))]
        del train, z
        require(min(map(len, groups)) >= max(KS), "Not enough training rows")

        def score(split):
            return scores(data, split, model, groups, device)
    else:
        require((lock/"complete.json").is_file(), "Evaluation without calibration")
    stage(lock, key, lambda p: freeze(p, score("validation"), data.classes, archive, slug == "dos"))
    points = read(lock/"boundaries.json")["choices"]
    anchor = next(r for r in points if r["k"] == 10)

    def test(folder):
        if "validation" not in data.ids:
            data.load("validation")
        batches = []
        for split in e7.SPLITS:
            batch = score(split)
            verify(split, batch, archive, anchor)
            batches.append(batch)
        evaluate(folder, batches, points, data)

    stage(ev, dict(lock=digest(lock), original=digest(archive/"evaluation")), test)
    return read(ev/"results.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--e5-root", type=Path, help="Restrict DoS archive search to one E5 tree")
    parser.add_argument("--check", action="store_true", help="Check frozen inputs only")
    args = parser.parse_args()
    os.umask(0o077)
    root = args.root.resolve()
    output = args.output or root/"outputs/research_1/e10_68d"
    jobs = {}
    for slug in [args.family] if args.family else FAMILIES:
        for seed in [args.seed] if args.seed else SEEDS:
            paths = locate(root, slug, seed, args.e5_root)
            for p in paths:
                require(not output.resolve().is_relative_to(p.resolve()), "Use a separate output")
            checked(paths[1], "best.pt")
            fold.HoldoutFold(paths[0], seed, FAMILIES[slug])
            jobs[slug, seed] = paths
            print(slug, seed, *paths, flush=True)
    if args.check:
        return
    require(torch.cuda.is_available(), "CUDA required on experiment server")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    results, keys = {}, {}
    for (slug, seed), paths in jobs.items():
        dest = output/slug/f"seed_{seed}"
        results[FAMILIES[slug], seed] = execute(paths, slug, seed, dest, torch.device("cuda"))
        keys[f"{slug}/{seed}"] = digest(dest/"evaluation")
    name = "summary" if len(jobs) == 12 else f"summary_{args.family or 'all'}_{args.seed or 'all'}"
    stage(output/name, dict(inputs=keys, report=sha256(Path(report.__file__))),
          lambda p: report.publish(p, results))
    print(output/name/"report.md")
