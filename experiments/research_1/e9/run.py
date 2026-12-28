"""E9: read-only E8 replay with a validation-only M0 budget sweep."""
import argparse
import os
from pathlib import Path

import numpy as np
import scipy

from common.checksums import sha256
from ..e1.storage import read, stage, table, write
from ..e8 import protocol
from ..e8_a import archive as ar, cross
from ..e8_a.archive import require
from . import audit, details, report

BASE = Path(__file__).resolve().parents[3]
E8 = BASE/"outputs/research_1/e8_68d"
DATA = [BASE/"data/research_1"/n for n in ("e0_85_68d", "e0_85_68d_e8")]
OUT = BASE/"outputs/research_1/e9_68d"


def compute(folder, root, path, family, seed, workers):
    classes, val, choices, original, grid = audit.calibrate(root, family, seed)
    table(folder/"m0_candidates.csv", [protocol.flat(r, classes) for r in grid])
    write(folder/"choices.json", [dict(setting=s, **r) for (s, m), r in choices.items()])
    known, unknown = [audit.load_batch(root, split, classes) for split in ar.SPLITS]
    ids = np.concatenate([d["id"] for d in (val, known, unknown)])
    require(len(np.unique(ids)) == len(ids), "Overlapping validation/test sources")
    ko, uo = [audit.replay(root, split, d, choices, original)
              for split, d in zip(ar.SPLITS, (known, unknown))]
    tables = {k: [] for k in ("metrics", "pairs", "samples", "profiles")}
    audit.summarize(classes, choices, known, ko, uo, tables)
    details.trace(path, workers, classes, val, choices, known, ko, tables)
    for name, rows in tables.items():
        for row in rows:
            row.update(family=family, seed=seed)
        if rows:
            table(folder/(name+".csv"), rows)
    write(folder/"summary.json", {k: v for k, v in tables.items() if k != "samples"})


def execute(e8, data, output, families, seeds, workers=2):
    require(workers > 0, "Expected positive workers")
    for src in [e8, *data]:
        require(not output.resolve().is_relative_to(src.resolve()), "Use separate output")
    source = [Path(m.__file__) for m in (audit, details, report, ar, cross, protocol, audit.fine)]
    version = {str(p.relative_to(BASE)): sha256(p) for p in source+[Path(__file__)]}
    inputs, summaries = [], []
    for slug in families:
        family = audit.FAMILIES[slug]
        for seed in seeds:
            root = e8/slug/f"seed_{seed}"
            out = output/slug/f"seed_{seed}"
            print(f"E9: {family}/{seed}", flush=True)
            path = cross.locate(root, seed, [d/slug for d in data]) if data else None
            key = dict(family=family, seed=seed, code=version, numpy=np.__version__,
                       scipy=scipy.__version__, root=str(root.resolve()), epsilon=details.EPS,
                       data=str(path.resolve()) if path else None,
                       stages={n: ar.digest(root/n) for n in
                               ("fit/C4", "locked", "known_test", "unknown_test", "evaluation")})
            stage(out, key, lambda folder: compute(folder, root, path, family, seed, workers))
            inputs.append(dict(family=family, seed=seed, digest=ar.digest(out)))
            summaries.append(read(ar.checked(out, "summary.json")))
    name = "summary" if tuple(families) == tuple(audit.FAMILIES) and tuple(seeds) == cross.SEEDS else (
        "summary_"+"-".join(families)+"_"+"-".join(map(str, seeds)))
    stage(output/name, inputs, lambda folder: report.publish(folder, summaries, bool(data)))
    print("E9 complete:", output/name/"report.md")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family", choices=audit.FAMILIES)
    p.add_argument("--seed", type=int, choices=cross.SEEDS)
    p.add_argument("--e8-root", type=Path, default=E8)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--output", type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--data-root", type=Path, action="append")
    group.add_argument("--scores-only", action="store_true")
    args = p.parse_args()
    os.umask(0o077)
    data = [] if args.scores_only else args.data_root or DATA
    out = args.output or (OUT.with_name("e9_scores_68d") if args.scores_only else OUT)
    execute(args.e8_root, data, out, [args.family] if args.family else list(audit.FAMILIES),
            [args.seed] if args.seed else cross.SEEDS, args.workers)
