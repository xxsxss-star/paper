"""Test paired attribution and the actual E0 -> E8 -> cross-split archive path."""
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from ..e0 import source, test_e0
from ..e1.storage import inventory, read, write
from ..e8 import fold, run, test_e8
from . import cross_holdout as ch


class CrossHoldout(unittest.TestCase):
    def test_pair(self):
        def batch(pred, out):
            return dict(pred=np.array(pred), rank=np.array([.9, .6, .8, .1]),
                        subtype=np.zeros(4), ids=np.arange(1, 5, dtype=np.uint64), group=np.arange(4),
                        near=np.zeros(4, bool), exact=np.zeros(4, bool),
                        **dict.fromkeys(("main", "K1", *[f"{v:.1%}" for v in ch.ar.BUDGETS]), np.array(out)))
        a, b = batch([0, 1, 0, 0], [-1, 1, 0, 0]), batch([0, 0, 2, 0], [0, 0, 2, -1])
        a["near"][0] = b["exact"][3] = True
        b["rank"][0] = .4
        tables = {k: [] for k in ("matrix", "decomposition", "shifts", "concentration", "sources")}
        ch.pair(a, b, np.ones(4, bool), {}, tables, ["file"])
        row = tables["decomposition"][0]
        self.assertEqual([row[k] for k in ("added", "recovered", "net", "clean_n")], [2, 2, 0, 2])
        self.assertEqual(tables["matrix"][2]["pass"], 1)
        self.assertEqual(tables["shifts"][1]["median_shift_pp"], -50)
        self.assertEqual(tables["concentration"][0]["top5"], 2)
        a["ids"][0] = 20
        with self.assertRaisesRegex(ValueError, "mismatch"):
            ch.compare({42: a, 17: b}, ([], {}), tables)

    def test_pipeline(self):
        ds = test_e0.fixture()
        ds.audit["files"] = [{"file": f"{i}.csv"} for i in range(8)]
        ftp = np.flatnonzero(ds.family == source.FAMILIES.index("Brute Force"))
        ds.subtype[ftp[25:]] = list(source.LABELS).index("SSH-Patator")
        counts = np.bincount(ds.subtype, minlength=len(source.LABELS))
        labels = {k: (v[0], int(n)) for (k, v), n in zip(source.LABELS.items(), counts)}
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
                patch.object(fold, "LABELS", labels), patch.object(run.training, "train", side_effect=test_e8.identity):
            base = Path(tmp)
            for slug, family in ch.FAMILIES.items():
                for seed in ch.cross.SEEDS:
                    suffix = Path(slug)/f"seed_{seed}"
                    path = base/"data"/suffix
                    test_e0.run_fold(ds, path, family, seed, "test")
                    # Ensure every validation budget has a feasible point. Reverse
                    # the final archive to exercise source matching, not row order.
                    for split in ("train", "validation", "known_test", "unknown_test"):
                        file = path/(split+".npz")
                        with np.load(file) as z:
                            batch = dict(z)
                        x = batch["X"]
                        x[:] = 0
                        x[:, :6] = np.eye(6)[batch["y"]]
                        if split == "unknown_test":
                            x[:20, :6] = np.eye(6)[0]
                            batch["overlap_train_after"][:] = True
                            if seed == 42:
                                x[0, 1] = .1
                                batch["overlap_train_after"][0] = False
                            if seed == 2026:
                                batch = {k: v[::-1] for k, v in batch.items()}
                        np.savez(file, **batch)
                    marker = path/"complete.json"
                    write(marker, dict(read(marker), sha256=inventory(path)))
                    run.execute(fold.HoldoutFold(path, seed, family), base/"e8"/suffix, test_e8.CPU)
                args = (slug, base/"e8", [base/"data"], base/"out", 1)
                ch.execute(*args)
                out = base/"out"/(slug+"_cross")
                n = len(ch.holdout.LABELS[family])
                self.assertEqual(len(test_e8.csv_rows(out/"matrix.csv")), n*3*7*5*3)
                self.assertEqual(len(test_e8.csv_rows(out/"decomposition.csv")), n*3*7)
                self.assertEqual("SSH-Patator" in (out/"report.md").read_text(), n == 2)
                with np.load(out/"matched.npz") as z:
                    self.assertEqual(len(z["ids"]), 40)
                result = test_e8.csv_rows(out/"decomposition.csv")
                self.assertEqual(sum(int(r["net"]) for r in result if r["setting"] == "main"
                                     and r["seed"] == "42" and r["target"] == "2026"), 1)
                ch.execute(*args)
                (path/"train.npz").write_bytes(b"tamper")
                with self.assertRaisesRegex(ValueError, "E0 mismatch"):
                    ch.execute(*args)
