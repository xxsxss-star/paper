"""Offline exact-search, validation and archive regression checks."""
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from ..e0 import source, test_e0
from ..e1.storage import read, write, inventory
from ..seeds import SeedFold
from ..e8 import fold, run as e8, test_e8
from ..e5 import run as e5
from . import run


class Sensitivity(unittest.TestCase):
    def test_rerun_selection(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            outputs = root/"outputs/research_1"
            def mark(folder, key):
                folder.mkdir(parents=True, exist_ok=True)
                write(folder/"complete.json", dict(key=key))
                return run.digest(folder)

            for suffix in ("", "_rerun"):
                data = root/"data/research_1"/("e0"+suffix)
                fit = outputs/("e1"+suffix)/"fit/C4"
                archive = outputs/("e5_68d"+suffix)/"dos/seed_42"
                e0 = mark(data, suffix)
                write(data/"split_manifest.json", dict(holdout="DoS", seed=42))
                c4 = mark(fit, dict(e0=e0))
                (fit/"best.pt").touch()
                lock = mark(archive/"locked", dict(e0=e0, c4=c4, m=10))
                ev = mark(archive/"evaluation", lock)
                summary = mark(archive/"summary", ev)
            with self.assertRaisesRegex(ValueError, "ambiguous frozen archives"):
                run.locate(root, "dos", 42)
            source = outputs/"supplement_ab/run"
            source.mkdir(parents=True)
            write(source/"sources.json", {"42": dict(e0=str(data), e5=str(archive))})
            self.assertEqual(run.locate(root, "dos", 42)[2], archive)
            original = outputs/"e5_68d/dos/seed_42"
            write(source/"sources.json", {"42": dict(e0=str(data.with_name("e0")), e5=str(original))})
            mark(outputs/"e7_68d/dos/seed_42/locked", dict(e0=e0, c4=c4, e5_summary=summary))
            self.assertEqual(run.locate(root, "dos", 42)[2], archive)
            self.assertEqual(run.locate(root, "dos", 42, original)[2], original)
            mark(archive/"evaluation", dict(bad=True))
            with self.assertRaisesRegex(ValueError, "Stage mismatch"):
                run.locate(root, "dos", 42)

    def test_multiblock(self):
        rng = np.random.default_rng(19)
        x = rng.normal(size=(59, 64))
        q = rng.normal(size=(11, 64))
        x[:10] = x[0]
        actual = run.nearest(x, q, test_e8.CPU, block=7, batch=4)
        expected = np.sort(np.linalg.norm(q[:, None]-x, axis=2), axis=1)[:, [4, 9, 19]]
        np.testing.assert_allclose(actual, expected, atol=1e-12)
        for i, k in enumerate(run.KS):
            np.testing.assert_array_equal(actual[:, i], e5.kth(x, q, test_e8.CPU, k, block=7, batch=4))
        with self.assertRaises(ValueError):
            run.nearest(x[:19], q, test_e8.CPU)

    def test_independent_selection(self):
        y = np.repeat(np.arange(6), 100)
        val = dict(y=y, pred=y)
        for k, offset in zip(run.KS, (0, 10, 20)):
            x = np.tile(np.arange(100), 6)+offset
            val[f"local_true_{k}"] = x
            val[f"local_{k}"] = x.copy()
        val["local_5"][:100] = 98
        val["local_20"][:100] = 120
        grids, points = run.calibrate(val, test_e8.CLASSES)
        self.assertEqual(len(grids), 15)
        self.assertEqual([p["q"] for p in points], [.98, .96, None])
        self.assertEqual(points[2]["status"], "infeasible")

    def test_archive(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
                patch.object(fold, "LABELS", test_e8.LABELS), \
                patch.object(e8.training, "train", side_effect=test_e8.identity):
            root = Path(tmp)
            data = test_e8.fixture(root/"data/research_1")
            archive = root/"outputs/research_1/e8_68d/portscan/seed_42"
            e8.execute(fold.PortFold(data), archive, test_e8.CPU)
            paths = run.locate(root, "portscan", 42)
            out = root/"e10"
            args = (paths, "portscan", 42, out, test_e8.CPU)
            result = run.execute(*args)
            self.assertEqual(len(result["metrics"]), 3)
            self.assertEqual(len(result["comparisons"]), 4)
            self.assertEqual(len(test_e8.csv_rows(out/"locked/candidates.csv")), 15)
            with patch.object(run, "scores", side_effect=AssertionError):
                self.assertEqual(result, run.execute(*args))
            run.report.publish(out, {("PortScan", 42): result})
            self.assertIn("PortScan", (out/"report.md").read_text())
            with np.load(out/"evaluation/unknown_test.npz") as z:
                d = dict(z)
            d["local_10"][:] = 999
            d["pred"][:] = 0
            anchor = read(out/"locked/boundaries.json")["choices"][1]
            with self.assertRaisesRegex(ValueError, "mismatch|differ"):
                run.verify("unknown_test", d, archive, anchor)
            (out/"locked/boundaries.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "modified outputs"):
                run.execute(*args)

    def test_twelve_folds(self):
        ds = test_e0.fixture()
        ds.audit["files"] = [{"file": f"{i}.csv"} for i in range(8)]
        for family in run.FAMILIES.values():
            idx = np.flatnonzero(ds.family == source.FAMILIES.index(family))
            sub = [i for i, (c, _) in enumerate(source.LABELS.values()) if c == family]
            ds.subtype[idx] = np.resize(sub, len(idx))
        sizes = np.bincount(ds.subtype, minlength=len(source.LABELS))
        labels = {k: (v[0], int(n)) for (k, v), n in zip(source.LABELS.items(), sizes)}
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
                patch.object(fold, "LABELS", labels), patch.object(run.training, "ARMS", ["C4"]), \
                patch.object(run.training, "train", side_effect=test_e8.identity):
            root = Path(tmp)
            results = {}
            for slug, family in run.FAMILIES.items():
                for seed in run.SEEDS:
                    suffix = Path(slug)/f"seed_{seed}"
                    path = root/"data/research_1/e0_85_68d"/suffix
                    test_e0.run_fold(ds, path, family, seed, "test")
                    for split in ("train", "validation", *run.e7.SPLITS):
                        f = path/(split+".npz")
                        with np.load(f) as z:
                            d = dict(z)
                        x = d["X"]
                        x[:] = 0
                        x[:, :6] = np.eye(6)[d["y"]]
                        x[np.arange(len(x)), (d["y"]+1) % 6] += np.arange(len(x)) % 20 * .0001
                        np.savez(f, **d)
                    marker = path/"complete.json"
                    write(marker, dict(read(marker), sha256=inventory(path)))
                    out = root/"outputs/research_1"
                    if slug == "dos":
                        data = SeedFold(path, seed)
                        c4 = out/"e1_68d"/suffix
                        e5.e1.execute(data, c4, test_e8.CPU, fit_only=True)
                        e5.execute(data, c4/"fit/C4", out/"e5_68d"/suffix, test_e8.CPU)
                    else:
                        e8.execute(fold.HoldoutFold(path, seed, family),
                                   out/"e8_68d"/suffix, test_e8.CPU)
                    inputs = run.locate(root, slug, seed)
                    results[family, seed] = run.execute(inputs, slug, seed, root/"e10"/suffix, test_e8.CPU)
            run.report.publish(root, results)
            self.assertEqual(len(test_e8.csv_rows(root/"metrics.csv")), 36)
            self.assertEqual(len(test_e8.csv_rows(root/"subtypes.csv")), 72)
            self.assertEqual(len(test_e8.csv_rows(root/"comparisons.csv")), 48)
