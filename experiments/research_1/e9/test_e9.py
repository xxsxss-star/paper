"""Exercise the audit with temporary E8 outputs only."""
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from ..e1.storage import read, write
from ..e8 import fold, run as e8, test_e8
from . import audit, run


class Audit(unittest.TestCase):
    def test_four_outcomes_and_empty_denominator(self):
        y = np.array([0, 1, 1, 1, 1, 2])
        pred = np.array([0, 0, 0, 0, 0, 1])
        old = np.array([0, 0, -1, 0, -1, 1])
        new = np.array([0, 0, 0, -1, -1, 1])
        all_rows, a, b = audit.paired(y, pred, old, new, ["Normal", "A", "B"])
        self.assertEqual([a[k] for k in ("both_pass", "m2_only", "m0_only", "both_alert")],
                         [1, 1, 1, 1])
        self.assertEqual(all_rows["net"], 0)
        self.assertEqual(all_rows["M2_rate"], .4)
        self.assertEqual(all_rows["M2_conditional"], .5)
        self.assertIsNone(b["M0_conditional"])

    def test_center_grid_and_infeasible(self):
        y = np.repeat(np.arange(6), 100)
        x = np.tile(np.arange(100) // 3, 6)/40
        val = dict(y=y, pred=y.copy(), center=x.copy(), center_true=x)
        val["pred"][:2] = 1
        val["center"][:2] = 1
        grid = audit.grid(val, "M0")
        self.assertEqual(len(grid), 501)
        self.assertIsNone(audit.fine.select(grid, .01)["q"])
        for row in grid:
            out, _ = audit.protocol.verdict(val, row)
            self.assertEqual(row["val_far"], (out[:100] != 0).mean())
            self.assertEqual(row["val_krr"], (out >= 0).mean())
            self.assertEqual(row["radii"][0], np.quantile(x[:100], row["q"], method="higher"))

    def test_pipeline(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
                patch.object(fold, "LABELS", test_e8.LABELS), \
                patch.object(e8.training, "train", side_effect=test_e8.identity):
            base = Path(tmp)
            data = base/"data/portscan/seed_17"
            data.parent.mkdir(parents=True)
            test_e8.fixture(base, 17).rename(data)
            path = data/"known_test.npz"
            with np.load(path) as z:
                d = dict(z)
            d["X"][20:22, :6] = np.eye(6)[0]
            d["X"][21, 1] = 5e-5
            d["overlap_train"] = np.zeros(120, bool)
            d["overlap_train_after"][20] = True
            np.savez(path, **d)
            manifest = data/"split_manifest.json"
            write(manifest, dict(read(manifest), files=[f"{i}.csv" for i in range(8)]))
            test_e8.seal(data, 17)
            root = base/"e8/portscan/seed_17"
            e8.execute(fold.PortFold(data, 17), root, test_e8.CPU)
            out = base/"audit"
            args = (base/"e8", [base/"data"], out, ["portscan"], [17], 1)
            run.execute(*args)
            run.execute(*args)
            result = out/"portscan/seed_17"
            self.assertEqual(len(test_e8.csv_rows(result/"m0_candidates.csv")), 501)
            rows = test_e8.csv_rows(result/"metrics.csv")
            self.assertEqual(len(rows), 30)
            samples = test_e8.csv_rows(result/"samples.csv")
            self.assertEqual(len(samples), 12)
            self.assertEqual([s["exact"] for s in samples[:2]], ["True", "False"])
            self.assertEqual([s["near"] for s in samples[:2]], ["False", "True"])
            self.assertTrue((out/"summary_portscan_17/report.md").is_file())
            saved = read(root/"evaluation/results.json")["metrics"]
            for r in rows:
                if r["setting"] == "main":
                    m, = [v for v in saved if v["method"] == r["method"]]
                    self.assertEqual(int(r["attack_pass_n"]), m["attack_pass_n"])
            with self.assertRaisesRegex(ValueError, "No matching E0"):
                run.execute(base/"e8", [base/"wrong"], out, ["portscan"], [17])
            (root/"locked/validation.npz").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "Modified file"):
                run.execute(base/"e8", [], base/"other", ["portscan"], [17])

    def test_nine_folds_from_e0(self):
        from ..e0 import test_e0, source
        ds = test_e0.fixture()
        ds.audit["files"] = [{"file": f"{i}.csv"} for i in range(8)]
        ftp = np.flatnonzero(ds.family == source.FAMILIES.index("Brute Force"))
        ds.subtype[ftp[25:]] = list(source.LABELS).index("SSH-Patator")
        counts = np.bincount(ds.subtype, minlength=len(source.LABELS))
        labels = {k: (v[0], int(n)) for (k, v), n in zip(source.LABELS.items(), counts)}
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
                patch.object(fold, "LABELS", labels), patch.object(e8.training, "EPOCHS", 1):
            base = Path(tmp)
            for slug, family in audit.FAMILIES.items():
                for seed in run.cross.SEEDS:
                    suffix = Path(slug)/f"seed_{seed}"
                    path = base/"data"/suffix
                    test_e0.run_fold(ds, path, family, seed, "test")
                    obj = fold.HoldoutFold(path, seed, family)
                    e8.execute(obj, base/"e8"/suffix, test_e8.CPU)
            args = (list(audit.FAMILIES), run.cross.SEEDS, 1)
            run.execute(base/"e8", [base/"data"], base/"out", *args)
            run.execute(base/"e8", [], base/"scores", *args)
            full = base/"out/summary"
            self.assertEqual((full/"metrics.csv").read_bytes(),
                             (base/"scores/summary/metrics.csv").read_bytes())
            self.assertEqual(len(test_e8.csv_rows(full/"metrics.csv")), 270)
            self.assertIn("共 9 折", (full/"report.md").read_text())
