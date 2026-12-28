"""Check fast calibration against per-record E7 decisions, including threshold ties."""
import csv
import io
import unittest
import warnings
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from ..e1 import test_fixed95
from ..e1.storage import read, write
from ..e5 import run as e5
from ..e7 import run as e7
from . import run


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class TestBudgets(unittest.TestCase):
    def test_sorted_grid_vs_direct_decisions(self):
        rng = np.random.default_rng(42)
        y = np.repeat(np.arange(6), 300)
        pred = y.copy()
        pred[::27] = (pred[::27]+1) % 6
        val = dict(y=y, pred=pred, all=rng.integers(0, 100, len(y)),
                   local_true=rng.integers(0, 200, len(y)), local=rng.integers(0, 200, len(y)))
        for m in run.METHODS:
            grid = run.validation_grid(val, m)
            self.assertEqual(len(grid), 501)
            for r in grid[::17]+grid[-1:]:
                scope, grouped = e7.METHODS[m]
                d = val["local_true" if scope == "local" else "all"]
                expected = [np.quantile(d[y == i] if grouped else d, r["q"], method="higher")
                            for i in range(6)]
                np.testing.assert_array_equal(r["radii"], expected)
                out, _ = e7.verdict(val, r)
                self.assertEqual(r["val_krr"], np.mean(out >= 0))
                self.assertEqual(r["val_far"], np.mean(out[y == 0] != 0))

    def test_minimum_feasible_or_missing(self):
        rows = [dict(q=.95, val_krr=.94, val_far=.02), dict(q=.96, val_krr=.95, val_far=.02),
                dict(q=.97, val_krr=.96, val_far=.017)]
        self.assertEqual(run.select(rows, .02)["q"], .96)
        missing = run.select(rows, .01)
        self.assertIsNone(missing["q"])
        self.assertEqual(missing["val_q"], .97)
        self.assertAlmostEqual(missing["far_gap"], .007)

    def test_same_budget_pairs(self):
        rows = [dict(method=m, budget=b, q=.98, limiting_class="Bot",
                     **{k: i for k in ("pass_n", "reject_n", "as_attack_n", "false_alarms", "retained")},
                     **{k: i*.001 for k in (*e7.DELTAS, "val_far", "val_krr", "correct_accept")})
                for b in run.BUDGETS for i, m in enumerate(run.METHODS)]
        rows[0]["q"] = None
        pairs = list(run.pairs(rows))
        self.assertEqual(len(pairs), 25)
        self.assertNotIn("far_pp", pairs[4])
        self.assertEqual(pairs[-1]["contrast"], "M2-G1")
        self.assertAlmostEqual(pairs[-1]["far_pp"], .3)
        self.assertEqual(pairs[-1]["pass_n_delta"], 3)

    def test_real_e5_e7_pipeline(self):
        original = test_fixed95.fixture

        def bigger(folder):
            original(folder)
            path = folder/"train.npz"
            with np.load(path) as batch:
                rows = {k: np.tile(batch[k], (3, 1) if k == "X" else 3) for k in batch}
            rows["source_row"] = np.arange(len(rows["y"]))
            np.savez(path, **rows)
            manifest = read(folder/"split_manifest.json")
            train = manifest["splits"]["train"]
            train["rows"] *= 3
            train["families"] = {k: v*3 for k, v in train["families"].items()}
            write(folder/"split_manifest.json", manifest)

        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), warnings.catch_warnings(), \
                patch.object(test_fixed95, "fixture", bigger):
            warnings.filterwarnings("ignore", message=".*distinct clusters.*")
            root = Path(tmp)
            fold, fit, prior, device = test_fixed95.inputs(root)
            source, out = root/"e7", root/"e7_4"
            e5.execute(fold, fit/"C4", prior, device)
            e7.execute(fold, fit/"C4", prior, source, device)
            with patch.object(e5, "kth", side_effect=AssertionError), \
                    patch.object(run, "test_data", side_effect=AssertionError):
                run.execute(source, out, check=True)
                self.assertFalse(out.exists())
            read_test = run.test_data

            def guarded(*args):
                self.assertTrue((out/"locked/complete.json").is_file())
                return read_test(*args)

            with patch.object(run, "test_data", side_effect=guarded), \
                    patch.object(e5, "kth", side_effect=AssertionError):
                run.execute(source, out)
            self.assertEqual(len(csv_rows(out/"locked/candidates.csv")), 2004)
            rows = csv_rows(out/"summary/metrics.csv")
            self.assertEqual(len(rows), 20)
            self.assertTrue(all(r["status"] == "fixed" for r in rows))
            self.assertEqual(len(csv_rows(out/"summary/pairs.csv")), 25)
            with patch.object(run, "test_data", side_effect=AssertionError):
                run.execute(source, out)
            (source/"locked/validation.npz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Modified"):
                run.execute(source, root/"other", check=True)
