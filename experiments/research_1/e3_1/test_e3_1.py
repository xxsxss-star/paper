"""Synthetic CPU checks for a paired ten-point evaluation."""
import csv
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from ..e1 import training
from ..e1.storage import read
from ..e1.test_e1 import exact
from ..e1.test_fixed95 import inputs
from ..e2 import run as e2
from . import run


class TestSensitivity(unittest.TestCase):
    def test_percentiles_and_filters(self):
        train, val = exact(), exact()
        theta = np.linspace(0., 1., 100)
        val["z"][:100, 0], val["z"][:100, 1] = np.cos(theta), np.sin(theta)
        val["pred"][90:100] = 1
        for rule, count in (("B1", 100), ("B4", 90)):
            series = run.sweep(train, val, rule)
            self.assertEqual([b["q"] for b in series], [.95, .96, .97, .98, .99])
            for b in series:
                self.assertEqual(b["validation"]["n_Normal"], 100)
                idx = int(np.ceil(b["q"]*(count-1)))
                self.assertAlmostEqual(b["radii"][0], 2*np.sin(theta[idx]/2))
            self.assertTrue(np.all(np.diff([b["radii"] for b in series], axis=0) >= 0))
            self.assertTrue(np.all(np.diff([b["validation"]["krr"] for b in series]) >= 0))

    def test_missing_class_never_falls_back(self):
        train = exact()
        train["pred"][-100:] = 0
        self.assertTrue(all(b["status"] == "unavailable" and "Bot" in b["reason"]
                            for b in run.sweep(train, exact(), "B4")))
        self.assertTrue(all(b["status"] == "fixed" for b in run.sweep(train, exact(), "B1")))

    def test_e2_replay_and_freeze_before_test(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            fold, fit, out, device = inputs(Path(tmp))
            c4, ref = fit/"C4", Path(tmp)/"ref"
            e2.execute(fold, c4, ref, device)
            load = fold.load

            def guarded(split):
                if split.endswith("_test"):
                    self.assertEqual(len(read(out/"locked/boundaries.json")), 10)
                return load(split)

            with patch.object(fold, "load", side_effect=guarded) as spy, \
                    patch.object(training, "train", side_effect=AssertionError), \
                    patch("experiments.research_1.e1.metrics.constraints", side_effect=AssertionError):
                run.execute(fold, c4, out, device, check=True)
                self.assertFalse(out.exists())
                self.assertEqual([c.args[0] for c in spy.call_args_list], ["train", "validation"])
                spy.reset_mock()
                run.execute(fold, c4, out, device)
                run.execute(fold, c4, out, device)
                self.assertEqual([c.args[0] for c in spy.call_args_list],
                                 ["train", "validation", "known_test", "unknown_test"])
            result = read(out/"evaluation/results.json")
            reference = read(ref/"evaluation/results.json")
            self.assertEqual(result["classifications"], reference["classifications"])
            self.assertEqual([r for r in result["rows"] if r["q"] == .95],
                             [r for r in reference["rows"] if r["rule"] in ("B1", "B4")])
            for name, n in (("validation", 10), ("metrics", 20), ("support", 60)):
                with (out/"summary"/(name+".csv")).open() as stream:
                    self.assertEqual(len(list(csv.DictReader(stream))), n)
            with np.load(out/"evaluation/unknown_test_decisions.npz") as z:
                for rule in ("B1", "B4"):
                    accepted = [z[f"{rule}_q{q}_out"] >= 0 for q in range(95, 100)]
                    self.assertTrue(np.all(np.diff(np.asarray(accepted, int), axis=0) >= 0))
            with self.assertRaisesRegex(ValueError, "independent"):
                run.execute(fold, c4, e2.OUTPUT, device)
            with self.assertRaisesRegex(ValueError, "C4"):
                run.execute(fold, fit/"C1", out, device)
