"""CPU regression tests with synthetic E0 data and original-format E1 weights."""
import csv
import io
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from ..e1 import training
from ..e1.storage import inventory, read
from ..e1.test_e1 import exact
from ..e1.test_fixed95 import inputs
from . import run as e2


class TestE2(unittest.TestCase):
    def test_independent_filters_and_true_class_distances(self):
        train, val = exact(), exact()
        for data in (train, val):
            data["pred"][:20] = 1
            data["z"][:20] = np.eye(6)[1]
        result = {rule: e2.estimate(train, val, rule) for rule in e2.RULES}
        for rule, tr, va in (("B1", 100, 100), ("B2", 80, 100),
                             ("B3", 100, 80), ("B4", 80, 80)):
            b = result[rule]
            self.assertEqual(b["counts"]["train_used_Normal"], tr)
            self.assertEqual(b["counts"]["validation_used_Normal"], va)
            center = np.array([4, 1, 0, 0, 0, 0])/np.sqrt(17) if tr == 100 else np.eye(6)[0]
            np.testing.assert_allclose(b["centers"][0], center)
            self.assertAlmostEqual(b["radii"][0], np.linalg.norm(center-np.eye(6)[int(va == 100)]))
            self.assertEqual(b["q"], .95)
        self.assertEqual(result["B4"], e2.fixed.fixed_b4(train, val))
        normal = [r for r in e2.diagnostics(result) if r["label"] == "Normal"]
        self.assertEqual([r["shift_from_B1"] > 0 for r in normal], [False, True, False, True])

    def test_unavailable_only_for_affected_rules(self):
        for index, failed in ((0, ["B2", "B4"]), (1, ["B3", "B4"])):
            data = [exact(), exact()]
            data[index]["pred"][-100:] = 0
            self.assertEqual([r for r in e2.RULES if e2.estimate(*data, r)["status"] == "unavailable"],
                             failed)

    def test_original_c4_only_and_b4_matches_e1(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            fold, fit, out, device = inputs(Path(tmp))
            c4 = fit/"C4"
            before = inventory(c4)
            reference = Path(tmp)/"reference"
            e2.fixed.execute(fold, fit, reference, device)
            load = fold.load

            def guarded(split):
                if split.endswith("_test"):
                    self.assertEqual(list(read(out/"locked/boundaries.json")), list(e2.RULES))
                return load(split)

            with patch.object(training, "train", side_effect=AssertionError), \
                    patch.object(fold, "load", side_effect=guarded) as spy:
                e2.execute(fold, c4, out, device, check=True)
                self.assertFalse(out.exists())
                self.assertEqual([c.args[0] for c in spy.call_args_list], ["train", "validation"])
                spy.reset_mock()
                e2.execute(fold, c4, out, device)
                e2.execute(fold, c4, out, device)
                self.assertEqual([c.args[0] for c in spy.call_args_list],
                                 ["train", "validation", "known_test", "unknown_test"])
            self.assertEqual(inventory(c4), before)
            ref = read(reference/"evaluation/C4/results.json")
            result = read(out/"evaluation/results.json")
            self.assertEqual(ref["classifications"], result["classifications"])
            self.assertEqual(ref["rows"], [r for r in result["rows"] if r["rule"] == "B4"])
            self.assertEqual(len(result["rows"]), 8)
            with (out/"summary/support.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 24)
            with np.load(out/"evaluation/known_test_decisions.npz") as z:
                for rule in e2.RULES:
                    np.testing.assert_array_equal(z[rule+"_out"],
                                                  np.where(z[rule+"_score"] <= 0, z["pred"], -1))
            with self.assertRaisesRegex(ValueError, "independent"):
                e2.execute(fold, c4, c4, device)
            with self.assertRaisesRegex(ValueError, "C4"):
                e2.execute(fold, fit/"C1", out, device, check=True)
            (out/"locked/boundaries.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "modified"):
                e2.execute(fold, c4, out, device)
