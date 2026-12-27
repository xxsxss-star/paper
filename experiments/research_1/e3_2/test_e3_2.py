"""Calibration, exact count boundaries, and E3-1 artifact compatibility."""
import csv
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ..e1.test_fixed95 import inputs
from ..e3_1 import run as sweep
from . import run


def example():
    counts = {}
    for c in run.CLASSES:
        counts["validation_total_"+c] = 100
        counts["validation_used_"+c] = 60 if c == "Bot" else 100
    locked = {"B4_q95": dict(counts=counts)}
    for i, q in enumerate(run.QS):
        v = dict(krr=q, far=[.05, .04, .03, .02, .01][i])
        for c in run.CLASSES:
            v["n_"+c] = 100
            v["car_"+c] = .57 if c == "Bot" else q
        locked[f"B1_q{95+i}"] = dict(rule="B1", status="fixed", q=q, validation=v)
    return locked


class TestCalibration(unittest.TestCase):
    def test_inclusive_and_unchanged(self):
        rows = run.candidates(example())
        self.assertEqual(rows[0]["relative_Bot"], .95)
        choices = run.select(rows[::-1])
        self.assertEqual([v["q"] for v in choices.values()], [.95, .97, .95, .97])
        self.assertTrue(all(r["effect"] == "选点不变" for r in run.compare(choices)))

    def test_third_constraint_changes_both_pairs(self):
        data = example()
        for q in (95, 96, 97):
            data[f"B1_q{q}"]["validation"]["car_Web Attack"] = .94
        rows = run.candidates(data)
        self.assertEqual(rows[0]["failed_classes"], "Web Attack")
        choices = run.select(rows)
        self.assertEqual([v["q"] for v in choices.values()], [.95, .97, .98, .98])
        self.assertTrue(all(r["effect"] == "选点改变" for r in run.compare(choices)))
        self.assertEqual([r["excluded_q"] for r in run.compare(choices)], ["0.95 0.96 0.97", "0.97"])

    def test_far_already_excludes_failed_candidate(self):
        data = example()
        data["B1_q95"]["validation"]["car_Bot"] = .56
        choices = run.select(run.candidates(data))
        self.assertEqual([r["q"] for r in choices.values()], [.95, .97, .96, .97])
        self.assertEqual([r["excluded_q"] for r in run.compare(choices)], ["0.95", ""])

    def test_no_valid_denominator_or_feasible_point(self):
        data = example()
        data["B4_q95"]["counts"]["validation_used_Bot"] = 0
        for i in range(95, 100):
            data[f"B1_q{i}"]["validation"]["car_Bot"] = 0.
        rows = run.candidates(data)
        self.assertIsNone(rows[0]["relative_Bot"])
        choices = run.select(rows)
        self.assertEqual([v["q"] for v in choices.values()], [.95, .97, None, None])
        self.assertTrue(all("无可行点" in d["effect"] for d in run.compare(choices)))

    def test_checkpoint_and_evaluation_chain(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            fold, fit, source, device = inputs(Path(tmp))
            c4, out = fit/"C4", Path(tmp)/"calibration"
            sweep.execute(fold, c4, source, device)
            original = run.evaluate

            def guard(*args):
                self.assertTrue((out/"locked/complete.json").exists())
                return original(*args)

            with patch.object(run, "evaluate", side_effect=guard) as spy:
                run.execute(source, c4, out, check=True)
                self.assertFalse(out.exists())
                spy.assert_not_called()
                run.execute(source, c4, out)
                run.execute(source, c4, out)
            with (out/"summary/metrics.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 8)
            self.assertEqual({r["rule"] for r in rows}, {"B1"})
            self.assertEqual({r["policy"] for r in rows}, set(run.POLICIES))
            with self.assertRaisesRegex(ValueError, "original"):
                run.execute(source, fit/"C1", out)
            with self.assertRaisesRegex(ValueError, "independent"):
                run.execute(source, c4, source)
            (source/"evaluation/results.json").write_text("{}")
            run.execute(source, c4, out, check=True)
            with self.assertRaisesRegex(ValueError, "Checksum"):
                run.execute(source, c4, out)
            (c4/"best.pt").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "Checksum"):
                run.execute(source, c4, out, check=True)
