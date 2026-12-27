"""CPU checks for the checkpoint-only E1 evaluation."""
import csv
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from . import fixed95 as f
from . import run as e1
from . import training as t
from .metrics import CLASSES, calibrate
from .storage import Fold, inventory, read, write
from .test_e1 import exact, fixture

CPU = torch.device("cpu")


def inputs(root):
    data, fit = root/"data", root/"original/fit"
    data.mkdir()
    fixture(data)
    for name in ("train", "validation", "known_test", "unknown_test"):
        path = data/(name+".npz")
        with np.load(path) as source:
            batch = dict(source)
        x = batch["X"]
        x.fill(0)
        if name == "unknown_test":
            x[:, :2] = 1
        else:
            x[:, :6] = np.eye(6)[batch["y"]]
            # Keep a misclassified Bot. K5 must fail, but B4 is still estimable.
            x[-1, :6] = x[0, :6]
        np.savez(path, **batch)
    write(data/"complete.json", dict(key="fixture:DoS:42", sha256=inventory(data)))
    fold = Fold(data)
    cfg = e1.configuration(fold, CPU)
    train, val = fold.load("train"), fold.load("validation")
    x, xv = [torch.from_numpy(d.pop("X")) for d in (train, val)]
    for arm in t.ARMS:
        model = t.BaselineMLP(68, 6)
        with torch.no_grad():
            for layer in model.modules():
                if isinstance(layer, torch.nn.Linear):
                    layer.weight.zero_()
                    layer.weight[:6, :6] = torch.eye(6)
                    layer.bias.zero_()
        score = f.classification(val["y"], t.infer(model, xv)["pred"])["macro_f1"]
        best = dict(epoch=1, macro_f1=score)
        # Publish checkpoints through the original E1 writer, including its old rules.
        with patch.object(t, "train", return_value=(model, [best], best)):
            e1.stage(fit/arm, dict(cfg, arm=arm),
                     lambda p: e1.fit_arm(p, arm, train, val, x, xv))
    return fold, fit, root/"new", CPU


class TestFixed95(unittest.TestCase):
    def test_correct_only_higher_no_constraints(self):
        tr, va = exact(), exact()
        tr["pred"][0] = 2
        tr["z"][0] = np.eye(6)[2]
        angles = np.linspace(0, 1, 100)
        va["z"][:100, 0] = np.cos(angles)
        va["z"][:100, 1] = np.sin(angles)
        va["pred"][99] = 1
        va["pred"][-20:] = 0
        self.assertEqual(calibrate(tr, va, "B4+K5")[0]["status"], "infeasible")
        with patch("experiments.research_1.e1.metrics.constraints", side_effect=AssertionError):
            b = f.fixed_b4(tr, va)
        self.assertEqual((b["status"], b["q"]), ("fixed", .95))
        np.testing.assert_array_equal(b["centers"], np.eye(6))
        self.assertAlmostEqual(b["radii"][0], 2*np.sin(angles[94]/2))
        self.assertEqual(b["counts"]["train_used_Normal"], 99)
        self.assertEqual(b["counts"]["validation_used_Bot"], 80)

    def test_missing_class_does_not_fall_back(self):
        for split in (0, 1):
            data = [exact(), exact()]
            data[split]["pred"][-100:] = 0
            b = f.fixed_b4(*data)
            self.assertEqual(b["status"], "unavailable")
            self.assertIn("Bot", b["reason"])
            self.assertNotIn("radii", b)

    def test_prediction_overrides_nearest_and_equality_is_accepted(self):
        data = dict(pred=np.array([1, 0, 1]), z=np.eye(2)[[0, 0, 1]])
        result = f.apply_boundary(data, dict(centers=np.eye(2), radii=[0, .1]))
        np.testing.assert_array_equal(result["out"], [-1, 0, 1])
        np.testing.assert_array_equal(result["radius"], [.1, 0, .1])
        np.testing.assert_array_equal(result["score"] <= 0, [False, True, True])

    def test_ranking_ties_and_wrong_class_denominator(self):
        # Known scores win 2, 1.5 and 0 pairs. Only the middle one is correct.
        r = f.ranking(np.array([0., 1., 3.]), np.array([1., 2.]), np.array([False, True, False]))
        self.assertAlmostEqual(r["auroc"], 3.5/6)
        self.assertEqual(r["oscr"], .25)
        self.assertEqual(f.ranking([], [1.], []), dict(auroc=None, oscr=None))

    def test_four_original_checkpoints_freeze_then_evaluate_and_resume(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            args = inputs(Path(tmp))
            fold, fit, out, _ = args
            original = {arm: inventory(fit/arm) for arm in t.ARMS}
            load = fold.load

            def guarded(split):
                if split.endswith("_test"):
                    self.assertEqual(list(read(out/"locked/boundaries.json")), list(t.ARMS))
                return load(split)

            with patch.object(t, "train", side_effect=AssertionError), patch.object(fold, "load", guarded):
                f.execute(*args, check=True)
                self.assertFalse(out.exists())
                f.execute(*args)
                with patch.object(f, "evaluate", side_effect=AssertionError):
                    f.execute(*args)
            self.assertEqual(original, {arm: inventory(fit/arm) for arm in t.ARMS})
            with (out/"summary/metrics.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 8)
            for row in rows:
                self.assertEqual((row["rule"], row["q"], row["status"]), ("B4", "0.95", "fixed"))
                self.assertEqual(float(row["car_Bot"]), .75)
                self.assertEqual(float(row["car_Normal"]), 1.)
                self.assertEqual(float(row["far"]), 0.)
                self.assertEqual(float(row["urr"]), 1.)
                self.assertEqual(float(row["unknown_pass"]), 0.)
                self.assertEqual(float(row["auroc"]), 1.)
                n = 90 if row["subset"] == "all" else 85
                self.assertAlmostEqual(float(row["oscr"]), (n-1)/n)
                self.assertAlmostEqual(float(row["correct_accept"]), (n-1)/n)
            with (out/"summary/classification.csv").open() as stream:
                result = next(csv.DictReader(stream))
                for c in CLASSES:
                    self.assertIn("recall_"+c, result)
                    self.assertIn("intra_"+c, result)
            with np.load(out/"evaluation/C4/unknown_test_decisions.npz") as d:
                np.testing.assert_array_equal(d["score"], d["distance"]-d["radius"])
                self.assertTrue((d["out"] == -1).all())
            (out/"summary/report.md").write_text("modified")
            with self.assertRaisesRegex(ValueError, "modified"):
                f.execute(*args)

    def test_reject_wrong_source_output_or_broken_weight(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            fold, fit, out, device = inputs(Path(tmp))
            with self.assertRaisesRegex(ValueError, "independent"):
                f.execute(fold, fit, fit/"C4", device)
            marker = fit/"C1/complete.json"
            saved = read(marker)
            for key, value in (("arm", "A6"), ("seed", 17), ("e0", "other"), ("batch", 128)):
                write(marker, dict(saved, key={**saved["key"], key: value}))
                with self.assertRaises(ValueError):
                    f.execute(fold, fit, out, device)
            write(marker, saved)
            (fit/"C1/best.pt").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "checksum"):
                f.execute(fold, fit, out, device)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
