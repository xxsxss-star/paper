"""CPU-only regression tests without real E0 files."""
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import training as t
from .metrics import (CLASSES, QS, calibrate, classification, constraints, decide,
                      known_rates, unknown_rates)
from .run import execute
from .storage import Fold, inventory, read, write


def exact(n=100):
    y = np.repeat(np.arange(6, dtype=np.int8), n)
    return dict(y=y, pred=y.copy(), z=np.eye(6)[y])


def fixture(folder):
    names = ["Destination Port"] + [str(i) for i in range(64)] + [
        "Protocol_0", "Protocol_6", "Protocol_17"]
    write(folder/"feature_names.json", names)
    write(folder/"preprocessor.json", dict(output=names))
    write(folder/"label_mapping.json", dict(known=CLASSES, holdout="DoS", unknown=-1))
    splits = {}
    rng = np.random.default_rng(37)
    for name in ("train", "validation", "known_test", "unknown_test"):
        y = np.repeat(np.arange(6, dtype=np.int8), [30, 20, 16, 12, 8, 4])
        n = len(y)
        counts = {label: int((y == i).sum()) for i, label in enumerate(CLASSES)}
        if name == "unknown_test":
            y.fill(-1)
            counts = {"DoS": n}
        splits[name] = dict(rows=n, families=counts)
        x = rng.normal(size=(n, 68)).astype(np.float32)
        np.savez(folder/(name+".npz"), X=x, y=y, file_id=np.zeros(n),
                 source_row=np.arange(n), overlap_train_after=np.arange(n) < 5)
    write(folder/"split_manifest.json", dict(seed=42, holdout="DoS", feature_count=68,
                                            source_key="fixture", splits=splits))
    write(folder/"complete.json", dict(key="fixture:DoS:42", sha256=inventory(folder)))


class TestE1(unittest.TestCase):
    def test_calibration_selects_minimum_and_accepts_equality(self):
        data = exact()
        for rule in ("B4+K5", "B1+K2"):
            sel, rows, frozen = calibrate(data, data, rule)
            self.assertEqual(sel["q"], min(QS))
            self.assertEqual(len(rows), 5)
            self.assertTrue(all(r["feasible"] for r in rows))
            self.assertEqual(frozen["radii"], [0.]*6)
        np.testing.assert_array_equal(decide(np.array([1, 0]), np.array([1., 1.]), [.5, 1.]), [1, -1])

    def test_higher_quantile_and_prediction_based_rejection(self):
        va = exact()
        angles = np.linspace(0, 1, 100)
        va["z"][:100, 0] = np.cos(angles)
        va["z"][:100, 1] = np.sin(angles)
        sel, rows, _ = calibrate(exact(), va, "B4+K5")
        self.assertAlmostEqual(rows[0]["radius_Normal"], 2*np.sin(angles[95]/2))
        self.assertEqual(sel["q"], .96)  # 97/100 accepted, including equality.
        va = exact()
        va["pred"][:4] = 1
        sel, rows, frozen = calibrate(exact(), va, "B4+K5")
        self.assertIsNone(frozen)
        self.assertEqual(sel["validation_used_Normal"], 96)
        self.assertEqual(rows[0]["n_Normal"], 100)
        self.assertEqual(rows[0]["normal_reject"], .04)
        self.assertIn("far", sel["reason"])

    def test_missing_correct_class_never_falls_back(self):
        tr = exact()
        tr["pred"][tr["y"] == 5] = 0
        sel, rows, frozen = calibrate(tr, exact(), "B4+K5")
        self.assertEqual((sel["status"], rows, frozen), ("unavailable", [], None))
        self.assertIn("Bot", sel["reason"])
        self.assertEqual(calibrate(tr, exact(), "B1+K2")[0]["status"], "selected")

    def test_k2_and_k5_are_different(self):
        y = exact()["y"]
        out = y.copy()
        out[:4] = 1
        out[-11:] = 0
        rates = known_rates(y, out)
        self.assertEqual(rates["normal_reject"], 0)
        self.assertEqual(rates["far"], .04)
        self.assertEqual(rates["min_car"], .89)
        self.assertEqual(rates["limiting_class"], "Bot")
        self.assertTrue(constraints(rates, "B1+K2")["feasible"])
        check = constraints(rates, "B4+K5")
        self.assertFalse(check["pass_car_Bot"])
        self.assertFalse(check["pass_far"])
        self.assertFalse(check["feasible"])

    def test_endpoints_and_macro_f1(self):
        r = unknown_rates(np.array([-1, 1, 0, -1]))
        self.assertEqual((r["urr"], r["unknown_as_attack"], r["unknown_pass"]), (.5, .25, .25))
        y = exact()["y"]
        r = classification(y, np.zeros_like(y))
        self.assertAlmostEqual(r["macro_f1"], 2/7/6)

    def test_fold_integrity(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            fixture(path)
            fold = Fold(path)
            (path/"train.npz").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "checksum"):
                fold.load("train")

    def test_four_arms_freeze_resume_and_integrity(self):
        with TemporaryDirectory() as tmp, patch.object(t, "EPOCHS", 2), redirect_stdout(io.StringIO()):
            path = Path(tmp)
            fixture(path)
            fold, out = Fold(path), path/"out"
            device = torch.device("cpu")
            with patch.object(fold, "load", wraps=fold.load) as load:
                execute(fold, out, device, check_only=True)
                self.assertFalse(out.exists())
                execute(fold, out, device, fit_only=True)
                self.assertEqual([call.args[0] for call in load.call_args_list],
                                 ["train", "validation"] * 2)
            for arm, (balanced, contrast) in t.ARMS.items():
                p = out/"fit"/arm
                weights = read(p/"frozen.json")["best"]["weights"]
                self.assertEqual(weights[-1] > weights[0], balanced)
                with np.load(p/"train_features.npz") as data:
                    self.assertEqual(data["z"].shape, (90, 64))
                history = np.genfromtxt(p/"history.csv", delimiter=",", skip_header=1)
                self.assertEqual(bool((history[:, 3] > 0).all()), contrast)
            with patch.object(t, "train", side_effect=AssertionError("unexpected retrain")):
                execute(fold, out, device)
                execute(fold, out, device)
            self.assertTrue((out/"summary/report.md").exists())
            rows = read(out/"evaluation/C4/results.json")["classifications"]
            self.assertEqual([r["n"] for r in rows], [90, 85])
            (out/"fit/C1/best.pt").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "modified"):
                execute(fold, out, device)


if __name__ == "__main__":
    unittest.main()
