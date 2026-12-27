"""CPU regression tests for the E6 frozen-boundary exam on extra unknown families."""
import csv
import io
import math
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from ..e1 import test_fixed95 as fx
from ..e1 import training
from ..e1.storage import Fold, inventory, read, write
from ..e1.test_e1 import fixture
from . import run as e6

CPU = torch.device("cpu")
SUBTYPES = ["k"+str(i) for i in range(13)]+["Infiltration", "Heartbleed"]
EXTRA = ("Infiltration", "Heartbleed")
FAR = math.sqrt(2-math.sqrt(2))


def add_extra(folder, sub=None, y=None, families=None):
    """Six exam rows: Infiltration = far, far, near; Heartbleed = far, near, near."""
    eye = np.eye(6, dtype=np.float32)
    far = (eye[0]+eye[1])/np.sqrt(2.)
    x = np.zeros((6, 68), np.float32)
    x[:, :6] = np.stack([far, far, eye[0], far, eye[0], eye[0]])
    sub = np.array([13, 13, 13, 14, 14, 14], np.int8) if sub is None else sub
    y = np.full(6, -1, np.int8) if y is None else y
    np.savez(folder/"extra_test.npz", X=x, y=y, file_id=np.zeros(6),
             source_row=np.arange(6), subtype_id=sub, overlap_train_after=np.zeros(6, bool))
    mapping = read(folder/"label_mapping.json")
    mapping.update(dict(subtypes=SUBTYPES, extra=list(EXTRA)))
    write(folder/"label_mapping.json", mapping)
    manifest = read(folder/"split_manifest.json")
    manifest["splits"]["extra_test"] = dict(
        rows=6, families=families or {"Infiltration": 3, "Heartbleed": 3})
    write(folder/"split_manifest.json", manifest)
    write(folder/"complete.json", dict(key="fixture:DoS:42", sha256=inventory(folder)))


def data_fold(root, **kwargs):
    data = root/"data"
    data.mkdir()
    fixture(data)
    add_extra(data, **kwargs)
    return Fold(data)


def inputs_with_extra(root):
    original = fx.fixture

    def patched(folder):
        original(folder)
        add_extra(folder)

    with patch.object(fx, "fixture", patched):
        return fx.inputs(root)


class TestLoadExtra(unittest.TestCase):
    def test_clean_fold_returns_family_labels(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            data = data_fold(Path(tmp))
            batch = e6.load_extra(data)
        self.assertEqual(list(batch["family"]), ["Infiltration"]*3+["Heartbleed"]*3)
        self.assertTrue((batch["y"] == -1).all())

    def test_malformed_rows_are_rejected(self):
        with self.subTest("known subtype in extra_test"):
            with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
                sub = np.array([13, 13, 13, 14, 14, 0], np.int8)
                fold = data_fold(Path(tmp), sub=sub)
                with self.assertRaisesRegex(ValueError, "outside the extra"):
                    e6.load_extra(fold)
        with self.subTest("manifest family mismatch"):
            with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
                fold = data_fold(Path(tmp), families={"Infiltration": 2, "Heartbleed": 4})
                with self.assertRaisesRegex(ValueError, "disagree with manifest"):
                    e6.load_extra(fold)
        with self.subTest("labelled exam rows"):
            with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
                fold = data_fold(Path(tmp), y=np.array([-1, -1, -1, -1, 3, -1], np.int8))
                with self.assertRaisesRegex(ValueError, "Malformed"):
                    e6.load_extra(fold)


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import warnings
        warnings.filterwarnings("ignore", message=".*distinct clusters.*")

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.fold, self.fit = None, None

    def tearDown(self):
        self.tmp.cleanup()

    def prepare(self):
        fold, fit, _, device = inputs_with_extra(self.root)
        return fold, fit/"C4", self.root/"e5", self.root/"e6", device

    def run_e5(self, device):
        with patch.object(training, "train", side_effect=AssertionError), \
                patch.object(e6.e5, "M", 3):
            e6.e5.execute(self.fold, self.fit, self.e5, device)

    def test_exam_reuses_locked_boundaries_and_scores_families(self):
        with redirect_stdout(io.StringIO()):
            self.fold, self.fit, self.e5, out, device = self.prepare()
            self.run_e5(device)
            load = self.fold.load

            def guarded(split):
                self.assertNotIn(split, ("unknown_test", "extra_test"))
                return load(split)

            with patch.object(training, "train", side_effect=AssertionError), \
                    patch.object(e6.e5, "M", 3), \
                    patch.object(self.fold, "load", side_effect=guarded) as spy:
                e6.execute(self.fold, self.fit, self.e5, out, device, check=True)
                self.assertFalse(out.exists())
                self.assertEqual([c.args[0] for c in spy.call_args_list], ["train", "validation"])
                spy.reset_mock()
                e6.execute(self.fold, self.fit, self.e5, out, device)
                self.assertEqual([c.args[0] for c in spy.call_args_list], ["train", "validation"])
                spy.reset_mock()
                e6.execute(self.fold, self.fit, self.e5, out, device)
                self.assertEqual([c.args[0] for c in spy.call_args_list], [])
            with np.load(out/"evaluation/extra_test_decisions.npz") as d:
                self.assertEqual(list(d["family"]), ["Infiltration"]*3+["Heartbleed"]*3)
                np.testing.assert_allclose(d["M0_score"], [FAR, FAR, 0, FAR, 0, 0], atol=1e-5)
                for name in e6.METHODS:
                    np.testing.assert_allclose(d[name+"_score"],
                                               d[name+"_distance"]-d[name+"_radius"], atol=1e-5)
                    np.testing.assert_array_equal(d[name+"_out"],
                                                  np.where(d[name+"_score"] <= 0, d["pred"], -1))
                self.assertTrue((d["pred"] == 0).all())
                self.assertEqual(list(d["M0_out"]), [-1, -1, 0, -1, 0, 0])
            with (out/"summary/metrics.csv").open() as stream:
                rows = {(r["method"], r["family"]): r for r in csv.DictReader(stream)}
            self.assertEqual(set(rows), {(m, f) for m in e6.METHODS
                                         for f in ("combined", "Infiltration", "Heartbleed")})
            # Three known Bot rows sit below the audit-affected Bot radius, so their
            # scores are negative and beat every exam row; the planted Bot row is wrong
            # and ties the near exam rows at 0. Near rows (score 0) halve-credit with
            # the 86 zero-score correct known rows, far rows (score > 0) beat them.
            want = dict(combined=(6, 3, .5, .5, 0., 409.5/540, 405/540),
                        Infiltration=(3, 2, 2/3, 1/3, 0., 226.5/270, 224/270),
                        Heartbleed=(3, 1, 1/3, 2/3, 0., 183/270, 181/270))
            for name in e6.METHODS:
                for family, (n, rejected, urr, pas, attack, auroc, oscr) in want.items():
                    row = rows[(name, family)]
                    self.assertEqual((int(row["n"]), int(row["rejected"])), (n, rejected))
                    self.assertAlmostEqual(float(row["urr"]), urr)
                    self.assertAlmostEqual(float(row["unknown_pass"]), pas)
                    self.assertEqual(float(row["unknown_as_attack"]), attack)
                    self.assertAlmostEqual(float(row["auroc"]), auroc)
                    self.assertAlmostEqual(float(row["oscr"]), oscr)
            with (out/"summary/destinations.csv").open() as stream:
                dests = list(csv.DictReader(stream))
            for name in e6.METHODS:
                combined = {d["verdict"]: int(d["count"]) for d in dests
                            if d["method"] == name and d["family"] == "combined"}
                self.assertEqual(combined, {"Unknown": 3, "Normal": 3})
            report = (out/"summary/report.md").read_text(encoding="utf-8")
            self.assertIn("Infiltration", report)
            for line in report.splitlines():
                self.assertNotIn("None", line)

    def test_tampered_e5_boundary_blocks_before_extra_is_read(self):
        with redirect_stdout(io.StringIO()):
            self.fold, self.fit, self.e5, out, device = self.prepare()
            self.run_e5(device)
            path = self.e5/"locked/boundaries.json"
            locked = read(path)
            locked["M0"]["radii"][0] += 1e-9
            write(path, locked)
            with patch.object(training, "train", side_effect=AssertionError), \
                    patch.object(e6.e5, "M", 3), \
                    patch.object(e6, "load_extra", side_effect=AssertionError):
                with self.assertRaisesRegex(ValueError, "Modified E5 outputs"):
                    e6.execute(self.fold, self.fit, self.e5, out, device)
            self.assertFalse(out.exists())

    def test_reject_outputs_inside_inputs(self):
        with redirect_stdout(io.StringIO()):
            self.fold, self.fit, self.e5, out, device = self.prepare()
            self.run_e5(device)
            with self.assertRaisesRegex(ValueError, "independent"):
                e6.execute(self.fold, self.fit, self.e5, self.e5/"inside", device)
            with self.assertRaisesRegex(ValueError, "C4"):
                e6.execute(self.fold, self.fit.parent/"C1", self.e5, out, device, check=True)


if __name__ == "__main__":
    unittest.main()
