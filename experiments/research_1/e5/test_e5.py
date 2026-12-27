"""CPU regression tests for the E5 drawing comparison and the label audit."""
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

from ..e1 import training
from ..e1.metrics import CLASSES
from ..e1.storage import inventory, read
from ..e1.test_fixed95 import inputs
from . import run as e5

CPU = torch.device("cpu")


def unit(rows):
    rows = np.asarray(rows, dtype=np.float64)
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def blob(centre, n, sigma, rng):
    return unit(centre + sigma*rng.normal(size=(n, len(centre))))


def fake_domain(d_by_use, ngroups=(1,)*6):
    def score(data, use):
        rows = np.asarray(d_by_use[use], dtype=np.float64)
        return np.zeros(len(rows), np.int64), rows
    return dict(ngroups=list(ngroups), score=score)


class TestKnn(unittest.TestCase):
    def test_exact_kth_and_guards(self):
        rng = np.random.default_rng(0)
        train, query = rng.normal(size=(50, 4)), rng.normal(size=(7, 4))
        dense = np.linalg.norm(query[:, None, :]-train[None, :, :], axis=2)
        want = np.sort(dense, axis=1)[:, e5.M-1]
        np.testing.assert_allclose(e5.kth(train, query, CPU, k=e5.M), want, atol=1e-10)
        self.assertEqual(len(e5.kth(train, np.zeros((0, 4)), CPU, k=e5.M)), 0)
        with self.assertRaisesRegex(ValueError, "at least"):
            e5.kth(train[:5], query, CPU, k=e5.M)

    def test_nearest_centres_matches_distance(self):
        centres = unit([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        rows = unit([[.9, .2, .1], [.1, .1, .9]])
        g, d = e5.nearest_centres(rows, centres)
        self.assertEqual(list(g), [0, 2])
        np.testing.assert_allclose(d, np.linalg.norm(rows-centres[g], axis=1))


class TestM1Selection(unittest.TestCase):
    def make(self, seed=7):
        rng = np.random.default_rng(seed)
        u1 = np.array([1., 0, 0])
        u2 = unit([[math.cos(.6), math.sin(.6), 0]])[0]
        groups = {
            0: np.concatenate([blob(u1, 150, .01, rng), blob(u2, 150, .01, rng)]),
            1: np.tile(u1, (300, 1)),
            2: np.concatenate([np.tile(u1, (190, 1)), blob(u2, 10, .005, rng)]),
            3: np.tile(u1, (100, 1)), 4: np.tile(u1, (100, 1)), 5: np.tile(u1, (100, 1)),
        }
        val = dict(y=np.concatenate([np.full(30, 0)]+[np.full(20, i) for i in range(1, 6)]),
                   z=np.concatenate([blob(u1, 20, .01, rng), blob(u2, 10, .01, rng)]
                                    + [np.tile(u1, (20, 1)) for _ in range(5)]))
        return groups, val

    def test_split_only_when_stable_and_large(self):
        groups, val = self.make()
        domain, err = e5.fit_m1(groups, val)
        self.assertEqual(err, "")
        self.assertEqual(domain["ngroups"], [2, 1, 1, 1, 1, 1])
        first = domain["selection"][0]
        self.assertEqual(first["k"], 2)
        self.assertTrue(first["tried"][0]["passed"])
        self.assertGreater(first["tried"][0]["min_val_share"], e5.SHARE_MIN)
        sliver = domain["selection"][2]
        self.assertEqual(sliver["k"], 1)
        self.assertFalse(sliver["tried"][0]["passed"])
        self.assertLess(sliver["tried"][0]["min_val_share"], e5.SHARE_MIN)
        blob_class = domain["selection"][1]
        self.assertEqual(blob_class["k"], 1)
        self.assertFalse(any(t["passed"] for t in blob_class["tried"]))

    def test_score_uses_nearest_own_class_centre(self):
        rng = np.random.default_rng(3)
        u1, u2 = np.array([1., 0, 0]), np.array([0, 1., 0])
        groups = {0: np.concatenate([blob(u1, 40, .01, rng), blob(u2, 40, .01, rng)])}
        groups.update({i: blob(u1, 40, .01, rng) for i in range(1, 6)})
        val = dict(y=np.concatenate([np.full(40, 0)]+[np.full(20, i) for i in range(1, 6)]),
                   z=np.concatenate([blob(u1, 20, .01, rng), blob(u2, 20, .01, rng)]
                                    + [blob(u1, 20, .01, rng) for _ in range(5)]))
        domain, _ = e5.fit_m1(groups, val)
        self.assertEqual(domain["ngroups"][0], 2)
        data = dict(y=np.array([0, 0]), pred=np.array([0, 0]),
                    z=np.concatenate([blob(u1, 1, .0005, rng), blob(u2, 1, .0005, rng)]))
        g, d = domain["score"](data, "pred")
        self.assertEqual(int(g[0]), 1-int(g[1]))
        centres = np.asarray(domain["centres"][0])
        np.testing.assert_allclose(d, np.linalg.norm(data["z"]-centres[g], axis=1))
        self.assertLess(d.max(), .05)


class TestCalibration(unittest.TestCase):
    def setUp(self):
        self.val = dict(y=np.concatenate([np.full(100, 0)]+[np.full(20, i) for i in range(1, 6)]),
                        pred=None, z=np.zeros((200, 3)))
        self.counts = {"train_total_Normal": 500}

    def prepare(self, far_normal):
        self.val["pred"] = self.val["y"].copy()
        d = np.zeros(len(self.val["y"]))
        d[:100] = np.concatenate([np.full(100-far_normal, .1), np.full(far_normal, .9)])
        self.domain = fake_domain({"y": d, "pred": d})

    def test_smallest_feasible_quantile(self):
        self.prepare(4)
        locked = e5.calibrate("M0", self.domain, self.val, self.counts)
        self.assertEqual((locked["status"], locked["q"]), ("fixed", .96))
        self.assertEqual([c["q"] for c in locked["candidates"]], list(e5.QS))
        self.assertEqual([c["feasible"] for c in locked["candidates"]], [False]+[True]*4)
        self.assertAlmostEqual(locked["validation"]["far"], 0.)
        self.assertEqual(len(locked["radii"]), 6)

    def test_misclassified_normal_cannot_be_fixed(self):
        self.prepare(0)
        self.val["pred"][1:11] = 1
        locked = e5.calibrate("M0", self.domain, self.val, self.counts)
        self.assertEqual(locked["status"], "infeasible")
        self.assertNotIn("radii", locked)
        self.assertEqual(len(locked["candidates"]), len(e5.QS))
        self.assertAlmostEqual(locked["candidates"][0]["far"], .1)

    def test_empty_group_blocks_instead_of_guessing(self):
        self.prepare(0)
        gt = np.zeros(len(self.val["y"]), np.int64)  # class 0 group 1 is never visited
        self.domain = dict(ngroups=[2]+[1]*5,
                           score=lambda data, use: (gt, np.full(len(gt), .1)))
        locked = e5.calibrate("M1", self.domain, self.val, self.counts)
        self.assertEqual(locked["status"], "unavailable")
        self.assertIn("no validation rows", locked["reason"])

    def test_apply_locked_matches_decision(self):
        self.prepare(0)
        locked = e5.calibrate("M0", self.domain, self.val, self.counts)
        data = dict(pred=self.val["y"].copy(), z=self.val["z"])
        d, radius, score, out = e5.apply_locked(self.domain, locked, data)
        np.testing.assert_allclose(score, d-radius)
        np.testing.assert_array_equal(out, np.where(score <= 0, data["pred"], -1))
        self.assertTrue((out == data["pred"]).all())


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import warnings
        warnings.filterwarnings("ignore", message=".*distinct clusters.*")

    def test_three_drawings_freeze_then_evaluate_and_resume(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            fold, fit, out, device = inputs(Path(tmp))
            c4 = fit/"C4"
            before = inventory(c4)
            with np.load(fold.path/"validation.npz") as z:
                n_val = len(z["y"])
            load = fold.load

            def guarded(split):
                if split.endswith("_test"):
                    self.assertTrue((out/"locked/complete.json").is_file())
                return load(split)

            with patch.object(training, "train", side_effect=AssertionError), \
                    patch.object(fold, "load", side_effect=guarded) as spy, \
                    patch.object(e5, "M", 3):
                e5.execute(fold, c4, out, device, check=True)
                self.assertFalse(out.exists())
                self.assertEqual([c.args[0] for c in spy.call_args_list], ["train", "validation"])
                spy.reset_mock()
                e5.execute(fold, c4, out, device)
                self.assertEqual([c.args[0] for c in spy.call_args_list],
                                 ["train", "validation", "train", "validation",
                                  "known_test", "unknown_test"])
                spy.reset_mock()
                e5.execute(fold, c4, out, device)
                self.assertEqual([c.args[0] for c in spy.call_args_list], [])
            self.assertEqual(inventory(c4), before)
            locked = read(out/"locked/boundaries.json")
            for name in e5.METHODS:
                self.assertEqual((locked[name]["status"], locked[name]["q"]), ("fixed", .95))
                self.assertEqual(locked[name]["validation"]["far"], 0.)
                self.assertEqual(locked[name]["validation"]["krr"], 1.)
            # Bot training has one planted mislabelled row (z=e_0), so M1 really splits it.
            self.assertEqual([s["k"] for s in locked["M1"]["selection"]], [1, 1, 1, 1, 1, 2])
            self.assertEqual(locked["M1"]["ngroups"], [1, 1, 1, 1, 1, 2])
            with np.load(out/"evaluation/known_test_decisions.npz") as d:
                for name in e5.METHODS:
                    np.testing.assert_allclose(d[name+"_score"],
                                               d[name+"_distance"]-d[name+"_radius"])
                    np.testing.assert_array_equal(d[name+"_out"],
                                                  np.where(d[name+"_score"] <= 0, d["pred"], -1))
                    self.assertTrue((d[name+"_out"][d["y"] == 5] != 5).any())
                    self.assertTrue(set(int(x) for x in d[name+"_out"][d["y"] == 5]) <= {-1, 0, 5})
            with np.load(out/"evaluation/unknown_test_decisions.npz") as d:
                for name in e5.METHODS:
                    self.assertTrue((d[name+"_out"] == -1).all())
            with (out/"summary/metrics.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 6)
            for row in rows:
                self.assertEqual(row["status"], "fixed")
                self.assertEqual(float(row["far"]), 0.)
                self.assertEqual(float(row["urr"]), 1.)
                self.assertEqual(float(row["unknown_pass"]), 0.)
                self.assertEqual(float(row["auroc"]), 1.)
                self.assertLess(float(row["oscr"]), 1.)
                self.assertLess(float(row["car_Bot"]), 1.)
            with (out/"summary/audit_summary.csv").open() as stream:
                audit = list(csv.DictReader(stream))
            self.assertEqual([a["label"] for a in audit], list(CLASSES))
            self.assertEqual(sum(int(a["n_val"]) for a in audit), n_val)
            self.assertEqual(sum(int(a["n_tail"]) for a in audit),
                             sum(max(1, math.ceil(int(a["n_val"])*e5.TAIL)) for a in audit))
            # The planted Bot mislabel (z=e_0) must be the audit's only "closer elsewhere" hit.
            self.assertEqual([float(a["closer_elsewhere"]) for a in audit], [0., 0., 0., 0., 0., 1.])
            with (out/"summary/audit_rows.csv").open() as stream:
                audit_rows = list(csv.DictReader(stream))
            self.assertEqual(len(audit_rows), sum(int(a["n_tail"]) for a in audit))
            planted = [r for r in audit_rows if r["closer_elsewhere"] == "True"]
            self.assertEqual(len(planted), 1)
            self.assertEqual(planted[0]["label"], "Bot")
            self.assertEqual(planted[0]["best_other_class"], "Normal")
            self.assertLess(float(planted[0]["best_other_knn"]), float(planted[0]["own_knn"]))
            for line in (out/"summary/report.md").read_text(encoding="utf-8").splitlines():
                self.assertNotIn("None", line)
            with (out/"summary/candidates.csv").open() as stream:
                self.assertEqual({r["method"] for r in csv.DictReader(stream)}, set(e5.METHODS))
            with self.assertRaisesRegex(ValueError, "independent"):
                e5.execute(fold, c4, c4, device)
            with self.assertRaisesRegex(ValueError, "C4"):
                e5.execute(fold, fit/"C1", out, device, check=True)
            (out/"locked/boundaries.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "modified"):
                e5.execute(fold, c4, out, device)

    def test_class_without_training_rows_raises_before_publish(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            fold, fit, out, device = inputs(Path(tmp))
            load = fold.load

            def guarded(split):
                batch = load(split)
                if split == "train":
                    batch["y"] = np.where(batch["y"] == 5, 4, batch["y"])
                return batch

            with patch.object(training, "train", side_effect=AssertionError), \
                    patch.object(fold, "load", guarded), patch.object(e5, "M", 3):
                with self.assertRaisesRegex(ValueError, "Bot"):
                    e5.execute(fold, fit/"C4", out, device)
            self.assertFalse((out/"locked/complete.json").exists())


if __name__ == "__main__":
    unittest.main()
