"""CPU checks, including a real E5 -> E7 run on E1's tiny fixture."""
import csv
import io
import unittest
import warnings
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from ..e1.storage import inventory
from ..e1.test_fixed95 import inputs
from ..e5 import run as e5
from . import run as run


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class TestE7(unittest.TestCase):
    def test_pooled_tenth_is_not_minimum_of_tenths(self):
        x = np.arange(1, 21, dtype=float)[:, None]
        q = np.zeros((1, 1))
        self.assertEqual(e5.kth(x, q, "cpu", block=4)[0], 10)
        self.assertEqual(min(e5.kth(x[i::2], q, "cpu")[0] for i in (0, 1)), 19)

    def test_estimate_by_truth_then_decide_by_prediction(self):
        y = np.repeat(np.arange(6), 100)
        pred = y.copy()
        pred[0] = 1
        val = dict(y=y, pred=pred, local_true=y+1., local=y+1., all=2*y+1.)
        val["local"][0] = 1.5
        val["local"][1] = 1.5
        expected = {"G1": [11]*6, "G2": [6]*6, "G3": list(range(1, 12, 2)), "M2": list(range(1, 7))}
        for name, radii in expected.items():
            candidate = run.grid(val, name)[0]
            self.assertEqual(candidate["radii"], radii)
        out, _ = run.verdict(val, candidate)
        np.testing.assert_array_equal(out[:3], [1, -1, 0])
        self.assertEqual(candidate["far"], .02)

    def test_rules_and_no_feasible_point(self):
        grid = [dict(q=.95, krr=.95, far=.04), dict(q=.96, krr=.96, far=.03)]
        self.assertEqual(run.select(grid, "K1")["q"], .95)
        self.assertEqual(run.select(grid, "K2")["q"], .96)
        grid[1]["far"] = .035
        policy = run.select(grid, "K2")
        self.assertIsNone(policy["q"])
        locked = dict(policies={"G1": policy}, grids={"G1": grid})
        row = run.working_point(locked, [], "G1")
        self.assertEqual((row["status"], row["val_q"]), ("infeasible", .96))
        self.assertAlmostEqual(row["far_gap"], .005)
        self.assertNotIn("unknown_pass", row)

    def test_msp_from_logits_and_global_threshold(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return x, x
        class Batch:
            def load(self, split):
                return dict(X=np.eye(6, dtype=np.float32), y=np.arange(6))
        val = run.forward(Batch(), "validation", Model(), torch.device("cpu"))
        np.testing.assert_allclose(val["msp"], 1-np.e/(np.e+5), rtol=1e-12)
        candidate = run.grid(val, "MSP")[0]
        self.assertEqual(len(set(candidate["radii"])), 1)
        self.assertEqual(candidate["krr"], 1.)

    def test_signed_pairs(self):
        values = [dict(method=m, q=.98, feasible=i != 0, pass_n=i,
                       **{k: .1*i for k in run.DELTAS})
                  for i, m in enumerate(("G1", "G2", "G3", "M2"))]
        pairs = list(run.differences(values, "same_q"))
        self.assertEqual([r["pass_n_delta"] for r in pairs], [1, 1, 2, 2])
        self.assertAlmostEqual(pairs[2]["unknown_pass_pp"], 20.)
        self.assertFalse(pairs[0]["right_feasible"])

    def test_pipeline(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), warnings.catch_warnings(), \
                patch.object(e5, "M", 3):
            warnings.filterwarnings("ignore", message=".*distinct clusters.*")
            root = Path(tmp)
            fold, fit, source, device = inputs(root)
            c4, out = fit/"C4", root/"e7"
            e5.execute(fold, c4, source, device)
            before = inventory(c4)
            args = fold, c4, source, out, device
            load = fold.load

            def guarded(split):
                if split.endswith("_test"):
                    self.assertTrue((out/"locked/complete.json").is_file())
                return load(split)

            with patch.object(fold, "load", side_effect=guarded) as spy:
                run.execute(*args, check=True)
                self.assertEqual([c.args[0] for c in spy.call_args_list], ["validation"])
                self.assertFalse(out.exists())
                run.execute(*args)
                spy.reset_mock()
                run.execute(*args)
                spy.assert_not_called()
            self.assertEqual(before, inventory(c4))
            summary = out/"summary"
            self.assertEqual(len(rows(summary/"pairs.csv")), 24)
            self.assertEqual(len(rows(summary/"sweep.csv")), 25)
            self.assertEqual(len(rows(summary/"metrics.csv")), 6)
            self.assertEqual([r["rule"] for r in rows(summary/"calibration.csv")], ["K1", "K2"])
            for split in run.SPLITS:
                filename = "evaluation/"+split+"_decisions.npz"
                with np.load(out/filename) as d, np.load(source/filename) as old:
                    np.testing.assert_array_equal(d["M2_out"], old["M2_out"])
                    self.assertTrue(np.all((d["msp"] >= 0) & (d["msp"] <= 1)))
                    self.assertTrue(np.all(d["all"] <= d["local"]+1e-10))
            (source/"summary/candidates.csv").write_text("changed")
            with self.assertRaisesRegex(ValueError, "Modified"):
                run.execute(*args)

    def test_rerun_discovery(self):
        with TemporaryDirectory() as tmp:
            from ..e1.storage import write
            root = Path(tmp)
            data = root/"data/research_1/e0_85_68d_rerun/dos/seed_42"
            out = root/"outputs/research_1"
            c4 = out/"e1_68d_rerun/dos/seed_42/fit/C4"
            e = out/"e5_68d_rerun/dos/seed_42"
            for p in (data, c4, e/"locked", e/"evaluation", e/"summary"):
                p.mkdir(parents=True)
            write(data/"split_manifest.json", {})
            write(data/"complete.json", dict(key="abc:DoS:42"))
            write(c4/"complete.json", {})
            write(e/"locked/complete.json", dict(key=dict(e0=run.sha256(data/"complete.json"),
                                                          c4=run.sha256(c4/"complete.json"))))
            (e/"summary/candidates.csv").touch()
            for s in run.SPLITS:
                (e/"evaluation"/(s+"_decisions.npz")).touch()
            self.assertEqual(run.discover(root), (data, c4, e))
            write(c4/"complete.json", dict(changed=True))
            with self.assertRaisesRegex(ValueError, "No matching"):
                run.discover(root)
