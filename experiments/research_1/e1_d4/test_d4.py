"""CPU regression checks for the paired sampling protocol."""
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from ..e1 import training as t
from ..e1.run import configuration
from ..e1.storage import Fold, inventory, read, write
from ..e1_d2.test_d2 import fixture
from .run import execute
from .sampling import ARMS, Schedule


class TestSampling(unittest.TestCase):
    def test_matched_draws_and_batches(self):
        y = np.array([0]*880 + [1]*20 + [2]*20 + [3]*20 + [4]*20 + [5]*51)
        short = np.zeros(len(y), dtype=bool)
        short[-10:] = True
        schedule = Schedule(y, short, 16, 42)
        for epoch in (1, 2):
            draw = {arm: schedule.order(arm, epoch) for arm in ARMS}
            mult = {k: np.bincount(v, minlength=len(y)) for k, v in draw.items()}
            self.assertTrue((mult["S0"] == 1).all())
            for k in ARMS[1:]:
                self.assertEqual(len(draw[k]), len(y))
                self.assertEqual((y[draw[k]] == 5).sum(), 51+schedule.extra)
                np.testing.assert_array_equal(mult[k][y == 0], mult["S1"][y == 0])
                self.assertTrue((mult[k][y != 0] >= 1).all())
            self.assertTrue((mult["S1"][(y == 5) & ~short] > 1).all())
            self.assertTrue((mult["S2"][(y == 5) & ~short] == 1).all())
            np.testing.assert_array_equal(mult["S2"], mult["S3"])
            np.testing.assert_array_equal(y[draw["S1"]], y[draw["S2"]])
            self.assertEqual((draw["S2"] != draw["S3"]).sum(),
                             2 * schedule.audit(draw["S2"])["empty_batches"])
            self.assertGreater(schedule.audit(draw["S2"])["empty_batches"], 0)
            for start in range(0, len(y), 16):
                self.assertEqual(short[draw["S3"][start:start+16]].sum(), 1)

    def test_last_singleton_and_reproducibility(self):
        y = np.array([0]*116 + [5]*5)
        short = np.arange(len(y)) > 118
        a, b = [Schedule(y, short, 10, 42) for _ in range(2)]
        for arm in ARMS:
            order = a.order(arm, 1)
            np.testing.assert_array_equal(order, b.order(arm, 1))
            self.assertEqual(a.audit(order)["batches"], 12)
        self.assertEqual(short[order[-11:]].sum(), 1)
        self.assertFalse(np.array_equal(order, a.order("S3", 2)))

    def test_invalid_pool(self):
        with self.assertRaises(ValueError):
            Schedule(np.array([5, 0, 0, 0]), np.zeros(4, dtype=bool), 2, 42)

    def test_pipeline_uses_only_train_and_validation(self):
        cpu = torch.device("cpu")
        with TemporaryDirectory() as tmp, patch.object(t, "BATCH", 10), patch.object(t, "EPOCHS", 2), \
                redirect_stdout(io.StringIO()):
            data, c4, out = fixture(Path(tmp))
            fold = Fold(data)
            train, val = fold.load("train"), fold.load("validation")
            model, _, best = t.train("C4", torch.from_numpy(train["X"]), train["y"],
                                     torch.from_numpy(val["X"]), val["y"])
            torch.save(model.state_dict(), c4/"best.pt")
            write(c4/"frozen.json", dict(best=best))
            for name, d in (("train", train), ("validation", val)):
                scores = t.infer(model, torch.from_numpy(d.pop("X")))
                np.savez(c4/(name+"_features.npz"), **scores, **d)
            key = dict(**configuration(fold, cpu), arm="C4")
            write(c4/"complete.json", dict(key=key, files=inventory(c4)))
            before = inventory(c4)
            execute(data, c4, out, cpu, check=True)
            self.assertFalse(out.exists())
            execute(data, c4, out, cpu)
            self.assertIn("S3", (out/"summary/report.md").read_text(encoding="utf-8"))
            for arm in ARMS:
                with np.load(out/arm/"validation_predictions.npz") as z:
                    np.testing.assert_array_equal(z["source_row"], val["source_row"])
                    self.assertTrue(np.isfinite(z["p_bot"]).all())
                rows = read(out/arm/"results.json")["metrics"]
                self.assertEqual(rows[0]["n"], len(train["y"]))
                self.assertEqual(rows[1]["bot_n"], 20)
            with patch(__package__+".run.fit", side_effect=AssertionError("unexpected refit")):
                execute(data, c4, out, cpu)
            self.assertEqual(inventory(c4), before)
            (c4/"best.pt").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "checksum"):
                execute(data, c4, out, cpu, check=True)


if __name__ == "__main__":
    unittest.main()
