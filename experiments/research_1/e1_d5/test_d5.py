"""CPU tests with no test arrays or CUDA requirement."""
import csv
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
from ..e1_d4 import run as d4
from .run import execute
from .training import ARMS, draw, make_plan


class TestD5(unittest.TestCase):
    def test_multipliers(self):
        y = np.array([0]*9000+[1]*200+[5]*800)
        tr = dict(y=y, masks={"short": np.arange(len(y)) >= 9997})
        for i, arm in enumerate(ARMS):
            plan = make_plan(tr, arm)
            for epoch in (1, 2):
                ids, audit = draw(plan, arm, epoch)
                counts = np.bincount(ids, minlength=len(y))
                self.assertEqual(len(ids), len(y))
                self.assertEqual(audit["short_bot_draws"], (i+1)*3 if i < 6 else 20)
                self.assertTrue((counts[(y != 0) & ~plan.target] == 1).all())
                self.assertEqual((counts == 0).sum(), plan.extra)
                if i < 6:
                    self.assertTrue((counts[plan.target] == i+1).all())
                else:
                    np.testing.assert_array_equal(ids, d4.schedule(tr).order("S2", epoch))

    def test_endpoints_and_calibration(self):
        cpu = torch.device("cpu")
        with TemporaryDirectory() as temp, patch.object(t, "BATCH", 10), patch.object(t, "EPOCHS", 1), \
                redirect_stdout(io.StringIO()):
            root = Path(temp)
            data, c4, out = fixture(root)
            with np.load(data/"train.npz") as f:
                batch = dict(f)
            # Leave two short Bot rows, enough room for all seven multipliers.
            batch["X"][-36:, 2] = batch["X"][1, 3]
            np.savez(data/"train.npz", **batch)
            write(data/"complete.json", dict(key="fixture:DoS:42", sha256=inventory(data)))
            fold = Fold(data)
            train, val = fold.load("train"), fold.load("validation")
            model, _, best = t.train("C4", torch.from_numpy(train["X"]), train["y"],
                                     torch.from_numpy(val["X"]), val["y"])
            torch.save(model.state_dict(), c4/"best.pt")
            write(c4/"frozen.json", dict(best=best))
            for name, d in (("train", train), ("validation", val)):
                features = t.infer(model, torch.from_numpy(d.pop("X")))
                np.savez(c4/(name+"_features.npz"), **features, **d)
            key = dict(**configuration(fold, cpu), arm="C4")
            write(c4/"complete.json", dict(key=key, files=inventory(c4)))
            d4.execute(data, c4, root/"d4", cpu)
            s2 = root/"d4/S2"
            before = inventory(s2)
            execute(data, c4, s2, out, cpu, check=True)
            self.assertFalse(out.exists())
            execute(data, c4, s2, out, cpu)
            with (out/"summary/selection.csv").open() as f:
                selections = list(csv.DictReader(f))
            self.assertEqual([r["arm"] for r in selections], list(ARMS))
            for arm in ARMS:
                self.assertEqual((out/arm/"best.pt").exists(), arm not in ("A0", "A6"))
                record = read(out/arm/"results.json")
                self.assertEqual(record["selection"]["train_total_Bot"], 40)
                self.assertEqual(record["selection"]["validation_total_Bot"], 20)
                self.assertEqual(record["selection"]["rule"], "B4+K5")
            self.assertTrue((out/"summary/report.md").exists())
            with patch(__package__+".run.fit", side_effect=AssertionError("unexpected refit")):
                execute(data, c4, s2, out, cpu)
            self.assertEqual(before, inventory(s2))
            (s2/"best.pt").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "checksum"):
                execute(data, c4, s2, out, cpu, check=True)


if __name__ == "__main__":
    unittest.main()
