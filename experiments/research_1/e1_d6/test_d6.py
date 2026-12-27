"""Exercise all four rules with small, deterministic CPU checkpoints."""
import csv
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from common.checksums import sha256
from ..e1.storage import inventory, write
from ..e1_d2.test_d2 import fixture
from .run import Fold, calibrate, e1, execute, read, verify_selection

CPU = torch.device("cpu")


def setup(root):
    data, c4, out = fixture(root)
    s2, previous = root/"S2", root/"D5"
    s2.mkdir()
    manifest = read(data/"split_manifest.json")
    for split in ("train", "validation", "known_test", "unknown_test"):
        src = split if split in ("train", "validation") else "validation"
        with np.load(data/(src+".npz")) as z:
            d = dict(z)
        y = d["y"]
        d["X"][:, 10:16] = np.eye(6)[y]
        d["X"][:, 16] = (y == 5) & (np.arange(len(y)) % 6 == 0)
        if split == "known_test":
            manifest["splits"][split] = manifest["splits"]["validation"]
            d["overlap_train_after"][-2:] = True
        if split == "unknown_test":
            y.fill(-1)
            d["X"][:, 10:17] = 1
            d["overlap_train_after"][:4] = True
            manifest["splits"][split] = dict(rows=len(y), families={"DoS": len(y)})
        np.savez(data/(split+".npz"), **d)
    write(data/"split_manifest.json", manifest)
    write(data/"complete.json", dict(key="fixture:DoS:42", sha256=inventory(data)))
    fold = Fold(data)
    cfg = e1.configuration(fold, CPU)
    best = dict(epoch=1, macro_f1=1., weights=[1.]*6)
    for arm, folder in (("A0", c4), ("A6", s2)):
        model = e1.t.BaselineMLP(68, 6)
        with torch.no_grad():
            for i, layer in enumerate(m for m in model.modules() if isinstance(m, torch.nn.Linear)):
                layer.weight.zero_()
                layer.bias.zero_()
                start = 10 if i == 0 else 0
                size = min(layer.out_features, 7)
                layer.weight[:size, start:start+size] = torch.eye(size)
            if arm == "A0":
                model.classifier.weight[0, 6] = 2
        torch.save(model.state_dict(), folder/"best.pt")
        features = []
        for name in ("train", "validation"):
            batch = fold.load(name)
            f = e1.embed(model, torch.from_numpy(batch.pop("X")), batch)
            features.append(f)
            suffix = "_features.npz" if arm == "A0" else "_predictions.npz"
            np.savez(folder/(name+suffix), **f)
        selections, boundaries = [], {}
        for rule in ("B1+K2", "B4+K5"):
            sel, _, params = calibrate(*features, rule)
            selections.append(sel)
            if params:
                boundaries[rule] = params
        if arm == "A0":
            write(c4/"frozen.json", dict(best=best, selections=selections, boundaries=boundaries))
            key = dict(cfg, arm="C4")
        else:
            write(s2/"results.json", dict(best=best))
            key = dict(cfg, arm="S2", c4=sha256(c4/"complete.json"), weights=best["weights"])
        write(folder/"complete.json", dict(key=key, files=inventory(folder)))
        p = previous/arm
        p.mkdir(parents=True)
        write(p/"results.json", dict(selection=sel, boundary=params, audit=dict(short_bot_draws=1, batches=1)))
    for arm in ("A0", "A6"):
        p = previous/arm
        key = dict(cfg, arm=arm, c4=sha256(c4/"complete.json"), s2=sha256(s2/"complete.json"),
                   audit=read(p/"results.json")["audit"])
        write(p/"complete.json", dict(key=key, files=inventory(p)))
    return data, c4, s2, previous, out, CPU


class TestD6(unittest.TestCase):
    def test_frozen_only_then_paired_evaluation(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            args = setup(Path(tmp))
            out = args[4]
            load = Fold.load
            def guarded(fold, split):
                self.assertIn(split, ("train", "validation"))
                return load(fold, split)
            with patch.object(Fold, "load", guarded):
                execute(*args, check=True)
                self.assertFalse(out.exists())
            execute(*args)
            with (out/"summary/metrics.csv").open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 8)
            full = {r["group"]: r for r in rows if r["subset"] == "all"}
            self.assertEqual(full["G3"]["status"], "infeasible")
            self.assertEqual(full["G3"]["urr"], "")
            self.assertEqual(full["G4"]["status"], "selected")
            self.assertEqual(full["G4"]["short_correct"], "10")
            self.assertEqual(full["G1"]["short_correct"], "7")
            self.assertEqual(rows[-1]["unknown_n"], "116")
            self.assertEqual(rows[-1]["short_n"], "9")
            self.assertIn("G2−G1", (out/"summary/report.md").read_text(encoding="utf-8"))
            with patch.object(e1, "test_arm", side_effect=AssertionError("unexpected evaluation")):
                execute(*args)

    def test_mismatched_checkpoint(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            args = setup(Path(tmp))
            (args[2]/"best.pt").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                execute(*args, check=True)

    def test_selection_drift(self):
        row = dict(rule="B4+K5", status="selected", q=.98)
        with self.assertRaisesRegex(ValueError, "Calibration mismatch"):
            verify_selection(row, None, dict(row, q=.99), None)


if __name__ == "__main__":
    unittest.main()
