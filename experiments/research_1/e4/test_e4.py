"""CPU synthetic checks. No real traffic or checkpoint needed."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from ..e1.metrics import CLASSES, center_of, distance
from ..e1.storage import Fold, inventory, read, write
from ..e1.test_e1 import fixture
from . import geometry as g
from . import run

CPU = torch.device("cpu")


def synthetic(root):
    data, c4 = root/"data", root/"fit/C4"
    data.mkdir()
    c4.mkdir(parents=True)
    fixture(data)
    rng = np.random.default_rng(42)
    for split, n in (("train", 100), ("validation", 48)):
        y = np.repeat(np.arange(6), n)
        z = np.eye(64)[y] + .02*rng.normal(size=(len(y), 64))
        z[::2, 12] += .4
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        arrays = dict(y=y, file_id=np.zeros(len(y)), source_row=np.arange(len(y)),
                      overlap_train_after=np.arange(len(y)) < 3)
        np.savez(data/(split+".npz"), **arrays)
        np.savez(c4/(split+"_features.npz"), **arrays, pred=y, z=z.astype(np.float32))
    for name in ("known_test", "unknown_test"):
        (data/(name+".npz")).unlink()
    write(data/"complete.json", dict(key="fixture:DoS:42", sha256=inventory(data)))
    fold = Fold(data)
    key = dict(arm="C4", seed=42, e0=fold.identity, classes=list(CLASSES), features=fold.names)
    write(c4/"complete.json", dict(key=key, files=inventory(c4)))
    return fold, c4, root/"out", CPU


class TestE4(unittest.TestCase):
    def test_exact_block_knn(self):
        rng = np.random.default_rng(5)
        x, q = rng.normal(size=(31, 64)), rng.normal(size=(8, 64))
        x[:11] = q[0]
        expected = np.sort(np.linalg.norm(q[:, None]-x, axis=2), axis=1)[:, 9]
        np.testing.assert_allclose(g.kth(x, q, CPU, block=7, batch=3), expected, atol=1e-6)

    def test_probes_and_pairing(self):
        rng = np.random.default_rng(7)
        c = center_of(rng.normal(size=(10, 64)))
        d = np.linspace(0, 2, 101)
        z = g.probes(c, d, rng)
        np.testing.assert_allclose(np.linalg.norm(z, axis=1), 1)
        np.testing.assert_allclose(distance(z, c), d, atol=1e-12)
        s, a = g.analyze(z, z[:50], CPU, rng)
        self.assertEqual(s["radius97"], np.quantile(a["distance"], .97, method="higher"))
        self.assertTrue((a["distance"][a["matched_index"]] <= s["radius97"]).all())

    def test_cache_and_preflight(self):
        with TemporaryDirectory() as tmp:
            fold, c4, out, device = synthetic(Path(tmp))
            with patch.object(fold, "verified", wraps=fold.verified) as verify:
                run.execute(fold, c4, out, device, check=True)
                self.assertEqual([c.args[0] for c in verify.call_args_list], ["train.npz", "validation.npz"])
            self.assertFalse(out.exists())
            with self.assertRaisesRegex(ValueError, "independent"):
                run.execute(fold, c4, c4, device)
            (c4/"validation_features.npz").write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "checksum"):
                run.execute(fold, c4, out, device, check=True)

    def test_pipeline(self):
        with TemporaryDirectory() as tmp:
            args = synthetic(Path(tmp))
            out = args[2]
            with patch.object(run.charts, "projection"), patch.object(run.charts, "distances"):
                run.execute(*args)
                with patch.object(run, "analyze", side_effect=AssertionError):
                    run.execute(*args)
            with (out/"summary/geometry.csv").open() as f:
                self.assertEqual([r["label"] for r in csv.DictReader(f)], list(CLASSES))
            s = read(out/"Normal/stats.json")
            with (out/"summary/bands.csv").open() as f:
                bands = [r for r in csv.DictReader(f) if r["label"] == "Normal"]
            self.assertEqual(sum(int(r["n"]) for r in bands), 48)
            self.assertEqual(sum(int(r["n"]) for r in bands[:3]), s["inside_n"])
            self.assertEqual(s["inside_n"]+s["outside_n"], 48)
            self.assertEqual(s["overlap_n"], 3)
            self.assertTrue((out/"summary/report.md").exists())
