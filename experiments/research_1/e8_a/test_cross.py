"""Small three-split integration test using E8's original writer."""
import csv
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np

from . import cross
from ..e8 import fold, run, test_e8, port_regression


class Cross(unittest.TestCase):
    def test_bounded_query_and_ties(self):
        x = np.array([[0., 1.], [1., 0.]])
        q = np.array([[0., 1.], [.125, 1.], [.125, 1.], [.13, 1.]])
        np.testing.assert_equal(cross.near_train(x, q, .125, 1), [0., .125, .125, np.inf])
        np.testing.assert_equal(cross.percentile(np.array([0., 1., 1., 2.]), q[:1, 1]), [.75])

    def test_pipeline(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
                patch.object(fold, "LABELS", test_e8.LABELS), \
                patch.dict(cross.ar.SIZES, PortScan=(120, 20)), \
                patch.object(run.training, "train", side_effect=test_e8.identity):
            root = Path(tmp)
            out = root/"result"
            for seed in cross.SEEDS:
                data = test_e8.fixture(root/str(seed), seed).rename(root/f"seed_{seed}")
                path = data/"unknown_test.npz"
                with np.load(path) as z:
                    batch = dict(z)
                batch["overlap_train"] = np.zeros(20, bool)
                batch["overlap_train_after"] = np.ones(20, bool)
                batch["X"][:, :6] = np.eye(6)[0]
                if seed != 2026:
                    batch["X"][0, 1] = .01
                    batch["overlap_train_after"][0] = False
                else:
                    batch = {k: v[::-1] for k, v in batch.items()}
                np.savez(path, **batch)
                test_e8.seal(data, seed)
                run.execute(fold.PortFold(data, seed), root/"e8"/data.name, test_e8.CPU)
            args = (root/"e8", [root], out)
            cross.execute(*args, check=True)
            self.assertFalse(out.exists())
            cross.execute(*args)
            cross.execute(*args)
            port_regression.verify(root/"e8/seed_42", out)
            ElementTree.parse(out/"cdf.svg")
            with (out/"matrix.csv").open() as f:
                rows = [r for r in csv.DictReader(f) if r["setting"] == "main" and r["subset"] == "all"]
            self.assertEqual(len(rows), 6)
            self.assertEqual([int(r["pass"]) for r in rows if r["origin"] == "reject"], [1, 1])
            with np.load(out/"matched.npz") as z:
                self.assertTrue(np.all(np.diff(z["source_row"]) == 1))
            with self.assertRaisesRegex(ValueError, "Expected E8"):
                cross.ar.inputs(root/"e8/seed_17", seed=42)
            (root/"seed_17/train.npz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "E0 mismatch"):
                cross.execute(*args, check=True)
