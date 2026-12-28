"""Synthetic CPU checks. No test depends on machine speed."""
from argparse import Namespace
from contextlib import redirect_stdout
import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import warnings

import numpy as np
import torch

from ..e1 import test_fixed95, test_e1
from ..e1.storage import read, write
from ..e5 import run as e5
from ..e7 import run as e7
from . import bench, run

CPU = torch.device("cpu")


def fixture(folder):
    test_e1.fixture(folder)
    path = folder/"train.npz"
    with np.load(path) as z:
        d = {k: np.repeat(z[k], 3, axis=0) for k in z.files}
    d["source_row"] = np.arange(len(d["y"]))
    np.savez(path, **d)
    manifest = folder/"split_manifest.json"
    m = read(manifest)
    tr = m["splits"]["train"]
    tr["rows"] *= 3
    tr["families"] = {k: 3*v for k, v in tr["families"].items()}
    write(manifest, m)


class Inference(unittest.TestCase):
    def test_exact_distances_and_bytes(self):
        rng = np.random.default_rng(17)
        x = rng.normal(size=(120, 64)).astype(np.float32)
        y = np.tile(np.arange(6), 20)
        z = torch.from_numpy(x[:9])
        pred = torch.tensor([2, 1, 3, 0, 3, 0, 2, 1, 3])
        for method in bench.METHODS:
            bank = bench.build(method, x, y, CPU)
            self.assertEqual(sum(map(bench.size, bank)), (6 if method == "M0" else len(y))*64*8)
            distances = bench.search(method, bank, z, pred)
            for i, c in enumerate(pred.tolist()):
                if method == "M0":
                    expected = np.linalg.norm(x[i]-bench.center_of(x[y == c]))
                else:
                    group = x if method == "G1" else x[y == c]
                    expected = e5.kth(group, x[i:i+1], CPU, block=6)[0]
                self.assertAlmostEqual(distances[i].item(), expected)
                self.assertAlmostEqual(bench.search(method, bank, z[i:i+1], pred[i:i+1]).item(), expected)
        self.assertAlmostEqual(bench.kth(z[:1].double(), bank[1], block=4).item(),
                               e5.kth(x[y == 1], x[:1], CPU)[0])

    def test_timing_counts(self):
        calls = []
        for single, n in ((True, 12), (False, 3)):
            times, mem = bench.measure(calls.append, [(i,) for i in range(4)], CPU, 2, 3, single)
            self.assertEqual(calls, [0, 1]+list(range(4))*3)
            self.assertEqual(len(times), n)
            self.assertIsNone(mem["peak_bytes"])
            calls.clear()

    def test_frozen_pipeline(self):
        opts = Namespace(rows=16, single=4, batch=8, warmup=1, repeats=2, seed=42)
        with TemporaryDirectory() as tmp, patch.object(test_fixed95, "fixture", fixture), \
                redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*distinct clusters.*")
            root = Path(tmp)
            fold, fit, source, device = test_fixed95.inputs(root)
            c4, ref, out = fit/"C4", root/"e7", root/"e11"
            e5.execute(fold, c4, source, device)
            e7.execute(fold, c4, source, ref, device)
            args = (root, ref, out, device, opts)
            run.execute(*args, check=True)
            self.assertFalse(out.exists())
            run.execute(*args)
            with (out/"timing.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 24)
            self.assertTrue(all(int(r["decision_diff"]) == 0 for r in rows))
            self.assertIn("均与原归档一致", (out/"report.md").read_text())
            with (out/"observations.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 120)
            with patch.object(run, "benchmark", side_effect=AssertionError):
                run.execute(*args)
            (ref/"locked/boundaries.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Modified file"):
                run.execute(*args, check=True)
