"""Numerical checks and replay of small archives written by the original pipelines."""
import csv
import io
import unittest
import warnings
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from ..e1.storage import read, write
from . import archive as ar
from . import run


class Diagnostics(unittest.TestCase):
    def test_roundoff_and_empty_group(self):
        d = dict(all=np.array([0., 0., .1, .2]), local=np.array([0., 2e-8, .2, .1]))
        row = run.stats(d, np.ones(4, bool))
        self.assertEqual([row[k] for k in ("exact_n", "close_n", "larger_n", "smaller_n")],
                         [1, 2, 1, 1])
        self.assertIsNone(run.stats(d, np.zeros(4, bool))["exact_rate"])

    def test_threshold_offsets_distance_increase(self):
        d = dict(all=np.array([.1, .2, .3, .4]), local=np.array([.1, .4, .3, .4]),
                 pred=np.zeros(4, int))
        cfg = {"G1": (.98, np.array([.2])), "G2": (.98, np.array([.3]))}
        outs = {m: ar.replay(d, m, r, None) for m, (_, r) in cfg.items()}
        row = run.bridge(d, np.ones(4, bool), "G1", "G2", cfg, outs)
        self.assertEqual((row["pass_to_reject"], row["reject_to_pass"]), (1, 1))
        self.assertEqual((row["score_first_delta"], row["threshold_second_delta"]), (-1, 1))
        self.assertEqual(row["threshold_first_delta"]+row["score_second_delta"], row["net_pass"])

    def test_replay_rejects_disagreement(self):
        d = dict(all=np.array([.1]), pred=np.array([0]), stored={"G1_out": [-1]})
        with self.assertRaisesRegex(ValueError, "Decision mismatch"):
            ar.replay(d, "G1", np.array([.1]), "G1_out")

    def test_published_formats(self):
        from ..e1 import test_fixed95
        from ..e5 import run as e5
        from ..e7 import run as e7
        from ..e7_4 import run as fine
        from ..e8 import fold, run as e8, test_e8
        original = test_fixed95.fixture

        def larger(folder):
            original(folder)
            for split in ("train", "known_test", "unknown_test"):
                path = folder/(split+".npz")
                with np.load(path) as batch:
                    rows = {k: np.concatenate([v]*(3 if split == "train" else 1)) for k, v in batch.items()}
                rows["source_row"] = np.arange(len(rows["y"])) + (501 if split == "unknown_test" else 1)
                np.savez(path, **rows)
            manifest = read(folder/"split_manifest.json")
            train = manifest["splits"]["train"]
            train["rows"] *= 3
            train["families"] = {k: v*3 for k, v in train["families"].items()}
            write(folder/"split_manifest.json", manifest)

        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), warnings.catch_warnings(), \
                patch.object(test_fixed95, "fixture", larger), \
                patch.object(fold, "LABELS", test_e8.LABELS), \
                patch.object(ar, "SIZES", {"DoS": (90, 90), "PortScan": (120, 20)}):
            warnings.filterwarnings("ignore", message=".*distinct clusters.*")
            root = Path(tmp)
            data, fit, prior, device = test_fixed95.inputs(root)
            src, budgets, port, out = [root/name for name in ("e7", "e74", "e8", "out")]
            e5.execute(data, fit/"C4", prior, device)
            e7.execute(data, fit/"C4", prior, src, device)
            fine.execute(src, budgets)
            with patch.object(e8.training, "train", side_effect=test_e8.identity):
                e8.execute(fold.PortFold(test_e8.fixture(root)), port, device)
            with patch.object(e5, "kth", side_effect=AssertionError):
                run.execute(src, budgets, port, out, check=True)
                self.assertFalse(out.exists())
                run.execute(src, budgets, port, out)
                run.execute(src, budgets, port, out)
            for name, count in (("transitions", 180), ("class_effects", 144),
                                ("thresholds", 288), ("changed", 96)):
                with (out/(name+".csv")).open(encoding="utf-8") as f:
                    self.assertEqual(len(list(csv.DictReader(f))), count)
            self.assertIn("PortScan", (out/"report.md").read_text())
            (port/"known_test/known_test.npz").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "Modified file"):
                run.execute(src, budgets, port, out, check=True)
