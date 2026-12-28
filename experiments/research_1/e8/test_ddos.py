"""Offline DDoS holdout tests. Only temporary synthetic data are used."""
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from ..e0 import source, test_e0
from ..e1.storage import inventory, read, write
from ..e8_a import ddos
from . import fold, run, test_e8

CLASSES = ("Normal", "DoS", "PortScan", "Brute Force", "Web Attack", "Bot")


class DDoS(unittest.TestCase):
    def test_e0_and_real_training(self):
        self.assertEqual(source.LABELS["DDoS"], ("DDoS", 128027))
        ds = test_e0.fixture()
        ds.audit["files"] = [{"file": f"{i}.csv"} for i in range(8)]
        counts = np.bincount(ds.subtype, minlength=len(source.LABELS))
        labels = {k: (v[0], int(n)) for (k, v), n in zip(source.LABELS.items(), counts)}
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
                patch.object(fold, "LABELS", labels), patch.object(run.training, "EPOCHS", 1):
            data, out, diag = [Path(tmp)/name for name in ("data", "out", "diag")]
            test_e0.run_fold(ds, data, "DDoS", 17, "test")
            for family, seed in (("DoS", 17), ("PortScan", 17), ("DDoS", 42)):
                with self.assertRaises(ValueError):
                    fold.HoldoutFold(data, seed, family)
            obj = fold.HoldoutFold(data, 17, "DDoS")
            self.assertEqual(obj.classes, CLASSES)
            run.execute(obj, out, test_e8.CPU, check=True)
            self.assertEqual(set(obj.ids), {"train", "validation"})
            run.execute(obj, out, test_e8.CPU)
            self.assertNotIn("extra_test", obj.ids)
            ddos.execute(out, diag, 17)
            self.assertIn("DDoS / 17", (diag/"report.md").read_text())
            with self.assertRaises(ValueError):
                ddos.execute(out, diag, 2026)

    def test_replay_and_resume(self):
        # Relabel the generic six-class fixture without changing numeric class indices.
        labels = {c: (c, 60 if c in CLASSES else 20) for c in (*CLASSES, "DDoS", *fold.EXTRA)}
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
                patch.object(fold, "LABELS", labels), \
                patch.object(run.training, "train", side_effect=test_e8.identity) as train:
            root = Path(tmp)
            data = test_e8.fixture(root, 2026)
            out, diag = root/"out", root/"diag"
            manifest = read(data/"split_manifest.json")
            manifest["holdout"] = "DDoS"
            for name in ("train", "validation", "known_test"):
                manifest["splits"][name]["families"] = dict.fromkeys(CLASSES, 20)
            manifest["splits"]["unknown_test"]["families"] = {"DDoS": 20}
            write(data/"label_mapping.json", dict(holdout="DDoS", known=CLASSES, unknown=-1,
                                                  extra=source.EXTRA, subtypes=list(labels)))
            write(data/"split_manifest.json", manifest)
            write(data/"complete.json", dict(key="tiny:DDoS:2026", sha256=inventory(data)))
            for _ in range(2):
                run.execute(fold.HoldoutFold(data, 2026, "DDoS"), out, test_e8.CPU)
                ddos.execute(out, diag, 2026)
            train.assert_called_once()
            rows = test_e8.csv_rows(out/"summary/subtypes.csv")
            self.assertEqual(len(rows), 29)
            for r in rows:
                self.assertEqual(r["subtype"], "DDoS")
                self.assertEqual(sum(int(r[k]) for k in ("reject_n", "as_attack_n", "pass_n")), 20)
            self.assertEqual(len(test_e8.csv_rows(out/"summary/budget_pairs.csv")), 25)
            self.assertEqual(len(test_e8.csv_rows(diag/"crossings.csv")), 36)
            self.assertEqual(len(test_e8.csv_rows(diag/"transitions.csv")), 90)
            self.assertNotIn("FTP", (diag/"report.md").read_text())
            self.assertIn("DDoS / 2026", (out/"summary/report.md").read_text())
