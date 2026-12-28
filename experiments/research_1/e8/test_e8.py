"""CPU integration tests with tiny, isolated E0 and archived DoS fixtures."""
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

from ..e0 import source, test_e0
from ..e1 import test_fixed95, training
from ..e1.storage import inventory, read, write
from ..e5 import run as e5
from ..e7 import run as e7
from ..e7_4 import run as fine
from . import fold, protocol, regression, run

CPU = torch.device("cpu")
CLASSES = ("Normal", "DoS", "DDoS", "Brute Force", "Web Attack", "Bot")
LABELS = {c: (c, 60 if c in CLASSES else 20) for c in (*CLASSES, "PortScan", *fold.EXTRA)}


def seal(path, seed=42):
    write(path/"complete.json", dict(key=f"tiny:PortScan:{seed}", sha256=inventory(path)))


def fixture(root, seed=42):
    path = root/"fold"
    path.mkdir(parents=True)
    write(path/"feature_names.json", fold.FEATURES)
    write(path/"preprocessor.json", dict(output=fold.FEATURES))
    write(path/"label_mapping.json", dict(holdout="PortScan", extra=fold.EXTRA, known=CLASSES,
                                         unknown=-1, subtypes=list(LABELS)))
    splits = {"extra_test": dict(rows=40, families={c: 20 for c in fold.EXTRA})}
    for i, s in enumerate(("train", "validation", "known_test", "unknown_test")):
        y = np.repeat(np.arange(6, dtype=np.int8), 20) if i < 3 else np.full(20, -1, np.int8)
        x = np.zeros((len(y), 68), np.float32)
        x[:, :6] = np.eye(6)[y]
        ids = np.arange(len(y))+1+i*1000
        group = ids.astype("S16").view("V16")
        np.savez(path/(s+".npz"), X=x, y=y, file_id=np.zeros_like(y), source_row=ids, group=group,
                 subtype_id=np.where(y == -1, 6, y), overlap_train_after=ids < 0)
        splits[s] = dict(rows=len(y), families={c: 20 for c in (CLASSES if i < 3 else ["PortScan"])})
    write(path/"split_manifest.json", dict(seed=seed, holdout="PortScan", feature_count=68,
          files=list(range(8)), source_key="tiny", splits=splits, shared_unique_values={}))
    seal(path, seed)
    return path


def identity(*args):
    model = training.BaselineMLP(68, 6)
    with torch.no_grad():
        for layer in model.modules():
            if isinstance(layer, torch.nn.Linear):
                layer.weight.zero_()
                layer.weight[:6, :6] = torch.eye(6)
                layer.bias.zero_()
    return model, [dict(epoch=1)], dict(epoch=1, macro_f1=1.)


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class TestPortScan(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.path = fixture(self.root)
        self.out = self.root/"out"
        labels = patch.object(fold, "LABELS", LABELS)
        labels.start()
        self.addCleanup(labels.stop)

    def test_e0_export_through_real_fit_and_summary(self):
        ds = test_e0.fixture()
        ds.audit["files"] = [{"file": f"{i}.csv"} for i in range(8)]
        sizes = np.bincount(ds.subtype, minlength=len(source.LABELS))
        labels = {name: (spec[0], int(n)) for (name, spec), n in zip(source.LABELS.items(), sizes)}
        path = self.root/"e0"
        with patch.object(fold, "LABELS", labels), patch.object(training, "EPOCHS", 1), \
                redirect_stdout(io.StringIO()):
            test_e0.run_fold(ds, path, "PortScan", 42, "test")
            data = fold.PortFold(path)
            run.execute(data, self.out, CPU)
            self.assertNotIn("extra_test", data.ids)
            results = read(self.out/"evaluation/results.json")
            self.assertEqual(results["metrics"][0]["unknown_n"], 40)
            self.assertEqual(len(results["budgets"]), 20)
            self.assertEqual(len(results["budget_pairs"]), 25)

    def test_train_real_c4_without_test_access(self):
        data = fold.PortFold(self.path)
        with patch.object(training, "EPOCHS", 1), redirect_stdout(io.StringIO()):
            run.execute(data, self.out, CPU, fit_only=True)
        self.assertEqual(set(data.ids), {"train", "validation"})
        row = csv_rows(self.out/"fit/C4/history.csv")[0]
        self.assertIn("recall_DoS", row)
        self.assertNotIn("recall_PortScan", row)

    def test_pipeline_resume_and_locks(self):
        data = fold.PortFold(self.path)
        load = data.load

        def guard(name):
            if name.endswith("_test"):
                self.assertTrue((self.out/"locked/complete.json").is_file())
            return load(name)

        with patch.object(data, "load", side_effect=guard), redirect_stdout(io.StringIO()), \
                patch.object(training, "train", side_effect=identity) as train:
            run.execute(data, self.out, CPU, check=True)
            self.assertFalse(self.out.exists())
            run.execute(data, self.out, CPU)
            with patch.object(e5, "kth", side_effect=AssertionError):
                run.execute(fold.PortFold(self.path), self.out, CPU)
            train.assert_called_once()
        summary = self.out/"summary"
        for name, count in (("metrics", 7), ("pairs", 5), ("calibration", 2), ("budgets", 20),
                            ("budget_pairs", 25), ("no_train_overlap", 7)):
            rows = csv_rows(summary/(name+".csv"))
            self.assertEqual(len(rows), count)
            self.assertTrue(all(r["status"] in ("fixed", "reference") for r in rows))
        self.assertIn("car_DoS", rows[0])
        self.assertNotIn("car_PortScan", rows[0])
        self.assertEqual(len(csv_rows(self.out/"locked/main_candidates.csv")), 30)
        self.assertEqual(len(csv_rows(self.out/"locked/budget_candidates.csv")), 2004)
        self.assertTrue((summary/"report.md").is_file())

    def test_split_seed_is_bound_to_the_fold(self):
        data = fold.PortFold(self.path, seed=42)
        self.assertEqual((data.seed, data.classes[0]), (42, "Normal"))
        alt = fixture(self.root/"alt", seed=17)
        self.assertEqual(fold.PortFold(alt, seed=17).seed, 17)
        with self.assertRaisesRegex(ValueError, "Expected E0 PortScan/42"):
            fold.PortFold(alt)
        with self.assertRaisesRegex(ValueError, "Expected E0 PortScan/17"):
            fold.PortFold(self.path, seed=17)

    def test_wrong_holdout_and_reused_sources(self):
        data = fold.PortFold(self.path)
        data.load("train")
        file = self.path/"validation.npz"
        with np.load(file) as z:
            values = dict(z)
        values["source_row"][0] = 1
        np.savez(file, **values)
        seal(self.path)
        data = fold.PortFold(self.path)
        data.load("train")
        with self.assertRaisesRegex(ValueError, "Shared source"):
            data.load("validation")
        m = read(self.path/"label_mapping.json")
        m["known"][1] = "PortScan"
        write(self.path/"label_mapping.json", m)
        seal(self.path)
        with self.assertRaisesRegex(ValueError, "mapping"):
            fold.PortFold(self.path)

    def test_paired_transitions_and_known_attack_cost(self):
        y = np.arange(6)
        known = dict(y=y, pred=np.array([0, 0, 2, 3, 4, 5]), local=np.zeros(6), all=np.zeros(6))
        unknown = dict(pred=np.zeros(4, dtype=np.int8), local=np.array([1, 1, 0, 0]),
                       all=np.array([0, 0, 1, 0]))
        rows, outs = [], {}
        for m in fine.METHODS:
            row = dict(method=m, q=.98, status="fixed", radii=[.5]*6, val_far=.02, val_krr=.98)
            result, _, outs[m] = protocol.measure(known, unknown, row, CLASSES)
            self.assertEqual(result["attack_pass_n"], 1)
            self.assertEqual(result["correct_n_DoS"], 0)
            rows.append(result)
        diff = list(protocol.compare(rows, outs, CLASSES))[-1]
        self.assertEqual((diff["pass_to_reject"], diff["reject_to_pass"], diff["pass_n_delta"]), (2, 1, -1))

    def test_infeasible(self):
        row = protocol.pick([dict(method="G1", q=.99, val_krr=.99, val_far=.04)], "K2")
        self.assertIsNone(row["q"])
        self.assertAlmostEqual(row["far_gap"], .01)
        result, ko, uo = protocol.measure(None, None, row, CLASSES)
        self.assertNotIn("far", result)
        self.assertIsNone(uo)

    def test_dos_regression(self):
        original = test_fixed95.fixture

        def bigger(folder):
            original(folder)
            path = folder/"train.npz"
            with np.load(path) as batch:
                rows = {k: np.concatenate([v]*3) for k, v in batch.items()}
            np.savez(path, **rows)
            manifest = read(folder/"split_manifest.json")
            train = manifest["splits"]["train"]
            train["rows"] *= 3
            train["families"] = {k: v*3 for k, v in train["families"].items()}
            write(folder/"split_manifest.json", manifest)

        with redirect_stdout(io.StringIO()), warnings.catch_warnings(), \
                patch.object(test_fixed95, "fixture", bigger):
            warnings.filterwarnings("ignore", message=".*distinct clusters.*")
            data, fit, prior, device = test_fixed95.inputs(self.root)
            src, budgets = self.root/"e7", self.root/"e74"
            e5.execute(data, fit/"C4", prior, device)
            e7.execute(data, fit/"C4", prior, src, device)
            fine.execute(src, budgets)
            regression.verify(src, budgets)
            (src/"evaluation/results.json").write_text("changed")
            with self.assertRaisesRegex(ValueError, "Modified"):
                regression.verify(src, budgets)
