"""CPU checks. Synthetic E0 and E1 fixtures deliberately have no test arrays."""
import csv
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from common.checksums import sha256
from ..e1.storage import inventory, read, write
from .diagnostics import CLASSES, PACKETS, measure, partitions
from .models import BETA, classifiers, training_weights
from .run import execute


def fixture(root):
    folder, c4 = root/"e0", root/"fit"
    folder.mkdir()
    c4.mkdir()
    names = ["Destination Port", "duration", *PACKETS] + [f"x{i}" for i in range(61)]
    names += ["Protocol_0", "Protocol_6", "Protocol_17"]
    fields = [dict(name=n, kind="log1p_zscore", scale=.7, mean=1.3) for n in names[:65]]
    write(folder/"feature_names.json", names)
    write(folder/"preprocessor.json", dict(output=names, fields=fields))
    write(folder/"label_mapping.json", dict(known=CLASSES, holdout="DoS", unknown=-1))
    splits = {}
    rng = np.random.default_rng(42)
    for split, n in (("train", 240), ("validation", 120)):
        y = np.repeat(np.arange(6, dtype=np.int8), n//6)
        pred = y.copy()
        pred[(y == 5) & (np.arange(n) % 2 == 0)] = 0
        x = rng.normal(size=(n, 68)).astype(np.float32)
        x[:, 0] = (np.log1p(np.where(np.arange(n) % 4 == 0, 8080, 443))-1.3)/.7
        x[:, 2] = (np.log1p(1)-1.3)/.7
        x[:, 3] = (np.log1p(1+np.arange(n) % 2)-1.3)/.7
        x[:, 4] = y
        ids = dict(file_id=np.zeros(n, dtype=np.uint8), source_row=np.arange(n)+n*10)
        np.savez(folder/(split+".npz"), X=x, y=y, **ids, overlap_train_after=np.zeros(n, bool))
        np.savez(c4/(split+"_features.npz"), pred=pred, y=y, **ids)
        splits[split] = dict(rows=n, families={label: n//6 for label in CLASSES},
                             missing_inputs={k: 0 for k in (*PACKETS, "Destination Port")})
    write(folder/"split_manifest.json", dict(seed=42, holdout="DoS", feature_count=68,
                                            source_key="fixture", splits=splits))
    write(folder/"complete.json", dict(key="fixture:DoS:42", sha256=inventory(folder)))
    key = dict(arm="C4", seed=42, e0=sha256(folder/"complete.json"),
               features=names, classes=CLASSES, beta=BETA)
    write(c4/"complete.json", dict(key=key, files=inventory(c4)))
    return folder, c4, root/"results"


class TestD2(unittest.TestCase):
    def test_masks(self):
        with TemporaryDirectory() as tmp:
            fold, _, _ = fixture(Path(tmp))
            pre = read(fold/"preprocessor.json")
            with np.load(fold/"train.npz") as data:
                x = data["X"]
            missing = dict.fromkeys([*PACKETS, "Destination Port"], 0)
            masks = partitions(x, pre["output"], pre, missing)
            np.testing.assert_array_equal(masks["short"], np.arange(len(x)) % 2 == 0)
            self.assertEqual(masks["short_dst8080"].sum(), 60)
            self.assertFalse((masks["short"] & masks["other"]).any())
            missing[PACKETS[0]] = 1
            with self.assertRaisesRegex(ValueError, "recover"):
                partitions(x, pre["output"], pre, missing)

    def test_errors_and_pairing(self):
        y = np.array([0, 0, 1, 2, 3, 4, 5, 5, 5], dtype=np.int8)
        guess = np.array([5, 1, 1, 5, 3, 4, 0, 5, 5])
        c4 = np.array([0, 0, 1, 2, 3, 4, 5, 0, 5])
        rows, cm = measure(y, guess, c4, {"all": y >= 0, "empty": y < 0}, "validation", "DT")
        self.assertEqual(rows[0]["normal_to_bot"], 1)
        self.assertEqual(rows[0]["normal_as_attack"], 2)
        self.assertEqual(rows[0]["other_attack_to_bot"], 1)
        self.assertEqual(rows[0]["bot_precision"], .5)
        self.assertEqual(rows[0]["bot_recall"], 2/3)
        self.assertEqual(rows[0]["bot_f1"], 4/7)
        self.assertEqual(rows[0]["recovered_vs_c4"], 1)
        self.assertEqual(rows[0]["lost_vs_c4"], 1)
        self.assertEqual(cm[5]["Normal"], 1)
        self.assertIsNone(rows[1]["bot_recall"])
        self.assertIsNone(rows[1]["bot_precision"])

    def test_models(self):
        models = classifiers(2)
        self.assertEqual(set(models), {"DT", "RF", "HGB"})
        self.assertTrue(all(m.random_state == 42 for m in models.values()))
        self.assertFalse(models["HGB"].early_stopping)
        self.assertEqual(models["RF"].n_jobs, 2)
        w = training_weights(np.repeat(np.arange(6), [100, 10, 10, 10, 10, 2]))
        self.assertGreater(w[5], w[0])

    def test_wrong_fold_and_alignment(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            data, c4, out = fixture(Path(tmp))
            path = c4/"validation_features.npz"
            with np.load(path) as z:
                changed = dict(z)
            changed["source_row"] = changed["source_row"][::-1]
            np.savez(path, **changed)
            with self.assertRaisesRegex(ValueError, "checksum"):
                execute(data, c4, out, check=True)
            marker = read(c4/"complete.json")
            marker["files"] = inventory(c4)
            write(c4/"complete.json", marker)
            with self.assertRaisesRegex(ValueError, "source_row mismatch"):
                execute(data, c4, out, check=True)
            marker["key"]["e0"] = "wrong"
            write(c4/"complete.json", marker)
            with self.assertRaisesRegex(ValueError, "exact E0"):
                execute(data, c4, out, check=True)
            self.assertFalse(out.exists())

    def test_full_pipeline_and_resume(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            data, c4, out = fixture(Path(tmp))
            execute(data, c4, out, jobs=1, check=True)
            self.assertFalse(out.exists())
            execute(data, c4, out, jobs=1)
            with (out/"summary/metrics.csv").open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 4*2*5)
            self.assertIn("0/10", (out/"summary/report.md").read_text(encoding="utf-8"))
            for name in classifiers(1):
                self.assertTrue((out/name/"model.joblib").exists())
                with np.load(out/name/"validation_predictions.npz") as d:
                    self.assertEqual(len(d["pred"]), 120)
            with patch(__package__+".run.evaluate", side_effect=AssertionError("unexpected refit")):
                execute(data, c4, out, jobs=1)
            (out/"DT/model.joblib").write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "modified outputs"):
                execute(data, c4, out, jobs=1)


if __name__ == "__main__":
    unittest.main()
