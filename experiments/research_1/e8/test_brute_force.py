"""End-to-end tests with small, isolated E0 and E8 fixtures."""
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from ..e0 import source, test_e0
from ..e1.storage import read, write, inventory
from ..e8_a import brute_force as diag
from . import fold, run, test_e8


class BruteForce(unittest.TestCase):
    def test_real_e0_and_training(self):
        ds = test_e0.fixture()
        ds.audit["files"] = [{"file": f"{i}.csv"} for i in range(8)]
        idx = np.flatnonzero(ds.family == source.FAMILIES.index(diag.FAMILY))
        ds.subtype[idx[25:]] = list(source.LABELS).index("SSH-Patator")
        sizes = np.bincount(ds.subtype, minlength=len(source.LABELS))
        labels = {k: (v[0], int(n)) for (k, v), n in zip(source.LABELS.items(), sizes)}
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
                patch.object(fold, "LABELS", labels), patch.object(run.training, "EPOCHS", 1):
            data, out, summary = [Path(tmp)/n for n in ("data", "e8", "e8_a")]
            test_e0.run_fold(ds, data, diag.FAMILY, 42, "test")
            with self.assertRaises(ValueError):
                fold.PortFold(data)
            obj = fold.HoldoutFold(data, 42, diag.FAMILY)
            self.assertEqual(obj.classes, ("Normal", "DoS", "DDoS", "PortScan", "Web Attack", "Bot"))
            run.execute(obj, out, test_e8.CPU)
            self.assertNotIn("extra_test", obj.ids)
            diag.execute(out, summary)
            self.assertIn("Brute Force / 42", (out/"summary/report.md").read_text())
            rows = test_e8.csv_rows(out/"summary/subtypes.csv")
            self.assertEqual({r["subtype"]: int(r["n"]) for r in rows},
                             {"FTP-Patator": 25, "SSH-Patator": 15})
            with self.assertRaises(ValueError):
                diag.execute(out, summary, 17)

    def test_full_grid_and_replay(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
                patch.object(run.training, "train", side_effect=test_e8.identity) as train:
            root = Path(tmp)
            data = test_e8.fixture(root)
            out, result = root/"out", root/"diag"
            labels = {k: v for k, v in test_e8.LABELS.items() if k not in ("PortScan", diag.FAMILY)}
            labels.update({"PortScan": ("PortScan", 60), "FTP-Patator": (diag.FAMILY, 12),
                           "SSH-Patator": (diag.FAMILY, 8)})
            classes = [c for c in source.FAMILIES if c != diag.FAMILY]
            m = read(data/"split_manifest.json")
            m["holdout"] = diag.FAMILY
            for name in ("train", "validation", "known_test", "unknown_test"):
                path = data/(name+".npz")
                with np.load(path) as z:
                    batch = dict(z)
                if name == "unknown_test":
                    m["splits"][name]["families"] = {diag.FAMILY: 20}
                    batch["subtype_id"] = np.repeat([list(labels).index(n) for n in diag.LABELS], [12, 8])
                    batch["X"][:10, :6] = np.eye(6)[0]
                else:
                    m["splits"][name]["families"] = {c: 20 for c in classes}
                    batch["subtype_id"] = np.array([list(labels).index(c) for c in classes])[batch["y"]]
                np.savez(path, **batch)
            write(data/"label_mapping.json", dict(holdout=diag.FAMILY, known=classes, unknown=-1,
                                                  extra=source.EXTRA, subtypes=list(labels)))
            write(data/"split_manifest.json", m)
            write(data/"complete.json", dict(key="tiny:Brute Force:42", sha256=inventory(data)))
            with patch.object(fold, "LABELS", labels):
                for _ in range(2):
                    run.execute(fold.HoldoutFold(data, 42, diag.FAMILY), out, test_e8.CPU)
                    diag.execute(out, result)
            train.assert_called_once()
            self.assertEqual(len(test_e8.csv_rows(out/"summary/subtypes.csv")), 58)
            self.assertEqual(len(test_e8.csv_rows(result/"crossings.csv")), 60)
            rows = test_e8.csv_rows(result/"transitions.csv")
            self.assertEqual(len(rows), 90)
            for row in rows:
                self.assertEqual(int(row["threshold_first_delta"])+int(row["score_second_delta"]),
                                 int(row["net_pass"]))

    def test_larger_not_crossing(self):
        d = dict(all=np.array([.1, .2, .4]), local=np.array([.15, .4, .5]))
        row = dict(base_radius=.2, target_radius=.4, score_first_delta=-1, score_second_delta=-1)
        counts = diag.crossing(d, np.ones(3, bool), row)
        self.assertEqual([counts[k] for k in ("larger", "base_cross", "base_larger_no_cross",
                          "base_larger_still_pass", "base_larger_still_reject")], [3, 1, 2, 1, 1])
