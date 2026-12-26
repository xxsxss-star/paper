"""Fast E0 regression checks. No CSV download or GPU needed."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from .cli import check, make_splits, run_fold
from .processing import KNOWN, fit, split_groups, transform
from .source import (BEHAVIOR, EXTRA, FAMILIES, FEATURES, HEADER, INPUT_COLUMNS, LABELS,
                     Dataset, clean, fingerprints, normalize_label, scan)


def fixture():
    # Each known family has 40 distinct groups. Inject a conflict between two classes.
    families = FAMILIES + EXTRA
    family = np.repeat(np.arange(len(families)), 40)
    n = len(family)
    values = np.zeros((n, len(INPUT_COLUMNS)))
    values[:, 0] = np.arange(n)
    values[40] = values[0]
    subtypes = np.array([next(j for j, v in enumerate(LABELS.values())
                              if v[0] == families[i]) for i in family])
    return Dataset(values, family, fingerprints(values), fingerprints(values),
                   {}, np.zeros(n, dtype=int), np.arange(n)+1, subtypes,
                   {"files": [{"file": "test.csv"}]})


class TestE0(unittest.TestCase):
    def test_input_validation(self):
        self.assertEqual(len(set(FEATURES)), 68)
        self.assertEqual(len(INPUT_COLUMNS), 66)
        self.assertEqual(FEATURES[0], "Destination Port")
        self.assertEqual(FEATURES[-3:], ["Protocol_0", "Protocol_6", "Protocol_17"])
        self.assertEqual(set(range(1, 86)) - set(INPUT_COLUMNS),
                         {1, 2, 3, 4, 7, 37, 38, 39, 40, 62, 63, 64, 65, 66, 67, 68, 69, 71, 85})
        self.assertEqual(normalize_label(" Web Attack – Brute Force "), "Web Attack - Brute Force")
        self.assertEqual(LABELS["Web Attack - Brute Force"][0], "Web Attack")
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "input.csv"
            p.write_bytes((HEADER + "\n" + ","*84 + "\n" + ","*84 + "Web Attack – XSS\n").encode("cp1252"))
            info, _ = scan(p)
            self.assertEqual((info["rows"], info["empty"], info["encoding"]), (1, 1, "cp1252"))
            p.write_text(HEADER + "\n1,2,3\n")
            with self.assertRaisesRegex(ValueError, "85 columns"):
                scan(p)

    def test_cleaning(self):
        f = pd.DataFrame(np.zeros((3, 85)), columns=range(1, 86))
        f[6] = [6, 17, 99]
        f[8] = [0, -1, 200]
        f[21] = [np.inf, 40, 100]
        f[73] = [-1, 0, 2]
        x, stats = clean(f)
        self.assertEqual(stats[21]["missing_after"], 2)
        self.assertEqual(x[0, BEHAVIOR.index(8)], 0)
        self.assertTrue(np.isnan(x[1, BEHAVIOR.index(8)]) and np.isnan(x[0, BEHAVIOR.index(73)]))
        self.assertTrue(np.isnan(x[2, -1]))
        f[62] = 1
        with self.assertRaisesRegex(ValueError, "not identical"):
            clean(f)

    def test_port_and_derived_fields_participate_in_grouping_and_model(self):
        f = pd.DataFrame(np.zeros((8, 85)), columns=range(1, 86))
        f[6] = 6
        f[5] = "80"
        f.loc[1, 5] = "443"
        for i, col in enumerate([49, 60, 61, 70, 72], 2):
            f.loc[i, col] = 1
        f.loc[7, 3] = 9000  # Source Port stays excluded.
        x, _ = clean(f)
        hashes = fingerprints(x)
        self.assertEqual(len(set(hashes)), 7)
        self.assertEqual(hashes[0], hashes[7])
        z = transform(x, fit(x, np.arange(len(x))))
        self.assertEqual(len(np.unique(z, axis=0)), 7)
        self.assertEqual(np.flatnonzero(z[0] != z[1]).tolist(), [0])

    def test_port_range_and_invalid_duration(self):
        f = pd.DataFrame(np.zeros((5, 85)), columns=range(1, 86))
        f[5] = [0, 65535, 65536, -1, 2.5]
        f[6] = 17
        f[8] = [1, -2, 1, 1, 1]
        x, stats = clean(f)
        self.assertEqual(stats[5]["missing_after"], 3)
        np.testing.assert_array_equal(x[:2, 0], [0, 65535])
        for col in (21, 22, 43, 44):
            self.assertTrue(np.isnan(x[1, BEHAVIOR.index(col)]))

    def test_train_only(self):
        a = np.zeros((5, len(INPUT_COLUMNS)))
        a[:, 0] = [1, 3, np.nan, 500, 1000]
        a[:, 1] = np.nan
        a[:, -1] = [0, 6, 17, np.nan, 0]
        a[:, BEHAVIOR.index(50)] = [0, 1, np.nan, 1, 1]
        params = fit(a, np.arange(3))
        self.assertEqual(params["fields"][0]["fill"], 2)
        self.assertEqual(params["fields"][BEHAVIOR.index(50)]["fill"], 0)
        self.assertEqual(params["fields"][1]["kind"], "missing")
        a[3:, 0] = 1e9
        self.assertEqual(params, fit(a, np.arange(3)))
        x = transform(a, params)
        self.assertEqual(x.shape, (5, 68))
        self.assertTrue(np.isfinite(x).all())
        np.testing.assert_array_equal(x[:3, -3:], np.eye(3))
        self.assertFalse(x[3, -3:].any())
        np.testing.assert_array_equal(x[1:2], transform(a[1:2], params))

    def test_all_holdouts(self):
        ds = fixture()
        for label in FAMILIES[1:]:
            for seed in (42, 17, 2026):
                splits, classes, y, _ = make_splits(ds, label, seed)
                self.assertEqual(len(classes), 6)
                self.assertNotIn(label, classes)
                self.assertTrue((ds.family[splits["unknown_test"]] == FAMILIES.index(label)).all())
                self.assertTrue((y[splits["extra_test"]] == -1).all())
                seen = set()
                for name in KNOWN:
                    rows = splits[name]
                    self.assertEqual(set(y[rows]), set(range(6)))
                    groups = set(ds.groups[rows])
                    self.assertTrue(seen.isdisjoint(groups))
                    seen.update(groups)

    def test_large_group_and_conflict(self):
        g = np.r_[np.zeros(501), np.arange(1, 500), np.arange(500, 1500)]
        g[-1] = 0
        y = np.repeat([0, 1], 1000)
        p, stats = split_groups(g, y, 42)
        np.testing.assert_array_equal(p, split_groups(g, y, 42)[0])
        self.assertEqual(stats["conflicting_groups"], 1)
        self.assertTrue((p[g == 0] == 0).all())
        np.testing.assert_array_equal(np.bincount(p), [1400, 300, 300])

    def test_export_and_integrity(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            run_fold(fixture(), path, "DoS", 42, "test")
            check(path, "test:DoS:42")
            with np.load(path / "unknown_test.npz", allow_pickle=False) as data:
                self.assertEqual(data["X"].shape, (40, 68))
                self.assertTrue((data["y"] == -1).all())
                self.assertEqual(data["overlap_train"].shape, (40,))
                self.assertTrue(np.array_equal(data["overlap_train"], data["overlap_train_after"]))
            with np.load(path / "known_test.npz") as data:
                self.assertFalse(data["overlap_train"].any())
                self.assertFalse(data["overlap_validation_after"].any())
            report = json.loads((path / "split_manifest.json").read_text())
            self.assertEqual(report["feature_count"], 68)
            self.assertEqual(len(report["splits"]["train"]["missing_inputs"]), 66)
            self.assertEqual(report["splits"]["known_test"]["rows"], 36)
            (path / "train.npz").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                check(path, "test:DoS:42")
