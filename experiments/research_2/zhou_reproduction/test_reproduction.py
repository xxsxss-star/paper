"""Contract checks using synthetic rows and score arrays."""

import argparse
from contextlib import redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from .data import CSV_FILES, read_flows, scale_splits, split_rows
from .features import BASELINE_COLUMNS, METADATA_COLUMNS, POOLS
from .model import make_autoencoder, reconstruction_errors
from .run import feature_groups, run
from .scoring import OperatingPoint, abnormal_score, fuse, select_candidates, validation_point


SMALL_COUNTS = {
    "train": {"normal": 4, "attack": 0},
    "validation": {"normal": 4, "attack": 4},
    "test": {"normal": 6, "attack": 6},
}


def synthetic_csvs(root: Path):
    columns = [*METADATA_COLUMNS, *BASELINE_COLUMNS, "Fwd Header Length", "Label"]
    for filename in CSV_FILES:
        with (root / filename).open("w", encoding="latin-1", newline="") as out:
            writer = csv.writer(out)
            writer.writerow([" " + x for x in columns])
            numeric = list(range(1, 80))
            numeric[BASELINE_COLUMNS.index("Init_Win_bytes_forward")] = -1
            for label in ("BENIGN", "BENIGN", "BENIGN", "DDoS", "Web Attack \x96 XSS"):
                writer.writerow(["text"] * 4 + numeric + [900, label])
            bad = numeric.copy()
            bad[0] = "Infinity"
            writer.writerow(["text"] * 4 + bad + [900, "BENIGN"])


class ReproductionChecks(unittest.TestCase):
    def test_header_filter_split_and_minmax(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            synthetic_csvs(Path(tmp))
            flows = read_flows(Path(tmp))
        self.assertEqual(flows.values.shape, (40, 79))
        self.assertEqual(flows.values[0, BASELINE_COLUMNS.index("Init_Win_bytes_forward")], -1)
        self.assertEqual(flows.values[0, BASELINE_COLUMNS.index("Fwd Header Length")],
                         BASELINE_COLUMNS.index("Fwd Header Length") + 1)
        self.assertIn("Web Attack - XSS", flows.labels)
        self.assertEqual(sum(f["rows_dropped"] for f in flows.files), 8)
        self.assertEqual(flows.source_rows[0].tolist(), [0, 1])
        self.assertEqual(flows.source_rows[-1].tolist(), [7, 5])
        parts = split_rows(flows.labels, 42, SMALL_COUNTS)
        combined = np.concatenate(list(parts.values()))
        self.assertEqual(len(np.unique(combined)), 24)
        for name, subset in parts.items():
            self.assertEqual(int(flows.is_normal[subset].sum()), SMALL_COUNTS[name]["normal"])
            again = split_rows(flows.labels, 42, SMALL_COUNTS)
            np.testing.assert_array_equal(subset, again[name])

        scaler, transformed = scale_splits(np.array([[1], [3], [9], [5]], dtype=np.float32),
                                           {"train": np.array([0, 1]), "validation": np.array([2]),
                                            "test": np.array([3])})
        np.testing.assert_array_equal(scaler.data_max_, [3])
        np.testing.assert_array_equal(transformed["validation"], [[4]])

    def test_candidate_pools_and_assembly(self):
        self.assertEqual([len(p) for p in POOLS.values()], [55, 53])
        data = np.vstack([np.zeros(79), np.arange(79)])
        groups, ranks, _ = feature_groups(data)
        for direction in POOLS:
            self.assertEqual(groups[direction + "_20"], ranks[direction][:20])
            self.assertEqual(groups[direction + "_40"][:30], groups[direction + "_30"])
            self.assertEqual(set(ranks[direction]), set(POOLS[direction]))
        self.assertEqual(len(groups), 7)

        candidate_points = {
            name: OperatingPoint(0.8 if name != "forward_30" else 0.9, 1.0, 1.0, 0.2)
            for name in groups
        }
        selected, weights = select_candidates(groups, candidate_points, 1)
        self.assertEqual(selected, ["forward_30", "backward_20"])
        normal, abnormal = fuse({"forward_30": np.array([0.8]),
                                 "backward_20": np.array([0.2])}, weights)
        self.assertGreater(abnormal[0], normal[0])
        self.assertAlmostEqual(normal[0] + abnormal[0], (0.9 + 0.8) / (0.9 + 5 * 0.8))

    def test_roc_cutoff_distinguishes_adjacent_fp32_scores(self):
        low = np.float32(0.5)
        high = np.nextafter(low, np.float32(1.0))
        scores = np.array([low, low, high, high], dtype=np.float64)
        actual = np.array([False, False, True, True])
        point = validation_point(actual, scores)
        self.assertEqual(point.auc, 1.0)
        self.assertGreater(point.threshold, low)
        self.assertLess(point.threshold, high)
        np.testing.assert_array_equal(scores > point.threshold, actual)
        inert = validation_point(actual, np.ones(4))
        self.assertEqual((inert.threshold, inert.tpr, inert.fpr), (1., 0., 0.))

    def test_reference_distribution(self):
        reference = np.array([0.00, 0.10, 0.20, 0.22, 0.28, 0.34, 0.40])
        errors = np.array([0.05, 0.20, 0.21, 0.30, 0.50])
        np.testing.assert_allclose(abnormal_score(errors, reference, 0.20),
                                   [0.25, 0.50, 0.50, 0.75, 1.00])
        np.testing.assert_allclose(abnormal_score(errors, np.array([0.20]), 0.20),
                                   [0.00, 0.50, 1.00, 1.00, 1.00])

    def test_feed_forward_dimensions_and_column_order(self):
        model = make_autoencoder(20)
        self.assertEqual(model(torch.ones(2, 20)).shape, (2, 20))
        column_numbers = [2, 0]
        matrix = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.float32)
        errors = reconstruction_errors(torch.nn.Identity(), matrix, column_numbers, torch.device("cpu"), 2)
        np.testing.assert_array_equal(errors, np.zeros(3))

    def test_report_wiring_without_model_training(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            synthetic_csvs(root)
            args = argparse.Namespace(csv_dir=root, output=root / "report", check_only=False,
                                      seed=42, epochs=10, batch_size=2048, learning_rate=0.001,
                                      models_per_direction=1)
            patch_root = run.__module__
            with (patch(patch_root + ".TABLE1", SMALL_COUNTS),
                  patch(patch_root + ".split_rows", side_effect=lambda y, seed: split_rows(y, seed, SMALL_COUNTS)),
                  patch(patch_root + ".torch.cuda.is_available", return_value=True),
                  patch(patch_root + ".torch.cuda.get_device_name", return_value="test"),
                  patch(patch_root + ".train_autoencoder", return_value=(torch.nn.Identity(), [])) as train,
                  patch(patch_root + ".reconstruction_errors",
                        side_effect=lambda model, values, *_: np.linspace(0.1, 0.9, len(values)))):
                run(args)
            self.assertEqual(train.call_count, 7)
            report = json.loads((args.output / "report.json").read_text())
            self.assertEqual(len(report["models"]), 7)
            self.assertEqual(len(report["selected_in_order"]), 2)
            self.assertEqual(report["split_table1_counts"], SMALL_COUNTS)
            with (args.output / "overall.csv").open() as f:
                self.assertEqual({row["method"] for row in csv.DictReader(f)}, {"single_ae", "grouped_ae"})
            with np.load(args.output / "split_manifest.npz") as manifest:
                self.assertEqual(manifest["test"].shape, (12, 2))


if __name__ == "__main__":
    unittest.main()
