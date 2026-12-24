"""Synthetic checks for the fixed groups and their evaluation wiring."""

import argparse
from collections import Counter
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

from ..zhou_reproduction.data import Flows
from ..zhou_reproduction.features import BASELINE_COLUMNS
from ..zhou_reproduction.model import make_autoencoder, reconstruction_errors
from . import compare_availability, run as experiment


class FiveGroupChecks(unittest.TestCase):
    def test_features_partition_all_original_numeric_columns(self) -> None:
        groups = experiment.FEATURE_GROUPS
        self.assertEqual([len(cols) for cols in groups.values()], [20, 18, 5, 5, 31])
        self.assertEqual(Counter(col for cols in groups.values() for col in cols), Counter(BASELINE_COLUMNS))

    def test_iat_fusion_keeps_only_intervals_supported_by_packet_counts(self) -> None:
        raw = np.zeros((4, len(BASELINE_COLUMNS)), dtype=np.float32)
        raw[:, BASELINE_COLUMNS.index("Total Fwd Packets")] = [0, 2, 1, 3]
        raw[:, BASELINE_COLUMNS.index("Total Backward Packets")] = [1, 1, 2, 2]
        patterns = compare_availability.availability_patterns(raw)
        for mask, row in zip(patterns.values(), range(4)):
            np.testing.assert_array_equal(np.flatnonzero(mask), [row])

        scores = {name: np.full(4, .25) for name in experiment.FEATURE_GROUPS}
        scores["forward_iat"].fill(1.0)
        scores["backward_iat"].fill(.9)
        weights = dict(zip(experiment.FEATURE_GROUPS, (.1, .2, .3, .15, .25)))
        result = compare_availability.fusion_margins(scores, weights, patterns)
        fixed = result[experiment.METHOD]
        gated = result[compare_availability.AVAILABILITY_METHOD]
        common = .55 * .25
        expected_abnormal = [.25, (common + .3) / .85, (common + .15 * .9) / .7, common + .3 + .15 * .9]
        np.testing.assert_allclose(gated, 2 * np.array(expected_abnormal) - 1)
        self.assertEqual(gated[-1], fixed[-1])
        np.testing.assert_array_equal(gated > 0, [False, True, False, True])

    def test_budget_uses_normal_validation_only_with_independent_cutoffs(self) -> None:
        fixed, skip = experiment.METHOD, compare_availability.AVAILABILITY_METHOD
        labels = np.array(["BENIGN"] * 100 + ["Bot", "DDoS"])
        # The two high attack scores must not enter calibration. The largest two
        # Normal scores tie for the skip method, so it must spend less than 1%.
        scores = {fixed: np.r_[np.arange(100) / 100, 1., 1.],
                  skip: np.r_[np.arange(99) / 100 - .5, .48, 1., 1.]}
        normal = labels == "BENIGN"
        patterns = {(): np.ones(len(labels), dtype=bool)}
        thresholds = compare_availability.final_cutoffs(scores, normal, .01)
        self.assertEqual(thresholds, {fixed: .98, skip: .48})
        flags, details = compare_availability.evaluate_split(labels, scores, patterns, thresholds)
        self.assertEqual((flags[fixed][normal].sum(), flags[skip][normal].sum()), (1, 0))
        self.assertEqual(details["neither_iat"]["alerts"][skip]["false_positive"], 0)
        self.assertEqual(compare_availability.final_cutoffs(scores, normal, 0), {fixed: .99, skip: .48})
        self.assertEqual(compare_availability.final_cutoffs(scores, normal, None), {fixed: 0., skip: 0.})

    def test_saved_split_scaler_and_fusion_without_training(self) -> None:
        samples = np.array([0, .1, .2, .3, .05, .6, .1, .8, .02, .55, .15, .95], dtype=np.float32)
        labels = np.array(["BENIGN"] * 4 + ["BENIGN", "DDoS", "BENIGN", "Bot"] * 2)
        coords = np.column_stack((np.zeros(len(samples), dtype=np.uint32),
                                  np.arange(1, len(samples) + 1, dtype=np.uint32)))
        files = [{"file": "synthetic.csv", "file_id": 0, "sha256": "synthetic"}]
        width = len(BASELINE_COLUMNS)
        flows = Flows(np.repeat(samples[:, None], width, axis=1), labels, coords, files)
        # Keep the manifest out of file order to exercise exact row restoration.
        splits = {"train": [2, 0, 3, 1], "validation": [4, 7, 5, 6], "test": [11, 8, 9, 10]}

        def zero_model(values, _device, epochs, batch_size, learning_rate, seed):
            self.assertEqual((epochs, batch_size, learning_rate, seed), (10, 4, .001, 42))
            np.testing.assert_allclose(values[:, 0], 4 * samples[splits["train"]])
            model = make_autoencoder(values.shape[1])
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.zero_()
            return model.eval(), []

        def score_on_cpu(model, matrix, columns, _device, batch_size):
            return reconstruction_errors(model, matrix, columns, torch.device("cpu"), batch_size)

        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(StringIO()):
            root = Path(temporary)
            source = root / "zhou"
            source.mkdir()
            report = {
                "baseline_columns": list(BASELINE_COLUMNS), "csv_root": str(root),
                "minmax_scale": [4.] * width, "minmax_offset": [0.] * width,
                "training": {"seed": 42, "epochs": 10, "batch_size": 4, "learning_rate": .001},
                "source_files": files,
                "split_by_label": {name: dict(Counter(labels[rows].tolist())) for name, rows in splits.items()},
            }
            (source / "report.json").write_text(json.dumps(report), encoding="utf-8")
            np.savez_compressed(source / "split_manifest.npz", **{name: coords[rows] for name, rows in splits.items()})
            output = root / "five"
            args = argparse.Namespace(reference_run=source, csv_dir=None, output=output)
            with (patch.object(experiment, "read_flows", return_value=flows),
                  patch.object(experiment, "train_autoencoder", side_effect=zero_model) as train,
                  patch.object(experiment, "reconstruction_errors", side_effect=score_on_cpu),
                  patch.object(torch.cuda, "is_available", return_value=True),
                  patch.object(torch.cuda, "get_device_name", return_value="synthetic")):
                experiment.run(args)
            self.assertEqual([call.args[0].shape[1] for call in train.call_args_list], [20, 18, 5, 5, 31])
            with (output / "overall.csv").open(newline="") as stream:
                result, = csv.DictReader(stream)
            self.assertEqual(result["method"], experiment.METHOD)
            self.assertEqual((int(result["true_positive"]), int(result["false_positive"])), (2, 0))
            checkpoint = torch.load(output / "models.pt", map_location="cpu", weights_only=True)
            self.assertEqual(set(checkpoint["models"]), set(experiment.FEATURE_GROUPS))
            self.assertEqual(list(checkpoint["report"]["eq8_weights"].values()), [0.2] * 5)
            with np.load(output / "split_manifest.npz") as manifest:
                for name, rows in splits.items():
                    np.testing.assert_array_equal(manifest[name], coords[rows])

            originals = {path.name: path.read_bytes() for path in output.iterdir()}
            compare_args = argparse.Namespace(run_dir=output, csv_dir=None, output=None, device="cpu")
            with patch.object(compare_availability, "read_flows", return_value=flows):
                compare_availability.run(compare_args)
            comparison = output.with_name("five_iat_availability")
            with (comparison / "overall.csv").open(newline="") as stream:
                fixed, available = list(csv.DictReader(stream))
            self.assertEqual(fixed, result)
            self.assertEqual(available["method"], compare_availability.AVAILABILITY_METHOD)
            self.assertEqual(available["threshold"], "0.0")
            comparison_report = json.loads((comparison / "report.json").read_text(encoding="utf-8"))
            pattern = comparison_report["by_iat_availability"]["test"]["neither_iat"]
            self.assertEqual((pattern["normal_rows"], pattern["attack_rows"]), (2, 2))

            # With two Normal validation examples the budget allows no false
            # positives. The higher Normal test score must still be reported.
            compare_args.fpr_budget = .01
            with patch.object(compare_availability, "read_flows", return_value=flows):
                compare_availability.run(compare_args)
            calibrated = output.with_name("five_iat_availability_fpr01")
            report = json.loads((calibrated / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["calibration_normal_count"], 2)
            self.assertEqual(report["false_positive_budget"], .01)
            self.assertEqual(report["saved_group_youden_thresholds"],
                             comparison_report["saved_group_youden_thresholds"])
            with (calibrated / "overall.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 2)
            for row in rows:
                name = row["method"]
                self.assertEqual(report["validation_normal_alerts"][name], 0)
                self.assertEqual(float(row["validation_fpr"]), 0.)
                self.assertEqual(float(row["threshold"]), report["thresholds"][name])
                self.assertEqual(int(row["false_positive"]), 1)
                pattern = report["by_iat_availability"]["test"]["neither_iat"]
                for metric in ("true_positive", "false_positive"):
                    self.assertEqual(pattern["alerts"][name][metric], int(row[metric]))
            with self.assertRaises(FileExistsError):
                compare_availability.run(compare_args)
            compare_args.fpr_budget = 1
            with self.assertRaisesRegex(ValueError, "fpr-budget"):
                compare_availability.run(compare_args)
            self.assertEqual({path.name: path.read_bytes() for path in output.iterdir()}, originals)


if __name__ == "__main__":
    unittest.main()
