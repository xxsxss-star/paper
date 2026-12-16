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
from . import run as experiment


class FiveGroupChecks(unittest.TestCase):
    def test_features_partition_all_original_numeric_columns(self) -> None:
        groups = experiment.FEATURE_GROUPS
        self.assertEqual([len(cols) for cols in groups.values()], [20, 18, 5, 5, 31])
        self.assertEqual(Counter(col for cols in groups.values() for col in cols), Counter(BASELINE_COLUMNS))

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
            np.testing.assert_allclose(values[:, 0], 2 * samples[splits["train"]])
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
                "minmax_scale": [2.] * width, "minmax_offset": [0.] * width,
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


if __name__ == "__main__":
    unittest.main()
