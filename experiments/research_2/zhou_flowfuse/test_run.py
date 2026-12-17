"""CPU replay using the real fixed-group scorer and FlowFuse fit."""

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

from ..zhou_five_groups import compare_availability
from ..zhou_five_groups.run import FEATURE_GROUPS
from ..zhou_reproduction.data import Flows
from ..zhou_reproduction.features import BASELINE_COLUMNS
from ..zhou_reproduction.model import make_autoencoder, reconstruction_errors
from ..zhou_reproduction.scoring import abnormal_score
from . import run as experiment


class FlowFuseReplayTest(unittest.TestCase):
    def test_replays_fixed_baseline_and_scores_each_group_once_per_split(self) -> None:
        rng = np.random.default_rng(42)
        labels = np.array(["BENIGN"] * 48 + ["BENIGN"] * 8 + ["Bot"] * 8
                          + ["BENIGN"] * 10 + ["DDoS"] * 10)
        width = len(BASELINE_COLUMNS)
        values = rng.uniform(0, .3, size=(len(labels), width)).astype(np.float32)
        values[labels != "BENIGN"] += .5
        coordinates = np.column_stack((np.zeros(len(labels), dtype=np.uint32),
                                       np.arange(1, len(labels) + 1, dtype=np.uint32)))
        files = [{"file": "flows.csv", "file_id": 0, "sha256": "synthetic"}]
        flows = Flows(values, labels, coordinates, files)
        splits = {"train": np.arange(48)[::-1], "validation": np.arange(48, 64),
                  "test": np.arange(64, len(labels))[::-1]}
        report = {
            "dataset": "synthetic",
            "baseline_columns": list(BASELINE_COLUMNS),
            "minmax_scale": [1.] * width,
            "minmax_offset": [0.] * width,
            "training": {"batch_size": 8, "seed": 42},
            "eq8_weights": {name: .2 for name in FEATURE_GROUPS},
            "source_files": files,
            "split_by_label": {name: dict(Counter(labels[rows].tolist())) for name, rows in splits.items()},
            "models": {},
        }
        models, references, train_mse = {}, {}, []
        for name, features in FEATURE_GROUPS.items():
            model = make_autoencoder(len(features))
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.zero_()
            columns = [BASELINE_COLUMNS.index(column) for column in features]
            errors = reconstruction_errors(model, values[splits["train"]], columns, torch.device("cpu"), 8)
            train_mse.append(errors)
            references[name] = torch.from_numpy(np.sort(errors))
            models[name] = model.state_dict()
            report["models"][name] = {"features": list(features), "validation": {"threshold": .03}}

        with tempfile.TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            root = Path(directory)
            source = root / "five"
            source.mkdir()
            report["csv_root"] = str(root)
            torch.save({"models": models, "sorted_normal_training_errors": references, "report": report},
                       source / "models.pt")
            np.savez(source / "split_manifest.npz", **{name: coordinates[rows] for name, rows in splits.items()})
            original_files = {path.name: path.read_bytes() for path in source.iterdir()}
            output = root / "flowfuse"
            args = argparse.Namespace(run_dir=source, output=output, device="cpu", csv_dir=None,
                                      seed=None, epochs=1, batch_size=8, learning_rate=.001,
                                      ensemble_size=2, compare_inputs=True)
            with (patch.object(experiment, "read_flows", return_value=flows),
                  patch.object(experiment, "reconstruction_errors", wraps=reconstruction_errors) as reconstruct,
                  patch.object(experiment, "fit_flowfuse", wraps=experiment.fit_flowfuse) as fit):
                experiment.run(args)

            expected_calls = [(len(rows), len(features)) for rows in splits.values()
                              for features in FEATURE_GROUPS.values()]
            self.assertEqual([(len(call.args[1]), len(call.args[2])) for call in reconstruct.call_args_list],
                             expected_calls)
            bounded_fit, raw_fit = fit.call_args_list
            self.assertEqual(raw_fit.kwargs, bounded_fit.kwargs)
            np.testing.assert_array_equal(raw_fit.args[0], np.column_stack(train_mse))
            expected_bounded = [abnormal_score(errors, np.sort(errors), .03) for errors in train_mse]
            np.testing.assert_array_equal(bounded_fit.args[0], np.column_stack(expected_bounded))

            legacy_output = root / "legacy"
            with patch.object(compare_availability, "read_flows", return_value=flows):
                compare_availability.run(argparse.Namespace(run_dir=source, csv_dir=None,
                                                            output=legacy_output, device="cpu"))
            with (legacy_output / "overall.csv").open(newline="") as stream:
                legacy_fixed = next(csv.DictReader(stream))
            with (output / "overall.csv").open(newline="") as stream:
                fixed, fused, raw = csv.DictReader(stream)
            self.assertEqual(fixed, legacy_fixed)
            self.assertEqual(fused["method"], experiment.FLOWFUSE_METHOD)
            self.assertEqual(raw["method"], experiment.RAW_FLOWFUSE_METHOD)
            saved = torch.load(output / "models.pt", weights_only=True)
            self.assertEqual(len(saved["flowfuse"]["members"]), 2)
            self.assertEqual(len(saved["flowfuse_raw_errors"]["members"]), 2)
            output_report = json.loads((output / "report.json").read_text())
            self.assertEqual(float(fused["threshold"]), output_report["flowfuse_validation_point"]["threshold"])
            self.assertEqual(float(raw["threshold"]),
                             output_report["flowfuse_raw_errors_validation_point"]["threshold"])
            self.assertAlmostEqual(output_report["delta_raw_vs_bounded"]["roc_auc"],
                                   float(raw["roc_auc"]) - float(fused["roc_auc"]))

            bounded_output = root / "bounded_only"
            bounded_args = argparse.Namespace(**{**vars(args), "output": bounded_output, "compare_inputs": False})
            with patch.object(experiment, "read_flows", return_value=flows):
                experiment.run(bounded_args)
            with (bounded_output / "overall.csv").open(newline="") as stream:
                self.assertEqual(list(csv.DictReader(stream)), [fixed, fused])
            self.assertEqual({path.name: path.read_bytes() for path in source.iterdir()}, original_files)


if __name__ == "__main__":
    unittest.main()
