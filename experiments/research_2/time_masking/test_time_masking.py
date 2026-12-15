"""Local contract checks. Synthetic rows and untrained weights only."""

import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch

from experiments.research_2.full_dataset_scoring.run import split_normal
from .data import COLUMNS, FEATURES, EXPECTED_CSV_NAMES, fit_scaling, read_flows, split_rows
from .evaluation import calibrate, evaluate
from .extract_csv import extract
from .model import TASKS, make_batch, network, row_errors
from .run import run


def fake_data(folder):
    # Repeated Normal feature vectors, a real zero IAT, a missing interval,
    # an invalid negative IAT, and both TCP-like and other attack labels.
    x = np.random.default_rng(21).integers(2, 400, (128, 22)).astype(float)
    x[0, 6] = 1
    x[1, 12] = -2
    x[2, 12:17] = 0
    df = pd.DataFrame(x, columns=COLUMNS)
    df["Label"] = ["BENIGN"] * 125 + ["DDoS", "DoS Hulk", "Bot"]
    df.columns = [" " + col for col in df.columns]
    path = folder / "test.zip"
    with ZipFile(path, "w") as out:
        for name in EXPECTED_CSV_NAMES:
            out.writestr("TrafficLabelling /" + name, df.to_csv(index=False))
    extract(path, folder / "csv")
    return folder / "csv"


class TimingChecks(unittest.TestCase):
    def test_split_uses_original_order_and_ignores_missing_times(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            x, y, _ = read_flows(fake_data(Path(tmp)))
        self.assertEqual(len(y), 8 * 128)
        self.assertTrue(np.isnan(x[0, 17:]).all())
        self.assertTrue(np.isnan(x[1, 12:17]).all())
        self.assertTrue((x[2, 12:17] == 0).all())
        split = split_rows(x, y, 42)
        train, validation, test = split_normal(x[y == "BENIGN", :12])
        order = np.random.default_rng(42).permutation(len(validation))
        np.testing.assert_array_equal(train, x[split.train, :12])
        np.testing.assert_array_equal(validation[order], x[np.r_[split.reference, split.calibration], :12])
        np.testing.assert_array_equal(test, x[split.test[:len(test)], :12])
        self.assertTrue((y[split.test[len(test):]] != "BENIGN").all())

    def test_available_inputs_and_targets(self):
        x = np.ones((4, 22), dtype=np.float32)
        x[[1, 3], 12:17] = np.nan
        x[[2, 3], 17:22] = np.nan
        for task, n_in, n_out, valid in [
            ("T1", 5, 5, [0]), ("T2", 12, 10, [0, 1, 2]),
            ("T3", 10, 12, [0, 1, 2]), ("T4", 11, 11, [0, 1, 2, 3]),
        ]:
            spec = TASKS[task]
            self.assertTrue(set(spec.inputs).isdisjoint(spec.targets))
            mask, a, b = make_batch(x, spec)
            self.assertEqual(np.flatnonzero(mask).tolist(), valid)
            self.assertEqual(a.shape, (len(valid), n_in))
            self.assertEqual(b.shape, (len(valid), n_out))
            self.assertTrue(torch.isfinite(a).all())
            torch.testing.assert_close(row_errors(torch.zeros_like(b), b), torch.ones(len(b)))

    def test_ignored_gradient(self):
        p = torch.tensor([[4., 100.]], requires_grad=True)
        error = row_errors(p, torch.tensor([[1., float("nan")]]))
        error.sum().backward()
        self.assertEqual(error.item(), 9)
        self.assertEqual(p.grad.tolist(), [[6., 0.]])

    def test_calibration_missing_rows_and_overlap(self):
        values = {"T1": np.array([1., 2., np.nan, 2., 2.]), "T2": np.arange(5.)}
        params = calibrate(values, .25)
        self.assertEqual(params["T1"]["validation_fpr"], 0.)
        labels = np.array(["BENIGN", "Bot", "Bot", "DoS Hulk", "DDoS"])
        test = {"T1": np.array([0., 4., np.nan, 0., 0.]), "T2": np.array([4., 0., 5., 5., 5.])}
        _, metrics, pairs = evaluate(labels, test, params)
        self.assertEqual(metrics.iloc[0].detection_without_dos_ddos, .5)
        self.assertEqual(metrics.iloc[0].attack_coverage, .75)
        bot = pairs[pairs.label == "Bot"].iloc[0]
        self.assertEqual((bot.left_only, bot.right_only, bot.common_right_only), (1, 1, 0))

    def test_files_and_baselines_without_training(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            csv = fake_data(root)
            x, y, _ = read_flows(csv)
            scale = fit_scaling(x[split_rows(x, y, 42).train])
            checkpoint = root / "existing.pt"
            torch.save({"features": FEATURES, "feature_mean": scale.mean[:12].tolist(),
                        "feature_scale": scale.scale[:12].tolist(),
                        "models": {k: network(*dims).state_dict() for k, dims in
                                   {"B": (12, 12), "C": (6, 2), "D": (6, 2)}.items()}}, checkpoint)
            args = argparse.Namespace(check_only=True, output=root / "out", csv_dir=csv,
                                      device="cpu", seed=42, with_baselines=False,
                                      baseline_checkpoint=checkpoint, epochs=10,
                                      batch_size=64, false_positive_budget=.01)
            run(args)
            self.assertFalse(args.output.exists())
            args.check_only = False
            def skip_training(rows, task, args, device):
                return network(len(task.inputs), len(task.targets)).eval(), {}
            with patch(run.__module__ + ".fit", side_effect=skip_training):
                run(args)
            info = json.loads((args.output / "report.json").read_text())
            self.assertEqual(len(info["calibration"]), 9)
            self.assertEqual(len(pd.read_csv(args.output / "overall.csv")), 9)
            self.assertTrue((args.output / "overlap.csv").is_file())
            state = torch.load(args.output / "time_models.pt", map_location="cpu", weights_only=True)
            self.assertTrue(set(TASKS) <= state["models"].keys())
            with self.assertRaises(FileExistsError):
                run(args)


if __name__ == "__main__":
    unittest.main()
