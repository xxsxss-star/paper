"""Regression checks for routed calibration, denominators, and validation grouping."""

import unittest

import numpy as np

from .data import validation_halves
from .run import calibrate, pipeline_known


class DosNormalReviewTests(unittest.TestCase):
    def test_only_true_normal_pass_stream_calibrates_the_budget(self):
        # The first 200 Normal rows and two known attacks pass as Normal.
        normal = np.r_[np.ones(201, dtype=bool), False, False]
        accepted = np.ones(len(normal), dtype=bool)
        predicted_normal = np.ones(len(normal), dtype=bool)
        predicted_normal[200] = False
        scores = {"a": np.r_[np.arange(200), 300, 400],
                  "b": np.r_[np.arange(198), 198, 198, 300, 400]}
        thresholds, metrics, primary = calibrate(scores, normal, accepted, predicted_normal)
        self.assertEqual(primary, 0.005)
        self.assertEqual(thresholds[primary], {"a": 198.0, "b": 198.0})
        self.assertEqual(metrics[primary]["a"]["validation_added_false_positives"], 1)
        self.assertEqual(metrics[primary]["b"]["validation_added_false_positives"], 0)
        self.assertEqual(metrics[primary]["a"]["validation_known_attack_realerts"], 2)
        self.assertAlmostEqual(metrics[primary]["a"]["normal_rejected_rate"], 1 / 201)
        self.assertAlmostEqual(metrics[primary]["a"]["normal_total_alert_rate"], 2 / 201)

    def test_known_retention_and_normal_alerts_use_distinct_denominators(self):
        normal = np.array([True, True, True, False, False])
        accepted = np.array([False, True, True, True, True])
        predicts_normal = np.array([True, False, True, True, False])
        result = pipeline_known(normal, accepted, predicts_normal, 1, 1)
        self.assertEqual(result["known_retention_rate"], 2 / 5)
        self.assertEqual(result["normal_rejected_rate"], 2 / 3)
        self.assertEqual(result["normal_total_alert_rate"], 1.0)

    def test_duplicate_shared_features_stay_in_one_validation_half(self):
        common = np.repeat(np.arange(32), 2)
        data = np.column_stack((common, np.arange(len(common)))).astype(np.float32)
        labels = np.repeat(np.arange(2), len(data) // 2)
        v1, v2 = validation_halves(data, labels, [0], 42)
        np.testing.assert_array_equal(v1[::2], v1[1::2])
        np.testing.assert_array_equal(v2, ~v1)
        self.assertEqual(int(v1.sum()), len(common) // 2)


if __name__ == "__main__":
    unittest.main()
