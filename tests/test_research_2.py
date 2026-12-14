import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from experiments.research_2.review import (
    BACKWARD_TARGETS,
    FORWARD,
    comparison_scores,
    fit_reconstruction,
    squared_errors,
    threshold_at_budget,
)
from experiments.research_2.run import summarize


class ResearchTwoTests(unittest.TestCase):
    def test_four_feature_loss_updates_only_selected_output_rows(self):
        values = np.ones((2, 12), dtype=np.float32)
        columns = (0, 1, 6, 7)
        initial = {}

        class InspectingAdam(torch.optim.Adam):
            def __init__(self, params, **kwargs):
                parameters = list(params)
                initial["output_bias"] = parameters[-1].detach().clone()
                super().__init__(parameters, **kwargs)

        with patch("experiments.research_2.review.torch.optim.Adam", InspectingAdam):
            model = fit_reconstruction(
                values, slice(None), slice(None), torch.device("cpu"),
                epochs=1, batch_size=2, seed=42, loss_columns=columns,
            )

        output_bias = model[-1].bias.detach()
        other = sorted(set(range(12)) - set(columns))
        torch.testing.assert_close(output_bias[other], initial["output_bias"][other], rtol=0, atol=0)
        self.assertTrue(torch.all(output_bias[list(columns)] != initial["output_bias"][list(columns)]))

    def test_masked_reverse_predictor_receives_only_forward_values(self):
        class ForwardOnly(nn.Module):
            def forward(self, values):
                if values.shape[1] != 6 or torch.any(values != 1):
                    raise AssertionError("Reverse features reached the predictor.")
                return values[:, :2]

        values = np.ones((2, 12), dtype=np.float32)
        values[1, BACKWARD_TARGETS] = 4
        errors = squared_errors(
            ForwardOnly(), values, FORWARD, BACKWARD_TARGETS, torch.device("cpu"), 1
        )
        np.testing.assert_array_equal(errors, [[0, 0], [9, 9]])

    def test_directional_fusion_uses_normalized_maximum(self):
        raw = {
            "B_forward": np.array([2.0, 0.0]),
            "B_backward": np.array([0.0, 8.0]),
            "C": np.array([5.0, 0.0]),
            "D": np.array([0.0, 4.0]),
        }
        scores = comparison_scores(raw, {"B_forward": 1, "B_backward": 2, "C": 5, "D": 2})
        np.testing.assert_array_equal(scores["E"], [1, 2])
        np.testing.assert_array_equal(scores["B"], [2, 4])

    def test_calibration_ties_do_not_exceed_the_budget(self):
        scores = np.array([0.0, 1.0, 1.0, 1.0])
        threshold = threshold_at_budget(scores, 0.25)
        self.assertEqual(threshold, 1.0)
        self.assertEqual(np.count_nonzero(scores > threshold), 0)
        self.assertEqual(threshold_at_budget(np.arange(4), 0.25), 2.0)

    def test_attack_alert_and_unknown_rejection_have_different_denominators(self):
        result = summarize(
            "E", np.array([False, False]), np.array([False, True]), np.array([True, False]),
            np.array([True, True, False]), np.array([True, True, False]),
            np.array([True, True, False, False]), np.array([True, True, False, True]),
        )
        self.assertEqual(result["unknown_recovery_rate"], 0.5)
        self.assertEqual(result["overall_unknown_rejection_rate"], 0.5)
        self.assertEqual(result["overall_unknown_attack_alert_rate"], 0.75)
        self.assertEqual(result["extra_normal_alert_rate_in_review"], 0.5)
