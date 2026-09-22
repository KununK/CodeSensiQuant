from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyse.ranking_analysis.ranking_metrics import (  # noqa: E402
    HessianErrorAccumulator,
    average_ranks,
    kendall_tau_b,
    spearman_correlation,
)


class HessianSensitivityTest(unittest.TestCase):
    def test_output_error_equals_full_hessian_quadratic(self) -> None:
        torch.manual_seed(0)
        weight = torch.randn(5, 4)
        quantized = weight + 0.1 * torch.randn(5, 4)
        activations = torch.randn(7, 4)
        delta = weight - quantized

        output_error = (activations @ delta.T).square().sum()
        hessian = activations.T @ activations
        quadratic = torch.trace(delta @ hessian @ delta.T)

        self.assertTrue(torch.allclose(output_error, quadratic, atol=1e-5, rtol=1e-5))

    def test_accumulator_computes_relative_degradation_damage(self) -> None:
        source = torch.tensor([[1.0, 2.0]])
        int2 = torch.tensor([[0.0, 0.0]])
        int4 = torch.tensor([[1.0, 1.0]])
        accumulator = HessianErrorAccumulator()
        accumulator.update(source, int2, int4, tokens=1)
        result = accumulator.as_dict()

        self.assertAlmostEqual(result["int2_hessian_mse"], 2.5)
        self.assertAlmostEqual(result["int4_hessian_mse"], 0.5)
        self.assertAlmostEqual(result["relative_hessian_degradation_damage"], 0.8)
        self.assertAlmostEqual(result["hessian_damage_fraction_of_int2_error"], 0.8)

    def test_rank_correlations_and_ties(self) -> None:
        self.assertEqual(average_ranks([3.0, 1.0, 1.0], descending=True), [1.0, 2.5, 2.5])
        self.assertAlmostEqual(spearman_correlation([1, 2, 3], [2, 4, 6]), 1.0)
        self.assertAlmostEqual(kendall_tau_b([1, 2, 3], [6, 4, 2]), -1.0)
        self.assertTrue(math.isnan(spearman_correlation([1, 1], [2, 3])))

if __name__ == "__main__":
    unittest.main()
