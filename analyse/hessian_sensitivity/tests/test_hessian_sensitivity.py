from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyse.hessian_sensitivity.compare_with_code import (  # noqa: E402
    load_code_results,
    write_outputs,
)
from analyse.hessian_sensitivity.metrics import (  # noqa: E402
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

    def test_accumulator_computes_relative_upgrade_gain(self) -> None:
        source = torch.tensor([[1.0, 2.0]])
        int2 = torch.tensor([[0.0, 0.0]])
        int4 = torch.tensor([[1.0, 1.0]])
        accumulator = HessianErrorAccumulator()
        accumulator.update(source, int2, int4, tokens=1)
        result = accumulator.as_dict()

        self.assertAlmostEqual(result["int2_hessian_mse"], 2.5)
        self.assertAlmostEqual(result["int4_hessian_mse"], 0.5)
        self.assertAlmostEqual(result["relative_hessian_upgrade_gain"], 0.8)
        self.assertAlmostEqual(result["hessian_error_recovery_fraction"], 0.8)

    def test_rank_correlations_and_ties(self) -> None:
        self.assertEqual(average_ranks([3.0, 1.0, 1.0], descending=True), [1.0, 2.5, 2.5])
        self.assertAlmostEqual(spearman_correlation([1, 2, 3], [2, 4, 6]), 1.0)
        self.assertAlmostEqual(kendall_tau_b([1, 2, 3], [6, 4, 2]), -1.0)
        self.assertTrue(math.isnan(spearman_correlation([1, 1], [2, 3])))

    def test_parse_code_restore_table(self) -> None:
        report = """# report
## Restore: All Layers
| Rank | Layer | BPW | Weighted Total | Delta vs base | a | b | c | d | HumanEval | x | HumanEval+ | y |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 3.6 | 12.50(41/328) | +4.57 | 0 | 0 | 0 | 0 | 13.41(22/164) | 0 | 11.59(19/164) | 0 |
| 2 | 0 | 3.6 | 10.00(40/328) | +2.00 | 0 | 0 | 0 | 0 | 11.00(18/164) | 0 | 9.00(15/164) | 0 |
## Degrade: All Layers
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.md"
            path.write_text(report, encoding="utf-8")
            parsed = load_code_results(path)
        self.assertEqual(set(parsed), {0, 1})
        self.assertEqual(parsed[1]["delta_vs_base"], 4.57)
        self.assertEqual(parsed[0]["humaneval_plus"], 9.0)

    def test_write_comparison_outputs(self) -> None:
        hessian = {
            layer: {
                "relative_hessian_upgrade_gain": float(4 - layer),
                "int2_relative_hessian_error": 0.5,
                "int4_relative_hessian_error": 0.2,
                "hessian_error_recovery_fraction": 0.6,
            }
            for layer in range(4)
        }
        code = {
            layer: {
                "reported_rank": layer + 1,
                "delta_vs_base": float(4 - layer),
                "weighted_total": 10.0,
                "humaneval": 11.0,
                "humaneval_plus": 9.0,
            }
            for layer in range(4)
        }
        metadata = {
            "calibration": {"num_samples_used": 2, "tokens_per_sample": 16}
        }
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            rows, summary = write_outputs(output, hessian, code, metadata)
            self.assertEqual(len(rows), 4)
            self.assertAlmostEqual(summary["spearman"], 1.0)
            self.assertTrue((output / "hessian_vs_code_layer_sensitivity.csv").is_file())
            self.assertTrue((output / "hessian_vs_code_layer_sensitivity.md").is_file())


if __name__ == "__main__":
    unittest.main()
