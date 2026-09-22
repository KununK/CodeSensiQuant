from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyse.ranking_analysis.collect_activation_fisher import (  # noqa: E402
    build_hook,
    causal_lm_sum_loss,
    combine_rows,
    dequantized_weight,
)
from analyse.ranking_analysis.proxy_metrics import (  # noqa: E402
    ModuleMoments,
    derived_damage_metrics,
    proxy_error_sums,
)


class FakeQuantLinear(torch.nn.Module):
    def __init__(self, weight_in_out: torch.Tensor) -> None:
        super().__init__()
        self.weight_in_out = weight_in_out
        self.in_features, self.out_features = weight_in_out.shape

    def dequantize_weight(self) -> torch.Tensor:
        return self.weight_in_out


class ProxySensitivityTest(unittest.TestCase):
    def test_forward_hook_collects_backward_gradient(self) -> None:
        moments = ModuleMoments()
        linear = torch.nn.Linear(3, 2, bias=False)
        handle = linear.register_forward_hook(build_hook(moments, collect_fisher=True))
        inputs = torch.randn(4, 3, requires_grad=True)
        linear(inputs).square().sum().backward()
        handle.remove()
        self.assertEqual(moments.calls, 1)
        self.assertEqual(moments.gradient_calls, 1)
        self.assertEqual(moments.input_tokens, 4)
        self.assertEqual(moments.gradient_tokens, 4)

    def test_moments(self) -> None:
        moments = ModuleMoments()
        moments.update_input(torch.tensor([[[1.0, -2.0], [3.0, 4.0]]]))
        moments.update_gradient(torch.tensor([[[2.0, 1.0], [0.0, 3.0]]]))
        self.assertTrue(torch.allclose(moments.input_abs_mean(), torch.tensor([2.0, 3.0], dtype=torch.float64)))
        self.assertTrue(torch.allclose(moments.input_square_mean(), torch.tensor([5.0, 10.0], dtype=torch.float64)))
        self.assertTrue(torch.allclose(moments.gradient_square_mean(), torch.tensor([2.0, 5.0], dtype=torch.float64)))

    def test_proxy_error_matches_manual_formula(self) -> None:
        source = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        quantized = torch.tensor([[0.0, 2.0], [3.0, 2.0]])
        moments = ModuleMoments()
        moments.update_input(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
        moments.update_gradient(torch.tensor([[2.0, 1.0], [0.0, 3.0]]))
        result = proxy_error_sums(source, quantized, moments, include_fisher=True, chunk_rows=1)

        input_abs_square = moments.input_abs_mean().float().square()
        input_square = moments.input_square_mean().float()
        gradient_square = moments.gradient_square_mean().float()
        error_square = (source - quantized).square()
        self.assertAlmostEqual(
            result["activation_error_sum"],
            float((error_square * input_abs_square.unsqueeze(0)).sum()),
        )
        self.assertAlmostEqual(
            result["fisher_error_sum"],
            float((error_square * gradient_square.unsqueeze(1) * input_square.unsqueeze(0)).sum()),
        )

    def test_dequantized_weight_transposes_in_out_layout(self) -> None:
        source = torch.empty(3, 2)
        packed = FakeQuantLinear(torch.arange(6.0).reshape(2, 3))
        result = dequantized_weight(packed, source)
        self.assertEqual(tuple(result.shape), (3, 2))
        self.assertTrue(torch.equal(result, packed.weight_in_out.T))

    def test_dequantized_weight_transposes_square_gptq_weight(self) -> None:
        source = torch.empty(2, 2)
        packed = FakeQuantLinear(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
        result = dequantized_weight(packed, source)
        self.assertTrue(torch.equal(result, torch.tensor([[1.0, 3.0], [2.0, 4.0]])))

    def test_derived_damage_metrics(self) -> None:
        result = derived_damage_metrics(
            {"activation_error_sum": 8.0},
            {"activation_error_sum": 2.0},
            prefix="activation",
            denominator=12.0,
        )
        self.assertAlmostEqual(result["relative_activation_degradation_damage"], 0.5)
        self.assertAlmostEqual(result["activation_damage_fraction_of_int2_error"], 0.75)

    def test_combined_rows_rank_by_gain_per_parameter(self) -> None:
        moments = ModuleMoments()
        moments.update_input(torch.ones(1, 2))
        moments.update_gradient(torch.ones(1, 2))
        int2 = {
            (0, "a"): {
                "activation_error_sum": 10.0,
                "activation_source_sum": 20.0,
                "fisher_error_sum": 5.0,
                "fisher_source_sum": 10.0,
            },
            (0, "b"): {
                "activation_error_sum": 16.0,
                "activation_source_sum": 20.0,
                "fisher_error_sum": 8.0,
                "fisher_source_sum": 10.0,
            },
        }
        int4 = {
            (0, "a"): {"activation_error_sum": 2.0, "fisher_error_sum": 1.0},
            (0, "b"): {"activation_error_sum": 4.0, "fisher_error_sum": 2.0},
        }
        rows, layer_rows = combine_rows(
            int2,
            int4,
            {(0, "a"): moments, (0, "b"): moments},
            {(0, "a"): 1_000_000, (0, "b"): 3_000_000},
            layers=[0],
            modules=["a", "b"],
            include_fisher=True,
        )
        by_module = {row["module"]: row for row in rows}
        self.assertEqual(by_module["a"]["activation_rank"], 1.0)
        self.assertEqual(by_module["b"]["activation_rank"], 2.0)
        self.assertAlmostEqual(
            layer_rows[0]["activation_degradation_damage_per_million_parameters"],
            5.0,
        )

    def test_causal_loss_predicts_next_token(self) -> None:
        logits = torch.full((1, 3, 5), -10.0)
        input_ids = torch.tensor([[1, 2, 3]])
        logits[0, 0, 2] = 10.0
        logits[0, 1, 3] = 10.0
        loss, tokens = causal_lm_sum_loss(logits, input_ids)
        self.assertEqual(tokens, 2)
        self.assertLess(float(loss), 1e-6)


if __name__ == "__main__":
    unittest.main()
