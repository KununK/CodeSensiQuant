from __future__ import annotations

import math
import unittest

import torch

from analyse.causal_calibration_selector.core import (
    DirectionalStats,
    allocate_by_utility,
    build_directional_hook,
    percentile_ranks,
    robust_rank_aggregate,
    teacher_kl_loss,
    utility_score,
)


class CausalCalibrationCoreTest(unittest.TestCase):
    def test_directional_gain_is_positive_toward_better_donor(self) -> None:
        base = torch.nn.Linear(2, 1, bias=False)
        donor = torch.nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            base.weight.copy_(torch.tensor([[1.0, 0.0]]))
            donor.weight.copy_(torch.tensor([[0.0, 1.0]]))
        stats = DirectionalStats()
        handle = base.register_forward_hook(build_directional_hook(donor, stats))
        x = torch.tensor([[1.0, 2.0]], requires_grad=True)
        output = base(x)
        loss = 0.5 * (output - 2.0).square().mean()
        loss.backward()
        handle.remove()
        self.assertEqual(stats.calls, 1)
        self.assertGreater(stats.summary()["predicted_kl_gain"], 0.0)

    def test_teacher_kl_is_zero_for_equal_logits(self) -> None:
        logits = torch.tensor([[[1.0, 0.0], [0.5, -0.5], [0.0, 1.0]]])
        mask = torch.ones((1, 3), dtype=torch.long)
        loss = teacher_kl_loss(logits, logits, mask, temperature=1.0)
        self.assertAlmostEqual(float(loss), 0.0, places=6)

    def test_directional_summary_reports_sample_stability(self) -> None:
        stats = DirectionalStats()
        stats.add(torch.tensor([-1.0]), torch.tensor([1.0]))
        stats.add(torch.tensor([-3.0]), torch.tensor([1.0]))
        summary = stats.summary()
        self.assertAlmostEqual(summary["predicted_kl_gain"], 2.0)
        self.assertGreater(summary["predicted_kl_gain_std"], 0.0)
        self.assertEqual(summary["predicted_kl_gain_positive_fraction"], 1.0)

    def test_directional_summary_rejects_non_finite_values(self) -> None:
        stats = DirectionalStats(calls=2, gain_values=[1.0, math.inf])
        with self.assertRaises(FloatingPointError):
            stats.summary()

    def test_directional_dot_uses_float64_accumulation(self) -> None:
        stats = DirectionalStats()
        stats.add(torch.tensor([1e20]), torch.tensor([1e20]))
        self.assertTrue(math.isfinite(stats.summary()["predicted_kl_gain"]))

    def test_directional_gain_recovers_backward_loss_scaling(self) -> None:
        reference = DirectionalStats()
        scaled = DirectionalStats()
        gradient = torch.tensor([-3.0, 2.0])
        delta = torch.tensor([4.0, 5.0])
        scale = 2**-16
        reference.add(gradient, delta)
        scaled.add(gradient * scale, delta, gradient_rescale=1.0 / scale)
        self.assertAlmostEqual(
            reference.summary()["predicted_kl_gain"],
            scaled.summary()["predicted_kl_gain"],
        )

    def test_directional_stats_merge_preserves_samples(self) -> None:
        aggregate = DirectionalStats(name="layers.0.test")
        first = DirectionalStats(name="layers.0.test")
        second = DirectionalStats(name="layers.0.test")
        first.add(torch.tensor([-1.0]), torch.tensor([2.0]))
        second.add(torch.tensor([-2.0]), torch.tensor([2.0]))
        aggregate.merge(first)
        aggregate.merge(second)
        summary = aggregate.summary()
        self.assertEqual(summary["calls"], 2)
        self.assertAlmostEqual(summary["predicted_kl_gain"], 3.0)

    def test_percentile_ranks_average_ties(self) -> None:
        self.assertEqual(percentile_ranks([1.0, 2.0, 2.0, 4.0]), [0.0, 0.5, 0.5, 1.0])

    def test_robust_rank_ignores_per_sample_gain_scale(self) -> None:
        aggregates, stability = robust_rank_aggregate(
            {
                "a": [3.0, 30.0, 0.003, 300000.0],
                "b": [2.0, 20.0, 0.002, 200000.0],
                "c": [1.0, 10.0, 0.001, 100000.0],
            }
        )
        self.assertEqual(aggregates["a"]["causal_rank_score"], 1.0)
        self.assertEqual(aggregates["b"]["causal_rank_score"], 0.5)
        self.assertEqual(aggregates["c"]["causal_rank_score"], 0.0)
        self.assertAlmostEqual(stability["spearman"], 1.0)

    def test_cost_normalized_allocation(self) -> None:
        rows = [
            {"layer": 0, "module": "a", "features": {"module_delta_bytes": 8}},
            {"layer": 0, "module": "b", "features": {"module_delta_bytes": 4}},
            {"layer": 0, "module": "c", "features": {"module_delta_bytes": 4}},
        ]
        gains = {(0, "a"): 8.0, (0, "b"): 6.0, (0, "c"): 2.0}
        scores = {
            key: utility_score(value, next(
                row["features"]["module_delta_bytes"]
                for row in rows
                if (row["layer"], row["module"]) == key
            ), 1.0)
            for key, value in gains.items()
        }
        selected, _ = allocate_by_utility(rows, scores, budget_bytes=8)
        self.assertEqual(selected, {(0, "b"), (0, "c")})


if __name__ == "__main__":
    unittest.main()

