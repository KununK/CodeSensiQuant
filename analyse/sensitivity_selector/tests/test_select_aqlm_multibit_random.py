from __future__ import annotations

import unittest
import argparse
import json
import tempfile
from pathlib import Path

from analyse.sensitivity_selector.select_aqlm_baselines import resolve_target_bpws
from analyse.sensitivity_selector.select_aqlm_multibit_random import select_random_trit


class RandomMultibitSelectionTest(unittest.TestCase):
    def test_selection_is_deterministic_disjoint_and_within_budget(self) -> None:
        keys = {(layer, "self_attn.q_proj") for layer in range(12)}
        base1 = {key: 60 + key[0] for key in keys}
        base2 = {key: 100 + key[0] for key in keys}
        donor4 = {key: 170 + 2 * key[0] for key in keys}
        kwargs = {
            "keys": keys,
            "base_total": 1200,
            "base1_bytes": base1,
            "base2_bytes": base2,
            "donor4_bytes": donor4,
            "target_bytes": 1250,
            "high_count": 3,
            "seed": 7,
        }

        first = select_random_trit(**kwargs)
        second = select_random_trit(**kwargs)

        self.assertEqual(first, second)
        high, low, total = first
        self.assertEqual(len(high), 3)
        self.assertTrue(high.isdisjoint(low))
        self.assertLessEqual(total, kwargs["target_bytes"])
        expected = kwargs["base_total"]
        expected += sum(donor4[key] - base2[key] for key in high)
        expected += sum(base1[key] - base2[key] for key in low)
        self.assertEqual(total, expected)

    def test_seed_changes_random_assignment(self) -> None:
        keys = {(layer, "mlp.down_proj") for layer in range(20)}
        base1 = {key: 50 for key in keys}
        base2 = {key: 100 for key in keys}
        donor4 = {key: 200 for key in keys}
        common = {
            "keys": keys,
            "base_total": 2000,
            "base1_bytes": base1,
            "base2_bytes": base2,
            "donor4_bytes": donor4,
            "target_bytes": 2050,
            "high_count": 4,
        }

        high0, low0, _ = select_random_trit(**common, seed=0)
        high1, low1, _ = select_random_trit(**common, seed=1)

        self.assertNotEqual((high0, low0), (high1, low1))

    def test_baseline_targets_can_be_reused_from_selector_plan(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            plan = Path(directory) / "selector.json"
            plan.write_text(json.dumps({"targets": [3.42, 3.87]}), encoding="utf-8")
            args = argparse.Namespace(target_bpw=[3.42], target_plan=str(plan))
            self.assertEqual(resolve_target_bpws(args), [3.42, 3.87])


if __name__ == "__main__":
    unittest.main()
