from __future__ import annotations

import argparse
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from analyse.sensitivity_selector import select_aqlm_baselines as baseline


class RandomTrialLabelTests(unittest.TestCase):
    def build(self, directory: str, trial_labels: bool, digits: int = 4, targets=None):
        args = argparse.Namespace(
            base_dir="base", donor_dir="donor", tokenizer_dir="", target_bpw=targets or [8.5, 8.8], target_plan="",
            strategy=["random_modules"], random_seed=[1, 2, 3], seed=0, random_trial_labels=trial_labels,
            experiment_tag="batch-test", target_decimals=digits, profile_name="random_test", run_prefix="random-batch-test",
            output_plan=str(Path(directory) / "plan.json"), output_profile=str(Path(directory) / "profile.sh"),
        )
        low = {(layer, module): 100 for layer in range(4) for module in baseline.ALL_LINEAR}
        high = dict.fromkeys(low, 200)
        with patch.object(baseline, "local_weight_bytes", return_value=10000), \
             patch.object(baseline, "infer_params", return_value=10000), \
             patch.object(baseline, "safetensors_layer_module_bytes", side_effect=[low, high]), \
             patch.object(baseline, "safetensors_layer_bytes", side_effect=[dict.fromkeys(range(4), 700),
                                                                          dict.fromkeys(range(4), 1400)]):
            return args, baseline.make_baseline_items(args)

    def test_display_trials_retain_actual_seeds_and_repeat_exactly(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, plan = self.build(tmp, True)
            self.assertEqual(plan, self.build(tmp, True)[1])
            self.assertEqual(plan["random_seeds"], [1, 2, 3])
            for budget_index in range(2):
                for trial in range(3):
                    item = plan["selected"][budget_index * 3 + trial]
                    self.assertEqual(item["random_trial"], trial)
                    self.assertEqual(item["random_seed"], trial + 1)
                    self.assertEqual(item["rng_seed"], f"{trial + 1}:{item['target_bpw']:.6f}")
                    self.assertIn(f"trial{trial}-seed{trial + 1}", item["name"])
            baseline.write_profile(plan, args)
            profile = Path(args.output_profile).read_text()
            self.assertIn("# Experiment batch: batch-test", profile)
            self.assertIn("# random_trial=0 actual_seed=1 rng_seed=1:8.500000", profile)
            self.assertNotIn("baseline-random-modules-seed0", profile)
            names = [line.split("|")[0] for line in profile.splitlines() if "|mixed-aqlm:" in line]
            self.assertEqual(len(names), 6)
            self.assertEqual(len(set(names)), 6)

    def test_default_names_and_bitmaps_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, old_style = self.build(tmp, False)
            _, new_style = self.build(tmp, True)
            for old, new in zip(old_style["selected"], new_style["selected"]):
                self.assertEqual(old["name"], f"baseline-random-modules-seed{old['random_seed']}")
                self.assertEqual(old["model"], new["model"])
                self.assertEqual(old["bpw"], new["bpw"])

    def test_two_decimal_labels_do_not_round_budget_or_actual_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, plan = self.build(tmp, True, digits=2)
            baseline.write_profile(plan, args)
            profile = Path(args.output_profile).read_text()
            self.assertIn('-target8.50-', profile)
            self.assertNotIn('-target8.5000-', profile)
            self.assertIn('target_bpw=8.50 estimated_bpw=', profile)
            old = self.build(tmp, True, digits=4)[1]
            self.assertEqual([x['model'] for x in plan['selected']], [x['model'] for x in old['selected']])
            self.assertEqual([x['bpw'] for x in plan['selected']], [x['bpw'] for x in old['selected']])
            with self.assertRaisesRegex(ValueError, 'collide'):
                self.build(tmp, True, digits=2, targets=[8.501, 8.502])


if __name__ == "__main__":
    unittest.main()
