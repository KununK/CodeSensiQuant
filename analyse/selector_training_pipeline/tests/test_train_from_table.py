from __future__ import annotations

import copy
import subprocess
import unittest
from pathlib import Path

from analyse.selector_training_pipeline.tests.test_learning import fixture
from analyse.selector_training_pipeline.train_from_table import prepare_features, profile_text


class TableTrainingTests(unittest.TestCase):
    def setUp(self):
        self.catalog, self.rows, _ = fixture()
        base_bpw = self.catalog.base_bytes * 8 / self.catalog.params
        for row in self.rows:
            row["features"].update(base_bpw=base_bpw, target_budget_bpw=row["target_bpw"] - base_bpw,
                                   target_bpw=row["target_bpw"], is_core=True, calib_calls=32.0,
                                   calib_delta_rel_mse=0.3)

    def test_feature_selection_matches_llama_policy_and_preserves_source(self):
        before = copy.deepcopy(self.rows)
        names = prepare_features(self.rows, self.catalog)
        self.assertNotIn("is_core", names)
        self.assertNotIn("calib_calls", names)
        self.assertNotIn("baseline_selected_rate", names)
        self.assertIn("calib_delta_rel_mse", names)
        self.assertIn("target_budget_bpw", names)
        self.assertEqual(self.rows, before)

    def test_missing_duplicate_stale_and_mapped_inputs_rejected(self):
        with self.assertRaises(ValueError):
            prepare_features([], self.catalog)
        with self.assertRaises(ValueError):
            prepare_features(self.rows[1:], self.catalog)
        with self.assertRaises(ValueError):
            prepare_features(self.rows + [self.rows[0]], self.catalog)
        for field in ("base_bpw", "target_budget_bpw", "module_delta_bpw"):
            bad = copy.deepcopy(self.rows)
            bad[0]["features"][field] += 0.1
            with self.assertRaises(ValueError):
                prepare_features(bad, self.catalog)
        bad = copy.deepcopy(self.rows)
        bad[0]["selector_target_bpw"] = 2.0
        with self.assertRaises(ValueError):
            prepare_features(bad, self.catalog)

    def test_generated_profile_is_shell_safe_and_keeps_target_separate(self):
        items = [{"run_name": "qwen-mlp-target3.2000", "target_bpw": 3.2, "bpw": 3.19,
                  "selected_modules": [{"layer": 0, "module": "mlp.up_proj"}],
                  "signature": "test", "model": "mixed-aqlm:base=a;donor=b;layers=0"}]
        text = profile_text("qwen_mlp", Path("plan.json"), items)
        check = subprocess.run(["bash", "-n"], input=text, text=True, capture_output=True)
        self.assertEqual(check.returncode, 0, check.stderr)
        result = subprocess.run(["bash", "-c", text + '\nprintf "%s\\n" "${#RUN_SPECS[@]}" "${RUN_SPECS[0]}"'],
                                text=True, capture_output=True, check=True)
        self.assertEqual(result.stdout.splitlines(), ["1", f"{items[0]['run_name']}|{items[0]['model']}|auto|none"])
        self.assertIn("target_bpw=3.2000 estimated_bpw=3.190000", text)


if __name__ == "__main__":
    unittest.main()
