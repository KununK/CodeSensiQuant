from __future__ import annotations

import copy
import unittest

from analyse.selector_llama_adapter.features import (
    BANNED_SOURCE_FEATURES,
    build_adapter_feature_dicts,
    feature_names,
)


def make_rows(scale: float = 1.0) -> list[dict]:
    rows = []
    roles = ("q_proj", "v_proj")
    for target in (3.2, 3.48):
        for layer in range(4):
            for role in roles:
                value = float(layer + 1 + (0.5 if role == "v_proj" else 0.0))
                rows.append(
                    {
                        "model": "Qwen2.5-Coder-14B-Instruct",
                        "target_bpw": target,
                        "layer": layer,
                        "module": f"self_attn.{role}",
                        "selected": layer >= 2,
                        "expected_wt": None,
                        "features": {
                            "layer_norm_pos": layer / 3,
                            "module_role": role,
                            "module_delta_bytes": 100 + 10 * layer,
                            "module_delta_bpw": 0.01 + 0.001 * layer,
                            "module_param_count": 1000,
                            "calib_delta_rel_mse": value,
                            "calib_delta_cosine": 1.0 - value * 0.001,
                            "calib_delta_rms": value * scale,
                            "calib_delta_abs_mean": value * 0.5 * scale,
                            "calib_base_output_rms": 2.0 * scale,
                            "calib_donor_output_rms": 2.1 * scale,
                            "calib_base_output_abs_mean": 1.0 * scale,
                            "calib_input_rms": value * scale,
                            "calib_input_abs_mean": value * 0.25 * scale,
                            "calib_input_outlier_frac": value * 1e-4,
                            "calib_base_output_outlier_frac": value * 2e-4,
                            "is_core": layer >= 2,
                            "layer_bucket": "late" if layer >= 2 else "early",
                        },
                    }
                )
    return rows


class AdapterFeatureTest(unittest.TestCase):
    def test_contract_excludes_qwen_fixed_structure_and_labels(self) -> None:
        rows = make_rows()
        features = build_adapter_feature_dicts(
            rows, selector_base_bpw=2.5853, selector_donor_bpw=3.6699
        )
        names = feature_names(features)
        for name in names:
            self.assertFalse(any(token in name for token in BANNED_SOURCE_FEATURES), name)
        self.assertNotIn("selected", names)
        self.assertNotIn("expected_wt", names)
        self.assertNotIn("module_delta_bpw", names)
        self.assertNotIn("module_cost_share", names)
        self.assertNotIn("module_param_share", names)

    def test_role_relative_features_are_scale_invariant(self) -> None:
        original = build_adapter_feature_dicts(
            make_rows(scale=1.0), selector_base_bpw=2.5853, selector_donor_bpw=3.6699
        )
        scaled = build_adapter_feature_dicts(
            make_rows(scale=13.0), selector_base_bpw=2.5853, selector_donor_bpw=3.6699
        )
        self.assertEqual(original, scaled)

    def test_placeholder_labels_do_not_change_features(self) -> None:
        rows = make_rows()
        changed = copy.deepcopy(rows)
        for row in changed:
            row["selected"] = not row["selected"]
            row["expected_wt"] = 12345
        original = build_adapter_feature_dicts(
            rows, selector_base_bpw=2.5853, selector_donor_bpw=3.6699
        )
        modified = build_adapter_feature_dicts(
            changed, selector_base_bpw=2.5853, selector_donor_bpw=3.6699
        )
        self.assertEqual(original, modified)


if __name__ == "__main__":
    unittest.main()
