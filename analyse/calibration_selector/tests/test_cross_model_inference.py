from __future__ import annotations

import unittest

from analyse.calibration_selector.build_inference_table import (
    budget_fraction,
    build_rows,
    mapped_target_bpw,
)
from analyse.learnable_selector.select_aqlm_learnable import template_rows
from analyse.learnable_selector.train_learnable_selector import feature_dict
from analyse.sensitivity_selector.export_labels import ALL_LINEAR, structure_layer_features


class StructureMappingTest(unittest.TestCase):
    def test_qwen_48_layer_features_are_unchanged(self) -> None:
        for layer in range(48):
            features = structure_layer_features(layer, 48)
            self.assertEqual(features["layer_norm_pos"], layer / 47)
            self.assertEqual(features["is_early_layer"], layer <= 9)
            self.assertEqual(features["is_left_edge"], 13 <= layer <= 19)
            self.assertEqual(features["is_core"], 20 <= layer <= 40)
            self.assertEqual(features["is_core_left"], 20 <= layer <= 24)
            self.assertEqual(features["is_core_mid"], 25 <= layer <= 34)
            self.assertEqual(features["is_core_right"], 35 <= layer <= 40)
            self.assertEqual(features["is_right_edge"], 41 <= layer <= 47)

    def test_llama_32_layers_map_to_reference_depth(self) -> None:
        groups = {
            name: {
                layer
                for layer in range(32)
                if structure_layer_features(layer, 32)[name]
            }
            for name in (
                "is_early_layer",
                "is_left_edge",
                "is_core",
                "is_core_left",
                "is_core_mid",
                "is_core_right",
                "is_right_edge",
            )
        }
        self.assertEqual(groups["is_early_layer"], set(range(0, 7)))
        self.assertEqual(groups["is_left_edge"], set(range(9, 13)))
        self.assertEqual(groups["is_core"], set(range(13, 27)))
        self.assertEqual(groups["is_core_left"], set(range(13, 17)))
        self.assertEqual(groups["is_core_mid"], set(range(17, 23)))
        self.assertEqual(groups["is_core_right"], set(range(23, 27)))
        self.assertEqual(groups["is_right_edge"], set(range(27, 32)))


class InferenceTableTest(unittest.TestCase):
    def test_budget_mapping_and_selector_conditioning(self) -> None:
        source_base = 2.5853
        source_donor = 3.6699
        selector_target = 3.2
        fraction = budget_fraction(selector_target, source_base, source_donor)
        physical_target = mapped_target_bpw(3.1, 4.2, fraction)

        cfg = {
            "num_hidden_layers": 32,
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
        }
        keys = {(layer, module) for layer in range(32) for module in ALL_LINEAR}
        rows, mappings = build_rows(
            model_name="llama-test",
            cfg=cfg,
            params=8_000_000_000,
            target_base_bpw=3.1,
            target_donor_bpw=4.2,
            selector_base_bpw=source_base,
            selector_donor_bpw=source_donor,
            selector_targets=[selector_target],
            selector_reference_params=14_769_689_600,
            base_module_bytes={key: 100 for key in keys},
            donor_module_bytes={key: 200 for key in keys},
            calibration_features={key: {"calib_delta_mse": 0.1} for key in keys},
            base_bit=1,
            donor_bit=2,
        )

        self.assertEqual(len(rows), 32 * len(ALL_LINEAR))
        self.assertEqual(len(mappings), 1)
        self.assertAlmostEqual(mappings[0]["allocation_target_bpw"], physical_target)
        row = rows[0]
        self.assertAlmostEqual(row["target_bpw"], physical_target)
        self.assertEqual(row["selector_target_bpw"], selector_target)
        self.assertFalse(row["selected"])

        model_features = feature_dict(row)
        self.assertEqual(model_features["target_bpw"], selector_target)
        self.assertAlmostEqual(
            model_features["target_budget_bpw"], selector_target - source_base
        )
        self.assertAlmostEqual(model_features["module_param_log10"], 7.4185399, places=5)
        self.assertNotEqual(
            model_features["module_delta_mib_log10"],
            row["features"]["module_delta_mib"],
        )

        templated = template_rows(rows, physical_target)[0]
        self.assertEqual(templated["selector_target_bpw"], selector_target)
        self.assertEqual(feature_dict(templated)["target_bpw"], selector_target)


if __name__ == "__main__":
    unittest.main()
