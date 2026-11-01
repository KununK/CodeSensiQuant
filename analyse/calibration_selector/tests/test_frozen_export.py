from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from analyse.calibration_selector.export_frozen import export_baselines, map_rows, profile_lines, random_item
from analyse.learnable_selector.train_learnable_selector import feature_dict
from analyse.selector_training_pipeline.tests.test_learning import fixture
from analyse.sensitivity_selector.select_aqlm_baselines import ModuleUnit, random_modules_candidate
from analyse.sensitivity_selector.select_aqlm_mixed import ALL_LINEAR, infer_params


class FrozenExportTest(unittest.TestCase):
    def test_llama_parameter_count_matches_dense_model(self):
        from transformers import LlamaConfig, LlamaForCausalLM

        cfg = LlamaConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, vocab_size=37)
        with torch.device('meta'):
            model = LlamaForCausalLM(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, 'config.json').write_text(cfg.to_json_string())
            self.assertEqual(infer_params(tmp), sum(p.numel() for p in model.parameters()))

    def test_profile_names_and_thinking_defaults_preserve_qwen_and_support_llama(self):
        cfg = {'profile_name': 'transfer', 'fp16': '/source', 'base': '/low', 'donor': '/high'}
        baselines = export_baselines(cfg)
        self.assertEqual(baselines[0]['run_name'], 'qwen3-14b-fp16')
        self.assertIn('DISABLE_THINKING=1', profile_lines(cfg, baselines, [], Path('/plan')))
        llama = cfg | {'baseline_prefix': 'llama31-8b-instruct', 'disable_thinking': False}
        baselines = export_baselines(llama)
        self.assertEqual(baselines[0]['run_name'], 'llama31-8b-instruct-fp16')
        self.assertEqual(baselines[1]['run_name'], 'llama31-8b-instruct-aqlm-1bit-1x8-magicoder-formal')
        lines = profile_lines(llama, baselines, [], Path('/plan'))
        self.assertIn('DISABLE_THINKING=0', lines)
        self.assertNotIn('DISABLE_THINKING=1', lines)
        with self.assertRaises(ValueError):
            profile_lines(llama | {'disable_thinking': 'false'}, baselines, [], Path('/plan'))
        with self.assertRaises(ValueError):
            export_baselines(cfg | {'baseline_prefix': 'bad|prefix'})

    def test_qwen3_parameter_count_matches_dense_model(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM

        for bias, tied in ((False, False), (True, False), (False, True)):
            cfg = Qwen3Config(hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                              num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                              vocab_size=37, attention_bias=bias, tie_word_embeddings=tied)
            with torch.device('meta'):
                model = Qwen3ForCausalLM(cfg)
            expected = sum(t.numel() for t in model.parameters())
            with tempfile.TemporaryDirectory() as tmp:
                Path(tmp, 'config.json').write_text(cfg.to_json_string())
                self.assertEqual(infer_params(tmp), expected)

    def test_budget_mapping_preserves_source_conditioning_without_labels(self):
        cat, _, _ = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {'model_type': 'qwen3', 'num_hidden_layers': 2, 'hidden_size': 16,
                   'intermediate_size': 32, 'num_attention_heads': 4, 'num_key_value_heads': 2, 'head_dim': 4}
            Path(tmp, 'config.json').write_text(json.dumps(cfg))
            target = replace(cat, base_dir=tmp, base_bytes=3100)
            base = dict.fromkeys(cat.costs, 100)
            high = {key: 100 + cost for key, cost in cat.costs.items()}
            calibration = {key: {'calib_delta_mse': .1} for key in cat.costs}
            with patch('analyse.calibration_selector.export_frozen.safetensors_layer_module_bytes',
                       side_effect=[base, high]):
                rows, mappings = map_rows({'model_name': 'qwen3-test', 'selector_anchors': [1.15, 1.3]},
                                          cat, target, calibration)
            self.assertEqual(len(rows), 28)
            for row in rows:
                self.assertNotIn('selected', row)
                self.assertIsNone(row['expected_wt'])
                self.assertEqual(feature_dict(row)['target_bpw'], row['selector_target_bpw'])
                self.assertEqual(row['features']['target_bpw'], row['target_bpw'])
            self.assertEqual([m['allocation_target_bpw'] for m in mappings], [3.25, 3.4])

    def test_random_keeps_existing_seed_and_unit_order(self):
        cat, _, _ = fixture()
        cat = replace(cat, block_extra=dict.fromkeys(cat.block_extra, 0))
        target = 1.3
        units = [ModuleUnit(layer, module, cat.costs[(layer, module)])
                 for layer in range(cat.depth) for module in ALL_LINEAR]
        for seed in (1, 2, 3):
            candidate = random_modules_candidate(target_bpw=target,
                                                 target_budget=int(target * cat.params / 8) - cat.base_bytes,
                                                 units=units, seed=seed)
            expected = {(layer, mod) for r in candidate.replacements for layer in r.layers
                        for mod in (r.modules or ALL_LINEAR)}
            actual = random_item(cat, target, seed)
            self.assertEqual({(r['layer'], r['module']) for r in actual['selected_modules']}, expected)
            self.assertEqual(actual['rng_seed'], f'{seed}:{target:.6f}')
            self.assertLessEqual(actual['bpw'], target)


if __name__ == '__main__':
    unittest.main()
