from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from analyse.calibration_selector.collect_module_features import RunningStats, build_hook
from analyse.calibration_selector.export_frozen import random_item
from analyse.calibration_selector.export_gptq import map_rows
from analyse.calibration_selector.gptq import GPTQCatalog, tensor_weight_bytes
from analyse.learnable_selector.train_learnable_selector import feature_dict
from analyse.selector_training_pipeline.core import Catalog
from analyse.sensitivity_selector.select_aqlm_mixed import ALL_LINEAR
from eval.utils.model_loading import parse_mixed_gptq_spec

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'eval' / 'utils'))
from model_size_report import mixed_gptq_checkpoint_bytes  # noqa: E402


def checkpoints(root):
    for bits in (2, 4):
        directory = root / str(bits)
        directory.mkdir()
        cfg = {'model_type': 'qwen2', 'num_hidden_layers': 2, 'hidden_size': 16,
               'intermediate_size': 32, 'num_attention_heads': 4, 'num_key_value_heads': 2,
               'vocab_size': 37, 'tie_word_embeddings': False,
               'quantization_config': {'quant_method': 'gptq', 'bits': bits,
                                       'group_size': 128, 'desc_act': False, 'sym': True}}
        (directory / 'config.json').write_text(json.dumps(cfg))
        state = {'model.embed_tokens.weight': torch.zeros(37, 16, dtype=torch.float16),
                 'lm_head.weight': torch.zeros(37, 16, dtype=torch.float16)}
        for layer in range(2):
            state[f'model.layers.{layer}.input_layernorm.weight'] = torch.ones(16, dtype=torch.float16)
            for module in ALL_LINEAR:
                prefix = f'model.layers.{layer}.{module}'
                state[prefix + '.qweight'] = torch.zeros(bits * 4, dtype=torch.int32)
                state[prefix + '.qzeros'] = torch.zeros(bits, dtype=torch.int32)
                state[prefix + '.scales'] = torch.ones(4, dtype=torch.float16)
                state[prefix + '.g_idx'] = torch.zeros(4, dtype=torch.int32)
        save_file(state, directory / 'model.safetensors')
    return GPTQCatalog.from_checkpoints(str(root / '2'), str(root / '4'))


class GPTQTransferTest(unittest.TestCase):
    def test_native_tensor_cost_includes_packing_metadata_and_excludes_headers(self):
        with tempfile.TemporaryDirectory() as tmp:
            catalog = checkpoints(Path(tmp))
            self.assertEqual(catalog.base_bytes, tensor_weight_bytes(catalog.base_dir))
            self.assertEqual(catalog.weight_bytes(set(catalog.costs)), tensor_weight_bytes(catalog.donor_dir))
            self.assertEqual(set(catalog.costs.values()), {40})
            for selected in (set(), {(0, ALL_LINEAR[0])}, {(0, m) for m in ALL_LINEAR}, set(catalog.costs)):
                item = catalog.item(selected)
                size, kind = mixed_gptq_checkpoint_bytes(parse_mixed_gptq_spec(item['model']), {})
                self.assertEqual(size, catalog.weight_bytes(selected))
                self.assertEqual(kind, 'mixed_gptq_packed_tensor_bytes')
            from transformers import AutoConfig, AutoModelForCausalLM

            config = AutoConfig.from_pretrained(catalog.base_dir)
            del config.quantization_config
            with torch.device('meta'):
                dense = AutoModelForCausalLM.from_config(config)
            self.assertEqual(catalog.params, sum(p.numel() for p in dense.parameters()))

    def test_actual_targets_and_source_conditioning_are_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            cat = checkpoints(Path(tmp))
            source = Catalog('low', 'high', cat.params, cat.base_bytes // 2,
                             {key: value // 2 for key, value in cat.costs.items()}, cat.block_extra)
            low = cat.base_bytes * 8 / cat.params
            high = cat.weight_bytes(set(cat.costs)) * 8 / cat.params
            targets = [low + .3 * (high - low), low + .8 * (high - low)]
            rows, mappings = map_rows({'model_name': 'test', 'target_bpws': targets}, source, cat,
                                      {key: {'calib_delta_rel_mse': .1} for key in cat.costs})
            self.assertEqual({row['target_bpw'] for row in rows}, set(targets))
            self.assertAlmostEqual(mappings[0]['budget_fraction'], .3)
            for row in rows:
                self.assertEqual(feature_dict(row)['target_bpw'], row['selector_target_bpw'])
                self.assertEqual(row['features']['module_delta_bytes'], cat.costs[(row['layer'], row['module'])])
                self.assertEqual((row['base_bit'], row['donor_bit']), (2, 4))
                self.assertNotIn('selected', row)
            for seed in (1, 2, 3):
                item = random_item(cat, targets[1], seed)
                self.assertLessEqual(item['bpw'], targets[1])
                self.assertEqual(item, random_item(cat, targets[1], seed))

    def test_invalid_targets_and_nonfinite_drift_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            cat = checkpoints(Path(tmp))
            with self.assertRaises(ValueError):
                map_rows({'model_name': 'test', 'target_bpws': [float('nan')]}, cat, cat, {})
        hook = build_hook(layer=0, module_name='self_attn.q_proj',
                          donor_module=torch.nn.Identity(), stats={(0, 'self_attn.q_proj'): RunningStats()})
        with self.assertRaises(FloatingPointError):
            hook(None, (torch.ones(1, 4),), torch.full((1, 4), float('nan')))


if __name__ == '__main__':
    unittest.main()
