from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from analyse.selector_training_pipeline.run import ROOT, prepare
from analyse.sensitivity_selector.select_aqlm_mixed import ALL_LINEAR


class MistralPipelineTests(unittest.TestCase):
    def test_same_formal_pipeline_accepts_mistral_and_uses_model_relative_budgets(self):
        cfg = json.loads((ROOT / 'analyse/selector_training_pipeline/configs/mistral7b_v03_code.json').read_text())
        self.assertEqual(cfg['feature_samples'], 32)
        self.assertEqual(cfg['feature_tokens_per_sample'], 1024)
        self.assertEqual(cfg['training_budget_fractions'], [.5, .65, .8, .9])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for field, bits in (('base_dir', 8), ('donor_dir', 16)):
                path = root / field
                path.mkdir()
                model = dict(model_type='mistral', num_hidden_layers=2, hidden_size=64,
                             intermediate_size=128, vocab_size=96, num_attention_heads=4,
                             num_key_value_heads=2, tie_word_embeddings=False,
                             quantization_config=dict(quant_method='aqlm', nbits_per_codebook=bits,
                                                      num_codebooks=1, in_group_size=8, out_group_size=1))
                (path / 'config.json').write_text(json.dumps(model))
                cfg[field] = str(path)
            cfg['calibration'] = str(root / 'calibration.pth')
            cfg.pop('calibration_features')
            config = root / 'pipeline.json'
            config.write_text(json.dumps(cfg))
            base_bytes = {(layer, role): 10 for layer in range(2) for role in ALL_LINEAR}
            high_bytes = {key: value + 10 for key, value in base_bytes.items()}
            prefix = 'analyse.sensitivity_selector.select_aqlm_mixed.'
            with patch(prefix + 'safetensors_layer_module_bytes', side_effect=[base_bytes, high_bytes]), \
                 patch(prefix + 'safetensors_layer_bytes', side_effect=[{0: 75, 1: 75}, {0: 145, 1: 145}]), \
                 patch(prefix + 'infer_params', return_value=1000), \
                 patch(prefix + 'local_weight_bytes', return_value=200):
                resolved, catalog = prepare(str(config))
            self.assertEqual(catalog.depth, 2)
            self.assertEqual(len(catalog.costs), 14)
            self.assertEqual(len(resolved['tasks']), 4)
            budgets = catalog.budgets(resolved['training_budget_fractions'])
            self.assertAlmostEqual(budgets[0]['target_bpw'], (200 + .5 * 140) * 8 / 1000)


if __name__ == '__main__':
    unittest.main()
