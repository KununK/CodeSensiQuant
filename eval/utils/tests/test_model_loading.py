from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_loading import _is_local_csq_checkpoint, _resolve_model_path  # noqa: E402
import model_loading  # noqa: E402


class ModelPathResolutionTest(unittest.TestCase):
    def test_long_virtual_spec_is_not_required_to_be_a_valid_filename(self) -> None:
        spec = "mixed-aqlm:" + "x" * 4096

        self.assertEqual(_resolve_model_path(spec), spec)
        self.assertFalse(_is_local_csq_checkpoint(spec))


class MixedGPTQTest(unittest.TestCase):
    def test_legacy_whole_layer_spec(self):
        spec = model_loading.parse_mixed_gptq_spec('mixed-gptq:base=low;donor=high;layers=0,2-3')
        self.assertEqual(spec['layers'], [0, 2, 3])
        self.assertIsNone(spec['replacements'][0]['modules'])
        self.assertEqual(spec['backend'], 'triton')

    def test_grouped_modules_and_numbered_donors(self):
        spec = model_loading.parse_mixed_gptq_spec(
            'mixed-gptq:base=low;donor=high;layers=0;modules=self_attn.q_proj;'
            'donor2=high;layers2=1;modules2=mlp.up_proj')
        self.assertEqual(spec['replacements'][0]['modules'], ['self_attn.q_proj'])
        self.assertEqual(spec['replacements'][1]['modules'], ['mlp.up_proj'])
        self.assertEqual(spec['layers'], [0, 1])

    def test_base_only_pins_backend_without_loading_donor(self):
        spec = model_loading.parse_mixed_gptq_spec('mixed-gptq:base=low;backend=triton')
        base = SimpleNamespace(config=SimpleNamespace())
        with patch.object(model_loading, '_load_gptq_model', return_value=base) as loader:
            self.assertIs(model_loading._load_mixed_gptq_model(spec, {}), base)
        loader.assert_called_once_with('low', {}, 'triton')
        self.assertEqual(spec['replacements'], [])

    def test_duplicate_and_incomplete_fields_fail(self):
        for text in ('base=low;base=other', 'base=low;donor=high', 'base=low;modules=x'):
            with self.assertRaises(ValueError):
                model_loading.parse_mixed_gptq_spec('mixed-gptq:' + text)

    def test_loader_only_replaces_requested_modules_and_loads_each_donor_once(self):
        def model():
            return SimpleNamespace(config=SimpleNamespace(), model=SimpleNamespace(layers=torch.nn.ModuleList([
                torch.nn.ModuleDict({'q': torch.nn.Linear(1, 1), 'k': torch.nn.Linear(1, 1)})
                for _ in range(2)])))

        base, donor = model(), model()
        original_k = base.model.layers[0]['k']
        spec = model_loading.parse_mixed_gptq_spec(
            'mixed-gptq:base=low;donor=high;layers=0;modules=q;donor2=high;layers2=1;modules2=k')
        with patch.object(model_loading, '_load_gptq_model', side_effect=[base, donor]) as loader:
            result = model_loading._load_mixed_gptq_model(spec, {})
        self.assertEqual(loader.call_count, 2)
        self.assertIs(result.model.layers[0]['q'], donor.model.layers[0]['q'])
        self.assertIs(result.model.layers[0]['k'], original_k)
        self.assertIs(result.model.layers[1]['k'], donor.model.layers[1]['k'])


if __name__ == "__main__":
    unittest.main()
