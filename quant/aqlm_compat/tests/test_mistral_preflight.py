import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location('mistral_preflight', ROOT / 'quant/aqlm_compat/preflight_mistral.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class PreflightTests(unittest.TestCase):
    def fixture(self, root):
        model = root / 'source'
        model.mkdir()
        cfg = dict(model_type='mistral', hidden_size=4096, intermediate_size=14336,
                   num_hidden_layers=32, num_attention_heads=32, num_key_value_heads=8,
                   vocab_size=32768, tie_word_embeddings=False, sliding_window=None)
        (model / 'config.json').write_text(json.dumps(cfg))
        (model / 'tokenizer_config.json').write_text('{}')
        (model / 'model.safetensors').touch()
        weights = {f'model.layers.{layer}.{role}.weight': 'model.safetensors'
                   for layer in range(32) for role in ('self_attn.q_proj', 'self_attn.k_proj',
                       'self_attn.v_proj', 'self_attn.o_proj', 'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj')}
        (model / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': weights}))
        calibration = root / 'calibration.pth'
        torch.save([torch.ones(1, 4096, dtype=torch.int64)] * 1024, calibration)
        calibration.with_suffix('.pth.meta.json').write_text(json.dumps(
            dict(model=str(model), num_samples=1024, model_seqlen=4096, seed=0,
                 add_eos_between_samples=False)))
        return model, calibration, root / 'output'

    def test_valid_inputs_and_nonempty_output_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            model, data, output = self.fixture(Path(tmp))
            self.assertEqual(module.validate(model, data, output)['linear_modules'], 224)
            self.assertFalse(output.exists())
            output.mkdir()
            (output / 'unexpected.txt').touch()
            with self.assertRaises(FileExistsError):
                module.validate(model, data, output)

    def test_partial_resume_does_not_require_end_of_run_args_pt(self):
        with tempfile.TemporaryDirectory() as tmp:
            model, data, output = self.fixture(Path(tmp))
            output.mkdir()
            (output / '0.pth').touch()
            (output / 'formal_launch.json').write_text(json.dumps(module.launch_identity(model, data, 8)))
            self.assertEqual(module.validate(model, data, output, resume=True)['layers'], 32)
            with self.assertRaises(ValueError):
                module.validate(model, data, output, resume=True, codebook_bits=16)
            torch.save([torch.zeros(1, 4096, dtype=torch.int64)] * 1024, data)
            with self.assertRaises(ValueError):
                module.validate(model, data, output, resume=True)

    def test_wrong_model_tokenizer_cache_and_missing_shard_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            model, data, output = self.fixture(Path(tmp))
            meta = data.with_suffix('.pth.meta.json')
            value = json.loads(meta.read_text())
            value['model'] = '/other/source'
            meta.write_text(json.dumps(value))
            with self.assertRaises(ValueError):
                module.validate(model, data, output)
            value['model'] = str(model)
            meta.write_text(json.dumps(value))
            (model / 'model.safetensors').unlink()
            with self.assertRaises(FileNotFoundError):
                module.validate(model, data, output)


if __name__ == '__main__':
    unittest.main()
