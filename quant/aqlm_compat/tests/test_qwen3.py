import importlib.util
import json
import os
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, LlamaConfig, MistralConfig, Qwen2Config, Qwen3Config


BACKEND = Path(os.environ.get('AQLM_ROOT', '/data/vlm/jlk/Quant/AQLM')).resolve()
sys.path.insert(0, str(BACKEND))
spec = importlib.util.spec_from_file_location('aqlm_main_test', BACKEND / 'main.py')
backend = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backend)
spec = importlib.util.spec_from_file_location('aqlm_convert_test', BACKEND / 'convert_to_hf.py')
converter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(converter)
from src.aq import QuantizedLinear, QuantizedWeight
from src.finetune import _compute_mse_on_batch, finetune_groupwise
from src.modelutils import find_sublayers, get_layers, get_sequential_groups, save_not_quantized_weights
from src.utils import first_hidden_states, map_tensor_tree, save_module


def tiny_model(config_class=Qwen3Config, layers=2):
    config = config_class(vocab_size=96, hidden_size=64, intermediate_size=128,
                          num_hidden_layers=layers, num_attention_heads=4,
                          num_key_value_heads=2, head_dim=16, max_position_embeddings=64,
                          attention_dropout=0.0, tie_word_embeddings=False)
    config._attn_implementation = 'eager'
    if config.model_type == 'mistral':
        config.sliding_window = None
    return AutoModelForCausalLM.from_config(config).eval()


class CompatibilityTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        torch.set_num_threads(2)
        cpu_only = patch('torch.cuda.is_available', return_value=False)
        cpu_only.start()
        self.addCleanup(cpu_only.stop)

    def test_capture_and_replay_qwen3_qwen2_llama_mistral(self):
        for cls in (Qwen3Config, Qwen2Config, LlamaConfig, MistralConfig):
            with self.subTest(model=cls.model_type):
                model = tiny_model(cls)
                data = [torch.randint(0, 96, (1, 8)) for _ in range(2)]
                with torch.no_grad():
                    reference = torch.cat([model.model(ids, use_cache=False).last_hidden_state for ids in data])
                original = model.model.layers[0]
                inps, kwargs = backend.get_inps(model, data, 8, [torch.device('cpu')], False)
                self.assertIs(model.model.layers[0], original)
                self.assertIn('position_embeddings', kwargs)
                for layer in get_layers(model):
                    outs = torch.empty_like(inps[0])
                    backend.update_outs(layer, inps[0], outs, False, **kwargs)
                    inps = [outs]
                actual = model.model.norm(inps[0])
                torch.testing.assert_close(actual, reference)

    def test_finetune_batch_one_and_two_and_checkpoint_save(self):
        model = tiny_model(layers=1)
        inps, kwargs = backend.get_inps(model, [torch.randint(0, 96, (1, 8))] * 4,
                                       8, [torch.device('cpu')], False)
        layer = model.model.layers[0]
        with torch.no_grad():
            target = torch.cat([first_hidden_states(layer(x.unsqueeze(0), **kwargs)) for x in inps[0]])
        for batch_size in (1, 2):
            loss = _compute_mse_on_batch(layer, iter([(inps[0][:batch_size], target[:batch_size])]), **kwargs)
            self.assertEqual(loss.item(), 0.0)
        with torch.no_grad():
            layer.mlp.down_proj.weight.add_(0.01)
        args = Namespace(devices=[torch.device('cpu')], offload_activations=False,
                         finetune_batch_size=2, local_batch_size=1, finetune_lr=1e-4,
                         finetune_adam_beta1=0.9, finetune_adam_beta2=0.999,
                         finetune_max_epochs=1, finetune_early_stop=3)
        trained = finetune_groupwise(layer=layer, train_inps=inps, train_outs=[target],
                                    valid_inps=inps, valid_outs=[target], args=args, **kwargs)
        self.assertTrue(all(torch.isfinite(p).all() for p in trained.parameters()))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / '0.pth'
            save_module(trained, path)
            restored = torch.load(path, weights_only=False)
            with torch.no_grad():
                torch.testing.assert_close(first_hidden_states(restored(inps[0][:1], **kwargs)),
                                           first_hidden_states(trained(inps[0][:1], **kwargs)))

    def test_aq_statistics_and_optimization(self):
        model = tiny_model(layers=1)
        inps, kwargs = backend.get_inps(model, [torch.randint(0, 96, (1, 8))],
                                       8, [torch.device('cpu')], False)
        names = list(find_sublayers(model.model.layers[0]))
        self.assertEqual(len(names), 7)
        self.assertEqual(sorted(sum(get_sequential_groups(model), [])), sorted(names))
        handlers = backend.init_aq_engines(model.model.layers[0], names, inps[0], torch.empty_like(inps[0]), **kwargs)
        args = Namespace(devices=[torch.device('cpu')], out_group_size=1, in_group_size=8,
                         num_codebooks=1, nbits_per_codebook=2, codebook_value_nbits=16,
                         codebook_value_num_groups=1, scale_nbits=0, init_max_iter=1,
                         init_max_points_per_centroid=None, lr=1e-4, max_epochs=1,
                         steps_per_epoch=1, relative_mse_tolerance=0.01, print_frequency=1, beam_size=1)
        quantized = handlers['self_attn.q_proj'].quantize(args=args, verbose=False)
        self.assertTrue(torch.isfinite(quantized()).all())
        self.assertTrue(all(handler.nsamples == 8 for handler in handlers.values()))

    def test_hf_conversion_8_and_16_bit_indices_preserves_norms(self):
        # Synthetic codebooks isolate packing/loading, not quantization quality.
        def init_codebooks(weight, *, codebook_size, in_group_size, **unused):
            books = torch.randn(1, codebook_size, 1, in_group_size) * 0.02
            codes = torch.randint(0, codebook_size, (weight.shape[0], weight.shape[1] // in_group_size, 1))
            codes.flatten()[:4] = torch.tensor([0, codebook_size // 2 - 1, codebook_size // 2, codebook_size - 1])
            return codes, books

        for cls, bits in ((cls, bits) for cls in (Qwen3Config, MistralConfig) for bits in (8, 16)):
            with self.subTest(model=cls.model_type, bits=bits), tempfile.TemporaryDirectory() as directory:
                directory = Path(directory)
                model = tiny_model(cls, layers=1)
                layer = model.model.layers[0]
                with patch('src.aq.init_aq_kmeans', side_effect=init_codebooks):
                    for name, linear in find_sublayers(layer).items():
                        weight = QuantizedWeight(reference_weight=linear.weight.detach(), in_group_size=8,
                                                 out_group_size=1, num_codebooks=1, nbits_per_codebook=bits)
                        parent, attr = name.rsplit('.', 1)
                        setattr(layer.get_submodule(parent), attr, QuantizedLinear(weight, linear.bias))
                save_module(layer, directory / '0.pth')
                save_not_quantized_weights(model, directory)
                state, exclusions = converter.get_converted_state_dict(model.config, bits, directory)
                self.assertIn('lm_head', exclusions)
                norms = ['input_layernorm.weight', 'post_attention_layernorm.weight']
                if cls is Qwen3Config:
                    norms += ['self_attn.q_norm.weight', 'self_attn.k_norm.weight']
                for norm in norms:
                    torch.testing.assert_close(state['model.layers.0.' + norm], layer.state_dict()[norm].half())
                config = converter.update_config(model.config.to_dict(),
                                                 dict(nbits_per_codebook=bits, num_codebooks=1,
                                                      out_group_size=1, in_group_size=8), exclusions)
                (directory / 'config.json').write_text(json.dumps(config))
                save_file(state, directory / 'model.safetensors')
                loaded = AutoModelForCausalLM.from_pretrained(directory, dtype=torch.float16, local_files_only=True)
                self.assertIsInstance(loaded.lm_head, torch.nn.Linear)
                for name, training_linear in find_quantized(layer).items():
                    inference_linear = loaded.model.layers[0].get_submodule(name)
                    self.assertEqual(inference_linear.nbits_per_codebook, bits)
                    torch.testing.assert_close(inference_linear.codes.to(torch.int32) % (2 ** bits),
                                               training_linear.quantized_weight.get_codes())
                    torch.testing.assert_close(inference_linear.codebooks, training_linear.quantized_weight.codebooks.half())

    def test_tensor_and_tuple_outputs_and_nested_device_move(self):
        value = torch.randn(2, 3)
        self.assertIs(first_hidden_states(value), value)
        self.assertIs(first_hidden_states((value, None)), value)
        nested = {'rope': (value, [value]), 'cache_position': torch.arange(3), 'unused': None}
        moved = map_tensor_tree(nested, lambda tensor: tensor.to('meta'))
        self.assertEqual(moved['rope'][1][0].device.type, 'meta')
        self.assertEqual(moved['cache_position'].dtype, torch.int64)
        self.assertIsNone(moved['unused'])

    def test_bfloat16_capture_float32_finetune_and_capture_failure_cleanup(self):
        model = tiny_model(layers=1).to(torch.bfloat16)
        ids = torch.randint(0, 96, (1, 8))
        inps, kwargs = backend.get_inps(model, [ids], 8, [torch.device('cpu')], False)
        layer = model.model.layers[0]
        with torch.no_grad():
            target = first_hidden_states(layer(inps[0], **kwargs))
        layer.float()
        loss = _compute_mse_on_batch(layer, iter([(inps[0], target)]), **kwargs)
        self.assertTrue(torch.isfinite(loss))
        previous_threads = torch.get_num_threads()
        with self.assertRaises((IndexError, RuntimeError)):
            backend.get_inps(model, [torch.full_like(ids, 1000)], 8, [torch.device('cpu')], False)
        self.assertIs(model.model.layers[0], layer)
        self.assertEqual(torch.get_num_threads(), previous_threads)


def find_quantized(layer):
    return {name: module for name, module in layer.named_modules() if isinstance(module, QuantizedLinear)}


if __name__ == '__main__':
    unittest.main()
