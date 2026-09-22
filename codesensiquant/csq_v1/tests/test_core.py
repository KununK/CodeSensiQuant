from __future__ import annotations

import json
import copy
import contextlib
import io
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

import torch
from transformers import Qwen2Config

from codesensiquant.csq_v1.adapters import QWEN2_LINEAR_MODULES, resolve_adapter
from codesensiquant.csq_v1.backend.aq import init_aq_kmeans
from codesensiquant.csq_v1.backend.core import get_inps
from codesensiquant.csq_v1.hf import CSQConfig, CSQForCausalLM
from codesensiquant.csq_v1.selector import _allocation_priority, allocate_modules


class SelectorAndInferenceTest(unittest.TestCase):
    def test_selector_priority_uses_sqrt_cost(self) -> None:
        self.assertEqual(_allocation_priority(0.5, 4), 0.25)
        self.assertEqual(_allocation_priority(0.5, 0), 0.5)
        self.assertGreater(_allocation_priority(0.8, 4), _allocation_priority(1.0, 16))

    def test_two_layer_quantization_and_fresh_source_resume(self) -> None:
        from transformers import Qwen2ForCausalLM
        from codesensiquant.csq_v1.train import DEFAULT_CONFIG, quantize_model
        from codesensiquant.csq_v1.selector import uniform_allocation

        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(2)
        torch.manual_seed(42)
        config = Qwen2Config(vocab_size=128, hidden_size=64, intermediate_size=128,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4)
        config._attn_implementation = "eager"
        model = Qwen2ForCausalLM(config).eval()
        fresh_source = copy.deepcopy(model)
        data = [torch.randint(0, 128, (1, 8)) for _ in range(6)]
        values = json.loads(DEFAULT_CONFIG.read_text())
        values.update(model_seqlen=8, devices=[torch.device("cpu")],
            offload_activations=False, resume=False, lambda1=0.0, lambda2=0.0,
            nbits_per_codebook=8, csq_base_nbits_per_codebook=8, csq_sensitive_nbits_per_codebook=16,
            init_max_iter=2, max_epochs=1, steps_per_epoch=2,
            finetune_batch_size=2, local_batch_size=2, finetune_max_epochs=2)
        allocation = uniform_allocation(model=model, adapter=resolve_adapter(model), bit=1)
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            args = SimpleNamespace(**values, save=directory)
            quantize_model(model, data[:4], data[4:], args, allocation)
            self.assertTrue((Path(directory) / "1.pth").is_file())
            args.resume = True
            quantize_model(fresh_source, data[:4], data[4:], args, allocation)
            self.assertEqual(model.state_dict().keys(), fresh_source.state_dict().keys())
            for name, tensor in model.state_dict().items():
                torch.testing.assert_close(tensor, fresh_source.state_dict()[name], rtol=0, atol=0)
            with torch.no_grad():
                expected = model(data[0]).logits
                actual = fresh_source(data[0]).logits
            self.assertTrue(torch.isfinite(actual).all())
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_tensor_and_tuple_block_losses_keep_all_samples(self) -> None:
        from codesensiquant.csq_v1.backend.finetune import _compute_mse_on_batch

        inputs = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
        targets = inputs * 2
        class Block(torch.nn.Module):
            def __init__(self, as_tuple):
                super().__init__()
                self.as_tuple = as_tuple
            def forward(self, x):
                return (x,) if self.as_tuple else x
        expected = torch.nn.functional.mse_loss(inputs, targets)
        for as_tuple in (False, True):
            loss = _compute_mse_on_batch(Block(as_tuple), iter([(inputs, targets)]))
            torch.testing.assert_close(loss, expected)

    def test_validation_targets_are_computed_before_quantization(self) -> None:
        from codesensiquant.csq_v1 import train

        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(3.0))

            def forward(self, inputs, **kwargs):
                return (inputs * self.weight,)

        class ReachedQuantization(Exception):
            pass

        layer = Block()
        model = SimpleNamespace(config=SimpleNamespace(use_cache=True))
        inputs = [torch.ones(2, 3, 4)]
        validation = [torch.full((1, 3, 4), 2.0)]
        targets = []
        original_update = train.update_outs

        def record_update(block, inps, outs, **kwargs):
            result = original_update(block, inps, outs, **kwargs)
            targets.append(outs.clone())
            return result

        def begin_quantization(*args, **kwargs):
            self.assertEqual(len(targets), 1)
            torch.testing.assert_close(targets[0], validation[0] * 3)
            raise ReachedQuantization()

        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(model_seqlen=3, devices=[torch.device('cpu')],
                offload_activations=False, save=directory, resume=False, true_sequential=False)
            allocation = SimpleNamespace(layer_bits=lambda _: {}, layer_loss_weights=lambda _: {})
            with patch.object(train, 'get_inps', side_effect=[(inputs, {}), (validation, {})]), \
                 patch.object(train, 'get_layers', return_value=[layer]), \
                 patch.object(train, 'quant_config_from_args', return_value={}), \
                 patch.object(train, 'update_outs', side_effect=record_update), \
                 patch.object(train, 'init_aq_engines', side_effect=begin_quantization):
                with self.assertRaises(ReachedQuantization):
                    train.quantize_model(model, [1], [2], args, allocation)

    def test_qwen_inputs_capture_position_embeddings(self) -> None:
        config = CSQConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=64,
        )
        model = CSQForCausalLM(config).eval()
        inps, forward_args = get_inps(
            model,
            [torch.tensor([[1, 2, 3, 4]])],
            model_seqlen=4,
            devices=[torch.device("cpu")],
            offload_activations=False,
        )
        self.assertEqual(tuple(inps[0].shape), (1, 4, 32))
        self.assertIsNotNone(forward_args["position_embeddings"])

    def test_small_codebook_initialization_pads_unused_entries(self) -> None:
        codes, codebooks = init_aq_kmeans(
            torch.randn(4, 8),
            num_codebooks=1,
            out_group_size=1,
            in_group_size=8,
            codebook_size=16,
            max_iter=1,
        )
        self.assertEqual(tuple(codes.shape), (4, 1, 1))
        self.assertEqual(tuple(codebooks.shape), (1, 16, 1, 8))

    def test_hf_model_replaces_configured_module(self) -> None:
        config = CSQConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=64,
            csq_quantization={
                "common": {"in_group_size": 8, "out_group_size": 1, "num_codebooks": 1},
                "modules": {"model.layers.0.self_attn.q_proj": {"bit": 1, "nbits_per_codebook": 8}},
            },
        )
        model = CSQForCausalLM(config).eval()
        with torch.no_grad():
            logits = model(torch.tensor([[1, 2, 3]])).logits
        self.assertEqual(tuple(logits.shape), (1, 3, 64))
        self.assertTrue(torch.isfinite(logits).all())

    def test_selector_builds_rows_without_training_table(self) -> None:
        config = Qwen2Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        model = CSQForCausalLM(CSQConfig(**config.to_dict(), csq_quantization={}))
        drift = {
            "kind": "csq_module_drift_v1",
            "features": [
                {"layer": layer, "module": module, "features": {"calib_delta_mse": layer + 1.0}}
                for layer in range(2)
                for module in QWEN2_LINEAR_MODULES
            ],
        }
        selector = {
            "kind": "learnable_selector_logreg_v1",
            "feature_names": ["calib_delta_mse"],
            "state": {"weight": [1.0], "bias": 0.0, "mean": [0.0], "std": [1.0]},
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            drift_path, selector_path = root / "drift.json", root / "selector.json"
            drift_path.write_text(json.dumps(drift), encoding="utf-8")
            selector_path.write_text(json.dumps(selector), encoding="utf-8")
            allocation = allocate_modules(
                model=model,
                adapter=resolve_adapter(model),
                drift_path=drift_path,
                selector_model_path=selector_path,
                target_bpw=12.0,
            )
        self.assertEqual(len(allocation.decisions), 14)
        self.assertGreaterEqual(allocation.selected_bpw, allocation.base_bpw)
        self.assertEqual(allocation.to_dict()["allocation_policy"], "score_over_sqrt_delta_bytes")


if __name__ == "__main__":
    unittest.main()
