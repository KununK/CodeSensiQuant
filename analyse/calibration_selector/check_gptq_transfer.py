from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from analyse.calibration_selector.collect_module_features import get_nested_module, transformer_layers
from analyse.calibration_selector.gptq import GPTQCatalog
from analyse.selector_training_pipeline.core import Catalog
from analyse.sensitivity_selector.select_aqlm_mixed import ALL_LINEAR
from analyse.task_feedback_selector.io import file_digest, write_json
from eval.utils.model_loading import (
    _load_gptq_model, _load_mixed_gptq_model, _restore_transformer_blocks, _set_nested_module,
    parse_mixed_gptq_spec,
)


def storage_bytes(model):
    storages = {(tensor.device, tensor.untyped_storage().data_ptr()): tensor.untyped_storage().nbytes()
                for tensor in list(model.parameters()) + list(model.buffers())}
    return sum(storages.values())


def unpack_weight(module):
    bits = module.bits
    shifts = torch.arange(0, 32, bits, device=module.qweight.device)
    weights = ((module.qweight[:, None, :].to(torch.int64) >> shifts[None, :, None])
               & ((1 << bits) - 1)).reshape(module.in_features, module.out_features)
    zeros = ((module.qzeros[:, :, None].to(torch.int64) >> shifts[None, None, :])
             & ((1 << bits) - 1)).reshape(-1, module.out_features)
    groups = module.g_idx.long()
    return ((weights.float() - zeros[groups].float()) * module.scales[groups].float()).to(module.scales.dtype)


@torch.no_grad()
def check_cache(model, tokenizer):
    results = []
    for prompt in ('def add(a, b):\n    return', 'Write a Python function to reverse a list.',
                   'def is_even(n):\n    return n %'):
        ids = tokenizer(prompt, return_tensors='pt').input_ids.to('cuda:0')
        full = model(input_ids=ids, use_cache=False).logits[:, -1].float()
        prefix = model(input_ids=ids[:, :-1], use_cache=True)
        cached = model(input_ids=ids[:, -1:], past_key_values=prefix.past_key_values,
                       use_cache=True).logits[:, -1].float()
        torch.testing.assert_close(full, cached, atol=.2, rtol=.05)
        results.append({'prompt': prompt, 'max_abs_logit_error': (full - cached).abs().max().item(),
                        'full_top1': full.argmax(-1).item(), 'cached_top1': cached.argmax(-1).item()})
    return results


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description='Engineering audit, not a task benchmark.')
    parser.add_argument('--plan', default='analyse/calibration_selector/plans/qwen25_coder_14b_gptq_frozen_selector_transfer.json')
    parser.add_argument('--output', default='analyse/calibration_selector/reports/qwen25_coder_14b_gptq_transfer_checks.json')
    args = parser.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    cfg = plan['config']
    for name, expected in plan['selector_sha256'].items():
        if file_digest(cfg['selectors'][name]) != expected:
            raise ValueError(f'Frozen selector changed: {name}')
    catalog = GPTQCatalog.from_checkpoints(cfg['base'], cfg['donor'])
    kwargs = {'dtype': 'auto', 'device_map': {'': 'cuda:0'}}
    base = _load_gptq_model(cfg['base'], kwargs, 'triton').eval().requires_grad_(False)
    donor = _load_gptq_model(cfg['donor'], kwargs, 'triton').eval().requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(cfg['base'], local_files_only=True)
    base_layers, donor_layers = transformer_layers(base), transformer_layers(donor)
    original_blocks = tuple(base_layers)
    original_modules = {(layer, role): get_nested_module(block, role)
                        for layer, block in enumerate(original_blocks) for role in ALL_LINEAR}
    nonquantized = []
    donor_tensors = donor.state_dict()
    for name, tensor in base.state_dict().items():
        if any(f'.{role}.' in name for role in ALL_LINEAR):
            continue
        if not torch.equal(tensor, donor_tensors[name]):
            raise AssertionError(f'Nonquantized base/donor tensors differ: {name}')
        nonquantized.append(name)
    del donor_tensors
    native_sizes = {'int2': storage_bytes(base), 'int4': storage_bytes(donor)}
    # Rotary and bit-unpacking buffers are generated, not serialized. Account
    # for the bit-dependent buffer sizes separately from packed weight storage.
    runtime_costs = {key: storage_bytes(get_nested_module(donor_layers[key[0]], key[1]))
                     - storage_bytes(module) for key, module in original_modules.items()}
    runtime_extra = {layer: storage_bytes(donor_layers[layer]) - storage_bytes(original_blocks[layer])
                     - sum(runtime_costs[(layer, role)] for role in ALL_LINEAR)
                     for layer in range(catalog.depth)}
    runtime = Catalog(cfg['base'], cfg['donor'], catalog.params, native_sizes['int2'],
                      runtime_costs, runtime_extra)
    if runtime.weight_bytes(set(runtime.costs)) != native_sizes['int4']:
        raise AssertionError('Native runtime catalog does not reproduce INT4 endpoint')
    numerical = []
    torch.manual_seed(0)
    for bits, model in ((2, base), (4, donor)):
        for role in ALL_LINEAR:
            module = get_nested_module(transformer_layers(model)[0], role)
            x = torch.randn(1, 3, module.in_features, device='cuda:0', dtype=module.scales.dtype) * .02
            weights = unpack_weight(module)
            expected = x @ weights
            if module.bias is not None:
                expected.add_(module.bias)
            actual = module(x)
            torch.testing.assert_close(actual, expected, atol=.025, rtol=.03)
            numerical.append({'bits': bits, 'module': role,
                              'max_abs_error': (actual - expected).abs().max().item()})
            del weights
    checked = []
    for item in plan['selected']:
        for layer, block in enumerate(original_blocks):
            base_layers[layer] = block
            for role in ALL_LINEAR:
                _set_nested_module(block, role, original_modules[(layer, role)])
        parsed = parse_mixed_gptq_spec(item['model'])
        for replacement in parsed['replacements']:
            if Path(replacement['donor']).resolve() != Path(cfg['donor']).resolve():
                raise AssertionError('Unexpected donor checkpoint')
            _restore_transformer_blocks(base, donor, replacement['layers'], replacement['modules'])
        selected = {(m['layer'], m['module']) for m in item['selected_modules']}
        observed = {(layer, role) for layer in range(catalog.depth) for role in ALL_LINEAR
                    if get_nested_module(base_layers[layer], role).bits == 4}
        if observed != selected:
            raise AssertionError(f"Loaded bit map differs from plan: {item['run_name']}")
        size = storage_bytes(base)
        if size != runtime.weight_bytes(selected):
            raise AssertionError('Loaded packed storage differs from plan')
        overhead = size - item['checkpoint_bytes_estimate']
        if not 0 <= overhead < 1024**2 or size * 8 / catalog.params > item['target_bpw']:
            raise AssertionError('Unexpected runtime overhead or actual tensor BPW exceeds target')
        result = {'run_name': item['run_name'], 'target_bpw': item['target_bpw'],
                  'tensor_bpw': size * 8 / catalog.params, 'loaded_tensor_bytes': size,
                  'generated_buffer_bytes': overhead, 'upgraded_modules': len(observed)}
        if item['variant'] != 'random':
            result['cache_check'] = check_cache(base, tokenizer)
        checked.append(result)
        print(f"Checked {item['run_name']} loaded_bpw={result['tensor_bpw']:.8f}", flush=True)
    del original_modules, original_blocks, base_layers, donor_layers, base, donor, module
    gc.collect()
    torch.cuda.empty_cache()
    # Exercise the public grouped-donor loader as well, not just block swapping.
    first = plan['selected'][0]
    loaded = _load_mixed_gptq_model(parse_mixed_gptq_spec(first['model']), kwargs).eval()
    if storage_bytes(loaded) != checked[0]['loaded_tensor_bytes']:
        raise AssertionError('Public mixed loader storage mismatch')
    loader_cache = check_cache(loaded, tokenizer)
    report = {'plan_sha256': file_digest(args.plan), 'selector_weights_updated': False,
              'nonquantized_tensors_identical': nonquantized,
              'native_storage_bytes': native_sizes, 'dequantization_checks': numerical,
              'allocations': checked, 'public_loader_cache_check': loader_cache}
    write_json(args.output, report)
    print(f'Wrote {args.output}; no task benchmarks executed.')


if __name__ == '__main__':
    main()
