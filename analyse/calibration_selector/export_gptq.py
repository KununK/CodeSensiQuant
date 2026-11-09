from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from analyse.calibration_selector.build_inference_table import build_rows
from analyse.calibration_selector.build_training_table import load_calibration_features
from analyse.calibration_selector.export_frozen import random_item
from analyse.calibration_selector.gptq import GPTQCatalog
from analyse.selector_training_pipeline.core import Catalog
from analyse.selector_training_pipeline.export import allocate_model
from analyse.selector_training_pipeline.learning import ALLOCATOR, predict_rows
from analyse.selector_training_pipeline.run import resolve
from analyse.sensitivity_selector.select_aqlm_mixed import quote_bash, safetensors_layer_module_bytes
from analyse.task_feedback_selector.artifacts import checkpoint_signature
from analyse.task_feedback_selector.io import file_digest, write_json


def map_rows(config: dict[str, Any], source: Catalog, target: GPTQCatalog,
             calibration: dict[tuple[int, str], dict[str, float]]):
    cfg = json.loads((Path(target.base_dir) / 'config.json').read_text())
    source_low = source.base_bytes * 8 / source.params
    source_high = source.weight_bytes(set(source.costs)) * 8 / source.params
    target_low = target.base_bytes * 8 / target.params
    target_high = target.weight_bytes(set(target.costs)) * 8 / target.params
    targets = config['target_bpws']
    if (not targets or len(set(targets)) != len(targets)
            or any(not math.isfinite(t) or not target_low < t < target_high for t in targets)):
        raise ValueError('Physical GPTQ targets must be distinct and between base/donor BPW')
    anchors = [source_low + (target - target_low) / (target_high - target_low)
               * (source_high - source_low) for target in sorted(targets)]
    rows, mappings = build_rows(
        model_name=config['model_name'], cfg=cfg, params=target.params,
        target_base_bpw=target_low, target_donor_bpw=target_high,
        selector_base_bpw=source_low, selector_donor_bpw=source_high,
        selector_targets=anchors, selector_reference_params=source.params,
        base_module_bytes=safetensors_layer_module_bytes(target.base_dir),
        donor_module_bytes=safetensors_layer_module_bytes(target.donor_dir),
        calibration_features=calibration, base_bit=2, donor_bit=4)
    by_anchor = dict(zip(anchors, sorted(targets)))
    for mapping in mappings:
        mapping['allocation_target_bpw'] = by_anchor[mapping['selector_target_bpw']]
    for row in rows:
        physical = by_anchor[row['selector_target_bpw']]
        row['target_bpw'] = physical
        row['features']['target_bpw'] = physical
        row['features']['target_budget_bpw'] = physical - target_low
        row['family'] = 'frozen-cross-quantizer'
        row.pop('selected', None)
    return rows, mappings


def main():
    parser = argparse.ArgumentParser(description='Frozen AQLM-trained selectors on GPTQ INT2/INT4.')
    parser.add_argument('--config', default='analyse/calibration_selector/configs/qwen25_coder_14b_gptq_frozen_transfer.json')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    config_path = Path(resolve(args.config))
    cfg = json.loads(config_path.read_text())
    outputs = {key: Path(resolve(cfg[key])) for key in ('output_table', 'output_plan', 'output_profile')}
    if len(set(outputs.values())) != 3:
        raise ValueError('Output paths must be distinct')
    if not args.overwrite and any(path.exists() for path in outputs.values()):
        raise FileExistsError('Outputs exist; choose new paths or --overwrite')
    for key in ('source_base', 'source_donor', 'base', 'donor', 'fp16', 'drift'):
        cfg[key] = resolve(cfg[key])
    cfg['selectors'] = {name: resolve(path) for name, path in cfg['selectors'].items()}
    if any(c in cfg['profile_name'] + cfg['run_prefix'] for c in '\n\r|;'):
        raise ValueError('Unsafe profile/run name')
    source = Catalog.from_checkpoints(cfg['source_base'], cfg['source_donor'])
    target = GPTQCatalog.from_checkpoints(cfg['base'], cfg['donor'])
    for path in (cfg['source_base'], cfg['source_donor'], cfg['base'], cfg['donor'], cfg['fp16']):
        model_config = json.loads((Path(path) / 'config.json').read_text())
        if model_config['model_type'] != 'qwen2' or model_config['num_hidden_layers'] != target.depth:
            raise ValueError('This experiment requires matching dense Qwen2 checkpoints')
    source_cfg = json.loads((Path(cfg['source_base']) / 'config.json').read_text())
    target_cfg = json.loads((Path(cfg['base']) / 'config.json').read_text())
    if (any(source_cfg.get(key) != target_cfg.get(key) for key in (
            'hidden_size', 'intermediate_size', 'num_attention_heads', 'num_key_value_heads', 'vocab_size'))
            or set(source.costs) != set(target.costs)):
        raise ValueError('This experiment changes quantizer, not source-model architecture')
    data = json.loads(Path(cfg['drift']).read_text())
    if (data.get('kind') != 'module_calibration_features_v1' or data.get('backend') != 'gptq'
            or data.get('gptq_backend') != 'triton' or data['num_samples_used'] != 32
            or data['tokens_per_sample'] != 1024 or data['token_counts'] != [1024] * 32):
        raise ValueError('Expected complete Triton GPTQ s32-t1024 drift')
    if any(resolve(data[field]) != cfg[field] for field in ('base', 'donor')):
        raise ValueError('Drift checkpoints do not match config')
    calibration = load_calibration_features(cfg['drift'])
    if set(calibration) != set(target.costs) or len(data['features']) != len(target.costs):
        raise ValueError('Drift must cover every module exactly once')
    for key, values in calibration.items():
        if values.get('calib_calls') != 32 or not all(math.isfinite(float(v)) for v in values.values()):
            raise ValueError(f'Incomplete/non-finite drift: {key}')
    rows, mappings = map_rows(cfg, source, target, calibration)
    hashes = {name: file_digest(path) for name, path in cfg['selectors'].items()}
    items = []
    for name, path in cfg['selectors'].items():
        model = json.loads(Path(path).read_text())
        predict_rows(rows, model)
        for mapping in mappings:
            physical = mapping['allocation_target_bpw']
            item = allocate_model(rows, model, target, physical)
            item.update(variant=name, selector_target_bpw=mapping['selector_target_bpw'],
                        run_name=f"{cfg['run_prefix']}-{name}-target{physical:.2f}")
            items.append(item)
    seeds = cfg['random_seeds']
    if len(set(seeds)) != len(seeds) or any(type(seed) is not int for seed in seeds):
        raise ValueError('Use distinct integer random seeds')
    for mapping in mappings:
        target_bpw = mapping['allocation_target_bpw']
        for seed in seeds:
            item = random_item(target, target_bpw, seed)
            item['run_name'] = f"{cfg['run_prefix']}-random-target{target_bpw:.2f}-seed{seed}"
            items.append(item)
    baselines = [
        {'run_name': cfg['run_prefix'] + '-fp16', 'model': cfg['fp16'], 'dtype': 'fp16'},
        {'run_name': cfg['run_prefix'] + '-int2',
         'model': f"mixed-gptq:base={cfg['base']};backend=triton", 'dtype': 'auto'},
        {'run_name': cfg['run_prefix'] + '-int4',
         'model': f"mixed-gptq:base={cfg['donor']};backend=triton", 'dtype': 'auto'}]
    if len({item['run_name'] for item in baselines + items}) != len(baselines + items):
        raise ValueError('Duplicate run names')
    if any(file_digest(cfg['selectors'][name]) != value for name, value in hashes.items()):
        raise RuntimeError('Frozen selector changed')
    table = outputs['output_table']
    table.parent.mkdir(parents=True, exist_ok=True)
    temporary = table.with_suffix('.jsonl.tmp')
    temporary.write_text(''.join(json.dumps(row, allow_nan=False) + '\n' for row in rows))
    temporary.replace(table)
    plan = {'policy': ALLOCATOR, 'backend': 'gptqmodel-triton', 'task_labels_used': False,
            'selector_weights_updated': False, 'config': cfg, 'config_sha256': file_digest(config_path),
            'selector_sha256': hashes, 'drift_sha256': file_digest(cfg['drift']),
            'table_sha256': file_digest(table), 'params': target.params,
            'base_bpw': target.base_bytes * 8 / target.params,
            'donor_bpw': target.weight_bytes(set(target.costs)) * 8 / target.params,
            'cost_basis': 'packed_safetensors_tensor_bytes_excluding_headers',
            'budget_mapping': 'equal upgrade fraction; source BPW conditioning, native GPTQ module costs',
            'mappings': mappings, 'baselines': baselines, 'selected': items,
            'checkpoint_signatures': {key: checkpoint_signature(cfg[key]) for key in ('base', 'donor')}}
    write_json(outputs['output_plan'], plan)
    lines = ['#!/usr/bin/env bash', '', f"PROFILE_NAME={quote_bash(cfg['profile_name'])}", '',
             '# Frozen Qwen AQLM-trained selectors; fresh GPTQ drift; no fitting/task labels.',
             '# All quantized runs use GPTQModel Triton. Targets are physical packed-tensor BPW.',
             '# Full seven-module selections replace the block; partial selections replace only linears.',
             f"# Plan: {outputs['output_plan']}", 'RUN_SPECS=(']
    for item in baselines + items:
        lines.append('  ' + quote_bash(f"{item['run_name']}|{item['model']}|{item.get('dtype', 'auto')}|none"))
        if 'target_bpw' in item:
            lines.append(f"  # target={item['target_bpw']:.2f} actual_tensor_bpw={item['bpw']:.8f} "
                         f"upgraded_modules={len(item['selected_modules'])} signature={item['signature']}")
            print(f"{item['run_name']} actual_tensor_bpw={item['bpw']:.8f} modules={len(item['selected_modules'])}")
    profile = outputs['output_profile']
    profile.parent.mkdir(parents=True, exist_ok=True)
    profile.write_text('\n'.join(lines + [')', '']))
    print(f"Wrote {table}\nWrote {outputs['output_plan']}\nWrote {profile}; no evaluations started.")


if __name__ == '__main__':
    main()
