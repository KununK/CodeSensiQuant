from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from analyse.calibration_selector.build_inference_table import build_rows
from analyse.calibration_selector.build_training_table import load_calibration_features
from analyse.selector_training_pipeline.core import Catalog
from analyse.selector_training_pipeline.export import allocate_model
from analyse.selector_training_pipeline.learning import ALLOCATOR, predict_rows
from analyse.selector_training_pipeline.run import resolve
from analyse.sensitivity_selector.select_aqlm_baselines import ModuleUnit, random_modules_candidate
from analyse.sensitivity_selector.select_aqlm_mixed import ALL_LINEAR, quote_bash, safetensors_layer_module_bytes
from analyse.task_feedback_selector.artifacts import checkpoint_signature
from analyse.task_feedback_selector.io import file_digest, write_json


def map_rows(config: dict[str, Any], source: Catalog, target: Catalog,
             calibration: dict[tuple[int, str], dict[str, float]]) -> tuple[list[dict[str, Any]], list[dict[str, float]]]:
    model_config = json.loads((Path(target.base_dir) / 'config.json').read_text())
    source_base = source.base_bytes * 8 / source.params
    source_high = source.weight_bytes(set(source.costs)) * 8 / source.params
    target_base = target.base_bytes * 8 / target.params
    target_high = target.weight_bytes(set(target.costs)) * 8 / target.params
    rows, mappings = build_rows(
        model_name=config['model_name'], cfg=model_config, params=target.params,
        target_base_bpw=target_base, target_donor_bpw=target_high,
        selector_base_bpw=source_base, selector_donor_bpw=source_high,
        selector_targets=config['selector_anchors'], selector_reference_params=source.params,
        base_module_bytes=safetensors_layer_module_bytes(target.base_dir),
        donor_module_bytes=safetensors_layer_module_bytes(target.donor_dir),
        calibration_features=calibration, base_bit=1, donor_bit=2,
    )
    for mapping in mappings:
        raw = mapping['allocation_target_bpw']
        mapping['unrounded_allocation_target_bpw'] = raw
        mapping['allocation_target_bpw'] = round(raw, 2)
        if not target_base < mapping['allocation_target_bpw'] < target_high:
            raise ValueError('Rounded deployment target must lie between base and donor')
    by_anchor = {item['selector_target_bpw']: item for item in mappings}
    if len({item['allocation_target_bpw'] for item in mappings}) != len(mappings):
        raise ValueError('Mapped budgets collide at two decimal places')
    for row in rows:
        physical = by_anchor[row['selector_target_bpw']]['allocation_target_bpw']
        row['target_bpw'] = physical
        row['features']['target_bpw'] = physical
        row['features']['target_budget_bpw'] = physical - target_base
        row.pop('selected', None)
    return rows, mappings


def random_item(catalog: Catalog, target: float, seed: int) -> dict[str, Any]:
    units = [ModuleUnit(layer, module, catalog.costs[(layer, module)])
             for layer in range(catalog.depth) for module in ALL_LINEAR]
    candidate = random_modules_candidate(target_bpw=target,
                                         target_budget=int(target * catalog.params / 8) - catalog.base_bytes,
                                         units=units, seed=seed)
    selected = {(layer, module) for replacement in candidate.replacements for layer in replacement.layers
                for module in (replacement.modules or ALL_LINEAR)}
    item = catalog.item(selected)
    if item['bpw'] > target + 1e-12:
        raise ValueError('Random allocation exceeds budget including full-block costs')
    return item | {'target_bpw': target, 'variant': 'random', 'random_seed': seed,
                   'rng_seed': f'{seed}:{target:.6f}'}


def export_baselines(config: dict[str, Any]) -> list[dict[str, str]]:
    prefix = config.get('baseline_prefix', 'qwen3-14b')
    if not prefix or any(c in prefix for c in '\n\r|;'):
        raise ValueError('Unsafe baseline prefix')
    return [
        {'run_name': f'{prefix}-fp16', 'model': config['fp16'], 'dtype': 'fp16'},
        {'run_name': f'{prefix}-aqlm-1bit-1x8-magicoder-formal', 'model': config['base'], 'dtype': 'auto'},
        {'run_name': f'{prefix}-aqlm-2bit-1x16-magicoder-formal', 'model': config['donor'], 'dtype': 'auto'},
    ]


def profile_lines(config: dict[str, Any], baselines: list[dict[str, Any]],
                  items: list[dict[str, Any]], plan_path: Path) -> list[str]:
    disable_thinking = config.get('disable_thinking', True)
    if not isinstance(disable_thinking, bool):
        raise ValueError('disable_thinking must be a boolean')
    lines = ['#!/usr/bin/env bash', '', f"PROFILE_NAME={quote_bash(config['profile_name'])}",
             f'DISABLE_THINKING={int(disable_thinking)}', '',
             '# Frozen source selectors; no target-model task feedback or retraining.',
             '# Source BPW anchors are mapped to native target budgets, rounded to two decimals.',
             f'# Plan: {plan_path}', 'RUN_SPECS=(']
    for item in baselines + items:
        lines.append('  ' + quote_bash(f"{item['run_name']}|{item['model']}|{item.get('dtype', 'auto')}|none"))
        if 'target_bpw' in item:
            lines.append(f"  # target_bpw={item['target_bpw']:.2f} estimated_bpw={item['bpw']:.6f} "
                         f"modules={len(item['selected_modules'])} signature={item['signature']}")
    return lines + [')', '']


def main():
    parser = argparse.ArgumentParser(description='Export frozen source selectors to dense Qwen3/Llama; no fitting or task labels.')
    parser.add_argument('--config', default='analyse/calibration_selector/configs/qwen3_14b_frozen_transfer.json')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    config_path = Path(resolve(args.config))
    cfg = json.loads(config_path.read_text())
    outputs = {key: Path(resolve(cfg[key])) for key in ('output_table', 'output_plan', 'output_profile')}
    if len(set(outputs.values())) != 3:
        raise ValueError('Use distinct output paths')
    if not args.overwrite and any(path.exists() for path in outputs.values()):
        raise FileExistsError('Export exists; use new paths or explicit --overwrite')
    for key in ('source_base', 'source_donor', 'base', 'donor', 'fp16', 'drift'):
        cfg[key] = resolve(cfg[key])
    for name in cfg['selectors']:
        cfg['selectors'][name] = resolve(cfg['selectors'][name])
    if any(c in cfg['profile_name'] + cfg['run_prefix'] for c in '\n\r|;'):
        raise ValueError('Unsafe profile/run name')
    low, high = [json.loads((Path(cfg[key]) / 'config.json').read_text()) for key in ('base', 'donor')]
    for key in ('model_type', 'num_hidden_layers', 'hidden_size', 'intermediate_size', 'head_dim',
                'num_attention_heads', 'num_key_value_heads', 'vocab_size'):
        if low.get(key) != high.get(key):
            raise ValueError(f'Base/donor architecture mismatch: {key}')
    expected_type = cfg.get('expected_model_type', 'qwen3')
    if expected_type not in ('qwen3', 'llama') or low['model_type'] != expected_type:
        raise ValueError(f'Expected supported dense {expected_type} checkpoints')
    if expected_type == 'llama' and ('baseline_prefix' not in cfg or cfg.get('disable_thinking') is not False):
        raise ValueError('Llama exports require an explicit baseline_prefix and disable_thinking=false')
    for model, bits in ((low, 8), (high, 16)):
        q = model['quantization_config']
        if (q['quant_method'], q['num_codebooks'], q['nbits_per_codebook'],
                q['in_group_size'], q['out_group_size']) != ('aqlm', 1, bits, 8, 1):
            raise ValueError('Expected standard AQLM 1x8 and 1x16 checkpoints')
    source = Catalog.from_checkpoints(cfg['source_base'], cfg['source_donor'])
    target = Catalog.from_checkpoints(cfg['base'], cfg['donor'])
    data = json.loads(Path(cfg['drift']).read_text())
    if data.get('kind') != 'module_calibration_features_v1':
        raise ValueError('Unexpected drift format')
    if data['num_samples_used'] != 32 or data['tokens_per_sample'] != 1024:
        raise ValueError('Expected s32-t1024 calibration features')
    for field in ('base', 'donor'):
        if resolve(data[field]) != cfg[field]:
            raise ValueError(f'Drift {field} does not match checkpoint')
    calibration = load_calibration_features(cfg['drift'])
    if set(calibration) != set(target.costs) or len(data['features']) != len(target.costs):
        raise ValueError('Drift must cover every module exactly once')
    for key, features in calibration.items():
        if features.get('calib_calls') != 32 or not all(math.isfinite(float(v)) for v in features.values()):
            raise ValueError(f'Incomplete/non-finite drift: {key}')
    rows, mappings = map_rows(cfg, source, target, calibration)
    selector_hashes = {name: file_digest(path) for name, path in cfg['selectors'].items()}
    items = []
    for name, path in cfg['selectors'].items():
        model = json.loads(Path(path).read_text())
        # Strictly checks the complete frozen feature schema before scoring; no zero-filled missing drift.
        predict_rows(rows, model)
        for mapping in mappings:
            anchor, physical = mapping['selector_target_bpw'], mapping['allocation_target_bpw']
            item = allocate_model(rows, model, target, physical)
            item.update(variant=name, selector_target_bpw=anchor,
                        run_name=f"{cfg['run_prefix']}-{name}-src{anchor:.2f}-target{physical:.2f}")
            items.append(item)
            print(f"{name} source_anchor={anchor:.2f} target={physical:.2f} "
                  f"estimated_bpw={item['bpw']:.6f} modules={len(item['selected_modules'])}")
    seeds = cfg['random_seeds']
    if len(set(seeds)) != len(seeds):
        raise ValueError('Duplicate random seeds')
    for mapping in mappings:
        physical = mapping['allocation_target_bpw']
        for seed in seeds:
            item = random_item(target, physical, seed)
            item['run_name'] = f"{cfg['run_prefix']}-random-target{physical:.2f}-seed{seed}"
            items.append(item)
    baselines = export_baselines(cfg)
    if len({item['run_name'] for item in baselines + items}) != len(baselines + items):
        raise ValueError('Duplicate run names')
    if any(file_digest(cfg['selectors'][name]) != value for name, value in selector_hashes.items()):
        raise RuntimeError('Frozen selector changed during export')
    table = outputs['output_table']
    table.parent.mkdir(parents=True, exist_ok=True)
    temporary = table.with_suffix('.jsonl.tmp')
    with temporary.open('w') as handle:
        for row in rows:
            handle.write(json.dumps(row, allow_nan=False) + '\n')
    temporary.replace(table)
    plan = {'policy': ALLOCATOR, 'task_labels_used': False, 'selector_weights_updated': False,
            'config': cfg, 'config_sha256': file_digest(config_path), 'selector_sha256': selector_hashes,
            'drift_sha256': file_digest(cfg['drift']), 'table_sha256': file_digest(table),
            'params': target.params, 'mappings': mappings, 'baselines': baselines, 'selected': items,
            'checkpoint_signatures': {key: checkpoint_signature(cfg[key]) for key in ('base', 'donor')}}
    write_json(outputs['output_plan'], plan)
    lines = profile_lines(cfg, baselines, items, outputs['output_plan'])
    profile = outputs['output_profile']
    profile.parent.mkdir(parents=True, exist_ok=True)
    profile.write_text('\n'.join(lines))
    print(f"Wrote {table}\nWrote {outputs['output_plan']}\nWrote {profile}; no evaluations started.")


if __name__ == '__main__':
    main()
