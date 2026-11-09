"""Read-only checks before launching formal Mistral AQLM quantization."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch


FORMAL_SETTINGS = {'num_codebooks': 1, 'in_group_size': 8, 'out_group_size': 1,
                   'nsamples': 1024, 'val_size': 128, 'model_seqlen': 4096,
                   'finetune_batch_size': 32, 'finetune_max_epochs': 10,
                   'finetune_early_stop': 3, 'finetune_keep_best': True,
                   'local_batch_size': 1, 'offload_activations': True,
                   'attn_implementation': 'eager', 'dtype': 'bfloat16', 'seed': 0,
                   'max_epochs': 1000, 'steps_per_epoch': 100, 'init_max_iter': 100,
                   'relative_mse_tolerance': .01, 'lr': 1e-4, 'finetune_lr': 1e-5}


def launch_identity(model: Path, calibration: Path, codebook_bits: int):
    return {**FORMAL_SETTINGS, 'nbits_per_codebook': codebook_bits,
            'model_path': str(model.resolve()), 'dataset': str(calibration.resolve()),
            'calibration_sha256': hashlib.sha256(calibration.read_bytes()).hexdigest(),
            'model_config_sha256': hashlib.sha256((model / 'config.json').read_bytes()).hexdigest(),
            'tokenizer_config_sha256': hashlib.sha256((model / 'tokenizer_config.json').read_bytes()).hexdigest()}


def validate(model: Path, calibration: Path, output: Path, *, resume: bool = False, codebook_bits: int = 8):
    model = model.resolve()
    if output.resolve() == model:
        raise ValueError('Source model and quantization output must differ')
    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError(f'Nonempty output directory: {output}; use a new path or explicit --resume')
    if resume and not any(output.glob('*.pth')):
        raise FileNotFoundError(f'No layer checkpoints to resume: {output}; omit --resume for a fresh run')
    config = json.loads((model / 'config.json').read_text())
    expected = {'model_type': 'mistral', 'hidden_size': 4096, 'intermediate_size': 14336,
                'num_hidden_layers': 32, 'num_attention_heads': 32, 'num_key_value_heads': 8,
                'vocab_size': 32768, 'tie_word_embeddings': False, 'sliding_window': None}
    for key, value in expected.items():
        if key not in config or config[key] != value:
            raise ValueError(f'Expected Mistral-7B-v0.3 config {key}={value!r}; got {config.get(key)!r}')
    if config.get('quantization_config'):
        raise ValueError('Formal quantization requires the original high-precision source model')
    index = json.loads((model / 'model.safetensors.index.json').read_text())
    for shard in set(index['weight_map'].values()):
        if not (model / shard).is_file():
            raise FileNotFoundError(f'Missing HF weight shard: {model / shard}')
    roles = ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj',
             'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj')
    if any(f'model.layers.{layer}.{role}.weight' not in index['weight_map']
           for layer in range(32) for role in roles):
        raise ValueError('HF weight index does not cover all 224 supported linear modules')
    data = torch.load(calibration, map_location='cpu', weights_only=True)
    if not isinstance(data, list) or len(data) != 1024:
        raise ValueError('Expected exactly 1024 calibration sequences')
    for position, tensor in enumerate(data):
        if not isinstance(tensor, torch.Tensor) or tensor.shape != (1, 4096) or tensor.dtype != torch.int64:
            raise ValueError(f'Invalid calibration sequence at {position}')
        if tensor.min().item() < 0 or tensor.max().item() >= config['vocab_size']:
            raise ValueError(f'Out-of-vocabulary calibration token at {position}')
    meta = json.loads(calibration.with_suffix(calibration.suffix + '.meta.json').read_text())
    if (Path(meta['model']).resolve() != model or meta['num_samples'] != 1024
            or meta['model_seqlen'] != 4096 or meta['seed'] != 0
            or meta.get('add_eos_between_samples') is not False):
        raise ValueError('Calibration metadata does not match source model/formal settings')
    if resume:
        # AQLM writes args.pt only after all layers finish. Record launch settings
        # beforehand so an interrupted run can still be resumed safely.
        prior = json.loads((output / 'formal_launch.json').read_text())
        if prior != launch_identity(model, calibration, codebook_bits):
            raise ValueError('Resume inputs/quantization settings differ from formal_launch.json')
        if (output / 'args.pt').exists():
            saved = torch.load(output / 'args.pt', map_location='cpu', weights_only=False)
            if any(saved.get(key) != value for key, value in FORMAL_SETTINGS.items()):
                raise ValueError('Saved args.pt differs from formal quantization settings')
            if saved.get('nbits_per_codebook') != codebook_bits:
                raise ValueError('Resume codebook width differs from args.pt')
    return {'model_type': config['model_type'], 'layers': 32, 'linear_modules': 224,
            'calibration_sequences': len(data), 'sequence_length': 4096, 'seed': 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--calibration', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--codebook-bits', type=int, choices=(8, 16), required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--record-launch', action='store_true')
    args = parser.parse_args()
    checks = validate(args.model, args.calibration, args.output, resume=args.resume,
                      codebook_bits=args.codebook_bits)
    if args.record_launch and not args.resume:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / 'formal_launch.json').write_text(
            json.dumps(launch_identity(args.model, args.calibration, args.codebook_bits), indent=2) + '\n')
    print('Mistral formal preflight passed: ' + json.dumps(checks))


if __name__ == '__main__':
    main()
