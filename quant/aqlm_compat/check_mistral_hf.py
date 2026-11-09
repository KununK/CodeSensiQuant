"""Audit converted Mistral weights and optionally exercise CUDA inference."""
from __future__ import annotations

import argparse
import ast
import json
import sys
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from eval.utils.generation_tokens import decode_continuation, tokenize_prompt
from quant.aqlm_compat.preflight_mistral import FORMAL_SETTINGS
from quant.aqlm_compat.smoke_qwen3_hf import TASKS, check_source, numerical_checks, source_from_text


def audit(checkpoint: Path, model_path: Path):
    args = torch.load(checkpoint / 'args.pt', map_location='cpu', weights_only=False)
    for key, value in FORMAL_SETTINGS.items():
        if args.get(key) != value:
            raise ValueError(f'Non-formal quantization setting: {key}={args.get(key)!r}')
    config = json.loads((model_path / 'config.json').read_text())
    if config['model_type'] != 'mistral' or config['num_hidden_layers'] != 32:
        raise ValueError('Expected a 32-layer Mistral checkpoint')
    bits = args['nbits_per_codebook']
    quant = config['quantization_config']
    if bits not in (8, 16) or any(quant[key] != value for key, value in
            dict(quant_method='aqlm', nbits_per_codebook=bits, num_codebooks=1,
                 in_group_size=8, out_group_size=1).items()):
        raise ValueError('Quantization metadata mismatch')
    source = Path(args['model_path'])
    original_tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    converted_tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    # save_pretrained modernizes JSON serialization and moves the template to
    # chat_template.jinja. Compare the loaded tokenization pipeline, not bytes.
    if (json.loads(original_tokenizer.backend_tokenizer.to_str())
            != json.loads(converted_tokenizer.backend_tokenizer.to_str())
            or original_tokenizer.chat_template != converted_tokenizer.chat_template
            or original_tokenizer.special_tokens_map != converted_tokenizer.special_tokens_map):
        raise ValueError('Converted tokenizer behavior differs from source')
    expected_keys = set()
    layers = []
    with ExitStack() as stack:
        handles = [stack.enter_context(safe_open(path, framework='pt', device='cpu'))
                   for path in sorted(model_path.glob('*.safetensors'))]
        tensors = {}
        for handle in handles:
            for key in handle.keys():
                if key in tensors:
                    raise ValueError(f'Duplicate HF tensor: {key}')
                tensors[key] = handle

        def compare(key, original):
            expected_keys.add(key)
            actual = tensors[key].get_tensor(key)
            if original.is_floating_point():
                expected = original.half()
                if not torch.isfinite(actual).all() or not torch.isfinite(original).all():
                    raise ValueError(f'Non-finite tensor: {key}')
            else:
                if original.min() < 0 or original.max() >= 2**bits:
                    raise ValueError(f'Code index outside codebook: {key}')
                expected = original.to(torch.int8 if bits == 8 else torch.int16)
            if actual.dtype != expected.dtype or not torch.equal(actual, expected):
                raise ValueError(f'Conversion changed tensor: {key}')

        for index in range(32):
            layer = torch.load(checkpoint / f'{index}.pth', map_location='cpu', weights_only=False)
            count = 0
            for module in layer.modules():
                if type(module).__name__ == 'QuantizedWeight':
                    count += 1
                    if tuple(module.codebooks.shape) != (1, 2**bits, 1, 8):
                        raise ValueError(f'Unexpected codebook shape in layer {index}')
            if count != 7:
                raise ValueError(f'Layer {index} contains {count}, not seven quantized modules')
            for name, parameter in layer.named_parameters():
                compare(f'model.layers.{index}.' + name.replace('quantized_weight.', ''), parameter.detach())
            layers.append(dict(layer=index, quantized_modules=count, exact_hf_match=True))
            del layer
        unquantized = torch.load(checkpoint / 'not_quantized_weights.pt', map_location='cpu', weights_only=True)
        for key, value in unquantized.items():
            compare(key, value)
        if expected_keys != set(tensors):
            raise ValueError(f'HF tensor coverage mismatch: {expected_keys ^ set(tensors)}')
        tensor_bytes = sum(tensors[key].get_tensor(key).nbytes for key in tensors)
    log = ROOT / 'quant/logs/aqlm' / (checkpoint.name + '.log')
    metrics = []
    for line in log.read_text().replace('\r', '\n').splitlines():
        if line.startswith("{'out_loss':"):
            metrics.append(ast.literal_eval(line))
    if len(metrics) != 32 or [item['Step'] for item in metrics] != list(range(32)):
        raise ValueError('Formal log does not contain all 32 completed layer metrics')
    return dict(codebook_bits=bits, layers=layers, quantized_modules=224,
                all_tensors_exact_after_fp16_cast_and_signed_packing=True,
                tensor_count=len(expected_keys), tensor_bytes=tensor_bytes,
                tensor_gib=tensor_bytes / 2**30, quantization_args=args,
                layer_metrics=metrics)


@torch.inference_mode()
def cuda_check(path: Path):
    torch.manual_seed(0)
    torch.cuda.reset_peak_memory_stats()
    model, loading = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float16, device_map={'': 'cuda:0'}, attn_implementation='eager',
        local_files_only=True, output_loading_info=True)
    model.eval()
    problems = {key: loading[key] for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')
                if loading.get(key)}
    if problems:
        raise ValueError(f'HF loading mismatch: {problems}')
    quantized = [m for m in model.modules() if type(m).__module__.startswith('aqlm.')
                 and type(m).__name__ == 'QuantizedLinear']
    if len(quantized) != 224 or not isinstance(model.lm_head, torch.nn.Linear):
        raise ValueError('Incorrect quantized module/output-head coverage')
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    result = dict(numerical=numerical_checks(model, tokenizer), synthetic_tasks=[])
    for task in TASKS:
        prompt = task['prompt']
        if task['mode'] == 'chat':
            prompt = tokenizer.apply_chat_template([
                dict(role='system', content='You are an expert Python programmer. Return only Python code.'),
                dict(role='user', content=prompt)], tokenize=False, add_generation_prompt=True)
        inputs = tokenize_prompt(model, tokenizer, prompt).to('cuda:0')
        ids = inputs.input_ids[0]
        if ids[0].item() != tokenizer.bos_token_id or ids[1].item() == tokenizer.bos_token_id:
            raise ValueError('Expected exactly one leading BOS')
        output = model.generate(**inputs, max_new_tokens=192, do_sample=False,
                                pad_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id)
        text = decode_continuation(model, tokenizer, ids, output[0])
        source = source_from_text(task, text)
        row = dict(name=task['name'], mode=task['mode'], generation=text,
                   check=check_source(task, source))
        result['synthetic_tasks'].append(row)
        print(f"Synthetic {task['name']}: {row['check']['status']}", flush=True)
    result['passed'] = sum(row['check']['passed'] for row in result['synthetic_tasks'])
    result['cuda_peak_gib'] = torch.cuda.max_memory_allocated() / 2**30
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--backend-root', default=str(ROOT.parent / 'AQLM'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cuda', action='store_true')
    args = parser.parse_args()
    sys.path.insert(0, args.backend_root)
    torch.set_num_threads(4)
    result = dict(schema='codesensiquant.mistral_hf_check.v1', checkpoint=str(args.checkpoint),
                  model=str(args.model), weights=audit(args.checkpoint, args.model),
                  protocol='synthetic_sanity_only_not_selector_feedback')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, default=str, allow_nan=False) + '\n')
    if args.cuda:
        result['cuda'] = cuda_check(args.model)
        args.output.write_text(json.dumps(result, indent=2, default=str, allow_nan=False) + '\n')
    print(f'Weight audit passed; report: {args.output}', flush=True)


if __name__ == '__main__':
    main()
