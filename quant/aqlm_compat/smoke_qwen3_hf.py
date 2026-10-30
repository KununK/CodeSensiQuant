"""Small synthetic code/numerical checks; not a benchmark or selector input."""
import argparse
import ast
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


TASKS = [
    dict(name='add', mode='chat', prompt='Write add(a, b) returning their sum.',
         checks='assert candidate(2, 3) == 5\nassert candidate(-4, 1) == -3'),
    dict(name='is_palindrome', mode='chat', prompt='Write is_palindrome(s) returning whether s equals its reverse, case-sensitive.',
         checks="assert candidate('racecar') is True\nassert candidate('python') is False\nassert candidate('') is True"),
    dict(name='factorial', mode='chat', prompt='Write factorial(n) for nonnegative integer n, including factorial(0)=1.',
         checks='assert candidate(0) == 1\nassert candidate(5) == 120\nassert candidate(8) == 40320'),
    dict(name='balanced', mode='chat', prompt='Write balanced(s) returning whether a string of only parentheses is balanced.',
         checks="assert candidate('') is True\nassert candidate('(())()') is True\nassert candidate(')(') is False\nassert candidate('(()') is False"),
    dict(name='reverse_string', mode='completion',
         prompt='def reverse_string(s):\n    """Return the characters of s in reverse order."""\n',
         checks="assert candidate('abc') == 'cba'\nassert candidate('') == ''"),
    dict(name='count_even', mode='completion',
         prompt='def count_even(numbers):\n    """Return the number of even integers in numbers."""\n',
         checks='assert candidate([1, 2, 3, 4, 6]) == 3\nassert candidate([]) == 0\nassert candidate([-2, 0, 1]) == 2'),
]


def source_from_text(task, text):
    if task['mode'] == 'completion':
        for stop in ('\n```', '\nif __name__', '\nclass ', '\ndef '):
            text = text.split(stop)[0]
        return task['prompt'] + text
    match = re.search(r'```(?:python|py)?\s*\n(.*?)```', text, re.S)
    return match.group(1) if match else text.strip()


def check_source(task, source):
    try:
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                return dict(passed=False, status='imports_disallowed_in_synthetic_smoke')
            if isinstance(node, ast.Attribute) and node.attr.startswith('__'):
                return dict(passed=False, status='dunder_disallowed_in_synthetic_smoke')
    except (SyntaxError, MemoryError, RecursionError, OverflowError, ValueError) as exc:
        return dict(passed=False, status='syntax_error', error=str(exc)[:400])
    # Restrict builtins and resources; do not give generated code file/network APIs.
    harness = '''import sys,json,resource,builtins
resource.setrlimit(resource.RLIMIT_CPU,(3,3))
resource.setrlimit(resource.RLIMIT_AS,(512*1024*1024,512*1024*1024))
resource.setrlimit(resource.RLIMIT_FSIZE,(0,0))
request=json.load(sys.stdin)
names="abs all any bool dict enumerate filter float int isinstance len list map max min next print range reversed round set sorted str sum tuple zip Exception ValueError TypeError".split()
namespace={"__builtins__":{name:getattr(builtins,name) for name in names}}
exec(request["source"],namespace)
namespace["candidate"]=namespace[request["name"]]
exec(request["checks"],namespace)
'''
    try:
        result = subprocess.run([sys.executable, '-I', '-c', harness],
                                input=json.dumps(dict(task, source=source)), text=True,
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=5)
        return dict(passed=result.returncode == 0,
                    status='pass' if result.returncode == 0 else 'execution_failed',
                    stderr=result.stderr[-1000:])
    except subprocess.TimeoutExpired:
        return dict(passed=False, status='timeout')


def relative_error(actual, expected):
    actual, expected = actual.float(), expected.float()
    return dict(max_abs=float((actual - expected).abs().max()),
                relative_rms=float((actual - expected).square().mean().sqrt()
                                   / expected.square().mean().sqrt().clamp_min(1e-8)))


@torch.inference_mode()
def numerical_checks(model, tokenizer):
    device = next(model.parameters()).device
    inputs = tokenizer('Write a short Python function that returns the sum of two integers.',
                       return_tensors='pt').to(device)
    prefix = model(**inputs, use_cache=True)
    token = prefix.logits[:, -1:].argmax(-1)
    cached = model(input_ids=token, past_key_values=prefix.past_key_values, use_cache=True).logits[:, -1]
    full_ids = torch.cat((inputs.input_ids, token), dim=1)
    full = model(input_ids=full_ids, attention_mask=torch.ones_like(full_ids), use_cache=False).logits[:, -1]
    cache = relative_error(cached, full)
    cache['argmax_agrees'] = bool(cached.argmax(-1).eq(full.argmax(-1)).all())
    cache['finite'] = bool(torch.isfinite(cached).all() and torch.isfinite(full).all())
    if not cache['finite'] or cache['relative_rms'] > 0.02:
        raise RuntimeError(f'Cached/full logits disagree: {cache}')
    kernels = []
    if getattr(model.config, 'quantization_config', None):
        from aqlm.utils import _dequantize_weight, unpack_int_data
        for name in ('self_attn.q_proj', 'mlp.down_proj'):
            module = model.model.layers[0].get_submodule(name)
            weight = _dequantize_weight(unpack_int_data(module.codes, module.nbits_per_codebook),
                                        module.codebooks, module.scales)
            for tokens in (1, 9):
                value = torch.randn(1, tokens, module.in_features, device=device, dtype=module.codebooks.dtype)
                actual = module(value)
                expected = F.linear(value, weight, module.bias)
                metric = relative_error(actual, expected)
                metric.update(module=name, tokens=tokens)
                kernels.append(metric)
                if not torch.isfinite(actual).all() or metric['relative_rms'] > 0.02:
                    raise RuntimeError(f'AQLM kernel/dequantization mismatch: {metric}')
            del weight
    return dict(cache=cache, kernels=kernels)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--max-new-tokens', type=int, default=256)
    args = parser.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError('This check exercises CUDA inference kernels; a visible GPU is required.')
    torch.cuda.reset_peak_memory_stats()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model, loading = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, device_map={'': 'cuda:0'}, attn_implementation='eager',
        local_files_only=True, output_loading_info=True)
    model.eval()
    problems = {key: loading.get(key) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')
                if loading.get(key)}
    if problems:
        raise RuntimeError(f'Checkpoint loading mismatch: {problems}')
    if not isinstance(model.lm_head, torch.nn.Linear):
        raise RuntimeError('lm_head was unexpectedly quantized.')
    quantized = [module for module in model.modules() if type(module).__module__.startswith('aqlm.')
                 and type(module).__name__ == 'QuantizedLinear']
    if getattr(model.config, 'quantization_config', None) and len(quantized) != 280:
        raise RuntimeError(f'Expected 280 AQLM linear modules, found {len(quantized)}')
    storages = {}
    for tensor in list(model.parameters()) + list(model.buffers()):
        storage = tensor.untyped_storage()
        storages[(str(tensor.device), storage.data_ptr())] = storage.nbytes()
    report = dict(schema='codesensiquant.qwen3_aqlm_smoke.v1', model=args.model,
                  protocol='synthetic_sanity_only_not_a_benchmark', thinking=False,
                  completion_stop_markers=['\n```', '\nif __name__', '\nclass ', '\ndef '],
                  max_new_tokens=args.max_new_tokens, quantized_modules=len(quantized),
                  loaded_tensor_gib=sum(storages.values()) / 2**30,
                  numerical=numerical_checks(model, tokenizer), tasks=[])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for task in TASKS:
        if task['mode'] == 'chat':
            text = tokenizer.apply_chat_template(
                [dict(role='user', content=task['prompt'] +
                      ' Return only the Python function, without imports or explanatory text.')],
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
        else:
            text = task['prompt']
        inputs = tokenizer(text, return_tensors='pt', add_special_tokens=False).to('cuda:0')
        torch.cuda.synchronize()
        start = time.perf_counter()
        generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                                   use_cache=True, pad_token_id=tokenizer.eos_token_id)
        torch.cuda.synchronize()
        tokens = generated[0, inputs.input_ids.shape[1]:]
        raw = tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        row = dict(name=task['name'], mode=task['mode'], raw_text=raw,
                   generation_seconds=time.perf_counter() - start, generated_tokens=len(tokens),
                   hit_length_limit=len(tokens) >= args.max_new_tokens)
        row['source'] = source_from_text(task, raw)
        row['check'] = check_source(task, row['source'])
        report['tasks'].append(row)
        report['passed'] = sum(item['check']['passed'] for item in report['tasks'])
        report['cuda_peak_allocated_gib'] = torch.cuda.max_memory_allocated() / 2**30
        output.write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps({key: row[key] for key in ('name', 'mode', 'generated_tokens', 'hit_length_limit', 'check')}), flush=True)
    print(json.dumps(dict(model=args.model, passed=report['passed'], total=len(TASKS),
                          loaded_tensor_gib=report['loaded_tensor_gib'],
                          cuda_peak_allocated_gib=report['cuda_peak_allocated_gib'],
                          numerical=report['numerical'], output=str(output))), flush=True)


if __name__ == '__main__':
    main()
