"""Mistral source-model CUDA/activation checks; no quantization or benchmark training."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from quant.aqlm_compat.smoke_qwen3_hf import (  # noqa: E402
    TASKS, check_source, numerical_checks, relative_error, source_from_text,
)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--calibration', required=True)
    parser.add_argument('--backend-root', default=str(ROOT.parent / 'AQLM'))
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError('A visible CUDA GPU is required')
    sys.path.insert(0, args.backend_root)
    spec = importlib.util.spec_from_file_location('mistral_backend_check', Path(args.backend_root) / 'main.py')
    backend = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backend)
    from src.modelutils import get_model

    torch.cuda.reset_peak_memory_stats()
    model = get_model(args.model, dtype='bfloat16', attn_implementation='eager').to('cuda:0').eval()
    if model.config.model_type != 'mistral':
        raise ValueError('Expected a Mistral source model')
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    numerical = numerical_checks(model, tokenizer)
    samples = torch.load(args.calibration, map_location='cpu', weights_only=True)[:2]
    samples = [sample[:, :128].to('cuda:0') for sample in samples]
    reference = torch.cat([model.model(input_ids=ids, attention_mask=torch.ones_like(ids),
                                      use_cache=False).last_hidden_state for ids in samples])
    inps, kwargs = backend.get_inps(model, samples, 128, [torch.device('cuda:0')], True)
    for layer in model.model.layers:
        outs = torch.empty_like(inps[0], pin_memory=True)
        backend.update_outs(layer, inps[0], outs, False, **kwargs)
        inps = [outs]
    replay = model.model.norm(inps[0].to('cuda:0'))
    torch.testing.assert_close(replay, reference, atol=.0625, rtol=.02)
    replay_error = relative_error(replay, reference)
    generations = []
    for task in TASKS:
        if task['mode'] == 'chat':
            prompt = tokenizer.apply_chat_template([
                dict(role='system', content='You are an expert Python programmer. Return only Python code.'),
                dict(role='user', content=task['prompt'])], tokenize=False, add_generation_prompt=True)
        else:
            prompt = task['prompt']
        inputs = tokenizer(prompt, return_tensors='pt',
                           add_special_tokens=task['mode'] != 'chat').to('cuda:0')
        ids = inputs.input_ids[0]
        if ids[0].item() != tokenizer.bos_token_id or ids[1].item() == tokenizer.bos_token_id:
            raise AssertionError('Expected exactly one leading BOS')
        output = model.generate(**inputs, max_new_tokens=192, do_sample=False, repetition_penalty=1.0,
                                pad_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id)
        # SentencePiece-style decoding can strip the first continuation space
        # if the suffix is decoded alone. Preserve the actual token context.
        prefix = tokenizer.decode(inputs.input_ids[0], skip_special_tokens=True,
                                  clean_up_tokenization_spaces=False)
        complete = tokenizer.decode(output[0], skip_special_tokens=True,
                                    clean_up_tokenization_spaces=False)
        if not complete.startswith(prefix):
            raise AssertionError('Decoded generation no longer starts with the input prefix')
        text = complete[len(prefix):]
        source = source_from_text(task, text)
        result = check_source(task, source)
        generations.append(dict(name=task['name'], mode=task['mode'], generation=text, result=result))
        print(f"Synthetic check {task['name']}: {result['status']}", flush=True)
    report = dict(model=args.model, dtype='bfloat16', attention='eager', numerical=numerical,
                  layer_replay_error=replay_error, synthetic_generations=generations,
                  cuda_peak_gib=torch.cuda.max_memory_allocated() / 1024**3,
                  decode_mode='contextual_prefix', quantization_started=False, benchmark_feedback_used=False)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(f'Wrote {destination}; source model checks only.')


if __name__ == '__main__':
    main()
