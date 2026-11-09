from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from transformers import AutoTokenizer

from eval.utils.generation_tokens import decode_continuation, tokenize_prompt

MODEL = Path('/data/vlm/.cache/huggingface/hub/models--mistralai--Mistral-7B-Instruct-v0.3/snapshots/c170c708c41dac9275d15a8fff4eca08d52bab71')


class GenerationTokenTests(unittest.TestCase):
    def test_existing_model_families_keep_identical_calls(self):
        for family in ('llama', 'qwen2', 'qwen3'):
            model = SimpleNamespace(config=SimpleNamespace(model_type=family))
            tokenizer = Mock()
            tokenize_prompt(model, tokenizer, 'prompt')
            tokenizer.assert_called_once_with('prompt', return_tensors='pt')
            decode_continuation(model, tokenizer, [1, 2], [1, 2, 3, 4])
            tokenizer.decode.assert_called_once_with([3, 4], skip_special_tokens=True)

    def test_prefix_mismatch_is_not_silently_repaired(self):
        model = SimpleNamespace(config=SimpleNamespace(model_type='mistral'))
        tokenizer = Mock()
        tokenizer.decode.side_effect = ['prompt', 'different']
        with self.assertRaisesRegex(ValueError, 'input prefix'):
            decode_continuation(model, tokenizer, [1], [1, 2])

    @unittest.skipUnless((MODEL / 'tokenizer.json').exists(), 'Local Mistral tokenizer required')
    def test_native_chat_has_one_bos_and_completion_keeps_indentation(self):
        tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        model = SimpleNamespace(config=SimpleNamespace(model_type='mistral'))
        prompt = tokenizer.apply_chat_template([dict(role='user', content='Write add(a, b).')],
                                               tokenize=False, add_generation_prompt=True)
        tokens = tokenize_prompt(model, tokenizer, prompt).input_ids[0].tolist()
        self.assertEqual(tokens[0], tokenizer.bos_token_id)
        self.assertNotEqual(tokens[1], tokenizer.bos_token_id)
        prompt = 'def add(a, b):\n'
        text = '    value = a + b\n    return value\n'
        prefix = tokenize_prompt(model, tokenizer, prompt).input_ids[0].tolist()
        complete = tokenize_prompt(model, tokenizer, prompt + text).input_ids[0].tolist()
        self.assertEqual(complete[:len(prefix)], prefix)
        actual = decode_continuation(model, tokenizer, prefix, complete)
        self.assertEqual(actual, text)
        self.assertNotEqual(tokenizer.decode(complete[len(prefix):], skip_special_tokens=True), text)
        compile(prompt + actual, '<candidate>', 'exec')


if __name__ == '__main__':
    unittest.main()
