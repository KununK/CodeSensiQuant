import unittest
from pathlib import Path

from transformers import AutoTokenizer

from quant.make_aqlm_calibration import load_config, row_to_text

ROOT = Path(__file__).resolve().parents[3]
MODEL = Path('/data/vlm/.cache/huggingface/hub/models--mistralai--Mistral-7B-Instruct-v0.3/snapshots/c170c708c41dac9275d15a8fff4eca08d52bab71')


@unittest.skipUnless((MODEL / 'tokenizer_config.json').is_file(), 'Local Mistral tokenizer required')
class MistralTokenizerTests(unittest.TestCase):
    def test_teacher_forced_prompt_keeps_instruction_and_native_special_tokens(self):
        cfg = load_config(ROOT / 'quant/aqlm_compat/mistral7b_v03_magicoder.offline.yaml')['calibration']
        tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, use_fast=False)
        row = dict(instruction='Write add(a, b).', response='def add(a, b):\n    return a + b')
        text = row_to_text(row, tokenizer, cfg)
        self.assertEqual(text.count('You are an expert Python programmer.'), 1)
        ids = tokenizer(text, add_special_tokens=False).input_ids
        native = tokenizer.apply_chat_template([
            dict(role='user', content=cfg['user_template'].format(**row)),
            dict(role='assistant', content=row['response'])], tokenize=True,
            add_generation_prompt=False, return_dict=False)
        self.assertEqual(ids, native)
        self.assertEqual(ids[0], tokenizer.bos_token_id)
        self.assertNotEqual(ids[1], tokenizer.bos_token_id)
        self.assertEqual(ids[-1], tokenizer.eos_token_id)
        self.assertIs(cfg['add_eos_between_samples'], False)


if __name__ == '__main__':
    unittest.main()
