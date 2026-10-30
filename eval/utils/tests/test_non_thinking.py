from __future__ import annotations

import argparse
import copy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_bigcodebench as bcb
import run_mbpp as mbpp
import run_mbppplus as mbppplus

ROOT = Path(__file__).resolve().parents[3]


class FakeTokenizer:
    chat_template = 'template'

    def apply_chat_template(self, messages, **kwargs):
        self.kwargs = kwargs
        return 'rendered'


class ThinkingTest(unittest.TestCase):
    def test_explicit_flag_is_recorded_and_passed_only_when_requested(self):
        task = {'prompt': 'Write a function.', 'test_list': ['assert f() == 1'],
                'instruct_prompt': 'Write a function.'}
        args = argparse.Namespace(model=None, dtype=None, quantization=None, limit=None, output_dir=None,
                                  no_resume=False, bcb_split=None, dataset_split=None, disable_thinking=False)
        for runner, filename in ((mbpp, 'mbpp.yaml'), (mbppplus, 'mbppplus.yaml'), (bcb, 'bigcodebench.yaml')):
            original = runner.load_config(ROOT / 'eval/utils' / filename)
            cfg = runner.apply_overrides(copy.deepcopy(original), args)
            self.assertNotIn('enable_thinking', cfg['prompt'])
            cfg['prompt']['use_chat_template'] = True
            tokenizer = FakeTokenizer()
            builder_args = (task, tokenizer, cfg) if runner is bcb else (task, tokenizer, cfg, [])
            self.assertEqual(runner.build_prompt(*builder_args), 'rendered')
            self.assertNotIn('enable_thinking', tokenizer.kwargs)
            args.disable_thinking = True
            cfg = runner.apply_overrides(cfg, args)
            runner.build_prompt(*builder_args)
            self.assertIs(tokenizer.kwargs['enable_thinking'], False)
            self.assertIs(cfg['prompt']['enable_thinking'], False)
            args.disable_thinking = False

    def test_batch_profile_flag_routes_to_chat_runners_not_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            profile = Path(tmp) / 'profile.sh'
            profile.write_text('PROFILE_NAME=test\nDISABLE_THINKING=1\nRUN_SPECS=("test|dummy|auto|none")\n')
            command = '''
source "$1"
mkdir() { :; }
tee() { /bin/cat; }
fake_python() { printf '%s\\n' "$@"; }
PYTHON_BIN=fake_python
run_basic_matrix full test "$2" config.yaml unused unused
'''
            for runner in ('run_mbpp.py', 'run_mbppplus.py', 'run_bigcodebench.py', 'run_humaneval.py'):
                import os
                result = subprocess.run(['bash', '-c', command, 'test', str(ROOT / 'eval/batch/common.sh'), runner],
                                        env={**os.environ, 'MODEL_PROFILE': str(profile), 'LIMIT': '', 'RUN_FILTER': ''},
                                        text=True, capture_output=True, check=True)
                self.assertEqual('--disable-thinking' in result.stdout.splitlines(), runner != 'run_humaneval.py')


if __name__ == '__main__':
    unittest.main()
