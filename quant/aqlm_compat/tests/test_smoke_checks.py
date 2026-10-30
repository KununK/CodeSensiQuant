import importlib.util
import unittest
from pathlib import Path


path = Path(__file__).resolve().parents[1] / 'smoke_qwen3_hf.py'
spec = importlib.util.spec_from_file_location('qwen3_smoke', path)
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


class SmokeChecksTests(unittest.TestCase):
    def test_correct_and_incorrect_function(self):
        task = smoke.TASKS[0]
        self.assertTrue(smoke.check_source(task, 'def add(a,b): return a+b')['passed'])
        self.assertFalse(smoke.check_source(task, 'def add(a,b): return a-b')['passed'])

    def test_completion_stops_before_next_definition(self):
        task = smoke.TASKS[4]
        source = smoke.source_from_text(task, '    return s[::-1]\n\ndef unfinished(')
        self.assertTrue(smoke.check_source(task, source)['passed'])

    def test_example_print_does_not_reject_correct_function(self):
        task = smoke.TASKS[4]
        source = smoke.source_from_text(task, '    return s[::-1]\n\nprint(reverse_string("abc"))\n```')
        self.assertTrue(smoke.check_source(task, source)['passed'])

    def test_rejects_imports_and_invalid_syntax(self):
        task = smoke.TASKS[0]
        self.assertEqual(smoke.check_source(task, 'import os')['status'],
                         'imports_disallowed_in_synthetic_smoke')
        self.assertEqual(smoke.check_source(task, 'def add(')['status'], 'syntax_error')


if __name__ == '__main__':
    unittest.main()
