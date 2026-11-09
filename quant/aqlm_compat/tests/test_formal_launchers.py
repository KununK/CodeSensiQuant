import os
import shlex
import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]


def command(script, bits, *extra):
    result = subprocess.run(['bash', str(ROOT / 'quant/aqlm_compat' / script), str(bits), *extra],
                            env=dict(os.environ, DRY_RUN='1'), capture_output=True, text=True, check=True)
    return shlex.split(result.stdout.splitlines()[0].removeprefix('Command:'))


class FormalLauncherTests(unittest.TestCase):
    def test_llama31_keeps_qwen_formal_algorithm_settings(self):
        for bits in (1, 2):
            qwen = command('quantize_qwen3_14b.sh', bits)
            llama = command('quantize_llama31_8b.sh', bits)
            start = qwen.index('--num_codebooks=1')
            self.assertEqual(qwen[start:], llama[llama.index('--num_codebooks=1'):])
            for setting in ('--nsamples=1024', '--val_size=128', '--model_seqlen=4096',
                            '--finetune_batch_size=32', '--finetune_max_epochs=10',
                            '--finetune_early_stop=3', '--relative_mse_tolerance=0.01',
                            '--dtype=bfloat16', '--offload_activations'):
                self.assertIn(setting, llama)

    def test_bit_widths_and_output_names(self):
        for bits, width in ((1, 8), (2, 16)):
            args = command('quantize_llama31_8b.sh', bits)
            self.assertIn(f'--nbits_per_codebook={width}', args)
            self.assertIn('Llama-3.1-8B-Instruct', args[2])
            self.assertIn('magicoder-llama31-8b-instruct-1024x4096.pth', args[3])
            destination = args[args.index('--save') + 1]
            self.assertTrue(destination.endswith(
                f'meta-llama-3.1-8b-instruct-aqlm-{bits}bit-1x{width}-magicoder-formal'))
            self.assertNotIn('--resume', args)

    def test_resume_is_explicit(self):
        args = command('quantize_llama31_8b.sh', 1, '--resume')
        self.assertEqual(args[-1], '--resume')

    def test_mistral_matches_formal_algorithm_and_uses_distinct_paths(self):
        for bits, width in ((1, 8), (2, 16)):
            reference = command('quantize_llama31_8b.sh', bits)
            args = command('quantize_mistral7b_v03.sh', bits)
            self.assertEqual(args[args.index('--num_codebooks=1'):],
                             reference[reference.index('--num_codebooks=1'):])
            self.assertIn('Mistral-7B-Instruct-v0.3', args[2])
            self.assertIn('magicoder-mistral7b-instruct-v03-1024x4096.pth', args[3])
            self.assertTrue(args[args.index('--save') + 1].endswith(
                f'mistral-7b-instruct-v0.3-aqlm-{bits}bit-1x{width}-magicoder-formal'))
            self.assertNotIn('--resume', args)
            self.assertEqual(command('quantize_mistral7b_v03.sh', bits, '--resume')[-1], '--resume')

    def test_mistral_rejects_accidental_smoke_overrides(self):
        for extra in (('--finetune_max_epochs=1',), ('--resume', '--finetune_batch_size=4')):
            result = subprocess.run(['bash', str(ROOT / 'quant/aqlm_compat/quantize_mistral7b_v03.sh'), '1', *extra],
                                    env=dict(os.environ, DRY_RUN='1'), capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)


if __name__ == '__main__':
    unittest.main()
