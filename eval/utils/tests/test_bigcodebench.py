from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_bigcodebench import compile_status, run_tests  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
PROFILES = ROOT / "eval" / "profiles"


def profile_specs(path: Path, **overrides: str) -> tuple[str, list[str]]:
    env = {**os.environ, **overrides}
    result = subprocess.run(
        ["bash", "-eu", "-c", 'source "$1"; printf "%s\\n" "$PROFILE_NAME" "${RUN_SPECS[@]}"',
         "profile-test", str(path)], cwd="/tmp", env=env, text=True, capture_output=True, check=True,
    )
    lines = result.stdout.splitlines()
    return lines[0], lines[1:]


class BigCodeBenchTests(unittest.TestCase):
    def test_binary_output_does_not_abort_or_change_test_outcome(self):
        task = {"test": "class CandidateTest(unittest.TestCase):\n"
                        "    def test_ok(self):\n        self.assertTrue(True)\n"}
        source = "import sys\nsys.stdout.buffer.write(bytes([31, 139, 255, 10]))\n"
        cfg = {"execution": {"enabled": True, "timeout_seconds": 10}}
        result = run_tests(task, source, cfg)
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["status"], "pass")
        self.assertIn("\ufffd", result["stdout"])
        failure = run_tests(task, source + "raise RuntimeError('candidate failed')\n", cfg)
        self.assertFalse(failure["passed"])
        self.assertEqual(failure["status"], "runtime_error")

    def test_invalid_code_is_failed_without_aborting_evaluation(self):
        self.assertEqual(compile_status("def solve():\n    return 1\n"), (True, ""))
        valid, error = compile_status("def solve(:\n")
        self.assertFalse(valid)
        self.assertTrue(error.startswith("SyntaxError:"))
        for kind in (MemoryError, RecursionError, OverflowError, ValueError):
            with self.subTest(kind=kind), patch("builtins.compile", side_effect=kind("invalid candidate")):
                valid, error = compile_status("candidate")
            self.assertFalse(valid)
            self.assertEqual(error, f"{kind.__name__}: invalid candidate")

    def test_llama_profile_reuses_exact_frozen_allocations(self):
        profile = PROFILES / "sensitivity" / "llama3_8b_instruct_aqlm_bigcodebench_generalization.sh"
        name, specs = profile_specs(profile)
        self.assertEqual(name, "llama3_8b_instruct_aqlm_bigcodebench_generalization")
        self.assertEqual(len(specs), 7)
        self.assertEqual(len({spec.split("|", 1)[0] for spec in specs}), 7)
        baseline = profile_specs(PROFILES / "llama3_8b_instruct.sh")[1]
        baseline += profile_specs(PROFILES / "llama3_8b_instruct_aqlm.sh")[1]
        aligned = profile_specs(PROFILES / "sensitivity" / "llama3_8b_instruct_aqlm_pipeline_selector_aligned.sh")[1]
        selector = [spec for spec in aligned if spec.split("|", 1)[0].endswith("-mlp_rank-target3.85")]
        random = profile_specs(PROFILES / "sensitivity" / "llama3_8b_instruct_aqlm_random_modules.sh")[1]
        random = [spec for spec in random if "-target3.85-baseline-random-modules-" in spec.split("|", 1)[0]]
        self.assertEqual(len(selector), 1)
        self.assertEqual(len(random), 3)
        self.assertEqual(specs, baseline + selector + random)
        for trial, seed in enumerate((1, 2, 3)):
            self.assertIn(f"trial{trial}-seed{seed}", random[trial].split("|", 1)[0])

    def test_fp16_override_is_preserved(self):
        profile = PROFILES / "sensitivity" / "llama3_8b_instruct_aqlm_bigcodebench_generalization.sh"
        _, specs = profile_specs(profile, LLAMA3_MODEL="/tmp/alternate-llama-source")
        self.assertEqual(specs[0].split("|")[1:], ["/tmp/alternate-llama-source", "fp16", "none"])

    def test_qwen_mlp_bigcodebench_reuses_only_two_frozen_source_runs(self):
        name, specs = profile_specs(PROFILES / 'sensitivity/qwen25_coder_14b_instruct_aqlm_mlp_bigcodebench_generalization.sh')
        _, original = profile_specs(PROFILES / 'sensitivity/qwen25_coder_14b_instruct_aqlm_mlp_selector.sh')
        wanted = [spec for spec in original if spec.split('|', 1)[0].endswith(('-target3.2000', '-target3.4800'))]
        self.assertEqual(name, 'qwen25_coder_14b_instruct_aqlm_mlp_bigcodebench_generalization')
        self.assertEqual(specs, wanted)
        self.assertEqual(len(specs), 2)


if __name__ == "__main__":
    unittest.main()
