from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_gsm8k import build_prompt, extract_answer, validate_resume_protocol  # noqa: E402
from summarize_gsm8k import main as summarize_main  # noqa: E402


class FakeTokenizer:
    chat_template = "fake"

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        self.messages = messages
        return "rendered prompt"


class GSM8KTest(unittest.TestCase):
    def test_extract_answer_prefers_explicit_marker(self) -> None:
        prediction, method = extract_answer("First 12, then 25. Therefore #### $1,234.50")
        self.assertEqual(prediction, "1234.5")
        self.assertEqual(method, "marker")

    def test_extract_answer_supports_boxed_and_last_number(self) -> None:
        self.assertEqual(extract_answer(r"Thus \\boxed{42}")[0], "42")
        self.assertEqual(extract_answer("The final answer is 17.")[0], "17")

    def test_extract_answer_rejects_pathological_numeric_magnitude(self) -> None:
        prediction, method = extract_answer("The final answer is " + "9" * 256)
        self.assertIsNone(prediction)
        self.assertEqual(method, "last_number")

    def test_extract_answer_preserves_large_valid_integer(self) -> None:
        value = "123456789012345678901234567890"
        self.assertEqual(extract_answer(f"#### {value}")[0], value)

    def test_chat_prompt_contains_few_shot_and_target(self) -> None:
        tokenizer = FakeTokenizer()
        config = {
            "prompt": {
                "use_chat_template": True,
                "system": "system",
                "question_template": "{question}",
                "instruction": "finish with marker",
            }
        }
        prompt = build_prompt(
            {"question": "target"},
            tokenizer,
            config,
            [{"question": "example", "answer": "work <<1+1=2>> #### 2"}],
        )
        self.assertEqual(prompt, "rendered prompt")
        self.assertEqual([message["role"] for message in tokenizer.messages], ["system", "user", "assistant", "user"])
        self.assertNotIn("<<", tokenizer.messages[2]["content"])
        self.assertIn("target", tokenizer.messages[-1]["content"])

    def test_resume_rejects_changed_prompt_but_allows_limit_change(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            previous = {
                "run": {"output_dir": str(root), "limit": 32, "resume": False},
                "dataset": {"path": "openai/gsm8k", "split": "test"},
                "model": {"name_or_path": "model"},
                "quantization": {"type": "none"},
                "generation": {"max_new_tokens": 512},
                "prompt": {"instruction": "old"},
            }
            (root / "config.resolved.yaml").write_text(
                yaml.safe_dump(previous), encoding="utf-8"
            )
            current = {**previous, "run": {"output_dir": str(root), "limit": None, "resume": True}}
            validate_resume_protocol(current)
            current = {**current, "prompt": {"instruction": "new"}}
            with self.assertRaisesRegex(ValueError, "evaluation protocol changed in prompt"):
                validate_resume_protocol(current)

    def test_summary_uses_average_ranks_for_ties(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixtures = {
                "base": ("int2-base", None, 10),
                "donor": ("int4-donor", None, 80),
                "layer0": ("int2-restore-l00-int4", 0, 14),
                "layer1": ("int2-restore-l01-int4", 1, 14),
                "layer2": ("int2-restore-l02-int4", 2, 12),
            }
            for dirname, (run_name, _layer, correct) in fixtures.items():
                output = root / dirname
                output.mkdir()
                (output / "summary.json").write_text(
                    json.dumps(
                        {
                            "schema": "codesensiquant.gsm8k.v1",
                            "run_name": run_name,
                            "accuracy": correct / 100,
                            "correct": correct,
                            "evaluated": 100,
                            "missing_predictions": 0,
                            "avg_generation_seconds": 1.0,
                        }
                    ),
                    encoding="utf-8",
                )
            with patch.object(
                sys,
                "argv",
                ["summarize_gsm8k.py", "--root", str(root), "--base-run", "int2-base"],
            ):
                summarize_main()
            ranking = json.loads((root / "ranking.json").read_text(encoding="utf-8"))
            self.assertEqual([row["layer"] for row in ranking["layer_ranking"]], [0, 1, 2])
            self.assertEqual([row["rank"] for row in ranking["layer_ranking"]], [1.5, 1.5, 3.0])
            self.assertTrue((root / "summary.csv").is_file())
            self.assertTrue((root / "ranking.md").is_file())

    def test_summary_degrade_mode_ranks_larger_accuracy_loss_first(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixtures = {
                "base": ("int4-base", 80),
                "unrelated": ("int2-restore-l00-int4", 20),
                "layer0": ("int4-degrade-l00-int2", 75),
                "layer1": ("int4-degrade-l01-int2", 60),
            }
            for dirname, (run_name, correct) in fixtures.items():
                output = root / dirname
                output.mkdir()
                (output / "summary.json").write_text(
                    json.dumps(
                        {
                            "schema": "codesensiquant.gsm8k.v1",
                            "run_name": run_name,
                            "accuracy": correct / 100,
                            "correct": correct,
                            "evaluated": 100,
                            "missing_predictions": 0,
                            "avg_generation_seconds": 1.0,
                        }
                    ),
                    encoding="utf-8",
                )
            with patch.object(
                sys,
                "argv",
                [
                    "summarize_gsm8k.py",
                    "--root",
                    str(root),
                    "--base-run",
                    "int4-base",
                    "--layer-regex",
                    r"degrade-l(\d+)-",
                    "--ranking-mode",
                    "degrade",
                ],
            ):
                summarize_main()
            ranking = json.loads((root / "ranking.json").read_text(encoding="utf-8"))
            self.assertEqual([row["layer"] for row in ranking["layer_ranking"]], [1, 0])
            self.assertEqual(ranking["layer_ranking"][0]["sensitivity_correct"], 20)
            self.assertEqual(len(ranking["results"]), 3)


if __name__ == "__main__":
    unittest.main()
