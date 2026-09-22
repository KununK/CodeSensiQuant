from __future__ import annotations

import sys
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_perplexity import evaluate_perplexity, load_corpus, summary_matches_config  # noqa: E402
from summarize_perplexity import main as summarize_main  # noqa: E402


class UniformLanguageModel(torch.nn.Module):
    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding = torch.nn.Embedding(vocab_size, 2)
        self.config = SimpleNamespace(use_cache=True)

    def get_input_embeddings(self) -> torch.nn.Module:
        return self.embedding

    def forward(self, input_ids, labels, use_cache=False):
        logits = torch.zeros((*input_ids.shape, self.vocab_size), device=input_ids.device)
        loss = F.cross_entropy(
            logits[:, :-1].reshape(-1, self.vocab_size),
            labels[:, 1:].reshape(-1),
            ignore_index=-100,
        )
        return SimpleNamespace(loss=loss)


class PerplexityTest(unittest.TestCase):
    def test_loads_heldout_manifest_split(self) -> None:
        from analyse.ranking_analysis.data import build_manifest

        manifest = build_manifest(
            domain="code",
            source={"kind": "test"},
            all_texts=["calibration", "held", "out"],
            calibration_indices=[0],
            ppl_indices=[1, 2],
            seed=0,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "texts.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            corpus, metadata = load_corpus(
                {"text_manifest": str(path), "text_split": "ppl_heldout", "separator": "|"}
            )
        self.assertEqual(corpus, "held|out")
        self.assertEqual(metadata["domain"], "code")

    def test_resume_rejects_smoke_result_for_full_run(self) -> None:
        config = {
            "run": {"limit": None},
            "dataset": {
                "path": "wikitext",
                "name": "wikitext-2-raw-v1",
                "split": "test",
                "add_special_tokens": True,
            },
            "model": {"name_or_path": "model", "dtype": "auto"},
            "quantization": {"type": "none"},
            "perplexity": {"sequence_length": 2048, "stride": 2048},
        }
        summary = {
            "schema": "codesensiquant.perplexity.v1",
            "model": "model",
            "dtype": "auto",
            "quantization": "none",
            "dataset": {
                "path": "wikitext",
                "name": "wikitext-2-raw-v1",
                "split": "test",
                "add_special_tokens": True,
            },
            "sequence_length": 2048,
            "stride": 2048,
            "limit": 2,
        }
        self.assertFalse(summary_matches_config(summary, config))
        summary["limit"] = None
        self.assertTrue(summary_matches_config(summary, config))

    def test_non_overlapping_windows_count_only_predicted_tokens(self) -> None:
        metrics = evaluate_perplexity(
            UniformLanguageModel(4),
            torch.arange(11).remainder(4).unsqueeze(0),
            sequence_length=4,
            stride=4,
            show_progress=False,
        )
        self.assertEqual(metrics["num_windows"], 3)
        self.assertEqual(metrics["evaluated_tokens"], 8)
        self.assertAlmostEqual(metrics["ppl"], 4.0, places=6)

    def test_summary_ranks_layer_restores_by_delta_nll(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixtures = {
                "base": ("int2-base", 10.0, 2.0),
                "donor": ("int4-donor", 5.0, 1.5),
                "layer0": ("int2-restore-l00-int4", 8.0, 1.8),
                "layer1": ("int2-restore-l01-int4", 9.0, 1.9),
            }
            for dirname, (run_name, ppl, mean_nll) in fixtures.items():
                output = root / dirname
                output.mkdir()
                (output / "summary.json").write_text(
                    json.dumps(
                        {
                            "run_name": run_name,
                            "ppl": ppl,
                            "mean_nll": mean_nll,
                            "evaluated_tokens": 8,
                            "num_windows": 3,
                            "elapsed_seconds": 1.0,
                        }
                    ),
                    encoding="utf-8",
                )
            with patch.object(
                sys,
                "argv",
                ["summarize_perplexity.py", "--root", str(root), "--base-run", "int2-base"],
            ):
                summarize_main()
            ranking = json.loads((root / "ranking.json").read_text(encoding="utf-8"))
            self.assertEqual([row["layer"] for row in ranking["layer_ranking"]], [0, 1])
            self.assertTrue((root / "summary.csv").is_file())
            self.assertTrue((root / "ranking.md").is_file())

    def test_summary_ranks_layer_degradation_by_nll_increase(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixtures = {
                "base": ("int4-base", 5.0, 1.5),
                "layer0": ("int4-degrade-l00-int2", 8.0, 1.8),
                "layer1": ("int4-degrade-l01-int2", 6.0, 1.6),
            }
            for dirname, (run_name, ppl, mean_nll) in fixtures.items():
                output = root / dirname
                output.mkdir()
                (output / "summary.json").write_text(
                    json.dumps(
                        {
                            "run_name": run_name,
                            "ppl": ppl,
                            "mean_nll": mean_nll,
                            "evaluated_tokens": 8,
                            "num_windows": 3,
                            "elapsed_seconds": 1.0,
                        }
                    ),
                    encoding="utf-8",
                )
            with patch.object(
                sys,
                "argv",
                [
                    "summarize_perplexity.py",
                    "--root", str(root),
                    "--base-run", "int4-base",
                    "--layer-regex", r"degrade-l(\d+)-",
                    "--ranking-mode", "degrade",
                ],
            ):
                summarize_main()
            ranking = json.loads((root / "ranking.json").read_text(encoding="utf-8"))
            self.assertEqual([row["layer"] for row in ranking["layer_ranking"]], [0, 1])
            self.assertAlmostEqual(ranking["layer_ranking"][0]["sensitivity_nll"], 0.3)

    def test_overlapping_windows_score_each_corpus_token_once(self) -> None:
        metrics = evaluate_perplexity(
            UniformLanguageModel(4),
            torch.arange(11).remainder(4).unsqueeze(0),
            sequence_length=4,
            stride=2,
            show_progress=False,
        )
        self.assertEqual(metrics["num_windows"], 5)
        self.assertEqual(metrics["evaluated_tokens"], 10)
        self.assertAlmostEqual(metrics["ppl"], 4.0, places=6)


if __name__ == "__main__":
    unittest.main()
