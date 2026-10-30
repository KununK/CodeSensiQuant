from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from analyse.task_feedback_selector.core import (
    FEATURE_NAMES, allocate, best_trials, build_features, propose_weights, seed_weights,
)
from analyse.task_feedback_selector.io import append_jsonl, digest, read_jsonl, write_json
from analyse.task_feedback_selector.prepare import SCHEMA, make_split, validate_manifest


def task(index: int, prompt: str | None = None):
    return {"task_id": str(index), "prompt": prompt or f"Task {index}",
            "solution": "def f(): return 1", "test_list": ["assert f() == 1"]}


def rows():
    return [{"layer": layer, "module": module, "features": {
        "module_delta_bytes": cost, "calib_delta_rel_mse": layer + cost / 10,
        "calib_delta_cosine": 0.95 - layer / 100,
        "layer_norm_pos": layer / 2,
    }} for layer in range(3) for module, cost in (("self_attn.q_proj", 10), ("mlp.down_proj", 30))]


class DataTests(unittest.TestCase):
    def test_excludes_ids_prompts_and_cross_partition_duplicates(self):
        source = [task(i) for i in range(20)] + [task(99, "  TASK   2 ")]
        forbidden = [task(1), task(90, "TASK 3")]
        result = make_split(source, forbidden, train_size=5, validation_size=5, seed=0)
        chosen = result["train"] + result["validation"]
        self.assertNotIn("1", {t["task_id"] for t in chosen})
        self.assertNotIn("3", {t["task_id"] for t in chosen})
        self.assertEqual(result["eligible_count"], 18)
        self.assertEqual(result, make_split(list(reversed(source)), forbidden,
                                          train_size=5, validation_size=5, seed=0))

    def test_refuses_to_silently_shrink_split(self):
        with self.assertRaises(ValueError):
            make_split([task(1)], [], train_size=1, validation_size=1, seed=0)

    def test_manifest_rejects_test_leakage_and_tampering(self):
        result = {"schema": SCHEMA, **make_split([task(i) for i in range(8)], [task(0)],
                                                train_size=3, validation_size=2, seed=0)}
        result["fingerprint"] = digest(result)
        validate_manifest(result)
        bad = copy.deepcopy(result)
        bad["train"][0] = task(0)
        bad["fingerprint"] = digest({k: v for k, v in bad.items() if k != "fingerprint"})
        with self.assertRaisesRegex(ValueError, "leakage"):
            validate_manifest(bad)
        bad = copy.deepcopy(result)
        bad["seed"] = 2
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            validate_manifest(bad)


class RankerTests(unittest.TestCase):
    def test_allocation_obeys_exact_bytes_and_replays(self):
        r = rows()
        matrix = build_features(r, [.2, .3, .4, .5, .6, .7], [.7, .6, .5, .4, .3, .2])
        allocation = allocate(r, matrix, seed_weights()[0], base_bytes=100, params=100, target_bpw=12)
        used = sum(item["delta_bytes"] for item in allocation["selected_modules"])
        self.assertLessEqual(used, 50)
        self.assertEqual(allocation["bpw"], (100 + used) * 8 / 100)
        self.assertEqual(allocation, allocate(r, matrix, seed_weights()[0], base_bytes=100,
                                             params=100, target_bpw=12))

    def test_role_correction_changes_module_map(self):
        r = rows()
        matrix = build_features(r, [.5] * 6, [.5] * 6)
        weight = [0.0] * len(FEATURE_NAMES)
        weight[FEATURE_NAMES.index("module_role=down_proj")] = 1
        allocation = allocate(r, matrix, weight, base_bytes=100, params=100, target_bpw=12.8)
        self.assertEqual({item["module"] for item in allocation["selected_modules"]}, {"mlp.down_proj"})

    def test_proposals_ignore_validation_feedback(self):
        trials = [{"index": i, "weights": weights, "allocation": {"signature": str(i)},
                   "train": {"passed": i, "test_pass_fraction": .5},
                   "validation": {"passed": 100 - i, "test_pass_fraction": .9}}
                  for i, weights in enumerate(seed_weights())]
        changed = copy.deepcopy(trials)
        for trial in changed:
            trial["validation"]["passed"] = trial["index"]
        self.assertEqual(propose_weights(5, trials, 0), propose_weights(5, changed, 0))
        self.assertEqual([trial["index"] for trial in best_trials(trials, 3)], [4, 3, 2])

    def test_duplicate_bitmaps_do_not_fill_validation_finalists(self):
        trials = [{"index": i, "allocation": {"signature": signature},
                   "train": {"passed": score, "test_pass_fraction": .5}}
                  for i, (signature, score) in enumerate((("a", 3), ("a", 3), ("b", 2)))]
        self.assertEqual([t["index"] for t in best_trials(trials, 3)], [0, 2])


class ResumeTests(unittest.TestCase):
    def test_repairs_only_broken_tail_and_preserves_valid_rows(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "feedback.jsonl"
            path.write_bytes(b'{"task_id":"1"}\n{"task_id":"2"}\n{"task_id":')
            self.assertEqual([r["task_id"] for r in read_jsonl(path, repair_tail=True)], ["1", "2"])
            self.assertEqual(path.read_bytes(), b'{"task_id":"1"}\n{"task_id":"2"}\n')

    def test_complete_last_row_without_newline_is_preserved(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "feedback.jsonl"
            path.write_text('{"task_id":"1"}')
            self.assertEqual(read_jsonl(path, repair_tail=True), [{"task_id": "1"}])
            self.assertTrue(path.read_bytes().endswith(b"\n"))

    def test_interior_corruption_is_never_deleted(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "feedback.jsonl"
            original = b'broken\n{"task_id":"1"}\n'
            path.write_bytes(original)
            with self.assertRaises(ValueError):
                read_jsonl(path, repair_tail=True)
            self.assertEqual(path.read_bytes(), original)


class ModuleSwitchTests(unittest.TestCase):
    def test_switching_restores_original_objects_and_does_not_change_donor(self):
        import torch
        from analyse.task_feedback_selector.evaluate import MixedEvaluator

        evaluator = MixedEvaluator.__new__(MixedEvaluator)
        original = torch.nn.Linear(2, 2)
        donor = torch.nn.Linear(2, 2)
        layer = torch.nn.Module()
        layer.mlp = torch.nn.Module()
        layer.mlp.down_proj = original
        evaluator.layers = [layer]
        evaluator.originals = {(0, "mlp.down_proj"): original}
        evaluator.donors = {(0, "mlp.down_proj"): donor}
        evaluator.activate({(0, "mlp.down_proj")})
        self.assertIs(layer.mlp.down_proj, donor)
        evaluator.activate(set())
        self.assertIs(layer.mlp.down_proj, original)
        self.assertIs(evaluator.donors[(0, "mlp.down_proj")], donor)


class EvaluationCacheTests(unittest.TestCase):
    def test_saved_generation_is_reused_before_execution_and_on_resume(self):
        from analyse.task_feedback_selector.evaluate import MixedEvaluator

        evaluator = MixedEvaluator.__new__(MixedEvaluator)
        evaluator.cfg = {"run": {"seed": 0}}
        evaluator.model = evaluator.donor = evaluator.tokenizer = None
        generate = Mock(return_value="def f(): return 1")
        evaluator.mbpp = SimpleNamespace(
            seed_everything=Mock(), build_prompt=Mock(return_value="prompt"),
            generate_completion=generate,
            build_candidate_source=lambda task, completion, cfg: completion,
            compile_status=lambda source: (True, ""),
            run_tests=lambda task, source, cfg: {"passed": True, "status": "passed"},
        )
        context = {"allocation": "test", "partition": "train"}
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            append_jsonl(path / "generations.jsonl", {
                "task_id": "1", "context": digest(context),
                "completion": "def f(): return 1", "generation_seconds": 0.1,
            })
            summary = evaluator.evaluate([task(1), task(2)], [], path, context)
            self.assertEqual(summary["passed"], 2)
            self.assertEqual(generate.call_count, 1)
            self.assertEqual(summary, evaluator.evaluate([task(1), task(2)], [], path, context))
            self.assertEqual(generate.call_count, 1)
            with self.assertRaisesRegex(ValueError, "context mismatch"):
                evaluator.evaluate([task(1), task(2)], [], path, {"allocation": "changed"})


class ExportTests(unittest.TestCase):
    def test_full_linear_layer_is_not_exported_as_whole_block(self):
        from analyse.task_feedback_selector.artifacts import export_item
        from analyse.sensitivity_selector.select_aqlm_mixed import ALL_LINEAR
        from eval.utils.model_loading import parse_mixed_aqlm_spec

        allocation = {"selected_modules": [{"layer": 0, "module": module} for module in ALL_LINEAR]}
        item = export_item(allocation, base_dir="base", donor_dir="donor")
        spec = parse_mixed_aqlm_spec(item["model"])
        self.assertEqual(len(spec["replacements"]), 1)
        self.assertEqual(set(spec["replacements"][0]["modules"]), set(ALL_LINEAR))
        self.assertNotIn("input_layernorm", spec["replacements"][0]["modules"])

    def test_mixed_spec_roundtrip_preserves_exact_module_selection(self):
        from analyse.task_feedback_selector.artifacts import export_item
        from eval.utils.model_loading import parse_mixed_aqlm_spec

        selected = {(0, "self_attn.q_proj"), (2, "self_attn.q_proj"), (1, "mlp.down_proj")}
        allocation = {"selected_modules": [{"layer": layer, "module": module}
                                            for layer, module in sorted(selected)]}
        item = export_item(allocation, base_dir="base", donor_dir="donor")
        spec = parse_mixed_aqlm_spec(item["model"])
        decoded = {(layer, module) for replacement in spec["replacements"]
                   for layer in replacement["layers"] for module in replacement["modules"]}
        self.assertEqual(decoded, selected)
        self.assertEqual(spec["base"], "base")
        self.assertTrue(all(r["donor"] == "donor" for r in spec["replacements"]))


class TrainingTests(unittest.TestCase):
    def test_training_resume_and_frozen_weights_replay_without_validation_search(self):
        from analyse.task_feedback_selector import train
        from analyse.task_feedback_selector.artifacts import allocation_for

        class FakeEvaluator:
            def __init__(self, *args):
                self.selected = set()

            def activate(self, selected):
                self.selected = selected

            def evaluate(self, tasks, few_shots, output_dir, context, *, donor_baseline=False):
                passed = 2 if donor_baseline else min(2, sum(l == 2 for l, m in self.selected))
                return {"evaluated": len(tasks), "passed": passed,
                        "test_pass_fraction": passed / len(tasks), "pass_at_1": passed / len(tasks)}

        r = rows()
        inputs = {"rows": r, "matrix": build_features(r, [.2, .3, .4, .5, .6, .7],
                                                     [.7, .6, .5, .4, .3, .2]),
                  "params": 100, "base_bytes": 100, "fingerprint": "inputs",
                  "identity": {"target_bpw": 12.0}}
        manifest = {"schema": SCHEMA, "evaluation_config": {
            "model": {}, "generation": {"do_sample": False}, "execution": {},
        }, "few_shots": [], **make_split([task(i) for i in range(8)], [task(0)],
                                         train_size=3, validation_size=2, seed=0)}
        manifest["fingerprint"] = digest(manifest)
        with tempfile.TemporaryDirectory() as root:
            data = Path(root) / "manifest.json"
            write_json(data, manifest)
            argv = ["train", "--manifest", str(data), "--table", "unused", "--adapter-model", "unused",
                    "--causal-scores", "unused", "--base-dir", "unused", "--donor-dir", "unused",
                    "--target-bpw", "12", "--num-trials", "5", "--validation-finalists", "2",
                    "--work-dir", str(Path(root) / "run")]
            with patch.object(train, "load_inputs", return_value=inputs), \
                 patch("analyse.task_feedback_selector.evaluate.MixedEvaluator", FakeEvaluator), \
                 patch("sys.argv", argv):
                train.main()
            model_path = Path(root) / "run" / "selector.json"
            model = json.loads(model_path.read_text())
            self.assertEqual(model["allocation"], allocation_for(inputs, model["weights"]))
            self.assertFalse(model["formal_test_results_used"])
            frozen = model_path.read_bytes()
            with patch.object(train, "load_inputs", return_value=inputs), \
                 patch("analyse.task_feedback_selector.evaluate.MixedEvaluator", FakeEvaluator), \
                 patch("sys.argv", argv + ["--resume"]):
                train.main()
            self.assertEqual(model_path.read_bytes(), frozen)


if __name__ == "__main__":
    unittest.main()
