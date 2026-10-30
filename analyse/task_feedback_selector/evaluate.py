from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

from analyse.task_feedback_selector.io import append_jsonl, digest, read_jsonl, write_json
from analyse.task_feedback_selector.mbpp import evaluation_helpers


def summarize(rows: list[dict[str, Any]], expected_ids: set[str]) -> dict[str, Any]:
    if len(rows) != len(expected_ids) or {row["task_id"] for row in rows} != expected_ids:
        raise ValueError("Feedback is incomplete or contains duplicate tasks")
    return {
        "evaluated": len(rows), "passed": sum(row["passed"] for row in rows),
        "pass_at_1": sum(row["passed"] for row in rows) / len(rows),
        "test_pass_fraction": sum(row["tests_passed"] / row["test_count"] for row in rows) / len(rows),
        "compile_passed": sum(row["compile_passed"] for row in rows),
        "avg_generation_seconds": sum(row["generation_seconds"] for row in rows) / len(rows),
    }


class MixedEvaluator:
    def __init__(self, base_dir: str, donor_dir: str, cfg: dict[str, Any], device: str):
        from eval.utils.model_loading import _get_nested_module, _transformer_layers

        self.mbpp = evaluation_helpers()
        self.cfg = copy.deepcopy(cfg)
        model_cfg = self.cfg["model"]
        model_cfg["device_map"] = {"": device}
        self.cfg["quantization"]["type"] = "none"
        model_cfg["name_or_path"] = base_dir
        print("Loading base checkpoint ...", flush=True)
        self.model, self.tokenizer = self.mbpp.load_model_and_tokenizer(self.cfg)
        model_cfg["name_or_path"] = donor_dir
        print("Loading donor checkpoint ...", flush=True)
        self.donor, _ = self.mbpp.load_model_and_tokenizer(self.cfg)
        self.layers = _transformer_layers(self.model)
        donor_layers = _transformer_layers(self.donor)
        if len(self.layers) != len(donor_layers):
            raise ValueError("Base/donor transformer depth mismatch")
        from analyse.sensitivity_selector.select_aqlm_mixed import ALL_LINEAR

        self.originals = {(l, m): _get_nested_module(layer, m)
                          for l, layer in enumerate(self.layers) for m in ALL_LINEAR}
        self.donors = {(l, m): _get_nested_module(layer, m)
                       for l, layer in enumerate(donor_layers) for m in ALL_LINEAR}

    def activate(self, selected: set[tuple[int, str]]) -> None:
        from eval.utils.model_loading import _set_nested_module

        if not selected.issubset(self.originals):
            raise ValueError("Allocation refers to unknown modules")
        for key, original in self.originals.items():
            _set_nested_module(self.layers[key[0]], key[1], self.donors[key] if key in selected else original)

    def evaluate(
        self, tasks: list[dict[str, Any]], few_shots: list[dict[str, Any]],
        output_dir: Path, context: dict[str, Any], *, donor_baseline: bool = False,
    ) -> dict[str, Any]:
        from tqdm import tqdm

        output_dir.mkdir(parents=True, exist_ok=True)
        identity = digest(context)
        context_path = output_dir / "context.json"
        if context_path.exists():
            if json.loads(context_path.read_text()) != context:
                raise ValueError(f"Resume context mismatch: {output_dir}")
        else:
            write_json(context_path, context)
        result_path, generation_path = output_dir / "results.jsonl", output_dir / "generations.jsonl"
        results = read_jsonl(result_path, repair_tail=True)
        generations = read_jsonl(generation_path, repair_tail=True)
        expected = {str(task["task_id"]) for task in tasks}
        for records in (results, generations):
            if len({row["task_id"] for row in records}) != len(records):
                raise ValueError(f"Duplicate cached task in {output_dir}")
            if any(row.get("context") != identity or row["task_id"] not in expected for row in records):
                raise ValueError(f"Invalid cached feedback in {output_dir}")
        completed = {row["task_id"] for row in results}
        cached = {row["task_id"]: row for row in generations}
        active_model = self.donor if donor_baseline else self.model
        for task in tqdm(tasks, desc=output_dir.name):
            task_id = str(task["task_id"])
            if task_id in completed:
                continue
            if task_id in cached:
                generation = cached[task_id]
            else:
                self.mbpp.seed_everything(int(self.cfg["run"].get("seed", 0)))
                prompt = self.mbpp.build_prompt(task, self.tokenizer, self.cfg, few_shots)
                started = time.perf_counter()
                completion = self.mbpp.generate_completion(active_model, self.tokenizer, prompt, self.cfg)
                generation = {"task_id": task_id, "context": identity, "completion": completion,
                              "generation_seconds": time.perf_counter() - started}
                append_jsonl(generation_path, generation)
            source = self.mbpp.build_candidate_source(task, generation["completion"], self.cfg)
            compile_passed, compile_error = self.mbpp.compile_status(source)
            tests_passed = 0
            status = "syntax_error"
            passed = False
            if compile_passed:
                outcome = self.mbpp.run_tests(task, source, self.cfg)
                passed, status = outcome["passed"], outcome["status"]
                if passed:
                    tests_passed = len(task["test_list"])
                else:
                    for test in task["test_list"]:
                        single = {**task, "test_list": [test], "challenge_test_list": []}
                        tests_passed += int(self.mbpp.run_tests(single, source, self.cfg)["passed"])
            row = {"task_id": task_id, "context": identity, "passed": passed,
                   "compile_passed": compile_passed, "compile_error": compile_error,
                   "status": status, "tests_passed": tests_passed, "test_count": len(task["test_list"]),
                   "generation_seconds": generation["generation_seconds"]}
            append_jsonl(result_path, row)
            results.append(row)
        summary = summarize(results, expected)
        write_json(output_dir / "summary.json", summary)
        print(f"{output_dir}: passed={summary['passed']}/{summary['evaluated']} "
              f"test_fraction={summary['test_pass_fraction']:.4f}", flush=True)
        return summary
