from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from threading import Barrier, Event, Lock
from unittest.mock import patch

from analyse.selector_training_pipeline.core import Catalog, layer_feedback, propose
from analyse.selector_training_pipeline.feedback import FeedbackRunner, read_feedback
from analyse.selector_training_pipeline.run import (
    QWEN_REGION_FEATURES, REQUIRED_CALIBRATION_FEATURES, feature_map, main, run_lock, search_oracles, train_selector,
)
from analyse.sensitivity_selector.select_aqlm_mixed import ALL_LINEAR
from analyse.task_feedback_selector.io import append_jsonl, write_json


def catalog(root: Path, depth: int = 4) -> Catalog:
    base, donor = root / "base", root / "donor"
    config = {"hidden_size": 8, "intermediate_size": 16, "num_attention_heads": 2,
              "num_key_value_heads": 1, "num_hidden_layers": depth}
    write_json(base / "config.json", config)
    write_json(donor / "config.json", config)
    return Catalog(str(base), str(donor), 10000, 1000,
                   {(layer, module): 10 + index for layer in range(depth) for index, module in enumerate(ALL_LINEAR)},
                   {layer: 5 for layer in range(depth)})


def feedback(count: int, size: int = 40) -> dict:
    return {"passed": count, "evaluated": size, "pass_at_1": count / size,
            "datasets": {"fake": {"passed": count, "evaluated": size, "pass_at_1": count / size,
                                   "outcomes": {str(i): i < count for i in range(size)}}}}


class FakeRunner:
    def __init__(self, cat: Catalog):
        self.cat = cat
        self.calls = 0
        self.cache = {}
        self.batches = []

    def evaluate_many(self, jobs):
        from eval.utils.model_loading import parse_mixed_aqlm_spec

        self.batches.append([dict(job) for job in jobs])
        for job in jobs:
            if job["name"] in self.cache:
                continue
            self.calls += 1
            if job["name"].startswith("baseline-"):
                self.cache[job["name"]] = feedback(40 if job["name"] == "baseline-2bit" else 1)
                continue
            if job["name"].startswith("degrade-layer-"):
                layer = int(job["name"].rsplit("-", 1)[-1])
                self.cache[job["name"]] = feedback(40 - layer - 1)
                continue
            spec = parse_mixed_aqlm_spec(job["model"])
            selected = set()
            if spec:
                for replacement in spec["replacements"]:
                    selected.update((layer, module) for layer in replacement["layers"]
                                    for module in (replacement["modules"] or ALL_LINEAR))
            self.cache[job["name"]] = feedback(1 + len(selected))
        return {job["name"]: self.cache[job["name"]] for job in jobs}


class PipelineTests(unittest.TestCase):
    def test_six_workers_two_per_gpu_deduplicate_and_process_all_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runner = FeedbackRunner(root, root, [], "test", dtype="auto", seed=0,
                                    gpus=["0", "1", "2", "0", "1", "2"], smoke_limit=None)
            barrier, lock = Barrier(6, timeout=10), Lock()
            active = {"0": 0, "1": 0, "2": 0}
            peaks, calls = dict(active), []

            def evaluate(job, gpu):
                with lock:
                    active[gpu] += 1
                    peaks[gpu] = max(peaks[gpu], active[gpu])
                    calls.append(job["name"])
                    first_wave = len(calls) <= 6
                if first_wave:
                    barrier.wait()
                with lock:
                    active[gpu] -= 1
                return feedback(1)

            names = ['baseline-2bit', 'baseline-1bit', *[f'degrade-layer-{i:03d}' for i in range(32)]]
            jobs = [{"name": name, "model": f"model-{i}"} for i, name in enumerate(names)]
            with patch.object(runner, "evaluate", side_effect=evaluate):
                measured = runner.evaluate_many([*jobs, jobs[0]])
            self.assertEqual(len(measured), 34)
            self.assertEqual(len(calls), len(set(calls)))
            self.assertEqual(peaks, {"0": 2, "1": 2, "2": 2})
            self.assertEqual(active, {"0": 0, "1": 0, "2": 0})
            self.assertEqual(runner.evaluate_many([]), {})

    def test_worker_failure_stops_queued_jobs_and_propagates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runner = FeedbackRunner(root, root, [], "test", dtype="auto", seed=0,
                                    gpus=["0"], smoke_limit=None)
            jobs = [{"name": f"job-{i}", "model": "model"} for i in range(3)]
            with patch.object(runner, "evaluate", side_effect=RuntimeError("failed")) as evaluate:
                with self.assertRaisesRegex(RuntimeError, "failed"):
                    runner.evaluate_many(jobs)
                self.assertEqual(evaluate.call_count, 1)
            with self.assertRaisesRegex(ValueError, "different model"):
                runner.evaluate_many([jobs[0], {**jobs[0], "model": "other"}])

    def test_layer_queue_keeps_running_while_both_baselines_are_unfinished(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runner = FeedbackRunner(root, root, [], 'test', dtype='auto', seed=0,
                                    gpus=['0', '1', '2', '0', '1', '2'], smoke_limit=None)
            started = {name: Event() for name in ('baseline-2bit', 'baseline-1bit')}
            layers_done, lock = Event(), Lock()
            completed_layers = []

            def evaluate(job, gpu):
                name = job['name']
                if name in started:
                    started[name].set()
                    if not layers_done.wait(10):
                        raise RuntimeError('Layers waited unnecessarily for baseline completion')
                else:
                    if not all(event.wait(10) for event in started.values()):
                        raise RuntimeError('Baselines were not started')
                    with lock:
                        completed_layers.append(name)
                        if len(completed_layers) == 32:
                            layers_done.set()
                return feedback(1)

            names = [*started, *[f'degrade-layer-{layer:03d}' for layer in range(32)]]
            with patch.object(runner, 'evaluate', side_effect=evaluate):
                measured = runner.evaluate_many([{'name': name, 'model': name} for name in names])
            self.assertEqual(set(measured), set(names))
            self.assertEqual(len(completed_layers), len(set(completed_layers)))

    def test_invalid_worker_parameters_rejected_before_preflight(self):
        for args in (["--workers-per-gpu", "0"], ["--workers-per-gpu", "2"]):
            with patch("sys.argv", ["pipeline", *args]), \
                 patch("analyse.selector_training_pipeline.run.prepare") as prepare, \
                 self.assertRaises(SystemExit):
                main()
            prepare.assert_not_called()

    def test_run_lock_prevents_two_writers_and_releases(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run"
            with run_lock(path):
                with self.assertRaisesRegex(RuntimeError, "still running"):
                    with run_lock(path):
                        self.fail("Second writer acquired a live run lock")
            with run_lock(path):
                self.assertTrue((path / "pipeline.lock").is_file())

    def test_actual_loader_preserves_conditional_layernorm_rule(self):
        import torch
        from eval.utils.model_loading import _restore_transformer_blocks

        def model(value):
            outer = torch.nn.Module()
            outer.model = torch.nn.Module()
            blocks = []
            for _ in range(2):
                block = torch.nn.Module()
                block.self_attn = torch.nn.Module()
                block.mlp = torch.nn.Module()
                for module in ALL_LINEAR:
                    group, name = module.split(".")
                    setattr(getattr(block, group), name, torch.nn.Linear(2, 2))
                block.input_layernorm = torch.nn.LayerNorm(2)
                block.input_layernorm.weight.data.fill_(value)
                blocks.append(block)
            outer.model.layers = torch.nn.ModuleList(blocks)
            outer.embedding = torch.nn.Linear(2, 2)
            return outer

        base, donor = model(1), model(2)
        embedding = base.embedding
        _restore_transformer_blocks(base, donor, [0], ["mlp.up_proj"])
        self.assertIs(base.model.layers[0].mlp.up_proj, donor.model.layers[0].mlp.up_proj)
        self.assertEqual(base.model.layers[0].input_layernorm.weight[0].item(), 1)
        _restore_transformer_blocks(base, donor, [1])
        self.assertIs(base.model.layers[1], donor.model.layers[1])
        self.assertEqual(base.model.layers[1].input_layernorm.weight[0].item(), 2)
        self.assertIs(base.embedding, embedding)

    def test_conditional_whole_block_export(self):
        from eval.utils.model_loading import parse_mixed_aqlm_spec

        with tempfile.TemporaryDirectory() as tmp:
            cat = catalog(Path(tmp))
            selected = {(0, module) for module in ALL_LINEAR} | {(1, "mlp.up_proj")}
            item = cat.item(selected)
            spec = parse_mixed_aqlm_spec(item["model"])
            self.assertTrue(any(r["layers"] == [0] and r["modules"] is None for r in spec["replacements"]))
            self.assertTrue(any(r["layers"] == [1] and r["modules"] == ["mlp.up_proj"] for r in spec["replacements"]))
            self.assertEqual(item["checkpoint_bytes_estimate"], 1000 + 91 + 5 + 15)

    def test_budget_includes_full_block_non_linear_cost(self):
        with tempfile.TemporaryDirectory() as tmp:
            cat = catalog(Path(tmp), depth=1)
            order = list(cat.costs)
            selected = cat.allocate(order, (1000 + 91) * 8 / cat.params)
            self.assertEqual(len(selected), 6)
            selected = cat.allocate(order, (1000 + 96) * 8 / cat.params)
            self.assertEqual(len(selected), 7)

    def test_budget_fractions_and_invalid_orders(self):
        with tempfile.TemporaryDirectory() as tmp:
            cat = catalog(Path(tmp))
            budgets = cat.budgets([0.9, 0.5])
            self.assertEqual([row["fraction"] for row in budgets], [0.5, 0.9])
            for invalid in ([], [0], [1], [0.5, 0.5], [float("nan")]):
                with self.assertRaises(ValueError):
                    cat.budgets(invalid)
            with self.assertRaises(ValueError):
                cat.allocate(list(cat.costs)[:-1], budgets[0]["target_bpw"])

    def test_layer_feedback_records_lost_and_gained_tasks(self):
        baseline = feedback(3)
        intervention = feedback(3)
        intervention["datasets"]["fake"]["outcomes"]["0"] = False
        intervention["datasets"]["fake"]["outcomes"]["4"] = True
        row = layer_feedback(baseline, {0: intervention})[0]
        self.assertEqual(row["damage"], 0)
        self.assertEqual(row["datasets"]["fake"]["lost_ids"], ["0"])
        self.assertEqual(row["datasets"]["fake"]["gained_ids"], ["4"])
        del intervention["datasets"]["fake"]["outcomes"]["4"]
        with self.assertRaises(ValueError):
            layer_feedback(baseline, {0: intervention})

    def test_proposals_are_deterministic_and_within_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            cat = catalog(Path(tmp))
            ranking = [{"layer": layer, "damage": 4 - layer} for layer in range(cat.depth)]
            calibration = {key: {"calib_delta_rel_mse": index / 10} for index, key in enumerate(cat.costs)}
            history = []
            target = cat.budgets([0.65])[0]["target_bpw"]
            for trial in range(16):
                kwargs = dict(target_bpw=target, trial=trial, seed=0)
                item = propose(cat, ranking, calibration, history, **kwargs)
                self.assertEqual(item, propose(cat, ranking, calibration, history, **kwargs))
                self.assertLessEqual(item["bpw"], target)
                history.append({**item, "feedback": feedback(1 + len(item["selected_modules"]))})

    def test_feedback_tail_repair_preserves_complete_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            path = directory / "results.jsonl"
            path.write_bytes(b'{"task_id":"0","passed":true}\n{"task_id":')
            self.assertIsNone(read_feedback(directory, 2))
            self.assertEqual(path.read_bytes(), b'{"task_id":"0","passed":true}\n')
            append_jsonl(path, {"task_id": "1", "passed": False})
            write_json(directory / "summary.json", {"evaluated": 2, "dataset_size": 2, "passed": 1})
            self.assertEqual(read_feedback(directory, 2)["passed"], 1)
            append_jsonl(path, {"task_id": "1", "passed": False})
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                read_feedback(directory, 2)

    def test_feedback_rejects_invalid_boolean(self):
        with tempfile.TemporaryDirectory() as tmp:
            append_jsonl(Path(tmp) / "results.jsonl", {"task_id": "0", "passed": "False"})
            with self.assertRaisesRegex(ValueError, "Invalid execution"):
                read_feedback(Path(tmp), 1)

    def test_runner_reuses_real_protocol_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = {"run": {}, "model": {}, "quantization": {}, "generation": {"max_new_tokens": 1024},
                      "prompt": {"protocol": "unchanged"}, "execution": {"timeout_seconds": 10}}
            tasks = [{"name": "fake", "runner": "fake.py", "expected_size": 2, "resolved_config": config}]
            runner = FeedbackRunner(root, root, tasks, "fingerprint", dtype="auto", seed=0, gpus=[None], smoke_limit=None)

            def command(args, log, **kwargs):
                cfg = json.loads(Path(args[-1]).read_text())
                self.assertEqual(cfg["prompt"], config["prompt"])
                self.assertEqual(cfg["generation"], config["generation"])
                self.assertTrue(cfg["run"]["resume"])
                output = Path(cfg["run"]["output_dir"])
                output.mkdir(parents=True)
                for i in range(2):
                    append_jsonl(output / "results.jsonl", {"task_id": str(i), "passed": i == 0})
                write_json(output / "summary.json", {"evaluated": 2, "dataset_size": 2, "passed": 1})

            job = {"name": "candidate", "model": "model"}
            with patch("analyse.selector_training_pipeline.feedback.run_command", side_effect=command) as mock:
                self.assertEqual(runner.evaluate_many([job])["candidate"]["passed"], 1)
                runner.evaluate_many([job])
                self.assertEqual(mock.call_count, 1)
                with self.assertRaisesRegex(ValueError, "context changed"):
                    runner.evaluate_many([{**job, "model": "different"}])
            self.assertNotIn("limit", config["run"])

    def test_checkpoint_and_calibration_provenance_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            cat = catalog(Path(tmp))
            cfg = {"base_dir": cat.base_dir, "donor_dir": cat.donor_dir, "calibration": str(Path(tmp) / "data.pth"),
                   "feature_samples": 32, "feature_tokens_per_sample": 1024}
            data = {"kind": "module_calibration_features_v1", "base": cat.base_dir, "donor": cat.donor_dir,
                    "calibration": cfg["calibration"], "num_samples_used": 32, "tokens_per_sample": 1024,
                    "features": [{"layer": layer, "module": module,
                                  "features": {**dict.fromkeys(REQUIRED_CALIBRATION_FEATURES, 0.1), "calib_calls": 32}}
                                 for layer, module in cat.costs]}
            self.assertEqual(len(feature_map(data, cfg, cat)), len(cat.costs))
            data["features"][0]["features"]["calib_calls"] = 31
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                feature_map(data, cfg, cat)
            data["features"][0]["features"]["calib_calls"] = 32
            data["base"] = str(Path(tmp) / "wrong")
            with self.assertRaisesRegex(ValueError, "does not match"):
                feature_map(data, cfg, cat)

    def test_search_train_frozen_weight_compatibility(self):
        import torch
        from analyse.learnable_selector.select_aqlm_learnable import score_rows
        from analyse.task_feedback_selector.io import read_jsonl

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            cat = catalog(work)
            ranking = [{"layer": layer, "damage": 4 - layer} for layer in range(cat.depth)]
            calibration = {key: {"calib_delta_rel_mse": (index + 1) / 10,
                                 "calib_input_rms": index + 1, "calib_calls": 32,
                                 "calib_elem_count": 1000, "calib_token_count": 1024}
                           for index, key in enumerate(cat.costs)}
            cfg = {"training_budget_fractions": [0.5, 0.65, 0.8, 0.9], "seed": 0,
                   "model_name": "fixture", "tasks": [{"name": "fake"}], "epochs": 10,
                   "lr": 0.05, "weight_decay": 0.001}
            runner = FakeRunner(cat)
            plan = search_oracles(cfg, cat, ranking, calibration, feedback(1), runner, work, trials=12)
            calls = runner.calls
            replay = search_oracles(cfg, cat, ranking, calibration, feedback(1), runner, work, trials=12)
            self.assertEqual(plan, replay)
            self.assertEqual(calls, runner.calls)
            model = train_selector(cfg, cat, plan, calibration, work, "fixture-fingerprint")
            rows = read_jsonl(work / "training_table.jsonl")
            self.assertEqual(len(rows), 4 * len(cat.costs))
            self.assertEqual(model["kind"], "learnable_selector_logreg_v1")
            self.assertFalse(QWEN_REGION_FEATURES & set(model["feature_names"]))
            self.assertFalse({"calib_calls", "calib_elem_count", "calib_token_count"} & set(model["feature_names"]))
            scored = score_rows(rows, model)
            self.assertTrue(all(math_score >= 0 and math_score <= 1 for math_score, _ in scored))
            self.assertTrue(torch.isfinite(torch.tensor(model["state"]["weight"])).all())
            for item in plan["selected"]:
                selected = {(m["layer"], m["module"]) for m in item["selected_modules"]}
                for row in rows:
                    if row["target_bpw"] == item["target_bpw"]:
                        self.assertEqual(row["selected"], (row["layer"], row["module"]) in selected)

    def test_one_command_pipeline_and_resume_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / "run"
            cat = catalog(root)
            source = root / "features.json"
            cfg = {"base_dir": cat.base_dir, "donor_dir": cat.donor_dir, "calibration": str(root / "data.pth"),
                   "calibration_features": str(source), "feature_samples": 32, "feature_tokens_per_sample": 1024,
                   "training_budget_fractions": [0.5, 0.65, 0.8, 0.9], "candidates_per_budget": 8,
                   "seed": 0, "model_name": "fixture", "dtype": "auto", "work_dir": str(work),
                   "tasks": [{"name": "fake", "expected_size": 40}], "epochs": 10,
                   "lr": 0.05, "weight_decay": 0.001}
            write_json(source, {"kind": "module_calibration_features_v1", "base": cat.base_dir, "donor": cat.donor_dir,
                                "calibration": cfg["calibration"], "num_samples_used": 32, "tokens_per_sample": 1024,
                                "features": [{"layer": layer, "module": module,
                                              "features": {**dict.fromkeys(REQUIRED_CALIBRATION_FEATURES, 0.1), "calib_calls": 32}}
                                             for layer, module in cat.costs]})
            runner = FakeRunner(cat)
            argv = ["pipeline", "--config", "unused", "--gpus", "0,1,2", "--workers-per-gpu", "2"]
            with patch("analyse.selector_training_pipeline.run.prepare", return_value=(cfg, cat)), \
                 patch("analyse.selector_training_pipeline.run.identity", side_effect=lambda value: {"config": value}), \
                 patch("analyse.selector_training_pipeline.run.FeedbackRunner", return_value=runner) as constructor:
                with patch("sys.argv", argv):
                    main()
                self.assertEqual(constructor.call_args.kwargs["gpus"], ["0", "1", "2", "0", "1", "2"])
                expected_names = ['baseline-2bit', 'baseline-1bit',
                                  *[f'degrade-layer-{layer:03d}' for layer in range(cat.depth)]]
                self.assertEqual([job['name'] for job in runner.batches[0]], expected_names)
                preview = json.loads((work / 'preview.json').read_text())
                self.assertEqual(preview['initial_feedback_scheduling'], 'shared_queue')
                self.assertEqual(preview['max_initial_feedback_parallelism'], 6)
                layer_report = json.loads((work / 'layer_feedback.json').read_text())
                self.assertEqual(layer_report['baseline'], {name: runner.cache[name] for name in expected_names[:2]})
                expected_ranking = layer_feedback(runner.cache['baseline-2bit'], {
                    layer: runner.cache[f'degrade-layer-{layer:03d}'] for layer in range(cat.depth)})
                self.assertEqual(layer_report['ranking'], expected_ranking)
                self.assertTrue((work / "completed.json").is_file())
                self.assertTrue((work / "selector.json").is_file())
                self.assertTrue((work / "report.md").is_file())
                self.assertFalse(list(work.glob("*.sh")))
                calls = runner.calls
                with patch("sys.argv", argv):
                    with self.assertRaises(FileExistsError):
                        main()
                with patch("sys.argv", argv + ["--resume"]):
                    main()
                self.assertEqual(runner.calls, calls)
                with patch('sys.argv', argv + ['--smoke']):
                    main()
                smoke_work = Path(str(work) + '-smoke')
                self.assertEqual([job['name'] for job in runner.batches[-1]], [
                    'baseline-2bit', 'degrade-layer-000', 'degrade-layer-002', 'degrade-layer-003'])
                smoke_preview = json.loads((smoke_work / 'preview.json').read_text())
                self.assertEqual(smoke_preview['initial_feedback_jobs'], 4)
                self.assertEqual(smoke_preview['max_initial_feedback_parallelism'], 4)
                self.assertFalse((smoke_work / 'selector.json').exists())
                cfg["seed"] = 1
                with patch("sys.argv", argv + ["--resume"]):
                    with self.assertRaisesRegex(ValueError, "changed"):
                        main()


if __name__ == "__main__":
    unittest.main()
