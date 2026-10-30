from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Queue
from threading import Event
from typing import Any

from analyse.task_feedback_selector.io import read_jsonl, write_json


def read_feedback(directory: Path, expected_size: int) -> dict[str, Any] | None:
    results = read_jsonl(directory / "results.jsonl", repair_tail=True)
    read_jsonl(directory / "generations.jsonl", repair_tail=True)
    if any(not isinstance(row.get("task_id"), (str, int)) or type(row.get("passed")) is not bool
           for row in results):
        raise ValueError(f"Invalid execution result: {directory}")
    ids = [str(row["task_id"]) for row in results]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate result task IDs: {directory}")
    if len(results) > expected_size:
        raise ValueError(f"Too many results: {directory}")
    summary_path = directory / "summary.json"
    if len(results) != expected_size or not summary_path.exists():
        return None
    try:
        summary = json.loads(summary_path.read_text())
    except json.JSONDecodeError:
        return None
    passed = sum(row["passed"] is True for row in results)
    if (summary.get("evaluated") != expected_size or summary.get("dataset_size") != expected_size
            or summary.get("passed") != passed):
        return None
    return {"evaluated": expected_size, "passed": passed, "pass_at_1": passed / expected_size,
            "outcomes": {str(row["task_id"]): row["passed"] is True for row in results}}


def run_command(command: list[str], log: Path, *, root: Path, gpu: str | None) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    env["PYTHONUNBUFFERED"] = "1"
    with log.open("a", encoding="utf-8") as handle:
        handle.write("\nCOMMAND " + json.dumps(command) + "\n")
        handle.flush()
        result = subprocess.run(command, cwd=root, env=env, stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Command failed (exit={result.returncode}); inspect {log}")


class FeedbackRunner:
    def __init__(self, root: Path, work: Path, tasks: list[dict[str, Any]], identity: str,
                 *, dtype: str, seed: int, gpus: list[str | None], smoke_limit: int | None):
        self.root, self.work, self.tasks, self.identity = root, work, tasks, identity
        self.dtype, self.seed, self.gpus, self.smoke_limit = dtype, seed, gpus, smoke_limit

    def evaluate(self, job: dict[str, Any], gpu: str | None) -> dict[str, Any]:
        directory = self.work / "feedback" / job["name"]
        context = {"pipeline": self.identity, "model": job["model"]}
        context_path = directory / "context.json"
        if context_path.exists() and json.loads(context_path.read_text()) != context:
            raise ValueError(f"Feedback context changed: {directory}")
        write_json(context_path, context)
        datasets = {}
        for task in self.tasks:
            name = task["name"]
            output = directory / name
            expected_size = min(task["expected_size"], self.smoke_limit or task["expected_size"])
            feedback = read_feedback(output, expected_size)
            if feedback is None:
                cfg = copy.deepcopy(task["resolved_config"])
                cfg["run"].update(name=job["name"], seed=self.seed, resume=True,
                                  limit=self.smoke_limit, output_dir=str(output))
                cfg["model"].update(name_or_path=job["model"], dtype=self.dtype,
                                    device_map={"": "cuda:0"})
                cfg["quantization"]["type"] = "none"
                config_path = directory / f"{name}.input.json"
                write_json(config_path, cfg)
                print(f"Evaluating {job['name']} / {name} on GPU {gpu or 'inherited'}; "
                      f"log={directory / (name + '.log')}", flush=True)
                run_command([sys.executable, task["runner"], "--config", str(config_path)],
                            directory / f"{name}.log", root=self.root, gpu=gpu)
                feedback = read_feedback(output, expected_size)
                if feedback is None:
                    raise ValueError(f"Runner did not produce complete feedback: {output}")
            datasets[name] = feedback
        total = sum(item["evaluated"] for item in datasets.values())
        passed = sum(item["passed"] for item in datasets.values())
        result = {"evaluated": total, "passed": passed, "pass_at_1": passed / total, "datasets": datasets}
        write_json(directory / "feedback.json", result)
        print(f"{job['name']}: {passed}/{total} ({passed / total:.4%})", flush=True)
        return result

    def evaluate_many(self, jobs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        unique = {job["name"]: job for job in jobs}
        if any(unique[job["name"]]["model"] != job["model"] for job in jobs):
            raise ValueError("Duplicate job name with different model")
        values = list(unique.values())
        if not values:
            return {}
        if not self.gpus:
            raise ValueError("At least one GPU worker slot is required")
        pending: Queue[dict[str, Any]] = Queue()
        for job in values:
            pending.put(job)
        stopped = Event()

        def worker(slot: int) -> dict[str, dict[str, Any]]:
            measured = {}
            while not stopped.is_set():
                try:
                    job = pending.get_nowait()
                except Empty:
                    break
                try:
                    measured[job["name"]] = self.evaluate(job, self.gpus[slot])
                except BaseException:
                    # Allow active evaluations to finish, but do not launch more after a failure.
                    stopped.set()
                    raise
            return measured

        if len(self.gpus) == 1:
            return worker(0)
        result = {}
        with ThreadPoolExecutor(max_workers=len(self.gpus)) as executor:
            futures = [executor.submit(worker, slot) for slot in range(min(len(self.gpus), len(values)))]
            for future in futures:
                result.update(future.result())
        return result
