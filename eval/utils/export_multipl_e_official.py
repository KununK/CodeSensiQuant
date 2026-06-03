from __future__ import annotations

import argparse
import gzip
import json
import shutil
import fnmatch
from pathlib import Path
from typing import Any

import yaml
from datasets import load_dataset
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export CodeSensiQuant MultiPL-E generations to official MultiPL-E json.gz format."
    )
    parser.add_argument("--input-root", default="eval/outputs/multipl_e")
    parser.add_argument("--output-root", default="eval/outputs/multipl_e_official_inputs")
    parser.add_argument("--dataset-path", default="nuprl/MultiPL-E")
    parser.add_argument("--split", default="test")
    parser.add_argument("--completion-field", choices=("clean_completion", "raw_completion"), default="clean_completion")
    parser.add_argument("--run-name-glob", default="")
    parser.add_argument("--run-name-regex", default="")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
    return rows


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a YAML mapping: {path}")
    return data


def dataset_name_from_run_dir(input_root: Path, run_dir: Path, cfg: dict[str, Any]) -> str:
    configured = cfg.get("dataset", {}).get("name")
    if configured:
        return str(configured)
    rel = run_dir.relative_to(input_root)
    if len(rel.parts) >= 2:
        return rel.parts[0]
    parent_name = input_root.name
    if "-" in parent_name:
        return parent_name
    if len(rel.parts) < 2:
        raise ValueError(f"Cannot infer dataset name from {run_dir}")
    return rel.parts[0]


def run_name_from_run_dir(input_root: Path, run_dir: Path) -> str:
    rel = run_dir.relative_to(input_root)
    if len(rel.parts) == 0:
        return run_dir.name
    if len(rel.parts) == 1:
        return rel.parts[0]
    if len(rel.parts) < 2:
        raise ValueError(f"Cannot infer run name from {run_dir}")
    return rel.parts[1]


def discover_run_dirs(input_root: Path) -> list[Path]:
    candidates = set(path.parent for path in input_root.glob("generations.jsonl"))
    candidates.update(path.parent for path in input_root.glob("*/generations.jsonl"))
    candidates.update(path.parent for path in input_root.glob("*/*/generations.jsonl"))
    return sorted(candidates)


def load_problem_map(dataset_path: str, dataset_name: str, split: str) -> dict[str, dict[str, Any]]:
    dataset = load_dataset(dataset_path, dataset_name, split=split)
    required = {"name", "language", "prompt", "tests", "stop_tokens"}
    missing = required.difference(dataset.column_names)
    if missing:
        raise ValueError(f"{dataset_path}/{dataset_name} is missing columns: {sorted(missing)}")
    return {str(row["name"]): dict(row) for row in dataset}


def official_problem_json(
    problem: dict[str, Any],
    completion: str,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    generation_cfg = cfg.get("generation", {})
    return {
        "name": problem["name"],
        "language": problem["language"],
        "temperature": float(generation_cfg.get("temperature", 0.0)),
        "top_p": float(generation_cfg.get("top_p", 1.0)),
        "max_tokens": int(generation_cfg.get("max_new_tokens", 1024)),
        "prompt": problem["prompt"],
        "tests": problem["tests"],
        "completions": [completion],
        "stop_tokens": problem["stop_tokens"],
    }


def write_gzip_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)


def export_run(
    input_root: Path,
    run_dir: Path,
    output_root: Path,
    dataset_path: str,
    split: str,
    completion_field: str,
    problem_maps: dict[str, dict[str, dict[str, Any]]],
    overwrite: bool,
) -> tuple[int, Path]:
    cfg_path = run_dir / "config.resolved.yaml"
    generations_path = run_dir / "generations.jsonl"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing resolved config: {cfg_path}")
    if not generations_path.exists():
        raise FileNotFoundError(f"Missing generations: {generations_path}")

    cfg = load_yaml(cfg_path)
    dataset_name = dataset_name_from_run_dir(input_root, run_dir, cfg)
    run_name = run_name_from_run_dir(input_root, run_dir)
    output_dir = output_root / dataset_name / run_name
    if output_dir.exists() and overwrite:
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if dataset_name not in problem_maps:
        problem_maps[dataset_name] = load_problem_map(dataset_path, dataset_name, split)
    problem_map = problem_maps[dataset_name]

    exported = 0
    for row in read_jsonl(generations_path):
        task_id = str(row["task_id"])
        if task_id not in problem_map:
            raise KeyError(f"{task_id!r} from {generations_path} not found in {dataset_path}/{dataset_name}")
        completion = str(row.get(completion_field, ""))
        if not completion.endswith("\n"):
            completion += "\n"
        problem_json = official_problem_json(problem_map[task_id], completion, cfg)
        write_gzip_json(output_dir / f"{task_id}.json.gz", problem_json)
        exported += 1

    return exported, output_dir


def main() -> None:
    args = parse_args()
    input_root = Path(args.input_root)
    output_root = Path(args.output_root)

    run_dirs = discover_run_dirs(input_root)
    if args.run_name_glob:
        run_dirs = [
            run_dir
            for run_dir in run_dirs
            if fnmatch.fnmatch(run_name_from_run_dir(input_root, run_dir), args.run_name_glob)
        ]
    if args.run_name_regex:
        import re

        pattern = re.compile(args.run_name_regex)
        run_dirs = [
            run_dir
            for run_dir in run_dirs
            if pattern.fullmatch(run_name_from_run_dir(input_root, run_dir))
        ]
    if not run_dirs:
        raise FileNotFoundError(f"No generations.jsonl found under {input_root}")

    problem_maps: dict[str, dict[str, dict[str, Any]]] = {}
    total = 0
    for run_dir in tqdm(run_dirs, desc="Exporting MultiPL-E official inputs"):
        exported, output_dir = export_run(
            input_root=input_root,
            run_dir=run_dir,
            output_root=output_root,
            dataset_path=args.dataset_path,
            split=args.split,
            completion_field=args.completion_field,
            problem_maps=problem_maps,
            overwrite=args.overwrite,
        )
        total += exported
        tqdm.write(f"{run_dir} -> {output_dir} ({exported} problems)")

    print(
        json.dumps(
            {
                "input_root": str(input_root),
                "output_root": str(output_root),
                "runs": len(run_dirs),
                "problems": total,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
