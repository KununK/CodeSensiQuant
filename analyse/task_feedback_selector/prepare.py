from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

from analyse.task_feedback_selector.io import digest, write_json
from analyse.task_feedback_selector.mbpp import evaluation_helpers


SCHEMA = "task_feedback_selector.mbpp_split.v1"


def normalized_prompt(task: dict[str, Any]) -> str:
    return re.sub(r"\s+", " ", str(task["prompt"])).strip().casefold()


def task_id(task: dict[str, Any]) -> str:
    return str(task["task_id"]).rsplit("/", 1)[-1]


def make_split(
    source: list[dict[str, Any]],
    forbidden: list[dict[str, Any]],
    *,
    train_size: int,
    validation_size: int,
    seed: int,
) -> dict[str, Any]:
    if train_size <= 0 or validation_size <= 0:
        raise ValueError("Adaptation and validation sizes must both be positive")
    excluded_ids = {task_id(row) for row in forbidden}
    excluded_prompts = {normalized_prompt(row) for row in forbidden}
    clean, excluded, invalid = [], [], []
    seen_ids, seen_prompts = set(), set()
    for row in sorted(source, key=lambda item: int(task_id(item))):
        key, prompt = task_id(row), normalized_prompt(row)
        if key in excluded_ids or prompt in excluded_prompts:
            excluded.append(key)
            continue
        if not row["solution"].strip() or not row["test_list"]:
            invalid.append(key)
            continue
        if key in seen_ids or prompt in seen_prompts:
            invalid.append(key)
            continue
        seen_ids.add(key)
        seen_prompts.add(prompt)
        clean.append(row)
    if len(clean) < train_size + validation_size:
        raise ValueError(
            f"Only {len(clean)} non-overlapping tasks remain; requested "
            f"{train_size}+{validation_size}. Reduce sizes or change the source."
        )
    random.Random(seed).shuffle(clean)
    return {
        "seed": seed,
        "source_count": len(source),
        "eligible_count": len(clean),
        "excluded_overlap_ids": excluded,
        "invalid_or_duplicate_ids": invalid,
        "train": clean[:train_size],
        "validation": clean[train_size : train_size + validation_size],
        "unused_ids": [task_id(row) for row in clean[train_size + validation_size :]],
        "excluded_ids": sorted(excluded_ids),
        "excluded_prompt_hashes": sorted(digest(value) for value in excluded_prompts),
    }


def validate_manifest(manifest: dict[str, Any]) -> None:
    if manifest.get("schema") != SCHEMA:
        raise ValueError("Unsupported MBPP split manifest")
    payload = {key: value for key, value in manifest.items() if key != "fingerprint"}
    if manifest.get("fingerprint") != digest(payload):
        raise ValueError("MBPP manifest fingerprint mismatch")
    forbidden_ids = set(manifest["excluded_ids"])
    forbidden_prompts = set(manifest["excluded_prompt_hashes"])
    seen_ids, seen_prompts = set(), set()
    for partition in ("train", "validation"):
        if not manifest[partition]:
            raise ValueError(f"Empty partition: {partition}")
        for row in manifest[partition]:
            key, prompt = task_id(row), digest(normalized_prompt(row))
            if key in forbidden_ids or prompt in forbidden_prompts:
                raise ValueError(f"Evaluation leakage in {partition}: {key}")
            if key in seen_ids or prompt in seen_prompts:
                raise ValueError(f"Duplicate or cross-partition task: {key}")
            seen_ids.add(key)
            seen_prompts.add(prompt)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare disjoint MBPP full-train adaptation tasks.")
    parser.add_argument("--config", default="eval/utils/mbpp.yaml")
    parser.add_argument("--plus-config", default="eval/utils/mbppplus.yaml")
    parser.add_argument("--train-size", type=int, default=64)
    parser.add_argument("--validation-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {output}; use --overwrite to replace the split")

    from datasets import load_dataset

    mbpp = evaluation_helpers()
    cfg = mbpp.load_config(args.config)
    mbpp.validate_config(cfg)
    path = cfg["dataset"]["path"]
    full_train = load_dataset(path, "full", split="train")
    source = [mbpp.mbpp_task(dict(row), cfg) for row in full_train]
    forbidden = [mbpp.mbpp_task(dict(row), cfg) for row in mbpp.load_mbpp_dataset(cfg)]
    plus_cfg = mbpp.load_config(args.plus_config)
    forbidden.extend(mbpp.mbpp_task(dict(row), plus_cfg) for row in mbpp.load_mbpp_dataset(plus_cfg))
    few_shots = mbpp.load_few_shot_examples(cfg)
    forbidden.extend(few_shots)
    # Extra prompt-split tasks are excluded even when only three examples are used.
    prompt_split = load_dataset(path, cfg["dataset"].get("name"), split="prompt")
    forbidden.extend(mbpp.mbpp_task(dict(row), cfg) for row in prompt_split)
    split = make_split(source, forbidden, train_size=args.train_size,
                       validation_size=args.validation_size, seed=args.seed)
    for partition in ("train", "validation"):
        for task in split[partition]:
            passed, error = mbpp.compile_status(task["solution"])
            if not passed:
                raise ValueError(f"Reference solution {task['task_id']} does not compile: {error}")
            result = mbpp.run_tests(task, task["solution"], cfg)
            if not result["passed"]:
                raise ValueError(f"Reference tests fail for {task['task_id']}: {result}")
    manifest = {
        "schema": SCHEMA,
        "source": {"path": path, "name": "full", "split": "train", "fingerprint": full_train._fingerprint},
        "exclusion_sources": [cfg["dataset"], plus_cfg["dataset"], {"path": path, "split": "prompt"}],
        "evaluation_config": cfg,
        "few_shots": few_shots,
        "reference_tests_verified": True,
        **split,
    }
    manifest["fingerprint"] = digest(manifest)
    validate_manifest(manifest)
    write_json(output, manifest)
    print(f"Wrote {output}: full_train={len(source)} overlap={len(split['excluded_overlap_ids'])} "
          f"eligible={split['eligible_count']} adaptation={len(split['train'])} "
          f"validation={len(split['validation'])}")


if __name__ == "__main__":
    main()
