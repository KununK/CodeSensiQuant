#!/usr/bin/env python3
"""Summarize aligned INT4-to-INT2 task-aware layer rankings."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyse.ranking_analysis.ranking_metrics import average_ranks  # noqa: E402


CODE_ROOTS = (
    "eval/outputs/humaneval",
    "eval/outputs/humanevalplus",
    "eval/outputs/mbpp",
    "eval/outputs/mbppplus",
)
BASE_RUN = "qwen25-coder-14b-instruct-gptq-int4-magicoder"
LAYER_REGEX = r"degrade-l(\d+)-int2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=("code", "math"), required=True)
    parser.add_argument("--root", action="append", default=[])
    parser.add_argument("--base-run", default=BASE_RUN)
    parser.add_argument("--layer-regex", default=LAYER_REGEX)
    parser.add_argument("--expected-layers", type=int, default=48)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def read_result(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_text(encoding="utf-8"))
    correct = result.get("passed", result.get("correct"))
    if correct is None or "evaluated" not in result:
        raise ValueError(f"Unsupported task summary: {path}")
    return {
        "run_name": str(result["run_name"]),
        "correct": int(correct),
        "evaluated": int(result["evaluated"]),
    }


def collect_root(root: Path, base_run: str, pattern: re.Pattern[str]) -> dict[int | None, dict[str, Any]]:
    rows: dict[int | None, dict[str, Any]] = {}
    for path in sorted(root.glob("*/summary.json")):
        result = read_result(path)
        match = pattern.search(result["run_name"])
        if result["run_name"] != base_run and match is None:
            continue
        key = int(match.group(1)) if match else None
        if key in rows:
            raise ValueError(f"Duplicate layer {key} under {root}")
        rows[key] = result
    if None not in rows:
        raise FileNotFoundError(f"Missing base run {base_run!r} under {root}")
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    roots = [Path(item) for item in args.root]
    if not roots:
        roots = [Path(item) for item in (CODE_ROOTS if args.domain == "code" else ("eval/outputs/gsm8k",))]
    pattern = re.compile(args.layer_regex)
    per_root = {root.name: collect_root(root, args.base_run, pattern) for root in roots}
    expected = set(range(args.expected_layers))
    for name, rows in per_root.items():
        missing = sorted(expected - {key for key in rows if key is not None})
        if missing:
            raise ValueError(f"{name} is missing layer results: {missing}")

    base_correct = sum(rows[None]["correct"] for rows in per_root.values())
    base_evaluated = sum(rows[None]["evaluated"] for rows in per_root.values())
    layer_rows: list[dict[str, Any]] = []
    for layer in range(args.expected_layers):
        correct = sum(rows[layer]["correct"] for rows in per_root.values())
        evaluated = sum(rows[layer]["evaluated"] for rows in per_root.values())
        if evaluated != base_evaluated:
            raise ValueError(f"L{layer} evaluated={evaluated}, base={base_evaluated}")
        row: dict[str, Any] = {
            "layer": layer,
            "correct": correct,
            "evaluated": evaluated,
            "score": correct / evaluated,
            "task_aware_damage_correct": base_correct - correct,
            "task_aware_damage": (base_correct - correct) / base_evaluated,
        }
        for name, rows in per_root.items():
            row[f"{name}_correct"] = rows[layer]["correct"]
            row[f"{name}_damage_correct"] = rows[None]["correct"] - rows[layer]["correct"]
        layer_rows.append(row)

    ranks = average_ranks(
        [float(row["task_aware_damage"]) for row in layer_rows], descending=True
    )
    for row, rank in zip(layer_rows, ranks):
        row["task_aware_rank"] = rank
    ranking = sorted(layer_rows, key=lambda row: (row["task_aware_rank"], row["layer"]))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "codesensiquant.ranking.task_aware.v1",
        "domain": args.domain,
        "direction": "int4_to_int2_degradation",
        "base_run": args.base_run,
        "base_correct": base_correct,
        "base_evaluated": base_evaluated,
        "base_score": base_correct / base_evaluated,
        "roots": [str(root) for root in roots],
        "layers": layer_rows,
        "layer_ranking": ranking,
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_csv(output.with_suffix(".csv"), layer_rows)

    metric = "4data pass@1" if args.domain == "code" else "GSM8K Exact Match"
    lines = [
        f"# {args.domain.title()} Task-Aware INT4-to-INT2 ranking",
        "",
        f"Metric: {metric}. Base: {base_correct}/{base_evaluated} ({base_correct/base_evaluated:.4%}).",
        "",
        "| Rank | Layer | Score | Correct loss |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for row in ranking:
        lines.append(
            f"| {row['task_aware_rank']:.1f} | L{row['layer']} | {row['score']:.4%} | "
            f"{row['task_aware_damage_correct']:+d} |"
        )
    output.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {output}, {output.with_suffix('.csv')}, and {output.with_suffix('.md')}")


if __name__ == "__main__":
    main()
