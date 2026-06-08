from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize official MultiPL-E result files.")
    parser.add_argument("--result-root", default="eval/outputs/multipl_e_official_results")
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def read_result(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def summarize_run(run_dir: Path) -> dict[str, Any]:
    files = sorted(run_dir.glob("*.results.json.gz"))
    problems = 0
    completions = 0
    passed = 0
    status_counts: dict[str, int] = {}
    min_completions: int | None = None
    max_completions = 0

    for path in files:
        data = read_result(path)
        results = data.get("results", [])
        problems += 1
        min_completions = len(results) if min_completions is None else min(min_completions, len(results))
        max_completions = max(max_completions, len(results))

        for result in results:
            completions += 1
            status = str(result.get("status", "unknown"))
            status_counts[status] = status_counts.get(status, 0) + 1
            if status == "OK" and result.get("exit_code") == 0:
                passed += 1

    return {
        "dataset": run_dir.parent.name if run_dir.parent.name != "multipl_e_official_results" else "",
        "run": run_dir.name,
        "problems": problems,
        "completions": completions,
        "passed": passed,
        "pass_at_1": passed / completions if completions else 0.0,
        "min_completions": min_completions or 0,
        "max_completions": max_completions,
        "status_counts": json.dumps(status_counts, sort_keys=True),
    }


def main() -> None:
    args = parse_args()
    result_root = Path(args.result_root)
    output = Path(args.output) if args.output else result_root / "summary.csv"
    run_dirs = sorted(path for path in result_root.glob("*/*") if path.is_dir())
    if not run_dirs:
        run_dirs = sorted(path for path in result_root.glob("*") if path.is_dir())
    rows = [summarize_run(path) for path in run_dirs]

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "run",
                "problems",
                "completions",
                "passed",
                "pass_at_1",
                "min_completions",
                "max_completions",
                "status_counts",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(output)


if __name__ == "__main__":
    main()
