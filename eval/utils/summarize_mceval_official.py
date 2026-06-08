from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize official McEval result files.")
    parser.add_argument("--result-root", default="eval/outputs/mceval_official_results")
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def display_path(path: Path) -> str:
    if not path.is_absolute():
        return str(path)
    try:
        return str(path.relative_to(Path.cwd()))
    except ValueError:
        return str(path)


def parse_score_line(path: Path, line: str) -> dict[str, Any]:
    language, payload = line.rstrip("\n").split("\t", 1)
    score = json.loads(payload)
    return {
        "language": language,
        "correct": int(score.get("correct", 0)),
        "total_count": int(score.get("total_count", 0)),
        "accuracy": float(score.get("accuracy", 0.0)),
        "fim_result": json.dumps(score.get("fim_result", {}), sort_keys=True),
        "source_file": display_path(path),
    }


def summarize_file(result_root: Path, path: Path) -> list[dict[str, Any]]:
    rel = path.relative_to(result_root)
    if len(rel.parts) >= 3:
        subset = rel.parts[0]
        run = rel.parts[1]
    elif len(rel.parts) == 2:
        subset = result_root.name
        run = rel.parts[0]
    else:
        raise ValueError(f"Unexpected McEval result path: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = parse_score_line(path, line)
            row["subset"] = subset
            row["run"] = run
            rows.append(row)
    return rows


def main() -> None:
    args = parse_args()
    result_root = Path(args.result_root)
    output = Path(args.output) if args.output else result_root / "summary.csv"
    files = sorted(
        path
        for path in result_root.rglob("*.jsonl")
        if not path.name.endswith("_detail.jsonl")
    )

    rows: list[dict[str, Any]] = []
    for path in files:
        rows.extend(summarize_file(result_root, path))

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "subset",
                "run",
                "language",
                "correct",
                "total_count",
                "accuracy",
                "fim_result",
                "source_file",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(output)


if __name__ == "__main__":
    main()
