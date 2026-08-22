from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize multiple code-probe metrics JSON files.")
    parser.add_argument(
        "--metrics",
        action="append",
        required=True,
        help="Metrics JSON path or glob. Repeat for multiple groups.",
    )
    parser.add_argument("--output", required=True, help="Output Markdown summary.")
    return parser.parse_args()


def expand_paths(patterns: list[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        matched = [Path(item) for item in glob.glob(pattern)]
        if matched:
            paths.extend(matched)
        else:
            paths.append(Path(pattern))
    unique = sorted({path.resolve(): path for path in paths}.values())
    missing = [str(path) for path in unique if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing metrics files: {missing}")
    return unique


def best_layer(metrics: dict[str, Any]) -> dict[str, Any]:
    return max(
        metrics["layers"],
        key=lambda row: (
            -1.0 if row.get("val_auc") is None else float(row["val_auc"]),
            -1.0 if row.get("val_accuracy") is None else float(row["val_accuracy"]),
        ),
    )


def fmt_float(value: Any) -> str:
    if value is None:
        return "NA"
    return f"{float(value):.4f}"


def compact_run_name(path: Path) -> str:
    name = path.name
    if name.endswith(".metrics.json"):
        name = name[: -len(".metrics.json")]
    return name


def main() -> None:
    args = parse_args()
    paths = expand_paths(args.metrics)

    lines = [
        "# Code Probe Summary",
        "",
        "| Run | Feature | Train | Test | Best Layer | Test AUC | Test Acc. | Majority Acc. | Pos. Rate | N | Pos. |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for path in paths:
        metrics = json.loads(path.read_text(encoding="utf-8"))
        row = best_layer(metrics)
        test = row.get("test", {})
        train_datasets = ",".join(metrics.get("train_datasets") or []) or "random"
        test_datasets = ",".join(metrics.get("test_datasets") or []) or "random"
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{compact_run_name(path)}`",
                    f"`{metrics.get('feature_mode', 'unknown')}`",
                    f"`{train_datasets}`",
                    f"`{test_datasets}`",
                    str(row["layer"]),
                    fmt_float(test.get("auc")),
                    fmt_float(test.get("accuracy")),
                    fmt_float(test.get("majority_accuracy")),
                    fmt_float(test.get("positive_rate")),
                    str(test.get("num_samples", "")),
                    str(test.get("num_positive", "")),
                ]
            )
            + " |"
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote probe summary: {output}")


if __name__ == "__main__":
    main()
