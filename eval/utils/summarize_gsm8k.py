from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize GSM8K layer sensitivity results.")
    parser.add_argument("--root", required=True)
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory for summary.csv, ranking.json, and ranking.md. Defaults to --root.",
    )
    parser.add_argument("--base-run", required=True)
    parser.add_argument("--layer-regex", default=r"restore-l(\d+)-")
    parser.add_argument(
        "--ranking-mode",
        choices=("restore", "degrade"),
        default="restore",
        help=(
            "restore ranks accuracy gains over a low-bit base; degrade ranks accuracy "
            "losses relative to a high-bit base."
        ),
    )
    return parser.parse_args()


def load_rows(root: Path, layer_regex: str, base_run: str) -> list[dict[str, Any]]:
    pattern = re.compile(layer_regex)
    rows = []
    for path in sorted(root.glob("*/summary.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        if summary.get("schema") != "codesensiquant.gsm8k.v1":
            continue
        match = pattern.search(str(summary["run_name"]))
        if summary["run_name"] != base_run and match is None:
            continue
        rows.append(
            {
                "run_name": summary["run_name"],
                "layer": int(match.group(1)) if match else None,
                "accuracy": float(summary["accuracy"]),
                "correct": int(summary["correct"]),
                "evaluated": int(summary["evaluated"]),
                "missing_predictions": int(summary["missing_predictions"]),
                "avg_generation_seconds": float(summary["avg_generation_seconds"]),
            }
        )
    return rows


def assign_average_ranks(rows: list[dict[str, Any]]) -> None:
    ordered = sorted(rows, key=lambda row: (-row["sensitivity_accuracy"], row["layer"]))
    start = 0
    while start < len(ordered):
        end = start + 1
        while (
            end < len(ordered)
            and ordered[end]["sensitivity_accuracy"]
            == ordered[start]["sensitivity_accuracy"]
        ):
            end += 1
        rank = ((start + 1) + end) / 2
        for row in ordered[start:end]:
            row["rank"] = rank
        start = end


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    output_dir = Path(args.output_dir) if args.output_dir else root
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(root, args.layer_regex, args.base_run)
    if not rows:
        raise FileNotFoundError(f"No GSM8K summary.json files found under {root}")
    base = next((row for row in rows if row["run_name"] == args.base_run), None)
    if base is None:
        raise ValueError(f"Base run {args.base_run!r} is missing under {root}")
    for row in rows:
        if row["evaluated"] != base["evaluated"]:
            raise ValueError(
                f"Incomparable sample counts: {row['run_name']}={row['evaluated']}, "
                f"base={base['evaluated']}"
            )
        row["delta_accuracy_vs_base"] = row["accuracy"] - base["accuracy"]
        row["delta_correct_vs_base"] = row["correct"] - base["correct"]
        sign = -1 if args.ranking_mode == "degrade" else 1
        row["sensitivity_accuracy"] = sign * row["delta_accuracy_vs_base"]
        row["sensitivity_correct"] = sign * row["delta_correct_vs_base"]
        row["rank"] = None

    layer_rows = [row for row in rows if row["layer"] is not None]
    assign_average_ranks(layer_rows)
    ranking = sorted(layer_rows, key=lambda row: (row["rank"], row["layer"]))
    output = {
        "schema": "codesensiquant.gsm8k-ranking.v1",
        "ranking_mode": args.ranking_mode,
        "base_run": args.base_run,
        "base_accuracy": base["accuracy"],
        "base_correct": base["correct"],
        "evaluated": base["evaluated"],
        "results": rows,
        "layer_ranking": ranking,
    }
    (output_dir / "ranking.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_csv(output_dir / "summary.csv", rows)

    if args.ranking_mode == "degrade":
        title = "# GSM8K 单层降级数学敏感度排名"
        description = "按相对高精度 base 的 GSM8K Exact Match 损失排序；并列结果使用平均排名。"
        sensitivity_label = "Accuracy loss"
        correct_label = "Correct loss"
    else:
        title = "# GSM8K 单层恢复数学敏感度排名"
        description = "按相对低精度 base 的 GSM8K Exact Match 增益排序；并列结果使用平均排名。"
        sensitivity_label = "Accuracy gain"
        correct_label = "Correct gain"
    lines = [
        title,
        "",
        f"Base accuracy: {base['accuracy']:.4%} ({base['correct']}/{base['evaluated']})。",
        "",
        description,
        "",
        f"| Rank | Layer | Accuracy | {sensitivity_label} | {correct_label} | Missing |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in ranking:
        lines.append(
            f"| {row['rank']:.1f} | L{row['layer']} | {row['accuracy']:.4%} | "
            f"{row['sensitivity_accuracy']:+.4%} | {row['sensitivity_correct']:+d} | "
            f"{row['missing_predictions']} |"
        )
    (output_dir / "ranking.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {output_dir / 'summary.csv'}")
    print(f"Wrote {output_dir / 'ranking.json'}")
    print(f"Wrote {output_dir / 'ranking.md'}")


if __name__ == "__main__":
    main()
