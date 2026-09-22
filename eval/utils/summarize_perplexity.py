from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize per-model perplexity results.")
    parser.add_argument("--root", required=True)
    parser.add_argument("--base-run", required=True)
    parser.add_argument("--layer-regex", default=r"restore-l(\d+)-")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--title", default="Perplexity")
    parser.add_argument("--ranking-mode", choices=("restore", "degrade"), default="restore")
    parser.add_argument("--expected-layers", type=int, default=None)
    return parser.parse_args()


def load_rows(root: Path, layer_regex: str) -> list[dict[str, Any]]:
    pattern = re.compile(layer_regex)
    rows: list[dict[str, Any]] = []
    for path in sorted(root.glob("*/summary.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        match = pattern.search(str(result["run_name"]))
        rows.append(
            {
                "run_name": result["run_name"],
                "layer": int(match.group(1)) if match else None,
                "ppl": float(result["ppl"]),
                "mean_nll": float(result["mean_nll"]),
                "evaluated_tokens": int(result["evaluated_tokens"]),
                "num_windows": int(result["num_windows"]),
                "elapsed_seconds": float(result["elapsed_seconds"]),
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    output_dir = Path(args.output_dir) if args.output_dir else root
    rows = load_rows(root, args.layer_regex)
    if not rows:
        raise FileNotFoundError(f"No summary.json files found under {root}")
    base = next((row for row in rows if row["run_name"] == args.base_run), None)
    if base is None:
        raise ValueError(f"Base run {args.base_run!r} is missing under {root}")
    for row in rows:
        if args.ranking_mode == "degrade":
            row["delta_ppl_vs_base"] = row["ppl"] - base["ppl"]
            row["delta_nll_vs_base"] = row["mean_nll"] - base["mean_nll"]
        else:
            row["delta_ppl_vs_base"] = base["ppl"] - row["ppl"]
            row["delta_nll_vs_base"] = base["mean_nll"] - row["mean_nll"]
        row["sensitivity_ppl"] = row["delta_ppl_vs_base"]
        row["sensitivity_nll"] = row["delta_nll_vs_base"]
        row["rank"] = None
    ranking = sorted(
        (row for row in rows if row["layer"] is not None),
        key=lambda row: (row["sensitivity_nll"], -row["layer"]),
        reverse=True,
    )
    if args.expected_layers is not None:
        observed = {int(row["layer"]) for row in ranking}
        expected = set(range(args.expected_layers))
        if observed != expected:
            raise ValueError(
                f"Incomplete layer results: missing={sorted(expected - observed)} "
                f"unexpected={sorted(observed - expected)}"
            )
    for rank, row in enumerate(ranking, start=1):
        row["rank"] = rank

    output = {
        "schema": "codesensiquant.perplexity-ranking.v1",
        "ranking_mode": args.ranking_mode,
        "base_run": args.base_run,
        "base_ppl": base["ppl"],
        "base_mean_nll": base["mean_nll"],
        "results": rows,
        "layer_ranking": ranking,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "ranking.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_csv(output_dir / "summary.csv", rows)

    if args.ranking_mode == "degrade":
        heading = f"# {args.title} INT4-to-INT2 layer sensitivity"
        base_label = "INT4 base"
        description = "Ranks layers by the NLL increase caused by degrading that layer from INT4 to INT2."
    else:
        heading = f"# {args.title} single-layer restoration sensitivity"
        base_label = "Low-bit base"
        description = "Ranks layers by the NLL decrease obtained by restoring that layer."
    lines = [
        heading,
        "",
        f"{base_label} PPL: {base['ppl']:.6f}; mean NLL: {base['mean_nll']:.8f}。",
        "",
        description,
        "",
        "| Rank | Layer | PPL | PPL damage | NLL damage |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in ranking:
        lines.append(
            f"| {row['rank']} | {row['layer']} | {row['ppl']:.6f} | "
            f"{row['sensitivity_ppl']:.6f} | {row['sensitivity_nll']:.8f} |"
        )
    (output_dir / "ranking.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {output_dir / 'summary.csv'}")
    print(f"Wrote {output_dir / 'ranking.json'}")
    print(f"Wrote {output_dir / 'ranking.md'}")


if __name__ == "__main__":
    main()
