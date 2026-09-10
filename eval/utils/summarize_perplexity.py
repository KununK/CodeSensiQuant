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
    rows = load_rows(root, args.layer_regex)
    if not rows:
        raise FileNotFoundError(f"No summary.json files found under {root}")
    base = next((row for row in rows if row["run_name"] == args.base_run), None)
    if base is None:
        raise ValueError(f"Base run {args.base_run!r} is missing under {root}")
    for row in rows:
        row["delta_ppl_vs_base"] = base["ppl"] - row["ppl"]
        row["delta_nll_vs_base"] = base["mean_nll"] - row["mean_nll"]
        row["rank"] = None
    ranking = sorted(
        (row for row in rows if row["layer"] is not None),
        key=lambda row: (row["delta_nll_vs_base"], -row["layer"]),
        reverse=True,
    )
    for rank, row in enumerate(ranking, start=1):
        row["rank"] = rank

    output = {
        "schema": "codesensiquant.perplexity-ranking.v1",
        "base_run": args.base_run,
        "base_ppl": base["ppl"],
        "base_mean_nll": base["mean_nll"],
        "results": rows,
        "layer_ranking": ranking,
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "ranking.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_csv(root / "summary.csv", rows)

    lines = [
        "# WikiText-2 单层恢复 PPL 排名",
        "",
        f"INT2 base PPL: {base['ppl']:.6f}; mean NLL: {base['mean_nll']:.8f}。",
        "",
        "按相对 INT2 base 的 NLL 降幅由高到低排序；正值表示恢复该层后改善。",
        "",
        "| Rank | Layer | PPL | Delta PPL | Delta NLL |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in ranking:
        lines.append(
            f"| {row['rank']} | {row['layer']} | {row['ppl']:.6f} | "
            f"{row['delta_ppl_vs_base']:.6f} | {row['delta_nll_vs_base']:.8f} |"
        )
    (root / "ranking.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {root / 'summary.csv'}")
    print(f"Wrote {root / 'ranking.json'}")
    print(f"Wrote {root / 'ranking.md'}")


if __name__ == "__main__":
    main()
