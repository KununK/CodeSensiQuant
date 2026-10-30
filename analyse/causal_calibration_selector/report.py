from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from analyse.causal_calibration_selector.core import (
    MODEL_KIND,
    ROBUST_SCORE_FIELD,
    utility_score,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Report causal calibration score stability.")
    parser.add_argument("--scores", required=True)
    parser.add_argument("--table", default="")
    parser.add_argument("--cost-power", type=float, default=1.0)
    parser.add_argument("--score-field", default=ROBUST_SCORE_FIELD)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.6g}"


def main() -> None:
    args = parse_args()
    data = json.loads(Path(args.scores).read_text(encoding="utf-8"))
    if data.get("kind") != MODEL_KIND:
        raise ValueError("Unsupported causal score artifact")
    items = list(data["features"])
    costs: dict[tuple[int, str], int] = {}
    if args.table:
        for row in read_jsonl(args.table):
            key = (int(row["layer"]), str(row["module"]))
            costs[key] = int(row["features"].get("module_delta_bytes", 0))

    for item in items:
        key = (int(item["layer"]), str(item["module"]))
        features = item["features"]
        if args.score_field not in features:
            raise ValueError(
                f"Score artifact lacks {args.score_field}; rerun causal collection"
            )
        score = float(features[args.score_field])
        item["utility"] = (
            utility_score(score, costs[key], args.cost_power) if key in costs else score
        )
    gains = [float(item["features"]["predicted_kl_gain"]) for item in items]
    if not any(abs(value) > 0 for value in gains):
        raise ValueError(
            "All predicted KL gains are zero; the score artifact has backward underflow"
        )
    scores = [float(item["features"][args.score_field]) for item in items]
    if max(scores) <= min(scores):
        raise ValueError(f"Score field {args.score_field} does not rank modules")
    fractions = [
        float(item["features"]["predicted_kl_gain_positive_fraction"])
        for item in items
        if "predicted_kl_gain_positive_fraction" in item["features"]
    ]
    stable_positive = sum(value >= 0.75 for value in fractions)
    unstable = sum(0.25 < value < 0.75 for value in fractions)
    ordered = sorted(items, key=lambda item: item["utility"], reverse=True)
    backward_scales = [float(value) for value in data.get("backward_loss_scales_used", [])]
    retried_samples = sum(
        value < float(data.get("backward_loss_scale_initial", 1.0))
        for value in backward_scales
    )
    split_half = data.get("split_half_stability", {})

    lines = [
        "# Causal Calibration Selector Report",
        "",
        f"- Scores: `{args.scores}`",
        f"- Objective: `{data['objective']}`",
        f"- Task labels used: `{str(data['task_labels_used']).lower()}`",
        f"- Samples: {data['num_samples_used']} (offset {data.get('sample_offset', 0)})",
        f"- Tokens per sample: {data['tokens_per_sample']}",
        f"- Mean teacher KL: {fmt(data['teacher_kl_mean'])}",
        f"- Raw gain range: {fmt(min(gains))} to {fmt(max(gains))}",
        f"- Selector score field: `{args.score_field}`",
        f"- Selector score range: {fmt(min(scores))} to {fmt(max(scores))}",
        f"- Split-half Spearman: {fmt(split_half.get('spearman'))}",
        f"- Backward loss scale range: "
        f"{f'{min(backward_scales):.6g} to {max(backward_scales):.6g}' if backward_scales else 'n/a'}",
        f"- Samples requiring scale retry: "
        f"{f'{retried_samples}/{len(backward_scales)}' if backward_scales else 'n/a'}",
        f"- CUDA peak allocated GiB: {fmt(data.get('cuda_peak_allocated_gib'))}",
        f"- CUDA peak reserved GiB: {fmt(data.get('cuda_peak_reserved_gib'))}",
        f"- Positive mean gain modules: {sum(value > 0 for value in gains)}/{len(gains)}",
        f"- Positive fraction >= 0.75: "
        f"{f'{stable_positive}/{len(items)}' if fractions else 'n/a'}",
        f"- Sign-unstable modules (0.25 < fraction < 0.75): "
        f"{f'{unstable}/{len(items)}' if fractions else 'n/a'}",
        f"- Cost power: {args.cost_power if args.table else 'not applied'}",
        "",
        f"## Top {min(args.top_k, len(ordered))} modules",
        "",
        "| Rank | Layer | Module | Utility | Robust rank | Rank stderr | Mean gain | Gain positive fraction |",
        "| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, item in enumerate(ordered[: args.top_k], start=1):
        f = item["features"]
        lines.append(
            f"| {rank} | {item['layer']} | {item['module']} | {fmt(item['utility'])} | "
            f"{fmt(f[args.score_field])} | {fmt(f.get('causal_rank_stderr'))} | "
            f"{fmt(f['predicted_kl_gain'])} | "
            f"{fmt(f.get('predicted_kl_gain_positive_fraction'))} |"
        )
    top_overlap = split_half.get("top_overlap", {})
    if top_overlap:
        lines.extend(("", "## Split-half overlap", "", "| Top-K | Overlap | Jaccard |", "| ---: | ---: | ---: |"))
        for top_k, values in sorted(top_overlap.items(), key=lambda item: int(item[0])):
            lines.append(
                f"| {top_k} | {values['overlap']} | {fmt(values['jaccard'])} |"
            )
    if not all(math.isfinite(float(item["utility"])) for item in ordered):
        raise ValueError("Report contains non-finite module utility")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote causal selector report: {output}")


if __name__ == "__main__":
    main()

