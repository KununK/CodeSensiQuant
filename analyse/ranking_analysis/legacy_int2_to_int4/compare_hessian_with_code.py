#!/usr/bin/env python3
"""Compare Hessian-proxy and code-execution layer sensitivity rankings."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyse.ranking_analysis.ranking_metrics import (  # noqa: E402
    average_ranks,
    kendall_tau_b,
    spearman_correlation,
)


def parse_args() -> argparse.Namespace:
    quant_root = REPO_ROOT.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hessian-scores",
        type=Path,
        default=(
            SCRIPT_DIR
            / "hessian/qwen25-coder-14b-gptq-int2-to-int4-magicoder-s32-t1024.json"
        ),
    )
    parser.add_argument(
        "--code-report",
        type=Path,
        default=quant_root / "report/7_07/mixed_2bit_4bit_layer_results.md",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=quant_root / "report/9_05",
    )
    parser.add_argument("--dpi", type=int, default=220)
    return parser.parse_args()


def load_hessian(path: Path) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != "codesensiquant.hessian_sensitivity.v1":
        raise ValueError(f"Unsupported Hessian score schema in {path}")
    results = {int(row["layer"]): row for row in data["layers"]}
    return results, data


def parse_score(value: str) -> float:
    match = re.match(r"([+-]?[0-9.]+)", value)
    if match is None:
        raise ValueError(f"Cannot parse score from {value!r}")
    return float(match.group(1))


def load_code_results(path: Path) -> dict[int, dict[str, float | int]]:
    text = path.read_text(encoding="utf-8")
    try:
        section = text.split("## Restore: All Layers", 1)[1].split("## Degrade:", 1)[0]
    except IndexError as exc:
        raise ValueError(f"Cannot find restore-layer table in {path}") from exc

    results: dict[int, dict[str, float | int]] = {}
    for line in section.splitlines():
        if not line.startswith("|"):
            continue
        fields = [field.strip() for field in line.strip("|").split("|")]
        if len(fields) < 13 or not fields[0].isdigit() or not fields[1].isdigit():
            continue
        layer = int(fields[1])
        results[layer] = {
            "reported_rank": int(fields[0]),
            "weighted_total": parse_score(fields[3]),
            "delta_vs_base": parse_score(fields[4]),
            "humaneval": parse_score(fields[9]),
            "humaneval_plus": parse_score(fields[11]),
        }
    return results


def validate_same_layers(hessian: dict[int, Any], code: dict[int, Any]) -> list[int]:
    if set(hessian) != set(code):
        raise ValueError(
            f"Layer mismatch: Hessian-only={sorted(set(hessian)-set(code))}, "
            f"code-only={sorted(set(code)-set(hessian))}"
        )
    return sorted(hessian)


def rank_map(layers: list[int], values: dict[int, float]) -> dict[int, float]:
    ranks = average_ranks([values[layer] for layer in layers], descending=True)
    return dict(zip(layers, ranks))


def top_layers(rank_by_layer: dict[int, float], k: int) -> list[int]:
    return sorted(rank_by_layer, key=lambda layer: (rank_by_layer[layer], layer))[:k]


def write_outputs(
    output_dir: Path,
    hessian: dict[int, dict[str, Any]],
    code: dict[int, dict[str, float | int]],
    metadata: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    layers = validate_same_layers(hessian, code)
    hessian_scores = {
        layer: float(hessian[layer]["relative_hessian_upgrade_gain"]) for layer in layers
    }
    code_scores = {layer: float(code[layer]["delta_vs_base"]) for layer in layers}
    hessian_ranks = rank_map(layers, hessian_scores)
    # Preserve the report's cross-dataset stability tie-break for tables and Top-k.
    # Rank correlations below still use the raw continuous code score, for which
    # Spearman assigns average ranks to exact ties.
    code_ranks = {layer: float(code[layer]["reported_rank"]) for layer in layers}
    summary: dict[str, Any] = {
        "spearman": spearman_correlation(
            [hessian_scores[layer] for layer in layers],
            [code_scores[layer] for layer in layers],
        ),
        "kendall_tau_b": kendall_tau_b(
            [hessian_scores[layer] for layer in layers],
            [code_scores[layer] for layer in layers],
        ),
        "top_k": {},
    }
    for k in (5, 10, 15):
        hessian_top = top_layers(hessian_ranks, k)
        code_top = top_layers(code_ranks, k)
        overlap = sorted(set(hessian_top) & set(code_top))
        summary["top_k"][str(k)] = {
            "overlap_count": len(overlap),
            "overlap_layers": overlap,
            "hessian_layers": hessian_top,
            "code_layers": code_top,
        }

    rows: list[dict[str, Any]] = []
    for layer in layers:
        rows.append(
            {
                "layer": layer,
                "hessian_rank": hessian_ranks[layer],
                "relative_hessian_upgrade_gain": hessian_scores[layer],
                "int2_relative_hessian_error": hessian[layer]["int2_relative_hessian_error"],
                "int4_relative_hessian_error": hessian[layer]["int4_relative_hessian_error"],
                "hessian_error_recovery_fraction": hessian[layer]["hessian_error_recovery_fraction"],
                "code_rank": code_ranks[layer],
                "code_delta_vs_int2": code_scores[layer],
                "code_weighted_total": code[layer]["weighted_total"],
                "humaneval": code[layer]["humaneval"],
                "humaneval_plus": code[layer]["humaneval_plus"],
                "absolute_rank_gap": abs(hessian_ranks[layer] - code_ranks[layer]),
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "hessian_vs_code_layer_sensitivity.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    (output_dir / "hessian_vs_code_layer_sensitivity.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    hessian_order = top_layers(hessian_ranks, len(layers))
    code_order = top_layers(code_ranks, len(layers))
    calibration = metadata["calibration"]
    lines = [
        "# Hessian Proxy vs Code-Execution Layer Sensitivity",
        "",
        "本实验使用同一组 Magicoder GPTQ INT2/INT4 checkpoint。Hessian 分数在 FP 模型激活上计算，",
        "主分数为 INT2 到 INT4 带来的相对局部重构误差下降；代码分数来自既有 HumanEval/HumanEval+ 单层恢复实验。",
        "",
        "## Summary",
        "",
        f"- Calibration: `{calibration['num_samples_used']}` samples, "
        f"maximum `{calibration['tokens_per_sample']}` tokens/sample.",
        f"- Spearman rank correlation: `{summary['spearman']:.4f}`.",
        f"- Kendall tau-b: `{summary['kendall_tau_b']:.4f}`.",
    ]
    for k in (5, 10, 15):
        item = summary["top_k"][str(k)]
        overlap = ", ".join(f"L{layer}" for layer in item["overlap_layers"]) or "none"
        lines.append(f"- Top-{k} overlap: `{item['overlap_count']}/{k}` ({overlap}).")
    lines.extend(
        [
            "",
            "## Top-15 Comparison",
            "",
            "| Rank | Hessian layer | Hessian gain | INT2 error | INT4 error | Code layer | Code delta |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for index in range(min(15, len(layers))):
        h_layer = hessian_order[index]
        c_layer = code_order[index]
        lines.append(
            f"| {index + 1} | L{h_layer} | {hessian_scores[h_layer]:.6g} | "
            f"{float(hessian[h_layer]['int2_relative_hessian_error']):.6g} | "
            f"{float(hessian[h_layer]['int4_relative_hessian_error']):.6g} | "
            f"L{c_layer} | {code_scores[c_layer]:+.2f} |"
        )
    lines.extend(
        [
            "",
            "## All Layers",
            "",
            "| Layer | Hessian rank | Hessian gain | Recovery | Code rank | Code delta | Rank gap |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in rows:
        lines.append(
            f"| L{row['layer']} | {row['hessian_rank']:.1f} | "
            f"{float(row['relative_hessian_upgrade_gain']):.6g} | "
            f"{float(row['hessian_error_recovery_fraction']):.3f} | "
            f"{row['code_rank']:.1f} | {float(row['code_delta_vs_int2']):+.2f} | "
            f"{row['absolute_rank_gap']:.1f} |"
        )
    (output_dir / "hessian_vs_code_layer_sensitivity.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return rows, summary


def plot_results(output_dir: Path, rows: list[dict[str, Any]], dpi: int) -> None:
    import matplotlib.pyplot as plt

    rows = sorted(rows, key=lambda row: int(row["layer"]))
    layers = [int(row["layer"]) for row in rows]
    hessian_ranks = [float(row["hessian_rank"]) for row in rows]
    code_ranks = [float(row["code_rank"]) for row in rows]

    fig, ax = plt.subplots(figsize=(14, 5.2), constrained_layout=True)
    ax.plot(layers, hessian_ranks, color="#2563eb", marker="o", markersize=3.8,
            linewidth=1.7, label="Hessian-proxy rank")
    ax.plot(layers, code_ranks, color="#dc2626", marker="s", markersize=3.5,
            linewidth=1.7, label="Code-execution rank")
    ax.set_title("Layer Sensitivity Ranking: Hessian Proxy vs Code Execution")
    ax.set_xlabel("Transformer layer")
    ax.set_ylabel("Sensitivity rank (1 = most sensitive)")
    ax.set_xlim(-0.5, max(layers) + 0.5)
    ax.set_ylim(len(layers) + 1, 0)
    ax.set_xticks(range(0, max(layers) + 1, 2))
    ax.grid(color="#d1d5db", linewidth=0.65, alpha=0.75)
    ax.legend(frameon=False, ncol=2, loc="upper center")
    for suffix in ("png", "pdf"):
        fig.savefig(output_dir / f"hessian_vs_code_layer_rank_curves.{suffix}", dpi=dpi)
    plt.close(fig)

    denominator = max(len(layers) - 1, 1)
    heatmap = [
        [(len(layers) - rank) / denominator for rank in hessian_ranks],
        [(len(layers) - rank) / denominator for rank in code_ranks],
    ]
    fig, ax = plt.subplots(figsize=(15, 3.2), constrained_layout=True)
    image = ax.imshow(heatmap, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=1.0,
                      interpolation="nearest")
    ax.set_title("Normalized Layer Sensitivity Rank")
    ax.set_xlabel("Transformer layer")
    ax.set_yticks([0, 1], labels=["Hessian proxy", "Code execution"])
    ax.set_xticks(range(len(layers)), labels=layers, fontsize=7)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02)
    colorbar.set_label("Sensitivity percentile (1 = most sensitive)")
    for suffix in ("png", "pdf"):
        fig.savefig(output_dir / f"hessian_vs_code_layer_rank_heatmap.{suffix}", dpi=dpi)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 5.8), constrained_layout=True)
    ax.scatter(hessian_ranks, code_ranks, color="#0f766e", s=32, alpha=0.8)
    for layer, x, y in zip(layers, hessian_ranks, code_ranks):
        ax.annotate(str(layer), (x, y), xytext=(3, 2), textcoords="offset points", fontsize=6)
    ax.plot([1, len(layers)], [1, len(layers)], color="#9ca3af", linestyle="--", linewidth=1)
    ax.set_xlabel("Hessian-proxy rank")
    ax.set_ylabel("Code-execution rank")
    ax.set_title("Layer Rank Agreement")
    ax.set_xlim(0, len(layers) + 1)
    ax.set_ylim(len(layers) + 1, 0)
    ax.invert_xaxis()
    ax.grid(color="#e5e7eb", linewidth=0.6)
    for suffix in ("png", "pdf"):
        fig.savefig(output_dir / f"hessian_vs_code_layer_rank_scatter.{suffix}", dpi=dpi)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    hessian, metadata = load_hessian(args.hessian_scores)
    code = load_code_results(args.code_report)
    rows, summary = write_outputs(args.output_dir, hessian, code, metadata)
    figures_written = True
    try:
        plot_results(args.output_dir, rows, args.dpi)
    except ModuleNotFoundError as exc:
        if exc.name != "matplotlib":
            raise
        figures_written = False
    print(f"Wrote Hessian/code comparison to {args.output_dir}")
    print(
        f"Spearman={summary['spearman']:.4f} "
        f"Kendall={summary['kendall_tau_b']:.4f} "
        f"Top10={summary['top_k']['10']['overlap_count']}/10"
    )
    if not figures_written:
        print(
            "Tables were written, but matplotlib is unavailable. "
            "Run this command with /usr/bin/python3 to generate figures."
        )


if __name__ == "__main__":
    main()
