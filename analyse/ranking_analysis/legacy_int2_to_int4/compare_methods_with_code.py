#!/usr/bin/env python3
"""Compare five layer-sensitivity rankings against task-aware code results."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyse.ranking_analysis.legacy_int2_to_int4.compare_hessian_with_code import (  # noqa: E402
    load_code_results,
)
from analyse.ranking_analysis.ranking_metrics import (  # noqa: E402
    average_ranks,
    kendall_tau_b,
    spearman_correlation,
)

OUTPUT_STEM = "quantization_sensitivity_method_comparison"
METHOD_ORDER = ("hessian", "activation", "fisher", "ppl", "task_aware")
METHOD_LABELS = {
    "hessian": "Hessian",
    "activation": "Activation",
    "fisher": "Fisher",
    "ppl": "PPL",
    "task_aware": "Task-Aware",
}


def parse_args() -> argparse.Namespace:
    quant_root = REPO_ROOT.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--proxy-scores",
        type=Path,
        default=(
            SCRIPT_DIR
            / "activation_fisher/"
            "qwen25-coder-14b-gptq-int2-to-int4-magicoder-s32-t1024.json"
        ),
    )
    parser.add_argument(
        "--hessian-scores",
        type=Path,
        default=(
            SCRIPT_DIR
            / "hessian/qwen25-coder-14b-gptq-int2-to-int4-magicoder-s32-t1024.json"
        ),
    )
    parser.add_argument(
        "--ppl-scores",
        type=Path,
        default=quant_root / "report/9_05/ppl_vs_code_layer_sensitivity.csv",
    )
    parser.add_argument(
        "--code-report",
        type=Path,
        default=quant_root / "report/7_07/mixed_2bit_4bit_layer_results.md",
    )
    parser.add_argument("--output-dir", type=Path, default=quant_root / "report/9_10")
    parser.add_argument("--dpi", type=int, default=220)
    return parser.parse_args()


def load_rows(path: Path, schema: str) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != schema:
        raise ValueError(f"Unsupported schema in {path}: {data.get('schema')!r}")
    return {int(row["layer"]): row for row in data["layers"]}, data


def load_ppl_results(path: Path) -> dict[int, dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {int(row["layer"]): row for row in csv.DictReader(handle)}


def rank_map(layers: list[int], values: dict[int, float]) -> dict[int, float]:
    return dict(zip(layers, average_ranks([values[layer] for layer in layers], descending=True)))


def top_layers(ranks: dict[int, float], k: int) -> list[int]:
    return sorted(ranks, key=lambda layer: (ranks[layer], layer))[:k]


def summarize(
    layers: list[int],
    scores: dict[int, float],
    code_scores: dict[int, float],
    ranks: dict[int, float],
    code_ranks: dict[int, float],
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "spearman_vs_code": spearman_correlation(
            [scores[layer] for layer in layers], [code_scores[layer] for layer in layers]
        ),
        "kendall_tau_b_vs_code": kendall_tau_b(
            [scores[layer] for layer in layers], [code_scores[layer] for layer in layers]
        ),
        "top_k_overlap_vs_code": {},
    }
    for k in (5, 10):
        method_top = top_layers(ranks, k)
        code_top = top_layers(code_ranks, k)
        overlap = sorted(set(method_top) & set(code_top))
        result["top_k_overlap_vs_code"][str(k)] = {
            "overlap_count": len(overlap),
            "overlap_layers": overlap,
            "method_layers": method_top,
            "code_layers": code_top,
        }
    return result


def build_comparison(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    proxy, proxy_meta = load_rows(args.proxy_scores, "codesensiquant.proxy_sensitivity.v1")
    hessian, hessian_meta = load_rows(
        args.hessian_scores, "codesensiquant.hessian_sensitivity.v1"
    )
    ppl = load_ppl_results(args.ppl_scores)
    code = load_code_results(args.code_report)
    if not (set(proxy) == set(hessian) == set(ppl) == set(code)):
        raise ValueError("Hessian, Activation/Fisher, PPL, and Task-Aware inputs differ by layer")

    layers = sorted(proxy)
    code_scores = {layer: float(code[layer]["delta_vs_base"]) for layer in layers}
    code_ranks = {layer: float(code[layer]["reported_rank"]) for layer in layers}
    scores = {
        "hessian": {
            layer: float(hessian[layer]["relative_hessian_upgrade_gain"]) for layer in layers
        },
        "activation": {
            layer: float(proxy[layer]["activation_upgrade_gain_per_million_parameters"])
            for layer in layers
        },
        "fisher": {
            layer: float(proxy[layer]["fisher_upgrade_gain_per_million_parameters"])
            for layer in layers
        },
        "ppl": {layer: float(ppl[layer]["delta_ppl_vs_int2"]) for layer in layers},
        "task_aware": code_scores,
    }
    ranks = {name: rank_map(layers, scores[name]) for name in METHOD_ORDER}
    # Preserve the ranks already published by the two end-to-end evaluations.
    ranks["ppl"] = {layer: float(ppl[layer]["ppl_rank"]) for layer in layers}
    ranks["task_aware"] = code_ranks

    metrics = {
        name: summarize(layers, scores[name], code_scores, ranks[name], code_ranks)
        for name in METHOD_ORDER
    }
    rows = []
    for layer in layers:
        rows.append(
            {
                "layer": layer,
                "hessian_rank": ranks["hessian"][layer],
                "hessian_score": scores["hessian"][layer],
                "activation_rank": ranks["activation"][layer],
                "activation_score": scores["activation"][layer],
                "fisher_rank": ranks["fisher"][layer],
                "fisher_score": scores["fisher"][layer],
                "ppl_rank": ranks["ppl"][layer],
                "ppl": float(ppl[layer]["ppl"]),
                "ppl_delta_vs_int2": scores["ppl"][layer],
                "task_aware_rank": ranks["task_aware"][layer],
                "task_aware_delta_vs_int2": code_scores[layer],
            }
        )
    summary = {
        "method_order": [METHOD_LABELS[name] for name in METHOD_ORDER],
        "metrics": metrics,
        "inputs": {
            "hessian": str(args.hessian_scores),
            "activation_fisher": str(args.proxy_scores),
            "ppl": str(args.ppl_scores),
            "task_aware": str(args.code_report),
        },
        "calibration": {
            "hessian": hessian_meta.get("calibration", {}),
            "activation_fisher": proxy_meta.get("calibration", {}),
        },
    }
    return rows, summary


def _format_overlap(item: dict[str, Any], k: int) -> str:
    return f"{item['top_k_overlap_vs_code'][str(k)]['overlap_count']}/{k}"


def write_outputs(output_dir: Path, rows: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{OUTPUT_STEM}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / f"{OUTPUT_STEM}.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Quantization Sensitivity Method Comparison",
        "",
        "五类排名均表示将单个 Transformer 层从 INT2 恢复到 INT4 时的层敏感性。",
        "Task-Aware 以 HumanEval/HumanEval+ 的真实代码执行增益为参照。",
        "",
        "## Method Taxonomy",
        "",
        "| Category | Representative methods | Core signal | Objective |",
        "| --- | --- | --- | --- |",
        "| Hessian | GPTQ, SpQR | `H = 2XX^T`; `Delta L ~= 1/2 Delta w^T H Delta w` | Minimize second-order local reconstruction damage |",
        "| Activation | AWQ | `a_j = E[abs(X_j)]`; activation-weighted quantization error | Protect channels that process large activations |",
        "| Fisher | SqueezeLLM | `F_i = E[(dL/dw_i)^2]`; `sum_i F_i[(w_i-q2_i)^2-(w_i-q4_i)^2]` | Minimize calibration-loss-sensitive weight damage |",
        "| PPL | PPL-guided layer-wise search | `Delta PPL_l = PPL(INT2) - PPL(restore_l)` | Preserve general language-modeling quality |",
        "| Task-Aware | CSQ (ours) | `Delta Task_l = Score(restore_l) - Score(INT2)` | Preserve target-task functional capability |",
        "",
        "## Ranking Agreement",
        "",
        "| Ranking source | Spearman vs Code | Kendall | Top-5 overlap | Top-10 overlap |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    metrics = summary["metrics"]
    for name in METHOD_ORDER:
        item = metrics[name]
        lines.append(
            f"| {METHOD_LABELS[name]} | {item['spearman_vs_code']:.4f} | "
            f"{item['kendall_tau_b_vs_code']:.4f} | {_format_overlap(item, 5)} | "
            f"{_format_overlap(item, 10)} |"
        )
    lines.extend(
        [
            "",
            "Hessian、Activation 和 Fisher 使用 Magicoder calibration；PPL 使用 WikiText-2 test split，",
            "Task-Aware 使用代码执行测试。因此该对照关注不同敏感性定义的排名一致性，而不是把它们视作同一目标的重复估计。",
            "",
            "## Layer Rankings",
            "",
            "| Layer | Hessian | Activation | Fisher | PPL | Task-Aware |",
            "| ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in rows:
        lines.append(
            f"| L{row['layer']} | {row['hessian_rank']:.1f} | "
            f"{row['activation_rank']:.1f} | {row['fisher_rank']:.1f} | "
            f"{row['ppl_rank']:.1f} | {row['task_aware_rank']:.1f} |"
        )
    (output_dir / f"{OUTPUT_STEM}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_results(output_dir: Path, rows: list[dict[str, Any]], dpi: int) -> None:
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as path_effects

    rows = sorted(rows, key=lambda row: int(row["layer"]))
    layers = [int(row["layer"]) for row in rows]
    series = [
        ("Hessian", "hessian_rank", "#7c3aed", "s", "--", (0, 5)),
        ("Activation", "activation_rank", "#2563eb", "o", ":", (1, 5)),
        ("Fisher", "fisher_rank", "#059669", "^", "-.", (2, 5)),
        ("PPL", "ppl_rank", "#d97706", "v", (0, (7, 2)), (3, 5)),
        ("Task-Aware", "task_aware_rank", "#dc2626", "D", "-", (0, 2)),
    ]
    fig, ax = plt.subplots(figsize=(15, 6.8))
    fig.subplots_adjust(left=0.065, right=0.99, bottom=0.12, top=0.82)
    ax.axhspan(0.5, 10.5, color="#fef2f2", alpha=0.75, zorder=0)
    for label, key, color, marker, linestyle, markevery in series:
        is_task_aware = label == "Task-Aware"
        line, = ax.plot(
            layers,
            [float(row[key]) for row in rows],
            label=label,
            color=color,
            marker=marker,
            linestyle=linestyle,
            markevery=markevery,
            markersize=4.5 if is_task_aware else 4.0,
            linewidth=2.6 if is_task_aware else 1.65,
            alpha=1.0 if is_task_aware else 0.76,
            zorder=10 if is_task_aware else 2,
        )
        if is_task_aware:
            line.set_path_effects(
                [path_effects.Stroke(linewidth=4.5, foreground="white"), path_effects.Normal()]
            )
    fig.suptitle("Layer Sensitivity Rankings: Proxy Signals vs Task-Aware", y=0.98)
    ax.set_xlabel("Transformer layer")
    ax.set_ylabel("Sensitivity rank (1 = most sensitive)")
    ax.set_xlim(-0.5, max(layers) + 0.5)
    ax.set_ylim(len(layers) + 0.5, 0.5)
    ax.set_xticks(range(0, max(layers) + 1, 2))
    ax.set_yticks([1, 5, 10, 20, 30, 40, 48])
    ax.grid(color="#d1d5db", linewidth=0.65, alpha=0.75)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=1.0,
        ncol=5,
        loc="center",
        bbox_to_anchor=(0.5, 0.91),
    )
    for suffix in ("png", "pdf"):
        fig.savefig(output_dir / f"{OUTPUT_STEM}_rank_curve.{suffix}", dpi=dpi)
    plt.close(fig)

    denominator = max(len(layers) - 1, 1)
    heatmap = [
        [(len(layers) - float(row[key])) / denominator for row in rows]
        for _, key, _, _, _, _ in series
    ]
    fig, ax = plt.subplots(figsize=(15, 4.3), constrained_layout=True)
    image = ax.imshow(heatmap, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=1.0)
    ax.set_title("Normalized Layer Sensitivity Rankings")
    ax.set_xlabel("Transformer layer")
    ax.set_yticks(range(len(series)), labels=[item[0] for item in series])
    ax.set_xticks(range(len(layers)), labels=layers, fontsize=7)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02)
    colorbar.set_label("Sensitivity percentile (1 = most sensitive)")
    for suffix in ("png", "pdf"):
        fig.savefig(output_dir / f"{OUTPUT_STEM}_rank_heatmap.{suffix}", dpi=dpi)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    rows, summary = build_comparison(args)
    write_outputs(args.output_dir, rows, summary)
    figures_written = True
    try:
        plot_results(args.output_dir, rows, args.dpi)
    except ModuleNotFoundError as exc:
        if exc.name != "matplotlib":
            raise
        figures_written = False
    print(f"Wrote five-method comparison to {args.output_dir}")
    for name in METHOD_ORDER:
        item = summary["metrics"][name]
        print(
            f"{METHOD_LABELS[name]}: Spearman={item['spearman_vs_code']:.4f} "
            f"Kendall={item['kendall_tau_b_vs_code']:.4f} "
            f"Top10={_format_overlap(item, 10)}"
        )
    if not figures_written:
        print("matplotlib is unavailable; tables were written but figures were skipped")


if __name__ == "__main__":
    main()
