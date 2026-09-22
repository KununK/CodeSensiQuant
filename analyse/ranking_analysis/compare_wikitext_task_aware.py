#!/usr/bin/env python3
"""Compare aligned WikiText-2 PPL with Code and Math Task-Aware rankings."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyse.ranking_analysis.ranking_metrics import (  # noqa: E402
    kendall_tau_b,
    spearman_correlation,
)

METHODS = ("wikitext2_ppl", "code_task_aware", "math_task_aware")
LABELS = {
    "wikitext2_ppl": "WikiText-2 PPL",
    "code_task_aware": "Code Task-Aware",
    "math_task_aware": "Math Task-Aware",
}
STYLES = {
    "wikitext2_ppl": ("#d97706", (0, (7, 2)), "v"),
    "code_task_aware": ("#dc2626", "-", "D"),
    "math_task_aware": ("#2563eb", "-", "o"),
}
STEM = "task_aware_vs_wikitext2_ppl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wikitext-ppl", required=True)
    parser.add_argument("--code-task-aware", required=True)
    parser.add_argument("--math-task-aware", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dpi", type=int, default=220)
    return parser.parse_args()


def indexed(path: str, rows_key: str) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {int(row["layer"]): row for row in data[rows_key]}, data


def top(ranks: dict[int, float], k: int) -> list[int]:
    return sorted(ranks, key=lambda layer: (ranks[layer], layer))[:k]


def agreement(
    layers: list[int],
    left: dict[int, float],
    right: dict[int, float],
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "spearman": spearman_correlation(
            [left[layer] for layer in layers], [right[layer] for layer in layers]
        ),
        "kendall_tau_b": kendall_tau_b(
            [left[layer] for layer in layers], [right[layer] for layer in layers]
        ),
    }
    for k in (5, 10):
        left_top = top(left, k)
        right_top = top(right, k)
        result[f"top{k}_overlap"] = sorted(set(left_top) & set(right_top))
    return result


def plot_curves(
    path: Path,
    title: str,
    layers: list[int],
    ranks: dict[str, dict[int, float]],
    methods: tuple[str, ...],
    dpi: int,
) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(14, 5.4))
    for index, method in enumerate(methods):
        color, linestyle, marker = STYLES[method]
        ax.plot(
            layers,
            [ranks[method][layer] for layer in layers],
            label=LABELS[method],
            color=color,
            linestyle=linestyle,
            marker=marker,
            markevery=(index, 3),
            linewidth=2.6 if "task_aware" in method else 1.9,
            markersize=5.2,
            alpha=0.95,
        )
    ax.set(
        title=title,
        xlabel="Layer",
        ylabel="Rank (1 = most sensitive)",
    )
    ax.set_xlim(-0.5, max(layers) + 0.5)
    ax.set_xticks(range(0, max(layers) + 1, 2))
    ax.set_ylim(len(layers) + 0.5, 0.5)
    ax.grid(alpha=0.3)
    ax.legend(frameon=True, ncol=len(methods))
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{suffix}"), dpi=dpi)
    plt.close(fig)


def plot_heatmap(
    path: Path,
    title: str,
    layers: list[int],
    ranks: dict[str, dict[int, float]],
    methods: tuple[str, ...],
    dpi: int,
) -> None:
    import matplotlib.pyplot as plt

    heatmap = [[ranks[method][layer] for layer in layers] for method in methods]
    height = 2.7 if len(methods) == 2 else 3.2
    fig, ax = plt.subplots(figsize=(15, height))
    image = ax.imshow(
        heatmap,
        aspect="auto",
        cmap="YlOrRd_r",
        vmin=1,
        vmax=len(layers),
    )
    ax.set(
        title=title,
        xlabel="Layer",
        yticks=range(len(methods)),
        yticklabels=[LABELS[method] for method in methods],
        xticks=range(len(layers)),
        xticklabels=layers,
    )
    ax.tick_params(axis="x", labelsize=7)
    fig.colorbar(image, ax=ax, label="Rank (lower is more sensitive)")
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{suffix}"), dpi=dpi)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    ppl, ppl_meta = indexed(args.wikitext_ppl, "layer_ranking")
    code, code_meta = indexed(args.code_task_aware, "layers")
    math, math_meta = indexed(args.math_task_aware, "layers")
    if not (set(ppl) == set(code) == set(math)):
        raise ValueError("WikiText-2, Code, and Math inputs do not contain identical layers")

    layers = sorted(ppl)
    ranks = {
        "wikitext2_ppl": {layer: float(ppl[layer]["rank"]) for layer in layers},
        "code_task_aware": {
            layer: float(code[layer]["task_aware_rank"]) for layer in layers
        },
        "math_task_aware": {
            layer: float(math[layer]["task_aware_rank"]) for layer in layers
        },
    }
    comparisons = {
        "wikitext2_vs_code": agreement(
            layers, ranks["wikitext2_ppl"], ranks["code_task_aware"]
        ),
        "wikitext2_vs_math": agreement(
            layers, ranks["wikitext2_ppl"], ranks["math_task_aware"]
        ),
        "code_vs_math": agreement(
            layers, ranks["code_task_aware"], ranks["math_task_aware"]
        ),
    }
    rows = [
        {"layer": layer, **{f"{method}_rank": ranks[method][layer] for method in METHODS}}
        for layer in layers
    ]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / f"{STEM}.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    payload = {
        "schema": "codesensiquant.ranking.wikitext_task_aware.v1",
        "direction": "int4_to_int2_degradation",
        "comparisons": comparisons,
        "inputs": vars(args),
        "metadata": {"wikitext2": ppl_meta, "code": code_meta, "math": math_meta},
        "rows": rows,
    }
    (output_dir / f"{STEM}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# WikiText-2 PPL vs Task-Aware rankings",
        "",
        "All rankings use the same GPTQ Magicoder checkpoints and measure INT4-to-INT2 layer degradation.",
        "",
        "| Comparison | Spearman | Kendall | Top-5 | Top-10 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    names = {
        "wikitext2_vs_code": "WikiText-2 vs Code Task-Aware",
        "wikitext2_vs_math": "WikiText-2 vs Math Task-Aware",
        "code_vs_math": "Code vs Math Task-Aware",
    }
    for name, item in comparisons.items():
        lines.append(
            f"| {names[name]} | {item['spearman']:.4f} | {item['kendall_tau_b']:.4f} | "
            f"{len(item['top5_overlap'])}/5 | {len(item['top10_overlap'])}/10 |"
        )
    (output_dir / f"{STEM}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    plot_curves(
        output_dir / f"{STEM}_curve",
        "WikiText-2 PPL vs Task-Aware layer sensitivity",
        layers,
        ranks,
        METHODS,
        args.dpi,
    )
    plot_heatmap(
        output_dir / f"{STEM}_heatmap",
        "WikiText-2 PPL vs Task-Aware layer sensitivity",
        layers,
        ranks,
        METHODS,
        args.dpi,
    )
    pairwise_dir = output_dir / "pairwise"
    pairwise_dir.mkdir(exist_ok=True)
    for task_method in ("code_task_aware", "math_task_aware"):
        methods = ("wikitext2_ppl", task_method)
        pair_stem = f"wikitext2_ppl_vs_{task_method}"
        title = f"WikiText-2 PPL vs {LABELS[task_method]}"
        plot_curves(pairwise_dir / f"{pair_stem}_curve", title, layers, ranks, methods, args.dpi)
        plot_heatmap(
            pairwise_dir / f"{pair_stem}_heatmap", title, layers, ranks, methods, args.dpi
        )
    print(f"Wrote WikiText-2/Task-Aware comparison to {output_dir}")


if __name__ == "__main__":
    main()
