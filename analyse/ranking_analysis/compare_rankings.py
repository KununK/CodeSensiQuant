#!/usr/bin/env python3
"""Compare aligned Hessian, Activation, Fisher, PPL, and Task-Aware rankings."""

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

METHODS = ("hessian", "activation", "fisher", "ppl", "task_aware")
PROXY_METHODS = METHODS[:-1]
LABELS = {
    "hessian": "Hessian",
    "activation": "Activation",
    "fisher": "Fisher",
    "ppl": "PPL",
    "task_aware": "Task-Aware",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=("code", "math"), required=True)
    parser.add_argument("--hessian", required=True)
    parser.add_argument("--activation-fisher", required=True)
    parser.add_argument("--ppl", required=True)
    parser.add_argument("--task-aware", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dpi", type=int, default=220)
    return parser.parse_args()


def indexed(path: str, rows_key: str) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {int(row["layer"]): row for row in data[rows_key]}, data


def top(ranks: dict[int, float], k: int) -> list[int]:
    return sorted(ranks, key=lambda layer: (ranks[layer], layer))[:k]


def plot_pairwise_rankings(
    output_dir: Path,
    stem: str,
    domain: str,
    layers: list[int],
    ranks: dict[str, dict[int, float]],
    styles: dict[str, tuple[Any, Any, str]],
    dpi: int,
) -> None:
    import matplotlib.pyplot as plt

    pairwise_dir = output_dir / "pairwise"
    pairwise_dir.mkdir(parents=True, exist_ok=True)
    for method in PROXY_METHODS:
        proxy_color, proxy_linestyle, proxy_marker = styles[method]
        task_color, task_linestyle, task_marker = styles["task_aware"]
        pair_stem = f"{stem}_{method}_vs_task_aware"

        fig, ax = plt.subplots(figsize=(14, 5.4))
        ax.plot(
            layers,
            [ranks[method][layer] for layer in layers],
            label=LABELS[method],
            color=proxy_color,
            linestyle=proxy_linestyle,
            marker=proxy_marker,
            markevery=(0, 3),
            linewidth=1.9,
            markersize=5,
            alpha=0.9,
        )
        ax.plot(
            layers,
            [ranks["task_aware"][layer] for layer in layers],
            label=LABELS["task_aware"],
            color=task_color,
            linestyle=task_linestyle,
            marker=task_marker,
            markevery=(1, 3),
            linewidth=2.7,
            markersize=5.5,
        )
        ax.set(
            title=f"{domain.title()}: {LABELS[method]} vs Task-Aware",
            xlabel="Layer",
            ylabel="Rank (1 = most sensitive)",
        )
        ax.set_xlim(-0.5, max(layers) + 0.5)
        ax.set_xticks(range(0, max(layers) + 1, 2))
        ax.set_ylim(len(layers) + 0.5, 0.5)
        ax.grid(alpha=0.3)
        ax.legend(frameon=True, ncol=2)
        fig.tight_layout()
        for suffix in ("png", "pdf"):
            fig.savefig(pairwise_dir / f"{pair_stem}_curve.{suffix}", dpi=dpi)
        plt.close(fig)

        heatmap = [
            [ranks[method][layer] for layer in layers],
            [ranks["task_aware"][layer] for layer in layers],
        ]
        fig, ax = plt.subplots(figsize=(15, 2.65))
        image = ax.imshow(heatmap, aspect="auto", cmap="YlOrRd_r", vmin=1, vmax=len(layers))
        ax.set(
            title=f"{domain.title()}: {LABELS[method]} vs Task-Aware",
            xlabel="Layer",
            yticks=(0, 1),
            yticklabels=(LABELS[method], LABELS["task_aware"]),
            xticks=range(len(layers)),
            xticklabels=layers,
        )
        ax.tick_params(axis="x", labelsize=7)
        fig.colorbar(image, ax=ax, label="Rank (lower is more sensitive)")
        fig.tight_layout()
        for suffix in ("png", "pdf"):
            fig.savefig(pairwise_dir / f"{pair_stem}_heatmap.{suffix}", dpi=dpi)
        plt.close(fig)


def main() -> None:
    args = parse_args()
    hessian, h_meta = indexed(args.hessian, "layers")
    proxy, p_meta = indexed(args.activation_fisher, "layers")
    ppl, ppl_meta = indexed(args.ppl, "layer_ranking")
    task, task_meta = indexed(args.task_aware, "layers")
    if not (set(hessian) == set(proxy) == set(ppl) == set(task)):
        raise ValueError("Ranking inputs do not contain identical layer sets")
    layers = sorted(task)
    ranks = {
        "hessian": {layer: float(hessian[layer]["hessian_rank"]) for layer in layers},
        "activation": {layer: float(proxy[layer]["activation_rank"]) for layer in layers},
        "fisher": {layer: float(proxy[layer]["fisher_rank"]) for layer in layers},
        "ppl": {layer: float(ppl[layer]["rank"]) for layer in layers},
        "task_aware": {layer: float(task[layer]["task_aware_rank"]) for layer in layers},
    }
    reference = ranks["task_aware"]
    metrics: dict[str, Any] = {}
    for method in METHODS:
        method_ranks = ranks[method]
        entry: dict[str, Any] = {
            "spearman_vs_task_aware": spearman_correlation(
                [method_ranks[layer] for layer in layers],
                [reference[layer] for layer in layers],
            ),
            "kendall_tau_b_vs_task_aware": kendall_tau_b(
                [method_ranks[layer] for layer in layers],
                [reference[layer] for layer in layers],
            ),
        }
        for k in (5, 10):
            method_top = top(method_ranks, k)
            reference_top = top(reference, k)
            entry[f"top{k}_overlap"] = sorted(set(method_top) & set(reference_top))
        metrics[method] = entry

    rows = [
        {"layer": layer, **{f"{method}_rank": ranks[method][layer] for method in METHODS}}
        for layer in layers
    ]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.domain}_ranking_comparison"
    with (output_dir / f"{stem}.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    payload = {
        "schema": "codesensiquant.ranking.comparison.v1",
        "domain": args.domain,
        "direction": "int4_to_int2_degradation",
        "metrics": metrics,
        "inputs": vars(args),
        "metadata": {"hessian": h_meta, "proxy": p_meta, "ppl": ppl_meta, "task": task_meta},
        "rows": rows,
    }
    (output_dir / f"{stem}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        f"# {args.domain.title()} aligned layer ranking comparison",
        "",
        "All rankings measure damage from replacing one INT4 layer with INT2.",
        "",
        "| Ranking | Spearman | Kendall | Top-5 | Top-10 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for method in METHODS:
        item = metrics[method]
        lines.append(
            f"| {LABELS[method]} | {item['spearman_vs_task_aware']:.4f} | "
            f"{item['kendall_tau_b_vs_task_aware']:.4f} | "
            f"{len(item['top5_overlap'])}/5 | {len(item['top10_overlap'])}/10 |"
        )
    lines.extend([
        "",
        "| Layer | Hessian | Activation | Fisher | PPL | Task-Aware |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in rows:
        lines.append(
            f"| L{row['layer']} | {row['hessian_rank']:.1f} | {row['activation_rank']:.1f} | "
            f"{row['fisher_rank']:.1f} | {row['ppl_rank']:.1f} | {row['task_aware_rank']:.1f} |"
        )
    lines.extend(
        [
            "",
            "## Pairwise figures",
            "",
            *[
                f"- `{LABELS[method]} vs Task-Aware`: `pairwise/{stem}_{method}_vs_task_aware_*`"
                for method in PROXY_METHODS
            ],
        ]
    )
    (output_dir / f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print(f"Wrote comparison tables to {output_dir}; matplotlib unavailable")
        return
    styles = {
        "hessian": ("#7c3aed", "--", "s"),
        "activation": ("#2563eb", ":", "o"),
        "fisher": ("#059669", "-.", "^"),
        "ppl": ("#d97706", (0, (7, 2)), "v"),
        "task_aware": ("#dc2626", "-", "D"),
    }
    fig, ax = plt.subplots(figsize=(15, 6.5))
    for method in METHODS:
        color, linestyle, marker = styles[method]
        ax.plot(
            layers,
            [ranks[method][layer] for layer in layers],
            label=LABELS[method], color=color, linestyle=linestyle, marker=marker,
            markevery=(METHODS.index(method), 5), linewidth=2.4 if method == "task_aware" else 1.6,
            alpha=1.0 if method == "task_aware" else 0.78,
        )
    ax.set(title=f"{args.domain.title()} layer sensitivity", xlabel="Layer", ylabel="Rank (1 = most sensitive)")
    ax.invert_yaxis()
    ax.grid(alpha=0.3)
    ax.legend(ncol=5)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(output_dir / f"{stem}_curve.{suffix}", dpi=args.dpi)
    plt.close(fig)

    heatmap = [[ranks[method][layer] for layer in layers] for method in METHODS]
    fig, ax = plt.subplots(figsize=(15, 3.8))
    image = ax.imshow(heatmap, aspect="auto", cmap="YlOrRd_r")
    ax.set(yticks=range(len(METHODS)), yticklabels=[LABELS[item] for item in METHODS],
           xticks=range(len(layers)), xticklabels=layers, xlabel="Layer")
    fig.colorbar(image, ax=ax, label="Rank (lower is more sensitive)")
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(output_dir / f"{stem}_heatmap.{suffix}", dpi=args.dpi)
    plt.close(fig)
    plot_pairwise_rankings(
        output_dir,
        stem,
        args.domain,
        layers,
        ranks,
        styles,
        args.dpi,
    )
    print(f"Wrote comparison tables and figures to {output_dir}")


if __name__ == "__main__":
    main()
