from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from analyse.selector_llama_adapter.ranker_v2 import (
    MODEL_KIND,
    build_priority_rows,
    finite_scores,
    module_key,
    pairwise_metrics,
    ranker_matrix,
    replay_qwen_targets,
    train_pairwise_ranker,
)


DEFAULT_SELECTOR_BASE_BPW = 2.5853
DEFAULT_SELECTOR_DONOR_BPW = 3.6699


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a Qwen-labeled pairwise ranker for unlabeled Llama adaptation."
    )
    parser.add_argument("--table", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--selector-base-bpw", type=float, default=DEFAULT_SELECTOR_BASE_BPW)
    parser.add_argument("--selector-donor-bpw", type=float, default=DEFAULT_SELECTOR_DONOR_BPW)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--layer-position-penalty", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_report(path: str | Path, output: dict[str, Any]) -> None:
    metrics = output["train_metrics"]
    lines = [
        "# Selector Llama Adapter Ranker v2",
        "",
        f"- Label source: Qwen-only `{output['table']}`",
        "- Llama task labels used: `false`",
        "- Objective: pairwise module-priority ranking",
        "- Allocation score: raw rank score (no sigmoid, no second cost division)",
        f"- Modules: {output['num_modules']}",
        f"- Features: {len(output['feature_names'])}",
        f"- Ordered pairs: {metrics['pair_count']}",
        f"- Pairwise accuracy: {metrics['pairwise_accuracy']:.4f}",
        f"- Weighted pairwise accuracy: {metrics['weighted_pairwise_accuracy']:.4f}",
        f"- Rank correlation: {metrics['rank_correlation']:.4f}",
        f"- Final loss: {output['final_loss']:.6f}",
        f"- Layer-position penalty: {output['layer_position_penalty']}",
        "",
        "## Qwen allocation replay",
        "",
        "| Target BPW | Expected | Predicted | Jaccard | Precision | Recall |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in output["qwen_replay"]:
        lines.append(
            f"| {item['target_bpw']:.4f} | {item['expected_modules']} | "
            f"{item['predicted_modules']} | {item['jaccard']:.4f} | "
            f"{item['precision']:.4f} | {item['recall']:.4f} |"
        )
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.table)
    if {str(row.get("model")) for row in rows} != {"Qwen2.5-Coder-14B-Instruct"}:
        raise ValueError("Ranker v2 training is restricted to the Qwen labeled table")

    priority_rows, relevance, targets = build_priority_rows(rows)
    x, feature_names = ranker_matrix(
        priority_rows,
        selector_base_bpw=args.selector_base_bpw,
        selector_donor_bpw=args.selector_donor_bpw,
    )
    state, scores, final_loss = train_pairwise_ranker(
        x,
        relevance,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        layer_position_penalty=args.layer_position_penalty,
        feature_names=feature_names,
        seed=args.seed,
    )
    finite_scores(scores)
    score_by_key = {
        module_key(row): float(score)
        for row, score in zip(priority_rows, scores.tolist(), strict=True)
    }
    output = {
        "kind": MODEL_KIND,
        "policy": "qwen_pairwise_ranker_unlabeled_llama_adaptation",
        "table": args.table,
        "training_labels": "qwen_only",
        "llama_task_labels_used": False,
        "feature_contract": "model_relative_role_normalized_ranker_v2",
        "selector_base_bpw": args.selector_base_bpw,
        "selector_donor_bpw": args.selector_donor_bpw,
        "source_targets": targets,
        "feature_names": feature_names,
        "state": state,
        "train_metrics": pairwise_metrics(scores, relevance),
        "qwen_replay": replay_qwen_targets(rows, score_by_key),
        "final_loss": final_loss,
        "layer_position_penalty": args.layer_position_penalty,
        "num_modules": len(priority_rows),
        "relevance_counts": {
            str(int(level)): int((relevance == level).sum())
            for level in sorted(set(relevance.tolist()))
        },
        "seed": args.seed,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    write_report(args.report, output)
    print(f"Wrote unlabeled cross-model ranker v2: {output_path}")
    print(
        f"modules={len(priority_rows)} features={len(feature_names)} "
        f"pairs={output['train_metrics']['pair_count']} "
        f"pair_acc={output['train_metrics']['pairwise_accuracy']:.4f}"
    )
    print(f"Wrote report: {args.report}")


if __name__ == "__main__":
    main()
