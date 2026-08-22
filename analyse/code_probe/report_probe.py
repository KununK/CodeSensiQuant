from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write a Markdown report for code probe metrics.")
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--top-k", type=int, default=12)
    return parser.parse_args()


def auc_value(row: dict[str, Any]) -> float:
    return -1.0 if row.get("val_auc") is None else float(row["val_auc"])


def main() -> None:
    args = parse_args()
    metrics = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
    layers = sorted(metrics["layers"], key=lambda row: (auc_value(row), row["val_accuracy"]), reverse=True)
    top_layers = layers[: args.top_k]

    feature_mode = metrics.get("feature_mode", "unknown")
    train_datasets = ",".join(metrics.get("train_datasets") or []) or "random-split"
    test_datasets = ",".join(metrics.get("test_datasets") or []) or "random-split"

    lines = [
        "# Code-sensitive Hidden-state Probe Report",
        "",
        f"- Metrics: `{args.metrics}`",
        f"- Samples: {metrics['num_samples']}",
        f"- Positive samples: {metrics['num_positive']}",
        f"- Layers: {metrics['num_layers']}",
        f"- Hidden size: {metrics['hidden_size']}",
        f"- Feature mode: `{feature_mode}`",
        f"- Train datasets: `{train_datasets}`",
        f"- Test datasets: `{test_datasets}`",
        "",
        "| Rank | Layer | Test AUC | Test Accuracy | Majority Acc. | Test Positive Rate | Weight Norm |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, row in enumerate(top_layers, start=1):
        auc = "NA" if row["val_auc"] is None else f"{row['val_auc']:.4f}"
        majority = row.get("val_majority_accuracy")
        majority_text = "NA" if majority is None else f"{majority:.4f}"
        lines.append(
            f"| {rank} | {row['layer']} | {auc} | {row['val_accuracy']:.4f} | "
            f"{majority_text} | {row['val_positive_rate']:.4f} | {row['weight_norm']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "高 AUC 层表示该层 pooled hidden state 更容易线性区分代码量化敏感样本。"
            "如果高分层和 mixed-AQLM oracle 的核心窗口重合，就说明代码敏感性可以从 hidden state 中被 probe 出来。",
        ]
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote probe report: {output}")


if __name__ == "__main__":
    main()
