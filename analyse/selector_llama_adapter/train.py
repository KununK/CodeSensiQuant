from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import torch

from analyse.learnable_selector.train_learnable_selector import metrics
from analyse.selector_llama_adapter.features import build_matrix


DEFAULT_SELECTOR_BASE_BPW = 2.5853
DEFAULT_SELECTOR_DONOR_BPW = 3.6699


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the Qwen-labeled, architecture-adapted Llama module selector."
    )
    parser.add_argument("--table", required=True, help="Qwen labeled training table JSONL.")
    parser.add_argument("--output", required=True, help="Output adapter model JSON.")
    parser.add_argument("--report", required=True, help="Output training report Markdown.")
    parser.add_argument("--selector-base-bpw", type=float, default=DEFAULT_SELECTOR_BASE_BPW)
    parser.add_argument("--selector-donor-bpw", type=float, default=DEFAULT_SELECTOR_DONOR_BPW)
    parser.add_argument("--epochs", type=int, default=1500)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def train_linear(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    epochs: int,
    lr: float,
    weight_decay: float,
) -> tuple[dict[str, Any], torch.Tensor, float]:
    mean = x.mean(dim=0)
    std = x.std(dim=0).clamp(min=1e-6)
    normalized = (x - mean) / std
    model = torch.nn.Linear(x.shape[1], 1)
    positives = float((y == 1).sum())
    negatives = float((y == 0).sum())
    loss_fn = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([negatives / max(positives, 1.0)])
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    final_loss = 0.0
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        logits = model(normalized).squeeze(-1)
        loss = loss_fn(logits, y)
        loss.backward()
        optimizer.step()
        final_loss = float(loss.detach())
    with torch.no_grad():
        scores = torch.sigmoid(model(normalized).squeeze(-1))
    state = {
        "weight": model.weight.detach().squeeze(0).tolist(),
        "bias": float(model.bias.detach()),
        "mean": mean.tolist(),
        "std": std.tolist(),
    }
    return state, scores, final_loss


def write_report(path: str | Path, output: dict[str, Any]) -> None:
    train_metrics = output["train_metrics"]
    lines = [
        "# Selector Llama Adapter Training Report",
        "",
        f"- Label source: Qwen-only `{output['table']}`",
        "- Llama task labels used: `false`",
        f"- Rows: {output['num_rows']}",
        f"- Features: {len(output['feature_names'])}",
        f"- Train AUC: {train_metrics['auc']:.4f}",
        f"- Train accuracy: {train_metrics['accuracy']:.4f}",
        f"- Final BCE loss: {output['final_loss']:.6f}",
        "",
        "The adapter excludes fixed Qwen core/edge buckets. Calibration values are converted",
        "to target-model global and module-role-relative percentiles/robust z-scores before",
        "the logistic selector is applied.",
    ]
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rows = read_jsonl(args.table)
    if not rows or any("selected" not in row for row in rows):
        raise ValueError("Training table must contain Qwen selected labels")
    if {str(row.get("model")) for row in rows} != {"Qwen2.5-Coder-14B-Instruct"}:
        raise ValueError("Adapter v1 training is restricted to the Qwen labeled table")

    x, names = build_matrix(
        rows,
        selector_base_bpw=args.selector_base_bpw,
        selector_donor_bpw=args.selector_donor_bpw,
    )
    y = torch.tensor([1.0 if row["selected"] else 0.0 for row in rows])
    state, scores, final_loss = train_linear(
        x,
        y,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    output = {
        "kind": "selector_llama_adapter_logreg_v1",
        "policy": "qwen_labels_unlabeled_llama_adaptation",
        "table": args.table,
        "llama_task_labels_used": False,
        "feature_contract": "model_relative_role_normalized_v1",
        "selector_base_bpw": args.selector_base_bpw,
        "selector_donor_bpw": args.selector_donor_bpw,
        "feature_names": names,
        "state": state,
        "train_metrics": metrics(scores, y),
        "final_loss": final_loss,
        "num_rows": len(rows),
        "num_positive": int(y.sum()),
        "seed": args.seed,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    write_report(args.report, output)
    print(f"Wrote selector Llama adapter: {output_path}")
    print(
        f"rows={len(rows)} features={len(names)} positives={output['num_positive']} "
        f"train_auc={output['train_metrics']['auc']:.4f}"
    )
    print(f"Wrote report: {args.report}")


if __name__ == "__main__":
    main()

