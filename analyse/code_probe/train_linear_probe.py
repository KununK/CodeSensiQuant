from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train one linear code-sensitivity probe per layer.")
    parser.add_argument(
        "--activations",
        action="append",
        default=[],
        help=(
            "Single-model hidden-state .pt file from collect_hidden_states.py. "
            "Kept for backward-compatible single-feature probes."
        ),
    )
    parser.add_argument(
        "--quant-activations",
        action="append",
        default=[],
        help="Quantized-model activations for paired feature modes. Can be repeated.",
    )
    parser.add_argument(
        "--reference-activations",
        action="append",
        default=[],
        help="Reference-model activations aligned with --quant-activations. Can be repeated.",
    )
    parser.add_argument(
        "--feature-mode",
        choices=("single", "delta", "concat_delta", "concat_quant_ref_delta"),
        default="single",
        help=(
            "single: use hidden_quant. delta: hidden_quant - hidden_ref. "
            "concat_delta: concat(hidden_quant, hidden_quant-hidden_ref). "
            "concat_quant_ref_delta: concat(hidden_quant, hidden_ref, hidden_quant-hidden_ref)."
        ),
    )
    parser.add_argument("--labels", required=True, help="JSONL labels from build_probe_labels.py.")
    parser.add_argument("--output", required=True, help="Output metrics JSON.")
    parser.add_argument("--model-output", default="", help="Optional output .pt for probe weights.")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--val-ratio", type=float, default=0.25)
    parser.add_argument(
        "--train-dataset",
        action="append",
        default=[],
        help="Train only on normalized dataset name. Repeat for multiple datasets.",
    )
    parser.add_argument(
        "--test-dataset",
        action="append",
        default=[],
        help="Evaluate only on normalized dataset name. Repeat for multiple datasets.",
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def activation_dict(paths: list[str]) -> tuple[dict[tuple[str, str], torch.Tensor], list[dict[str, Any]]]:
    rows: dict[tuple[str, str], torch.Tensor] = {}
    metadata: list[dict[str, Any]] = []
    for path in paths:
        data = torch.load(path, map_location="cpu")
        activations = data["activations"].to(torch.float32)
        for idx, row in enumerate(data["metadata"]):
            key = (str(row["dataset"]), str(row["task_id"]))
            if key in rows:
                raise ValueError(f"Duplicate activation key {key} across activation files")
            rows[key] = activations[idx]
            metadata.append(dict(row))
    return rows, metadata


def read_labels(labels_path: str) -> dict[tuple[str, str], dict[str, Any]]:
    labels = {}
    for row in read_jsonl(labels_path):
        labels[(str(row["dataset"]), str(row["task_id"]))] = row
    return labels


def build_feature(quant: torch.Tensor, reference: torch.Tensor | None, mode: str) -> torch.Tensor:
    if mode == "single":
        return quant
    if reference is None:
        raise ValueError(f"--feature-mode {mode} requires reference activations")
    delta = quant - reference
    if mode == "delta":
        return delta
    if mode == "concat_delta":
        return torch.cat([quant, delta], dim=-1)
    if mode == "concat_quant_ref_delta":
        return torch.cat([quant, reference, delta], dim=-1)
    raise ValueError(f"Unsupported feature mode: {mode}")


def load_labeled_features(args: argparse.Namespace) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
    labels = read_labels(args.labels)
    if args.feature_mode == "single":
        if not args.activations:
            raise ValueError("--feature-mode single requires --activations")
        quant_rows, activation_metadata = activation_dict(args.activations)
        reference_rows: dict[tuple[str, str], torch.Tensor] = {}
    else:
        if not args.quant_activations or not args.reference_activations:
            raise ValueError(f"--feature-mode {args.feature_mode} requires quant and reference activations")
        quant_rows, activation_metadata = activation_dict(args.quant_activations)
        reference_rows, _ = activation_dict(args.reference_activations)

    xs: list[torch.Tensor] = []
    ys: list[int] = []
    metadata: list[dict[str, Any]] = []
    for row in activation_metadata:
        key = (str(row["dataset"]), str(row["task_id"]))
        if key not in labels or key not in quant_rows:
            continue
        reference = reference_rows.get(key) if reference_rows else None
        if args.feature_mode != "single" and reference is None:
            continue
        xs.append(build_feature(quant_rows[key], reference, args.feature_mode))
        ys.append(int(labels[key]["label"]))
        merged = dict(row)
        merged["label"] = int(labels[key]["label"])
        merged["label_name"] = labels[key].get("label_name", "")
        metadata.append(merged)

    if not xs:
        raise ValueError("No activation rows matched the provided labels.")
    return torch.stack(xs), torch.tensor(ys, dtype=torch.float32), metadata


def roc_auc(scores: torch.Tensor, labels: torch.Tensor) -> float | None:
    labels = labels.detach().cpu()
    scores = scores.detach().cpu()
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    greater = 0.0
    total = float(len(pos) * len(neg))
    for value in pos:
        greater += float((value > neg).sum().item())
        greater += 0.5 * float((value == neg).sum().item())
    return greater / total


def dataset_indices(
    metadata: list[dict[str, Any]],
    *,
    train_datasets: list[str],
    test_datasets: list[str],
    val_ratio: float,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if train_datasets or test_datasets:
        train_set = set(train_datasets)
        test_set = set(test_datasets)
        if not train_set or not test_set:
            raise ValueError("--train-dataset and --test-dataset must be used together")
        train = [idx for idx, row in enumerate(metadata) if row["dataset"] in train_set]
        test = [idx for idx, row in enumerate(metadata) if row["dataset"] in test_set]
        if not train or not test:
            raise ValueError(
                f"Empty train/test split: train={len(train)} test={len(test)} "
                f"train_datasets={sorted(train_set)} test_datasets={sorted(test_set)}"
            )
        return torch.tensor(train, dtype=torch.long), torch.tensor(test, dtype=torch.long)

    indices = list(range(len(metadata)))
    random.Random(seed).shuffle(indices)
    val_count = max(1, int(round(len(indices) * val_ratio))) if len(indices) > 1 else 0
    val = indices[:val_count]
    train = indices[val_count:] or indices
    return torch.tensor(train, dtype=torch.long), torch.tensor(val, dtype=torch.long)


def binary_metrics(scores: torch.Tensor, labels: torch.Tensor) -> dict[str, Any]:
    if len(labels) == 0:
        return {
            "auc": None,
            "accuracy": None,
            "positive_rate": None,
            "majority_accuracy": None,
            "num_samples": 0,
            "num_positive": 0,
        }
    pred = (scores >= 0.5).to(labels.dtype)
    pos_rate = float(labels.mean().item())
    return {
        "auc": roc_auc(scores, labels),
        "accuracy": float((pred == labels).float().mean().item()),
        "positive_rate": pos_rate,
        "majority_accuracy": max(pos_rate, 1.0 - pos_rate),
        "num_samples": int(len(labels)),
        "num_positive": int(labels.sum().item()),
    }


def train_layer_probe(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    train_idx: torch.Tensor,
    test_idx: torch.Tensor,
    epochs: int,
    lr: float,
    weight_decay: float,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    x_train = x[train_idx]
    y_train = y[train_idx]
    x_test = x[test_idx]
    y_test = y[test_idx]

    mean = x_train.mean(dim=0, keepdim=True)
    std = x_train.std(dim=0, keepdim=True).clamp(min=1e-6)
    x_train = (x_train - mean) / std
    x_test = (x_test - mean) / std

    model = torch.nn.Linear(x.shape[1], 1)
    pos = float((y_train == 1).sum().item())
    neg = float((y_train == 0).sum().item())
    pos_weight = torch.tensor([neg / max(pos, 1.0)])
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        logits = model(x_train).squeeze(-1)
        loss = loss_fn(logits, y_train)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        train_scores = torch.sigmoid(model(x_train).squeeze(-1))
        test_scores = torch.sigmoid(model(x_test).squeeze(-1))
        metrics = {
            "train": binary_metrics(train_scores, y_train),
            "test": binary_metrics(test_scores, y_test),
            # Backward-compatible top-level aliases consumed by report_probe.py.
            "train_auc": roc_auc(train_scores, y_train),
            "val_auc": roc_auc(test_scores, y_test),
            "val_accuracy": binary_metrics(test_scores, y_test)["accuracy"],
            "val_positive_rate": binary_metrics(test_scores, y_test)["positive_rate"],
            "val_majority_accuracy": binary_metrics(test_scores, y_test)["majority_accuracy"],
            "weight_norm": float(model.weight.norm().item()),
        }
        state = {
            "weight": model.weight.detach().cpu(),
            "bias": model.bias.detach().cpu(),
            "mean": mean.detach().cpu(),
            "std": std.detach().cpu(),
        }
    return metrics, state


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    x, y, metadata = load_labeled_features(args)
    train_idx, test_idx = dataset_indices(
        metadata,
        train_datasets=args.train_dataset,
        test_datasets=args.test_dataset,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    layer_metrics: list[dict[str, Any]] = []
    probe_states: dict[str, Any] = {}
    for layer in tqdm(range(x.shape[1]), desc="Training layer probes"):
        metrics, state = train_layer_probe(
            x[:, layer, :],
            y,
            train_idx=train_idx,
            test_idx=test_idx,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        metrics["layer"] = layer
        layer_metrics.append(metrics)
        probe_states[str(layer)] = state

    output = {
        "num_samples": len(y),
        "num_positive": int(y.sum().item()),
        "num_layers": int(x.shape[1]),
        "hidden_size": int(x.shape[2]),
        "feature_mode": args.feature_mode,
        "train_datasets": args.train_dataset,
        "test_datasets": args.test_dataset,
        "train_indices": train_idx.tolist(),
        "test_indices": test_idx.tolist(),
        "metadata": metadata,
        "layers": layer_metrics,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.model_output:
        model_output = Path(args.model_output)
        model_output.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"states": probe_states, "metrics": output}, model_output)

    best = max(
        layer_metrics,
        key=lambda row: (-1.0 if row["val_auc"] is None else row["val_auc"], row["val_accuracy"] or -1.0),
    )
    print(
        f"Wrote probe metrics: {output_path} samples={len(y)} positives={int(y.sum().item())} "
        f"feature_mode={args.feature_mode} best_layer={best['layer']} "
        f"test_auc={best['val_auc']} test_acc={best['val_accuracy']}"
    )


if __name__ == "__main__":
    main()
