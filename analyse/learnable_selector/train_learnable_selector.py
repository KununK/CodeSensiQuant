from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import torch


MODULE_ROLES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
MODULE_KINDS = ("attention", "mlp")
LAYER_BUCKETS = ("early", "early_mid", "late_mid", "late")
FEATURE_GROUPS = {
    "budget_cost": {
        "target_bpw",
        "target_budget_bpw",
        "module_param_log10",
        "module_delta_bpw",
        "module_delta_mib_log10",
    },
    "structure": {
        "layer_norm_pos",
        "is_early_layer",
        "is_left_edge",
        "is_core",
        "is_core_left",
        "is_core_mid",
        "is_core_right",
        "is_right_edge",
        "is_q_proj",
        "is_k_proj",
        "is_v_proj",
        "is_o_proj",
        "is_gate_proj",
        "is_up_proj",
        "is_down_proj",
    },
    "ranker": {
        "ranker_selected",
        "ranker_priority_norm",
        "ranker_min_target_bpw",
        "ranker_selected_order_norm",
    },
    "baseline": {
        "baseline_selected_rate",
        "baseline_tail_selected",
        "baseline_window_selected",
        "baseline_naive_selected",
        "baseline_random_selected_rate",
    },
    "probe": {
        "probe_lowbit_auc_mean",
        "probe_lowbit_auc_max",
        "probe_midbit_auc_mean",
        "probe_midbit_auc_max",
        "probe_best_layer_count",
    },
    "calib_activation": set(),
    "calib_delta": set(),
    "calibration": set(),
    "calibration_with_meta": set(),
}
CALIB_META_FEATURES = {
    "calib_calls",
    "calib_elem_count",
    "calib_token_count",
}
CALIB_ACTIVATION_PREFIXES = (
    "calib_input_",
    "calib_base_output_",
    "calib_donor_output_",
)
CALIB_DELTA_PREFIXES = ("calib_delta_",)


def is_calibration_activation_feature(name: str) -> bool:
    return name.startswith(CALIB_ACTIVATION_PREFIXES)


def is_calibration_delta_feature(name: str) -> bool:
    return name.startswith(CALIB_DELTA_PREFIXES)


def is_calibration_clean_feature(name: str) -> bool:
    return (
        name.startswith("calib_")
        and name not in CALIB_META_FEATURES
        and (
            is_calibration_activation_feature(name)
            or is_calibration_delta_feature(name)
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a first-pass learnable mixed-AQLM selector.")
    parser.add_argument("--table", required=True, help="Training table JSONL from build_training_table.py.")
    parser.add_argument("--output", required=True, help="Output model JSON.")
    parser.add_argument("--report", default="", help="Optional training report Markdown.")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--feature-group",
        action="append",
        choices=tuple(FEATURE_GROUPS) + ("all",),
        default=[],
        help=(
            "Feature groups to keep. Repeatable. Defaults to all features. "
            "`all` overrides other groups."
        ),
    )
    return parser.parse_args()


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def bool_float(value: Any) -> float:
    return 1.0 if bool(value) else 0.0


def feature_dict(row: dict[str, Any]) -> dict[str, float]:
    f = row["features"]
    selector_target_bpw = float(
        row.get("selector_target_bpw", f.get("selector_target_bpw", row["target_bpw"]))
    )
    selector_target_budget_bpw = float(
        f.get("selector_target_budget_bpw", f.get("target_budget_bpw", 0.0))
    )
    selector_module_param_count = float(
        f.get("selector_module_param_count", f["module_param_count"])
    )
    selector_module_delta_mib = float(
        f.get("selector_module_delta_mib", f.get("module_delta_mib", 0.0))
    )
    result: dict[str, float] = {
        "target_bpw": selector_target_bpw,
        "target_budget_bpw": selector_target_budget_bpw,
        "layer_norm_pos": float(f["layer_norm_pos"]),
        "module_param_log10": math.log10(max(selector_module_param_count, 1.0)),
        "module_delta_bpw": float(f.get("module_delta_bpw", 0.0)),
        "module_delta_mib_log10": math.log10(max(selector_module_delta_mib, 1e-6)),
        "ranker_selected": bool_float(f.get("ranker_selected", False)),
        "ranker_priority_norm": float(f.get("ranker_priority_norm", 1.0)),
        "ranker_min_target_bpw": float(f.get("ranker_min_target_bpw", 0.0)),
        "ranker_selected_order_norm": float(f.get("ranker_selected_order_norm", 1.0)),
        "baseline_selected_rate": float(f.get("baseline_selected_rate", 0.0)),
        "baseline_tail_selected": float(f.get("baseline_tail_selected", 0.0)),
        "baseline_window_selected": float(f.get("baseline_window_selected", 0.0)),
        "baseline_naive_selected": float(f.get("baseline_naive_selected", 0.0)),
        "baseline_random_selected_rate": float(f.get("baseline_random_selected_rate", 0.0)),
        "probe_lowbit_auc_mean": float(f.get("probe_lowbit_auc_mean", 0.5)),
        "probe_lowbit_auc_max": float(f.get("probe_lowbit_auc_max", 0.5)),
        "probe_midbit_auc_mean": float(f.get("probe_midbit_auc_mean", 0.5)),
        "probe_midbit_auc_max": float(f.get("probe_midbit_auc_max", 0.5)),
        "probe_best_layer_count": float(f.get("probe_best_layer_count", 0.0)),
    }
    for name in (
        "is_early_layer",
        "is_left_edge",
        "is_core",
        "is_core_left",
        "is_core_mid",
        "is_core_right",
        "is_right_edge",
        "is_q_proj",
        "is_k_proj",
        "is_v_proj",
        "is_o_proj",
        "is_gate_proj",
        "is_up_proj",
        "is_down_proj",
    ):
        result[name] = bool_float(f.get(name, False))
    for role in MODULE_ROLES:
        result[f"module_role={role}"] = 1.0 if f.get("module_role") == role else 0.0
    for kind in MODULE_KINDS:
        result[f"module_kind={kind}"] = 1.0 if f.get("module_kind") == kind else 0.0
    for bucket in LAYER_BUCKETS:
        result[f"layer_bucket={bucket}"] = 1.0 if f.get("layer_bucket") == bucket else 0.0
    for name, value in f.items():
        if not name.startswith("calib_") or name in result:
            continue
        if isinstance(value, bool):
            result[name] = bool_float(value)
        elif isinstance(value, (int, float)) and math.isfinite(float(value)):
            result[name] = float(value)
    return result


def selected_feature_names(
    feature_names: list[str],
    feature_groups: list[str] | tuple[str, ...] | None,
) -> list[str]:
    groups = list(feature_groups or [])
    if not groups or "all" in groups:
        return feature_names

    allowed_exact: set[str] = set()
    for group in groups:
        allowed_exact.update(FEATURE_GROUPS[group])

    result = []
    for name in feature_names:
        if name in allowed_exact:
            result.append(name)
            continue
        if "structure" in groups and (
            name.startswith("module_role=")
            or name.startswith("module_kind=")
            or name.startswith("layer_bucket=")
        ):
            result.append(name)
            continue
        if "calibration_with_meta" in groups and name.startswith("calib_"):
            result.append(name)
            continue
        if "calibration" in groups and is_calibration_clean_feature(name):
            result.append(name)
            continue
        if "calib_activation" in groups and is_calibration_activation_feature(name):
            result.append(name)
            continue
        if "calib_delta" in groups and is_calibration_delta_feature(name):
            result.append(name)
    if not result:
        raise ValueError(f"No features selected for groups: {groups}")
    return result


def build_matrix(
    rows: list[dict[str, Any]],
    feature_groups: list[str] | tuple[str, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    dicts = [feature_dict(row) for row in rows]
    all_feature_names = sorted({name for item in dicts for name in item})
    feature_names = selected_feature_names(all_feature_names, feature_groups)
    x = torch.tensor([[item.get(name, 0.0) for name in feature_names] for item in dicts], dtype=torch.float32)
    y = torch.tensor([1.0 if row["selected"] else 0.0 for row in rows], dtype=torch.float32)
    return x, y, feature_names


def roc_auc(scores: torch.Tensor, labels: torch.Tensor) -> float | None:
    labels = labels.detach().cpu()
    scores = scores.detach().cpu()
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    total = float(len(pos) * len(neg))
    wins = 0.0
    for score in pos:
        wins += float((score > neg).sum().item())
        wins += 0.5 * float((score == neg).sum().item())
    return wins / total


def metrics(scores: torch.Tensor, labels: torch.Tensor) -> dict[str, Any]:
    pred = (scores >= 0.5).to(labels.dtype)
    pos_rate = float(labels.mean().item()) if len(labels) else 0.0
    return {
        "auc": roc_auc(scores, labels),
        "accuracy": float((pred == labels).float().mean().item()) if len(labels) else None,
        "majority_accuracy": max(pos_rate, 1.0 - pos_rate),
        "positive_rate": pos_rate,
        "num_samples": int(len(labels)),
        "num_positive": int(labels.sum().item()),
    }


def train_model(x: torch.Tensor, y: torch.Tensor, args: argparse.Namespace) -> tuple[dict[str, Any], torch.Tensor]:
    mean = x.mean(dim=0, keepdim=True)
    std = x.std(dim=0, keepdim=True).clamp(min=1e-6)
    x_norm = (x - mean) / std
    model = torch.nn.Linear(x.shape[1], 1)
    pos = float((y == 1).sum().item())
    neg = float((y == 0).sum().item())
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / max(pos, 1.0)]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    for _ in range(args.epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(x_norm).squeeze(-1), y)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        scores = torch.sigmoid(model(x_norm).squeeze(-1))
    state = {
        "weight": model.weight.detach().cpu().squeeze(0).tolist(),
        "bias": float(model.bias.detach().cpu().item()),
        "mean": mean.squeeze(0).tolist(),
        "std": std.squeeze(0).tolist(),
    }
    return state, scores


def leave_one_target_metrics(
    rows: list[dict[str, Any]],
    x: torch.Tensor,
    y: torch.Tensor,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    result = []
    targets = sorted({float(row["target_bpw"]) for row in rows})
    for target in targets:
        train_idx = torch.tensor(
            [idx for idx, row in enumerate(rows) if float(row["target_bpw"]) != target],
            dtype=torch.long,
        )
        test_idx = torch.tensor(
            [idx for idx, row in enumerate(rows) if float(row["target_bpw"]) == target],
            dtype=torch.long,
        )
        state, _ = train_model(x[train_idx], y[train_idx], args)
        weight = torch.tensor(state["weight"], dtype=torch.float32)
        bias = torch.tensor(state["bias"], dtype=torch.float32)
        mean = torch.tensor(state["mean"], dtype=torch.float32)
        std = torch.tensor(state["std"], dtype=torch.float32)
        with torch.no_grad():
            scores = torch.sigmoid(((x[test_idx] - mean) / std) @ weight + bias)
        item = metrics(scores, y[test_idx])
        item["target_bpw"] = target
        result.append(item)
    return result


def write_report(path: str | Path, output: dict[str, Any]) -> None:
    lines = [
        "# Learnable Selector Training Report",
        "",
        f"- Table: `{output['table']}`",
        f"- Rows: {output['num_rows']}",
        f"- Features: {len(output['feature_names'])}",
        f"- Feature groups: `{','.join(output['feature_groups'])}`",
        f"- Train AUC: {output['train_metrics']['auc']:.4f}",
        f"- Train accuracy: {output['train_metrics']['accuracy']:.4f}",
        "",
        "| Held-out Target BPW | AUC | Accuracy | Majority Acc. | Pos. Rate | N | Pos. |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in output["leave_one_target_metrics"]:
        auc = "NA" if row["auc"] is None else f"{row['auc']:.4f}"
        lines.append(
            f"| {row['target_bpw']:.4f} | {auc} | {row['accuracy']:.4f} | "
            f"{row['majority_accuracy']:.4f} | {row['positive_rate']:.4f} | "
            f"{row['num_samples']} | {row['num_positive']} |"
        )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rows = read_jsonl(args.table)
    feature_groups = args.feature_group or ["all"]
    x, y, feature_names = build_matrix(rows, feature_groups=feature_groups)
    state, train_scores = train_model(x, y, args)
    output = {
        "kind": "learnable_selector_logreg_v1",
        "table": args.table,
        "feature_groups": feature_groups,
        "feature_names": feature_names,
        "state": state,
        "train_metrics": metrics(train_scores, y),
        "leave_one_target_metrics": leave_one_target_metrics(rows, x, y, args),
        "num_rows": len(rows),
        "num_positive": int(y.sum().item()),
        "seed": args.seed,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.report:
        write_report(args.report, output)
    train_auc = output["train_metrics"]["auc"]
    print(f"Wrote learnable selector model: {output_path}")
    print(f"rows={len(rows)} positives={output['num_positive']} train_auc={train_auc:.4f}")
    if args.report:
        print(f"Wrote training report: {args.report}")


if __name__ == "__main__":
    main()
