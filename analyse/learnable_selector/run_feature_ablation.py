from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyse.learnable_selector.select_aqlm_learnable import (  # noqa: E402
    candidate_from_selected,
    score_rows,
    select_modules,
    template_rows,
)
from analyse.learnable_selector.train_learnable_selector import (  # noqa: E402
    build_matrix,
    leave_one_target_metrics,
    metrics,
    read_jsonl,
    train_model,
    write_report,
)
from analyse.sensitivity_selector.select_aqlm_mixed import (  # noqa: E402
    build_model_spec,
    estimate_candidate_bytes,
    infer_params,
    local_weight_bytes,
    quote_bash,
    safetensors_layer_bytes,
    safetensors_layer_module_bytes,
)


VARIANTS: dict[str, list[str]] = {
    "structure_only": ["budget_cost", "structure"],
    "structure_baseline": ["budget_cost", "structure", "baseline"],
    "structure_ranker": ["budget_cost", "structure", "ranker"],
    "structure_probe": ["budget_cost", "structure", "probe"],
    "structure_ranker_probe": ["budget_cost", "structure", "ranker", "probe"],
    "calibration_only": ["budget_cost", "calibration"],
    "structure_calibration": ["budget_cost", "structure", "calibration"],
    "structure_calib_activation": ["budget_cost", "structure", "calib_activation"],
    "structure_calib_delta": ["budget_cost", "structure", "calib_delta"],
    "structure_ranker_calibration": ["budget_cost", "structure", "ranker", "calibration"],
    "structure_calibration_with_meta": ["budget_cost", "structure", "calibration_with_meta"],
    "all_features": ["all"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train learnable-selector feature ablations and generate one mixed-AQLM eval profile."
    )
    parser.add_argument("--table", required=True)
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--donor-dir", required=True)
    parser.add_argument("--tokenizer-dir", default="")
    parser.add_argument("--target-bpw", action="append", type=float, default=[])
    parser.add_argument(
        "--variant",
        action="append",
        choices=tuple(VARIANTS),
        default=[],
        help="Ablation variant to run. Repeatable. Defaults to the standard six variants.",
    )
    parser.add_argument("--profile-name", required=True)
    parser.add_argument("--run-prefix", required=True)
    parser.add_argument("--output-profile", required=True)
    parser.add_argument("--output-plan", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--report-dir", required=True)
    parser.add_argument("--summary", default="", help="Optional Markdown summary path.")
    parser.add_argument(
        "--sort-by",
        choices=("score", "score_per_byte", "hybrid"),
        default="hybrid",
    )
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--skip-heldout",
        action="store_true",
        help="Skip leave-one-target retraining metrics. Useful for fast profile generation.",
    )
    parser.add_argument(
        "--torch-threads",
        type=int,
        default=1,
        help="Torch CPU threads for small logistic selector training.",
    )
    return parser.parse_args()


def train_variant(
    rows: list[dict[str, Any]],
    variant: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    feature_groups = VARIANTS[variant]
    x, y, feature_names = build_matrix(rows, feature_groups=feature_groups)
    state, train_scores = train_model(x, y, args)
    return {
        "kind": "learnable_selector_logreg_v1",
        "ablation_variant": variant,
        "table": args.table,
        "feature_groups": feature_groups,
        "feature_names": feature_names,
        "state": state,
        "train_metrics": metrics(train_scores, y),
        "leave_one_target_metrics": [] if args.skip_heldout else leave_one_target_metrics(rows, x, y, args),
        "num_rows": len(rows),
        "num_positive": int(y.sum().item()),
        "seed": args.seed,
    }


def build_variant_allocations(
    rows: list[dict[str, Any]],
    model_data: dict[str, Any],
    variant: str,
    args: argparse.Namespace,
    sizing: dict[str, Any],
) -> list[dict[str, Any]]:
    selected_items = []
    for target in sorted(set(args.target_bpw)):
        target_rows = template_rows(rows, target)
        scored = score_rows(target_rows, model_data)
        selected, selected_rows = select_modules(
            scored,
            base_total=sizing["base_total"],
            params=sizing["params"],
            target_bpw=target,
            sort_by=args.sort_by,
        )
        candidate = candidate_from_selected(
            name=f"{variant}-bpw{target:.4f}",
            selected=selected,
            description=f"Feature ablation `{variant}` allocation for target BPW {target:.4f}.",
        )
        checkpoint_bytes = estimate_candidate_bytes(
            candidate,
            sizing["base_total"],
            sizing["base_layer_bytes"],
            sizing["donor_layer_bytes"],
            sizing["base_module_bytes"],
            sizing["donor_module_bytes"],
        )
        selected_items.append(
            {
                "variant": variant,
                "name": candidate.name,
                "family": "learnable_feature_ablation",
                "description": candidate.description,
                "target_bpw": target,
                "bpw": checkpoint_bytes * 8 / sizing["params"],
                "checkpoint_bytes": checkpoint_bytes,
                "checkpoint_gib": checkpoint_bytes / 1024**3,
                "selected_modules": selected_rows,
                "replacements": [
                    {"layers": list(replacement.layers), "modules": list(replacement.modules)}
                    for replacement in candidate.replacements
                ],
                "model": build_model_spec(
                    candidate,
                    args.base_dir,
                    args.donor_dir,
                    args.tokenizer_dir or args.base_dir,
                ),
            }
        )
    return selected_items


def write_profile(args: argparse.Namespace, selected_items: list[dict[str, Any]]) -> None:
    lines = [
        "#!/usr/bin/env bash",
        "",
        f"PROFILE_NAME={quote_bash(args.profile_name)}",
        "",
        "# Generated by analyse/learnable_selector/run_feature_ablation.py",
        f"# Plan: {args.output_plan}",
        "# Format:",
        "#   run_name|model|dtype|quantization",
        "RUN_SPECS=(",
    ]
    for item in selected_items:
        run_name = f"{args.run_prefix}-{item['variant']}-target{item['target_bpw']:.4f}"
        lines.append("  " + quote_bash(f"{run_name}|{item['model']}|auto|none"))
        lines.append(
            f"  # selected_bpw={item['bpw']:.4f} selected_modules={len(item['selected_modules'])} "
            f"variant={item['variant']}"
        )
    lines.append(")")
    lines.append("")
    output_profile = Path(args.output_profile)
    output_profile.parent.mkdir(parents=True, exist_ok=True)
    output_profile.write_text("\n".join(lines), encoding="utf-8")


def write_summary(path: str | Path, plan: dict[str, Any], model_outputs: dict[str, dict[str, Any]]) -> None:
    lines = [
        "# Learnable Selector Feature Ablation",
        "",
        f"- Table: `{plan['table']}`",
        f"- Sort by: `{plan['sort_by']}`",
        f"- Targets: {', '.join(f'{x:.4f}' for x in plan['targets'])}",
        "",
        "## Training Metrics",
        "",
        "| Variant | Groups | Features | Train AUC | Train Acc. |",
        "|---|---|---:|---:|---:|",
    ]
    for variant, output in model_outputs.items():
        auc = output["train_metrics"]["auc"]
        acc = output["train_metrics"]["accuracy"]
        lines.append(
            f"| {variant} | `{','.join(output['feature_groups'])}` | "
            f"{len(output['feature_names'])} | {auc:.4f} | {acc:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Generated Allocations",
            "",
            "| Variant | Target BPW | Selected BPW | Modules |",
            "|---|---:|---:|---:|",
        ]
    )
    for item in plan["selected"]:
        lines.append(
            f"| {item['variant']} | {item['target_bpw']:.4f} | "
            f"{item['bpw']:.4f} | {len(item['selected_modules'])} |"
        )
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if not args.target_bpw:
        args.target_bpw = [2.60, 3.20, 3.30, 3.48]
    variants = args.variant or list(VARIANTS)
    args.tokenizer_dir = args.tokenizer_dir or args.base_dir

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(int(args.torch_threads), 1))

    rows = read_jsonl(args.table)
    model_dir = Path(args.model_dir)
    report_dir = Path(args.report_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    sizing = {
        "params": infer_params(args.base_dir),
        "base_total": local_weight_bytes(args.base_dir),
        "base_layer_bytes": safetensors_layer_bytes(args.base_dir),
        "donor_layer_bytes": safetensors_layer_bytes(args.donor_dir),
        "base_module_bytes": safetensors_layer_module_bytes(args.base_dir),
        "donor_module_bytes": safetensors_layer_module_bytes(args.donor_dir),
    }

    selected_items: list[dict[str, Any]] = []
    model_outputs: dict[str, dict[str, Any]] = {}
    for variant in variants:
        model_data = train_variant(rows, variant, args)
        model_outputs[variant] = model_data

        model_path = model_dir / f"{variant}.json"
        report_path = report_dir / f"{variant}.md"
        model_path.write_text(json.dumps(model_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        write_report(report_path, model_data)

        allocations = build_variant_allocations(rows, model_data, variant, args, sizing)
        selected_items.extend(allocations)
        print(
            f"{variant}: features={len(model_data['feature_names'])} "
            f"train_auc={model_data['train_metrics']['auc']:.4f}"
        )
        for item in allocations:
            print(
                f"  target={item['target_bpw']:.4f} -> bpw={item['bpw']:.4f} "
                f"modules={len(item['selected_modules'])}"
            )

    plan = {
        "policy": "learnable_selector_feature_ablation_v1",
        "table": args.table,
        "base_dir": args.base_dir,
        "donor_dir": args.donor_dir,
        "tokenizer_dir": args.tokenizer_dir,
        "sort_by": args.sort_by,
        "targets": sorted(set(args.target_bpw)),
        "variants": {name: VARIANTS[name] for name in variants},
        "selected": selected_items,
    }
    output_plan = Path(args.output_plan)
    output_plan.parent.mkdir(parents=True, exist_ok=True)
    output_plan.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_profile(args, selected_items)
    if args.summary:
        write_summary(args.summary, plan, model_outputs)

    print(f"Wrote feature ablation plan: {args.output_plan}")
    print(f"Wrote feature ablation profile: {args.output_profile}")
    if args.summary:
        print(f"Wrote feature ablation summary: {args.summary}")


if __name__ == "__main__":
    main()
