from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyse.learnable_selector.train_learnable_selector import feature_dict  # noqa: E402
from analyse.sensitivity_selector.select_aqlm_baselines import selected_keys_to_replacements  # noqa: E402
from analyse.sensitivity_selector.select_aqlm_mixed import (  # noqa: E402
    Candidate,
    Replacement,
    build_model_spec,
    estimate_candidate_bytes,
    infer_params,
    local_weight_bytes,
    quote_bash,
    safetensors_layer_bytes,
    safetensors_layer_module_bytes,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate mixed-AQLM profiles from a trained learnable selector."
    )
    parser.add_argument("--table", required=True, help="Training table JSONL used as feature template.")
    parser.add_argument("--model", required=True, help="Model JSON from train_learnable_selector.py.")
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--donor-dir", required=True)
    parser.add_argument("--tokenizer-dir", default="")
    parser.add_argument(
        "--target-bpw",
        action="append",
        type=float,
        default=[],
        help="Physical target BPW. Defaults to all target BPWs present in the table.",
    )
    parser.add_argument("--profile-name", required=True)
    parser.add_argument("--run-prefix", required=True)
    parser.add_argument("--output-profile", required=True)
    parser.add_argument("--output-plan", required=True)
    parser.add_argument(
        "--sort-by",
        choices=("score", "score_per_byte", "hybrid"),
        default="hybrid",
        help="Greedy ordering for module restores.",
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


def score_rows(rows: list[dict[str, Any]], model_data: dict[str, Any]) -> list[tuple[float, dict[str, Any]]]:
    feature_names = model_data["feature_names"]
    state = model_data["state"]
    weight = torch.tensor(state["weight"], dtype=torch.float32)
    bias = torch.tensor(state["bias"], dtype=torch.float32)
    mean = torch.tensor(state["mean"], dtype=torch.float32)
    std = torch.tensor(state["std"], dtype=torch.float32)
    scored = []
    for row in rows:
        features = feature_dict(row)
        x = torch.tensor([features.get(name, 0.0) for name in feature_names], dtype=torch.float32)
        score = torch.sigmoid(((x - mean) / std) @ weight + bias).item()
        scored.append((float(score), row))
    return scored


def template_rows(rows: list[dict[str, Any]], target_bpw: float) -> list[dict[str, Any]]:
    targets = sorted({float(row["target_bpw"]) for row in rows})
    nearest = min(targets, key=lambda item: abs(item - target_bpw))
    result = []
    for row in rows:
        if float(row["target_bpw"]) != nearest:
            continue
        item = json.loads(json.dumps(row))
        item["target_bpw"] = target_bpw
        if "selector_target_bpw" not in item:
            item["features"]["target_bpw"] = target_bpw
            item["features"]["target_budget_bpw"] = max(
                target_bpw - float(item["features"].get("base_bpw", 0.0)),
                0.0,
            )
        result.append(item)
    return result


def sort_key(score: float, row: dict[str, Any], mode: str) -> tuple[float, float]:
    delta = max(float(row["features"].get("module_delta_bytes", 1.0)), 1.0)
    if mode == "score":
        return score, score / delta
    if mode == "score_per_byte":
        return score / delta, score
    return score / math.sqrt(delta), score


def select_modules(
    scored: list[tuple[float, dict[str, Any]]],
    *,
    base_total: int,
    params: int,
    target_bpw: float,
    sort_by: str,
) -> tuple[set[tuple[int, str]], list[dict[str, Any]]]:
    target_bytes = int(target_bpw * params / 8)
    budget = max(target_bytes - base_total, 0)
    used = 0
    selected: set[tuple[int, str]] = set()
    selected_rows = []
    ordered = sorted(scored, key=lambda item: sort_key(item[0], item[1], sort_by), reverse=True)
    for score, row in ordered:
        delta = int(row["features"].get("module_delta_bytes", 0))
        if delta <= 0:
            continue
        if used + delta > budget:
            continue
        key = (int(row["layer"]), str(row["module"]))
        selected.add(key)
        used += delta
        selected_rows.append(
            {
                "layer": key[0],
                "module": key[1],
                "score": score,
                "delta_bytes": delta,
                "bpw_after": (base_total + used) * 8 / params,
            }
        )
    return selected, selected_rows


def candidate_from_selected(name: str, selected: set[tuple[int, str]], description: str) -> Candidate:
    replacements = selected_keys_to_replacements(selected)
    return Candidate(
        name=name,
        family="learnable",
        description=description,
        expected_wt=0.0,
        replacements=replacements,
    )


def main() -> None:
    args = parse_args()
    tokenizer_dir = args.tokenizer_dir or args.base_dir
    rows = read_jsonl(args.table)
    targets = sorted(set(args.target_bpw)) or sorted({float(row["target_bpw"]) for row in rows})
    model_data = json.loads(Path(args.model).read_text(encoding="utf-8"))
    params = infer_params(args.base_dir)
    base_total = local_weight_bytes(args.base_dir)
    base_layer_bytes = safetensors_layer_bytes(args.base_dir)
    donor_layer_bytes = safetensors_layer_bytes(args.donor_dir)
    base_module_bytes = safetensors_layer_module_bytes(args.base_dir)
    donor_module_bytes = safetensors_layer_module_bytes(args.donor_dir)

    selected_items = []
    for target in targets:
        target_rows = template_rows(rows, target)
        scored = score_rows(target_rows, model_data)
        selected, selected_rows = select_modules(
            scored,
            base_total=base_total,
            params=params,
            target_bpw=target,
            sort_by=args.sort_by,
        )
        candidate = candidate_from_selected(
            name=f"learnable-bpw{target:.4f}",
            selected=selected,
            description=f"Learnable selector allocation for target BPW {target:.4f}.",
        )
        checkpoint_bytes = estimate_candidate_bytes(
            candidate,
            base_total,
            base_layer_bytes,
            donor_layer_bytes,
            base_module_bytes,
            donor_module_bytes,
        )
        selected_items.append(
            {
                "name": candidate.name,
                "family": candidate.family,
                "description": candidate.description,
                "target_bpw": target,
                "selector_target_bpw": target_rows[0].get("selector_target_bpw", target),
                "bpw": checkpoint_bytes * 8 / params,
                "checkpoint_bytes": checkpoint_bytes,
                "checkpoint_gib": checkpoint_bytes / 1024**3,
                "selected_modules": selected_rows,
                "replacements": [
                    {"layers": list(replacement.layers), "modules": list(replacement.modules)}
                    for replacement in candidate.replacements
                ],
                "model": build_model_spec(candidate, args.base_dir, args.donor_dir, tokenizer_dir),
            }
        )

    plan = {
        "policy": "learnable_selector_logreg_v1",
        "model_path": args.model,
        "table": args.table,
        "base_dir": args.base_dir,
        "donor_dir": args.donor_dir,
        "tokenizer_dir": tokenizer_dir,
        "params": params,
        "sort_by": args.sort_by,
        "targets": targets,
        "selected": selected_items,
    }
    output_plan = Path(args.output_plan)
    output_plan.parent.mkdir(parents=True, exist_ok=True)
    output_plan.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "#!/usr/bin/env bash",
        "",
        f"PROFILE_NAME={quote_bash(args.profile_name)}",
        "",
        "# Generated by analyse/learnable_selector/select_aqlm_learnable.py",
        "# Policy: learnable_selector_logreg_v1",
        f"# Plan: {args.output_plan}",
        "# Format:",
        "#   run_name|model|dtype|quantization",
        "RUN_SPECS=(",
    ]
    for item in selected_items:
        run_name = f"{args.run_prefix}-target{item['target_bpw']:.4f}-{item['name']}"
        lines.append("  " + quote_bash(f"{run_name}|{item['model']}|auto|none"))
        lines.append(
            f"  # selected_bpw={item['bpw']:.4f} selected_modules={len(item['selected_modules'])} "
            f"description={item['description']}"
        )
    lines.append(")")
    lines.append("")
    output_profile = Path(args.output_profile)
    output_profile.parent.mkdir(parents=True, exist_ok=True)
    output_profile.write_text("\n".join(lines), encoding="utf-8")

    for item in selected_items:
        print(
            f"target={item['target_bpw']:.4f} -> bpw={item['bpw']:.4f} "
            f"modules={len(item['selected_modules'])}"
        )
    print(f"Wrote learnable selector plan: {output_plan}")
    print(f"Wrote eval profile: {output_profile}")


if __name__ == "__main__":
    main()
