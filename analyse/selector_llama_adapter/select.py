from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch

from analyse.selector_llama_adapter.features import build_matrix
from analyse.sensitivity_selector.select_aqlm_baselines import selected_keys_to_replacements
from analyse.sensitivity_selector.select_aqlm_mixed import (
    Candidate,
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
        description="Apply the Qwen-labeled selector Llama adapter without Llama task labels."
    )
    parser.add_argument("--table", required=True, help="Unlabeled Llama inference table JSONL.")
    parser.add_argument("--model", required=True, help="Adapter model JSON.")
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--donor-dir", required=True)
    parser.add_argument("--tokenizer-dir", default="")
    parser.add_argument("--target-bpw", action="append", type=float, default=[])
    parser.add_argument("--profile-name", required=True)
    parser.add_argument("--run-prefix", required=True)
    parser.add_argument("--output-profile", required=True)
    parser.add_argument("--output-plan", required=True)
    parser.add_argument("--sort-by", choices=("score", "score_per_byte", "hybrid"), default="hybrid")
    return parser.parse_args()


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def score_rows(rows: list[dict[str, Any]], model: dict[str, Any]) -> list[float]:
    if model.get("kind") != "selector_llama_adapter_logreg_v1":
        raise ValueError(f"Unsupported adapter model: {model.get('kind')}")
    if model.get("llama_task_labels_used") is not False:
        raise ValueError("Adapter model does not certify label-free Llama inference")
    x, names = build_matrix(
        rows,
        selector_base_bpw=float(model["selector_base_bpw"]),
        selector_donor_bpw=float(model["selector_donor_bpw"]),
        names=list(model["feature_names"]),
    )
    if names != model["feature_names"]:
        raise AssertionError("Adapter feature ordering mismatch")
    state = model["state"]
    weight = torch.tensor(state["weight"])
    bias = torch.tensor(state["bias"])
    mean = torch.tensor(state["mean"])
    std = torch.tensor(state["std"])
    with torch.no_grad():
        return torch.sigmoid(((x - mean) / std) @ weight + bias).tolist()


def sort_key(score: float, row: dict[str, Any], mode: str) -> tuple[float, float]:
    delta = max(float(row["features"].get("module_delta_bytes", 1.0)), 1.0)
    if mode == "score":
        return score, score / delta
    if mode == "score_per_byte":
        return score / delta, score
    return score / math.sqrt(delta), score


def exact_target_rows(rows: list[dict[str, Any]], target: float) -> list[dict[str, Any]]:
    result = [row for row in rows if abs(float(row["target_bpw"]) - target) <= 1e-6]
    if not result:
        available = sorted({float(row["target_bpw"]) for row in rows})
        raise ValueError(f"Target {target} is not in inference table; available={available}")
    return result


def select_modules(
    rows: list[dict[str, Any]],
    scores: list[float],
    *,
    base_total: int,
    params: int,
    target_bpw: float,
    sort_by: str,
) -> tuple[set[tuple[int, str]], list[dict[str, Any]]]:
    budget = max(int(target_bpw * params / 8) - base_total, 0)
    ordered = sorted(
        zip(scores, rows, strict=True),
        key=lambda item: sort_key(item[0], item[1], sort_by),
        reverse=True,
    )
    selected: set[tuple[int, str]] = set()
    selected_rows: list[dict[str, Any]] = []
    used = 0
    for score, row in ordered:
        delta = int(row["features"].get("module_delta_bytes", 0))
        if delta <= 0 or used + delta > budget:
            continue
        key = (int(row["layer"]), str(row["module"]))
        selected.add(key)
        used += delta
        selected_rows.append(
            {
                "layer": key[0],
                "module": key[1],
                "score": float(score),
                "delta_bytes": delta,
                "bpw_after": (base_total + used) * 8 / params,
            }
        )
    return selected, selected_rows


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.table)
    if any(bool(row.get("selected")) for row in rows):
        raise ValueError("Llama inference table contains non-placeholder selected labels")
    if any(row.get("expected_wt") is not None for row in rows):
        raise ValueError("Llama inference table contains task-result leakage")

    model = json.loads(Path(args.model).read_text(encoding="utf-8"))
    targets = args.target_bpw or sorted({float(row["target_bpw"]) for row in rows})
    tokenizer_dir = args.tokenizer_dir or args.base_dir
    params = infer_params(args.base_dir)
    base_total = local_weight_bytes(args.base_dir)
    base_layer_bytes = safetensors_layer_bytes(args.base_dir)
    donor_layer_bytes = safetensors_layer_bytes(args.donor_dir)
    base_module_bytes = safetensors_layer_module_bytes(args.base_dir)
    donor_module_bytes = safetensors_layer_module_bytes(args.donor_dir)

    selected_items = []
    for target in targets:
        target_rows = exact_target_rows(rows, target)
        scores = score_rows(target_rows, model)
        selected, selected_rows = select_modules(
            target_rows,
            scores,
            base_total=base_total,
            params=params,
            target_bpw=target,
            sort_by=args.sort_by,
        )
        candidate = Candidate(
            name=f"adapter-bpw{target:.4f}",
            family="selector-llama-adapter",
            description=f"Unlabeled Llama-adapted selector allocation for target BPW {target:.4f}.",
            expected_wt=0.0,
            replacements=selected_keys_to_replacements(selected),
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
                "bpw": checkpoint_bytes * 8 / params,
                "checkpoint_bytes": checkpoint_bytes,
                "checkpoint_gib": checkpoint_bytes / 1024**3,
                "selected_modules": selected_rows,
                "replacements": [
                    {"layers": list(item.layers), "modules": list(item.modules)}
                    for item in candidate.replacements
                ],
                "model": build_model_spec(candidate, args.base_dir, args.donor_dir, tokenizer_dir),
            }
        )

    plan = {
        "policy": "selector_llama_adapter_logreg_v1",
        "training_labels": "qwen_only",
        "llama_task_labels_used": False,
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
    output_plan.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    lines = [
        "#!/usr/bin/env bash",
        "",
        f"PROFILE_NAME={quote_bash(args.profile_name)}",
        "",
        "# Generated by analyse/selector_llama_adapter/select.py",
        "# Llama task labels used: false",
        f"# Plan: {args.output_plan}",
        "RUN_SPECS=(",
    ]
    for item in selected_items:
        run_name = f"{args.run_prefix}-target{item['target_bpw']:.4f}-{item['name']}"
        lines.append("  " + quote_bash(f"{run_name}|{item['model']}|auto|none"))
        lines.append(
            f"  # selected_bpw={item['bpw']:.4f} "
            f"selected_modules={len(item['selected_modules'])}"
        )
    lines.extend((")", ""))
    output_profile = Path(args.output_profile)
    output_profile.parent.mkdir(parents=True, exist_ok=True)
    output_profile.write_text("\n".join(lines), encoding="utf-8")

    for item in selected_items:
        print(
            f"target={item['target_bpw']:.4f} -> bpw={item['bpw']:.4f} "
            f"modules={len(item['selected_modules'])}"
        )
    print(f"Wrote selector Llama adapter plan: {output_plan}")
    print(f"Wrote eval profile: {output_profile}")


if __name__ == "__main__":
    main()

