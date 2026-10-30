from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from analyse.selector_llama_adapter.ranker_v2 import (
    MODEL_KIND,
    allocate_by_rank,
    finite_scores,
    ranker_matrix,
    score_matrix,
)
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
        description="Apply pairwise ranker v2 to an unlabeled target-model drift table."
    )
    parser.add_argument("--table", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--donor-dir", required=True)
    parser.add_argument("--tokenizer-dir", default="")
    parser.add_argument("--target-bpw", action="append", type=float, default=[])
    parser.add_argument("--profile-name", required=True)
    parser.add_argument("--run-prefix", required=True)
    parser.add_argument("--output-profile", required=True)
    parser.add_argument("--output-plan", required=True)
    return parser.parse_args()


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.table)
    if any(bool(row.get("selected")) for row in rows):
        raise ValueError("Target inference table contains non-placeholder selected labels")
    if any(row.get("expected_wt") is not None for row in rows):
        raise ValueError("Target inference table contains task-result leakage")

    model = json.loads(Path(args.model).read_text(encoding="utf-8"))
    if model.get("kind") != MODEL_KIND or model.get("llama_task_labels_used") is not False:
        raise ValueError("Model is not a certified unlabeled ranker v2 artifact")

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
        target_rows = [row for row in rows if abs(float(row["target_bpw"]) - target) <= 1e-6]
        if not target_rows:
            raise ValueError(f"Target {target} is not present in the inference table")
        x, names = ranker_matrix(
            target_rows,
            selector_base_bpw=float(model["selector_base_bpw"]),
            selector_donor_bpw=float(model["selector_donor_bpw"]),
            names=list(model["feature_names"]),
        )
        if names != model["feature_names"]:
            raise AssertionError("Ranker feature ordering mismatch")
        scores = score_matrix(x, model["state"])
        finite_scores(scores)
        budget = max(int(target * params / 8) - base_total, 0)
        selected, selected_rows = allocate_by_rank(
            target_rows,
            scores.tolist(),
            budget_bytes=budget,
        )
        for item in selected_rows:
            item["bpw_after"] = (base_total + item.pop("used_bytes")) * 8 / params

        candidate = Candidate(
            name=f"ranker-v2-bpw{target:.4f}",
            family="selector-llama-adapter-ranker-v2",
            description=f"Unlabeled pairwise-ranker allocation for target BPW {target:.4f}.",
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
        "policy": MODEL_KIND,
        "training_labels": "qwen_only",
        "target_task_labels_used": False,
        "model_path": args.model,
        "table": args.table,
        "base_dir": args.base_dir,
        "donor_dir": args.donor_dir,
        "tokenizer_dir": tokenizer_dir,
        "params": params,
        "allocator": "raw_rank_score_greedy_budget",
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
        "# Generated by analyse/selector_llama_adapter/select_ranker_v2.py",
        "# Target-model task labels used: false",
        f"# Plan: {args.output_plan}",
        "RUN_SPECS=(",
    ]
    for item in selected_items:
        run_name = f"{args.run_prefix}-target{item['target_bpw']:.4f}"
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
    print(f"Wrote ranker v2 plan: {output_plan}")
    print(f"Wrote eval profile: {output_profile}")


if __name__ == "__main__":
    main()
