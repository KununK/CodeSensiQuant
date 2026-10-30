from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from analyse.causal_calibration_selector.core import (
    MODEL_KIND,
    ROBUST_SCORE_FIELD,
    allocate_by_utility,
    utility_score,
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
        description="Allocate mixed precision from target-model causal calibration utility."
    )
    parser.add_argument("--table", required=True, help="Unlabeled target-model inference table.")
    parser.add_argument("--scores", required=True, help="Output from collect.py.")
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--donor-dir", required=True)
    parser.add_argument("--tokenizer-dir", default="")
    parser.add_argument("--target-bpw", action="append", type=float, default=[])
    parser.add_argument("--cost-power", type=float, default=1.0)
    parser.add_argument("--score-field", default=ROBUST_SCORE_FIELD)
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
    if args.cost_power < 0:
        raise ValueError("cost-power must be non-negative")
    rows = read_jsonl(args.table)
    if any(bool(row.get("selected")) for row in rows):
        raise ValueError("Target inference table contains selected labels")
    if any(row.get("expected_wt") is not None for row in rows):
        raise ValueError("Target inference table contains task-result leakage")

    score_data = json.loads(Path(args.scores).read_text(encoding="utf-8"))
    if score_data.get("kind") != MODEL_KIND or score_data.get("task_labels_used") is not False:
        raise ValueError("Scores are not a certified unlabeled causal-calibration artifact")
    raw_gain = {
        (int(item["layer"]), str(item["module"])): float(
            item["features"]["predicted_kl_gain"]
        )
        for item in score_data["features"]
    }
    if not all(math.isfinite(value) for value in raw_gain.values()):
        raise ValueError("Causal scores contain non-finite predicted KL gains")
    if not any(abs(value) > 0 for value in raw_gain.values()):
        raise ValueError(
            "All predicted KL gains are zero; refusing an underflowed score artifact"
        )
    selector_score = {}
    for item in score_data["features"]:
        features = item["features"]
        if args.score_field not in features:
            raise ValueError(
                f"Score artifact lacks {args.score_field}; rerun causal collection"
            )
        key = (int(item["layer"]), str(item["module"]))
        selector_score[key] = float(features[args.score_field])
    if not all(math.isfinite(value) for value in selector_score.values()):
        raise ValueError(f"Score field {args.score_field} contains non-finite values")
    if max(selector_score.values()) <= min(selector_score.values()):
        raise ValueError(f"Score field {args.score_field} does not rank modules")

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
        row_keys = {(int(row["layer"]), str(row["module"])) for row in target_rows}
        missing = sorted(row_keys - set(raw_gain))
        if missing:
            raise ValueError(f"Causal scores are missing modules: {missing[:5]}")
        score_by_key = {}
        for row in target_rows:
            key = (int(row["layer"]), str(row["module"]))
            delta_bytes = int(row["features"].get("module_delta_bytes", 0))
            score_by_key[key] = utility_score(
                selector_score[key], delta_bytes, args.cost_power
            )

        budget_bytes = max(int(target * params / 8) - base_total, 0)
        selected, selected_rows = allocate_by_utility(
            target_rows,
            score_by_key,
            budget_bytes=budget_bytes,
        )
        for item in selected_rows:
            key = (item["layer"], item["module"])
            item["selector_score"] = selector_score[key]
            item["predicted_kl_gain"] = raw_gain[key]
            item["bpw_after"] = (base_total + item.pop("used_bytes")) * 8 / params

        candidate = Candidate(
            name=f"causal-calibration-bpw{target:.4f}",
            family="causal-calibration-selector",
            description=f"Target-model causal calibration allocation at BPW {target:.4f}.",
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
        "target_task_labels_used": False,
        "objective": score_data["objective"],
        "scores": args.scores,
        "table": args.table,
        "base_dir": args.base_dir,
        "donor_dir": args.donor_dir,
        "tokenizer_dir": tokenizer_dir,
        "params": params,
        "cost_power": args.cost_power,
        "score_field": args.score_field,
        "allocator": "per_sample_causal_rank_per_cost_greedy_budget",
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
        "# Generated by analyse/causal_calibration_selector/select.py",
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
    print(f"Wrote causal selector plan: {output_plan}")
    print(f"Wrote eval profile: {output_profile}")


if __name__ == "__main__":
    main()

