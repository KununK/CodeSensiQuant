#!/usr/bin/env python3
"""Build fixed-budget mixed-AQLM allocations from conventional proxy scores."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyse.sensitivity_selector.select_aqlm_baselines import (  # noqa: E402
    selected_keys_to_replacements,
)
from analyse.sensitivity_selector.select_aqlm_mixed import (  # noqa: E402
    ALL_LINEAR,
    Candidate,
    build_model_spec as build_binary_model_spec,
    estimate_candidate_bytes,
    infer_params,
    local_weight_bytes,
    quote_bash,
    safetensors_layer_bytes,
    safetensors_layer_module_bytes,
)
from analyse.sensitivity_selector.select_aqlm_multibit import (  # noqa: E402
    build_model_spec as build_multibit_model_spec,
    module_rows as multibit_module_rows,
    select_trit,
)


METHODS = ("hessian", "activation", "fisher", "ppl")
MODULE_SCORE_KEYS = {
    "hessian": (
        "relative_hessian_upgrade_gain",
        "relative_hessian_degradation_damage",
    ),
    "activation": (
        "activation_upgrade_gain_per_million_parameters",
        "activation_degradation_damage_per_million_parameters",
    ),
    "fisher": (
        "fisher_upgrade_gain_per_million_parameters",
        "fisher_degradation_damage_per_million_parameters",
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hessian", required=True, help="Module-level Hessian score JSON.")
    parser.add_argument(
        "--activation-fisher",
        required=True,
        help="Module-level activation/Fisher score JSON.",
    )
    parser.add_argument(
        "--ppl",
        required=True,
        help=(
            "Layer-level PPL ranking JSON or legacy restore CSV. "
            "Its layer scores are broadcast to modules."
        ),
    )
    parser.add_argument("--base-dir", required=True, help="AQLM 1-bit HF checkpoint.")
    parser.add_argument("--donor-dir", required=True, help="AQLM 2-bit HF checkpoint.")
    parser.add_argument(
        "--donor4-dir",
        default="",
        help="AQLM 4-bit HF checkpoint, required for targets above full 2-bit BPW.",
    )
    parser.add_argument("--tokenizer-dir", default="")
    parser.add_argument("--target-bpw", action="append", type=float, required=True)
    parser.add_argument(
        "--multibit-high-count",
        type=int,
        default=32,
        help="Highest-score modules promoted from 2-bit to 4-bit for multibit targets.",
    )
    parser.add_argument(
        "--method",
        action="append",
        choices=METHODS,
        default=[],
        help="Proxy to include. Repeat as needed; defaults to all four.",
    )
    parser.add_argument("--profile-name", required=True)
    parser.add_argument("--run-prefix", required=True)
    parser.add_argument("--output-profile", required=True)
    parser.add_argument("--output-plan", required=True)
    return parser.parse_args()


def read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def module_key(row: dict[str, Any]) -> tuple[int, str]:
    return int(row["layer"]), str(row["module"])


def load_module_scores(
    path: str | Path, score_keys: tuple[str, ...]
) -> dict[tuple[int, str], float]:
    data = read_json(path)
    rows = data.get("modules")
    if not isinstance(rows, list):
        raise ValueError(f"Expected a modules list in {path}")
    if not rows:
        raise ValueError(f"Empty modules list in {path}")
    score_key = next((key for key in score_keys if key in rows[0]), None)
    if score_key is None:
        raise ValueError(f"None of score keys {score_keys} are present in {path}")
    scores: dict[tuple[int, str], float] = {}
    for row in rows:
        key = module_key(row)
        if key in scores:
            raise ValueError(f"Duplicate module score {key} in {path}")
        score = float(row[score_key])
        if not math.isfinite(score):
            raise ValueError(f"Non-finite {score_key} for {key} in {path}")
        scores[key] = score
    return scores


def load_ppl_scores(path: str | Path) -> dict[tuple[int, str], float]:
    path = Path(path)
    if path.suffix.lower() == ".csv":
        by_layer: dict[int, float] = {}
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                layer = int(row["layer"])
                score_text = row.get("delta_nll_vs_int2") or row.get("delta_ppl_vs_int2")
                if score_text is None:
                    raise ValueError(f"Missing legacy PPL restore score for layer {layer} in {path}")
                score = float(score_text)
                if not math.isfinite(score):
                    raise ValueError(f"Non-finite PPL sensitivity for layer {layer} in {path}")
                by_layer[layer] = score
        return {
            (layer, module): score
            for layer, score in by_layer.items()
            for module in ALL_LINEAR
        }

    data = read_json(path)
    rows = data.get("layer_ranking")
    if not isinstance(rows, list):
        raise ValueError(f"Expected a layer_ranking list in {path}")
    by_layer: dict[int, float] = {}
    for row in rows:
        layer = int(row["layer"])
        score_value = row.get("sensitivity_nll")
        if score_value is None:
            score_value = row["sensitivity_ppl"]
        score = float(score_value)
        if not math.isfinite(score):
            raise ValueError(f"Non-finite PPL sensitivity for layer {layer} in {path}")
        by_layer[layer] = score
    return {
        (layer, module): score
        for layer, score in by_layer.items()
        for module in ALL_LINEAR
    }


def validate_score_keys(
    scores: dict[tuple[int, str], float],
    module_deltas: dict[tuple[int, str], int],
    method: str,
) -> None:
    expected = set(module_deltas)
    actual = set(scores)
    if actual != expected:
        missing = sorted(expected - actual)[:10]
        extra = sorted(actual - expected)[:10]
        raise ValueError(
            f"{method} score/module mismatch: expected={len(expected)} actual={len(actual)} "
            f"missing={missing} extra={extra}"
        )


def select_modules(
    scores: dict[tuple[int, str], float],
    module_deltas: dict[tuple[int, str], int],
    *,
    budget_bytes: int,
    base_total: int,
    params: int,
) -> tuple[set[tuple[int, str]], list[dict[str, Any]]]:
    ordered = sorted(
        scores,
        key=lambda key: (
            scores[key] / math.sqrt(max(module_deltas[key], 1)),
            scores[key],
            -key[0],
            key[1],
        ),
        reverse=True,
    )
    selected: set[tuple[int, str]] = set()
    selected_rows: list[dict[str, Any]] = []
    used = 0
    for key in ordered:
        delta = module_deltas[key]
        if delta <= 0 or used + delta > budget_bytes:
            continue
        score = scores[key]
        used += delta
        selected.add(key)
        selected_rows.append(
            {
                "layer": key[0],
                "module": key[1],
                "score": score,
                "priority": score / math.sqrt(delta),
                "delta_bytes": delta,
                "bpw_after": (base_total + used) * 8 / params,
            }
        )
    return selected, selected_rows


def main() -> None:
    args = parse_args()
    methods = tuple(dict.fromkeys(args.method or METHODS))
    targets = sorted(set(args.target_bpw))
    tokenizer_dir = args.tokenizer_dir or args.base_dir

    base_total = local_weight_bytes(args.base_dir)
    params = infer_params(args.base_dir)
    base_layer_bytes = safetensors_layer_bytes(args.base_dir)
    donor_layer_bytes = safetensors_layer_bytes(args.donor_dir)
    base_module_bytes = safetensors_layer_module_bytes(args.base_dir)
    donor_module_bytes = safetensors_layer_module_bytes(args.donor_dir)
    module_deltas = {
        key: donor_module_bytes[key] - base_module_bytes[key]
        for key in sorted(base_module_bytes)
        if key in donor_module_bytes
    }

    activation_fisher_path = args.activation_fisher
    score_maps = {
        "hessian": load_module_scores(args.hessian, MODULE_SCORE_KEYS["hessian"]),
        "activation": load_module_scores(
            activation_fisher_path, MODULE_SCORE_KEYS["activation"]
        ),
        "fisher": load_module_scores(activation_fisher_path, MODULE_SCORE_KEYS["fisher"]),
        "ppl": load_ppl_scores(args.ppl),
    }
    for method in methods:
        validate_score_keys(score_maps[method], module_deltas, method)

    donor_total = local_weight_bytes(args.donor_dir)
    donor4_module_bytes: dict[tuple[int, str], int] = {}
    needs_multibit = any(int(target * params / 8) > donor_total for target in targets)
    if needs_multibit:
        if not args.donor4_dir:
            raise ValueError(
                "--donor4-dir is required when a target exceeds the full 2-bit checkpoint BPW"
            )
        donor4_module_bytes = safetensors_layer_module_bytes(args.donor4_dir)
        validate_score_keys(
            {key: float(value) for key, value in donor4_module_bytes.items()},
            module_deltas,
            "donor4",
        )

    selected_items: list[dict[str, Any]] = []
    for method in methods:
        for target in targets:
            target_bytes = int(target * params / 8)
            if target_bytes > donor_total:
                promoted, demoted, checkpoint_bytes = select_trit(
                    scores=score_maps[method],
                    base_total=donor_total,
                    base1_bytes=base_module_bytes,
                    base2_bytes=donor_module_bytes,
                    donor4_bytes=donor4_module_bytes,
                    target_bytes=target_bytes,
                    high_count=args.multibit_high_count,
                )
                promoted_rows = multibit_module_rows(promoted, score_maps[method])
                demoted_rows = multibit_module_rows(demoted, score_maps[method])
                selected_items.append(
                    {
                        "method": method,
                        "allocation_mode": "trit_1_2_4",
                        "score_granularity": (
                            "layer_score_broadcast_to_modules" if method == "ppl" else "module"
                        ),
                        "target_bpw": target,
                        "bpw": checkpoint_bytes * 8 / params,
                        "checkpoint_bytes": checkpoint_bytes,
                        "checkpoint_gib": checkpoint_bytes / 1024**3,
                        "selected_modules": promoted_rows + demoted_rows,
                        "promoted_to_4bit": promoted_rows,
                        "demoted_to_1bit": demoted_rows,
                        "replacements": [],
                        "model": build_multibit_model_spec(
                            base_dir=args.donor_dir,
                            tokenizer_dir=tokenizer_dir,
                            donor_groups=[
                                (args.donor4_dir, promoted),
                                (args.base_dir, demoted),
                            ],
                        ),
                    }
                )
                continue

            budget_bytes = max(target_bytes - base_total, 0)
            selected, selected_rows = select_modules(
                score_maps[method],
                module_deltas,
                budget_bytes=budget_bytes,
                base_total=base_total,
                params=params,
            )
            granularity = "layer_score_broadcast_to_modules" if method == "ppl" else "module"
            candidate = Candidate(
                name=f"{method}-target{target:.4f}",
                family=f"proxy-{method}",
                description=(
                    f"{method} proxy allocation at target BPW {target:.4f}; "
                    f"score granularity={granularity}."
                ),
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
                    "method": method,
                    "allocation_mode": "binary_1_to_2",
                    "score_granularity": granularity,
                    "target_bpw": target,
                    "bpw": checkpoint_bytes * 8 / params,
                    "checkpoint_bytes": checkpoint_bytes,
                    "checkpoint_gib": checkpoint_bytes / 1024**3,
                    "selected_modules": selected_rows,
                    "replacements": [
                        {"layers": list(item.layers), "modules": list(item.modules)}
                        for item in candidate.replacements
                    ],
                    "model": build_binary_model_spec(
                        candidate, args.base_dir, args.donor_dir, tokenizer_dir
                    ),
                }
            )

    plan = {
        "schema": "codesensiquant.aqlm_proxy_allocations.v2",
        "policy": "proxy_fixed_budget_binary_and_multibit_v2",
        "policies": {
            "binary_1_to_2": "proxy_score_over_sqrt_module_cost",
            "trit_1_2_4": "top_raw_score_to_4bit_bottom_raw_score_to_1bit",
        },
        "score_direction": "higher_proxy_score_receives_higher_precision",
        "score_sources": {
            "hessian": args.hessian,
            "activation": args.activation_fisher,
            "fisher": args.activation_fisher,
            "ppl": args.ppl,
        },
        "base_dir": args.base_dir,
        "donor_dir": args.donor_dir,
        "donor4_dir": args.donor4_dir or None,
        "tokenizer_dir": tokenizer_dir,
        "params": params,
        "methods": list(methods),
        "targets": targets,
        "multibit_high_count": args.multibit_high_count,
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
        "# Generated by analyse/ranking_analysis/build_aqlm_proxy_allocations.py",
        "# Binary allocation: proxy score / sqrt(AQLM 1bit-to-2bit module delta bytes)",
        "# Multibit allocation: highest raw proxy scores -> 4bit; lowest -> 1bit; others remain 2bit",
        "# PPL restore gain is measured at layer granularity and broadcast within each layer.",
        f"# Plan: {args.output_plan}",
        "RUN_SPECS=(",
    ]
    for item in selected_items:
        run_name = f"{args.run_prefix}-{item['method']}-target{item['target_bpw']:.4f}"
        lines.append("  " + quote_bash(f"{run_name}|{item['model']}|auto|none"))
        if item["allocation_mode"] == "trit_1_2_4":
            lines.append(
                f"  # selected_bpw={item['bpw']:.4f} "
                f"promoted4={len(item['promoted_to_4bit'])} "
                f"demoted1={len(item['demoted_to_1bit'])} "
                f"score_granularity={item['score_granularity']}"
            )
        else:
            lines.append(
                f"  # selected_bpw={item['bpw']:.4f} "
                f"selected_modules={len(item['selected_modules'])} "
                f"score_granularity={item['score_granularity']}"
            )
    lines.extend((")", ""))
    output_profile = Path(args.output_profile)
    output_profile.parent.mkdir(parents=True, exist_ok=True)
    output_profile.write_text("\n".join(lines), encoding="utf-8")

    for item in selected_items:
        detail = (
            f"promoted4={len(item['promoted_to_4bit'])} "
            f"demoted1={len(item['demoted_to_1bit'])}"
            if item["allocation_mode"] == "trit_1_2_4"
            else f"modules={len(item['selected_modules'])}"
        )
        print(
            f"method={item['method']:10s} target={item['target_bpw']:.4f} "
            f"bpw={item['bpw']:.4f} {detail}"
        )
    print(f"Wrote proxy allocation plan: {output_plan}")
    print(f"Wrote eval profile: {output_profile}")


if __name__ == "__main__":
    main()
