from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyse.sensitivity_selector.select_aqlm_multibit import (  # noqa: E402
    ModuleKey,
    bpw,
    build_model_spec,
)
from analyse.sensitivity_selector.select_aqlm_mixed import (  # noqa: E402
    infer_params,
    local_weight_bytes,
    quote_bash,
    safetensors_layer_module_bytes,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate fixed-budget random controls for AQLM 1/2/4-bit mixed evaluation."
    )
    parser.add_argument("--base1-dir", required=True, help="AQLM 1-bit HF checkpoint.")
    parser.add_argument("--base2-dir", required=True, help="AQLM 2-bit HF checkpoint.")
    parser.add_argument("--donor4-dir", required=True, help="AQLM 4-bit HF checkpoint.")
    parser.add_argument("--tokenizer-dir", default="", help="Defaults to base2-dir.")
    parser.add_argument("--target-bpw", type=float, default=3.70)
    parser.add_argument(
        "--high-count",
        type=int,
        default=32,
        help="Number of randomly selected modules promoted from 2-bit to 4-bit.",
    )
    parser.add_argument(
        "--random-seed",
        action="append",
        type=int,
        default=[],
        help="Random seed. Repeat for multiple controls; defaults to 0, 1, and 2.",
    )
    parser.add_argument("--profile-name", required=True)
    parser.add_argument("--run-prefix", required=True)
    parser.add_argument("--output-profile", required=True)
    parser.add_argument("--output-plan", required=True)
    return parser.parse_args()


def validate_module_maps(*maps: dict[ModuleKey, int]) -> set[ModuleKey]:
    expected = set(maps[0])
    if not expected:
        raise ValueError("Checkpoint contains no layer/module weights")
    for module_map in maps[1:]:
        if set(module_map) != expected:
            missing = sorted(expected - set(module_map))
            extra = sorted(set(module_map) - expected)
            raise ValueError(
                "Checkpoint module maps differ: "
                f"missing={missing[:5]} extra={extra[:5]}"
            )
    return expected


def select_random_trit(
    *,
    keys: set[ModuleKey],
    base_total: int,
    base1_bytes: dict[ModuleKey, int],
    base2_bytes: dict[ModuleKey, int],
    donor4_bytes: dict[ModuleKey, int],
    target_bytes: int,
    high_count: int,
    seed: int,
) -> tuple[set[ModuleKey], set[ModuleKey], int]:
    rng = random.Random(f"{seed}:{target_bytes}:{high_count}")
    high_candidates = sorted(
        key for key in keys if donor4_bytes[key] - base2_bytes[key] > 0
    )
    if high_count <= 0 or high_count >= len(high_candidates):
        raise ValueError(f"high-count must be in [1, {len(high_candidates) - 1}]")
    rng.shuffle(high_candidates)
    high = set(high_candidates[:high_count])
    total = base_total + sum(donor4_bytes[key] - base2_bytes[key] for key in high)

    low_candidates = sorted(
        key
        for key in keys - high
        if base1_bytes[key] - base2_bytes[key] < 0
    )
    rng.shuffle(low_candidates)
    low: set[ModuleKey] = set()
    selected_low_order: list[ModuleKey] = []
    for key in low_candidates:
        if total <= target_bytes:
            break
        low.add(key)
        selected_low_order.append(key)
        total += base1_bytes[key] - base2_bytes[key]

    if total > target_bytes:
        raise ValueError("The available random 1-bit downgrades cannot satisfy the target budget")

    # Reclaim unused budget without introducing a sensitivity signal.
    restore_order = list(selected_low_order)
    rng.shuffle(restore_order)
    for key in restore_order:
        restore_cost = base2_bytes[key] - base1_bytes[key]
        if total + restore_cost <= target_bytes:
            low.remove(key)
            total += restore_cost
    return high, low, total


def module_rows(keys: set[ModuleKey]) -> list[dict[str, Any]]:
    return [{"layer": layer, "module": module} for layer, module in sorted(keys)]


def main() -> None:
    args = parse_args()
    seeds = sorted(set(args.random_seed or [0, 1, 2]))
    tokenizer_dir = args.tokenizer_dir or args.base2_dir
    params = infer_params(args.base2_dir)
    base_total = local_weight_bytes(args.base2_dir)
    base1_bytes = safetensors_layer_module_bytes(args.base1_dir)
    base2_bytes = safetensors_layer_module_bytes(args.base2_dir)
    donor4_bytes = safetensors_layer_module_bytes(args.donor4_dir)
    keys = validate_module_maps(base1_bytes, base2_bytes, donor4_bytes)
    target_bytes = int(args.target_bpw * params / 8.0)

    runs: list[dict[str, Any]] = []
    for seed in seeds:
        high, low, total = select_random_trit(
            keys=keys,
            base_total=base_total,
            base1_bytes=base1_bytes,
            base2_bytes=base2_bytes,
            donor4_bytes=donor4_bytes,
            target_bytes=target_bytes,
            high_count=args.high_count,
            seed=seed,
        )
        runs.append(
            {
                "name": f"random-trit-top{args.high_count}-seed{seed}",
                "seed": seed,
                "target_bpw": args.target_bpw,
                "bpw": bpw(total, params),
                "checkpoint_bytes": total,
                "promoted_to_4bit": module_rows(high),
                "demoted_to_1bit": module_rows(low),
                "model": build_model_spec(
                    base_dir=args.base2_dir,
                    tokenizer_dir=tokenizer_dir,
                    donor_groups=[(args.donor4_dir, high), (args.base1_dir, low)],
                ),
            }
        )

    plan = {
        "policy": "random_multibit_fixed_budget_v1",
        "base1_dir": args.base1_dir,
        "base2_dir": args.base2_dir,
        "donor4_dir": args.donor4_dir,
        "tokenizer_dir": tokenizer_dir,
        "params": params,
        "base2_checkpoint_bytes": base_total,
        "base2_bpw": bpw(base_total, params),
        "target_bpw": args.target_bpw,
        "high_count": args.high_count,
        "random_seeds": seeds,
        "runs": runs,
    }
    output_plan = Path(args.output_plan)
    output_plan.parent.mkdir(parents=True, exist_ok=True)
    output_plan.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "#!/usr/bin/env bash",
        "",
        f"PROFILE_NAME={quote_bash(args.profile_name)}",
        "",
        "# Generated by analyse/sensitivity_selector/select_aqlm_multibit_random.py",
        "# Policy: random 2->4 promotions and random 2->1 demotions under an exact byte budget.",
        f"# Plan: {args.output_plan}",
        "# Format:",
        "#   run_name|model|dtype|quantization",
        "RUN_SPECS=(",
    ]
    for run in runs:
        run_name = f"{args.run_prefix}-{run['name']}-target{run['target_bpw']:.4f}"
        lines.append("  " + quote_bash(f"{run_name}|{run['model']}|auto|none"))
        lines.append(
            f"  # actual_bpw={run['bpw']:.4f} "
            f"promoted4={len(run['promoted_to_4bit'])} demoted1={len(run['demoted_to_1bit'])}"
        )
    lines.extend((")", ""))
    output_profile = Path(args.output_profile)
    output_profile.parent.mkdir(parents=True, exist_ok=True)
    output_profile.write_text("\n".join(lines), encoding="utf-8")

    for run in runs:
        print(
            f"seed={run['seed']}: target={run['target_bpw']:.4f} actual={run['bpw']:.4f} "
            f"promoted4={len(run['promoted_to_4bit'])} demoted1={len(run['demoted_to_1bit'])}"
        )
    print(f"Wrote random multibit plan: {output_plan}")
    print(f"Wrote eval profile: {output_profile}")


if __name__ == "__main__":
    main()
