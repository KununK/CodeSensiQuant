from __future__ import annotations

import argparse
import json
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
    Replacement,
    infer_params,
    layer_list_text,
    local_weight_bytes,
    module_list_text,
    quote_bash,
    safetensors_layer_module_bytes,
)

ModuleKey = tuple[int, str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate selector-ranked AQLM 1/2/4-bit mixed evaluation profiles."
    )
    parser.add_argument(
        "--score-allocation",
        required=True,
        help="CSQ allocation.json containing one selector score for every module.",
    )
    parser.add_argument("--base1-dir", required=True, help="AQLM 1-bit HF checkpoint.")
    parser.add_argument("--base2-dir", required=True, help="AQLM 2-bit HF checkpoint.")
    parser.add_argument("--donor4-dir", required=True, help="AQLM 4-bit HF checkpoint.")
    parser.add_argument("--tokenizer-dir", default="", help="Defaults to base2-dir.")
    parser.add_argument("--trit-target-bpw", type=float, default=3.70)
    parser.add_argument(
        "--trit-high-count",
        type=int,
        default=32,
        help="Number of highest-score modules promoted from 2-bit to 4-bit.",
    )
    parser.add_argument("--two-to-four-target-bpw", type=float, default=3.68)
    parser.add_argument("--profile-name", required=True)
    parser.add_argument("--run-prefix", required=True)
    parser.add_argument("--output-profile", required=True)
    parser.add_argument("--output-plan", required=True)
    return parser.parse_args()


def load_scores(path: str | Path) -> dict[ModuleKey, float]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = data.get("modules")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Allocation contains no module scores: {path}")
    scores = {(int(row["layer"]), str(row["module"])): float(row["score"]) for row in rows}
    if len(scores) != len(rows):
        raise ValueError("Allocation contains duplicate layer/module rows")
    return scores


def validate_module_maps(scores: dict[ModuleKey, float], *maps: dict[ModuleKey, int]) -> None:
    expected = set(scores)
    for module_map in maps:
        missing = sorted(expected - set(module_map))
        if missing:
            raise ValueError(f"Checkpoint is missing {len(missing)} scored modules: {missing[:5]}")


def replacement_fields(
    donor_dir: str,
    replacements: tuple[Replacement, ...],
    *,
    start_index: int,
) -> tuple[list[str], int]:
    fields: list[str] = []
    index = start_index
    for replacement in replacements:
        suffix = "" if index == 1 else str(index)
        fields.append(f"donor{suffix}={donor_dir}")
        fields.append(f"layers{suffix}={layer_list_text(replacement.layers)}")
        if replacement.modules:
            fields.append(f"modules{suffix}={module_list_text(replacement.modules)}")
        index += 1
    return fields, index


def build_model_spec(
    *,
    base_dir: str,
    tokenizer_dir: str,
    donor_groups: list[tuple[str, set[ModuleKey]]],
) -> str:
    fields = [f"base={base_dir}"]
    index = 1
    for donor_dir, keys in donor_groups:
        replacements = selected_keys_to_replacements(keys)
        replacement_parts, index = replacement_fields(donor_dir, replacements, start_index=index)
        fields.extend(replacement_parts)
    fields.append(f"tokenizer={tokenizer_dir}")
    return "mixed-aqlm:" + ";".join(fields)


def bpw(total_bytes: int, params: int) -> float:
    return total_bytes * 8.0 / params


def module_rows(keys: set[ModuleKey], scores: dict[ModuleKey, float]) -> list[dict[str, Any]]:
    return [
        {"layer": layer, "module": module, "score": scores[(layer, module)]}
        for layer, module in sorted(keys, key=lambda key: (-scores[key], key[0], key[1]))
    ]


def select_two_to_four(
    *,
    scores: dict[ModuleKey, float],
    base_total: int,
    base2_bytes: dict[ModuleKey, int],
    donor4_bytes: dict[ModuleKey, int],
    target_bytes: int,
) -> tuple[set[ModuleKey], int]:
    selected: set[ModuleKey] = set()
    total = base_total
    for key in sorted(scores, key=lambda key: (-scores[key], key[0], key[1])):
        delta = donor4_bytes[key] - base2_bytes[key]
        if delta <= 0 or total + delta > target_bytes:
            continue
        selected.add(key)
        total += delta
    return selected, total


def select_trit(
    *,
    scores: dict[ModuleKey, float],
    base_total: int,
    base1_bytes: dict[ModuleKey, int],
    base2_bytes: dict[ModuleKey, int],
    donor4_bytes: dict[ModuleKey, int],
    target_bytes: int,
    high_count: int,
) -> tuple[set[ModuleKey], set[ModuleKey], int]:
    ordered_high = sorted(scores, key=lambda key: (-scores[key], key[0], key[1]))
    if high_count <= 0 or high_count >= len(ordered_high):
        raise ValueError(f"trit-high-count must be in [1, {len(ordered_high) - 1}]")
    high = set(ordered_high[:high_count])
    total = base_total + sum(donor4_bytes[key] - base2_bytes[key] for key in high)

    low: set[ModuleKey] = set()
    for key in sorted(scores, key=lambda key: (scores[key], key[0], key[1])):
        if total <= target_bytes:
            break
        if key in high:
            continue
        delta = base1_bytes[key] - base2_bytes[key]
        if delta >= 0:
            continue
        low.add(key)
        total += delta

    if total > target_bytes:
        raise ValueError("The available 1-bit downgrades cannot satisfy the ternary target budget")

    # Restore the least-low-priority downgraded modules when their cost fits.
    for key in sorted(low, key=lambda key: (-scores[key], key[0], key[1])):
        restore_cost = base2_bytes[key] - base1_bytes[key]
        if total + restore_cost <= target_bytes:
            low.remove(key)
            total += restore_cost
    return high, low, total


def main() -> None:
    args = parse_args()
    tokenizer_dir = args.tokenizer_dir or args.base2_dir
    scores = load_scores(args.score_allocation)
    params = infer_params(args.base2_dir)
    base_total = local_weight_bytes(args.base2_dir)
    base1_bytes = safetensors_layer_module_bytes(args.base1_dir)
    base2_bytes = safetensors_layer_module_bytes(args.base2_dir)
    donor4_bytes = safetensors_layer_module_bytes(args.donor4_dir)
    validate_module_maps(scores, base1_bytes, base2_bytes, donor4_bytes)

    two_target_bytes = int(args.two_to_four_target_bpw * params / 8.0)
    promoted, two_total = select_two_to_four(
        scores=scores,
        base_total=base_total,
        base2_bytes=base2_bytes,
        donor4_bytes=donor4_bytes,
        target_bytes=two_target_bytes,
    )
    trit_target_bytes = int(args.trit_target_bpw * params / 8.0)
    trit_high, trit_low, trit_total = select_trit(
        scores=scores,
        base_total=base_total,
        base1_bytes=base1_bytes,
        base2_bytes=base2_bytes,
        donor4_bytes=donor4_bytes,
        target_bytes=trit_target_bytes,
        high_count=args.trit_high_count,
    )

    runs = [
        {
            "name": "selector-2to4",
            "target_bpw": args.two_to_four_target_bpw,
            "bpw": bpw(two_total, params),
            "checkpoint_bytes": two_total,
            "promoted_to_4bit": module_rows(promoted, scores),
            "demoted_to_1bit": [],
            "model": build_model_spec(
                base_dir=args.base2_dir,
                tokenizer_dir=tokenizer_dir,
                donor_groups=[(args.donor4_dir, promoted)],
            ),
        },
        {
            "name": f"selector-trit-top{args.trit_high_count}",
            "target_bpw": args.trit_target_bpw,
            "bpw": bpw(trit_total, params),
            "checkpoint_bytes": trit_total,
            "promoted_to_4bit": module_rows(trit_high, scores),
            "demoted_to_1bit": module_rows(trit_low, scores),
            "model": build_model_spec(
                base_dir=args.base2_dir,
                tokenizer_dir=tokenizer_dir,
                donor_groups=[(args.donor4_dir, trit_high), (args.base1_dir, trit_low)],
            ),
        },
    ]

    plan = {
        "policy": "csq_selector_raw_score_multibit_v1",
        "score_allocation": args.score_allocation,
        "score_target_bpw": json.loads(Path(args.score_allocation).read_text(encoding="utf-8")).get(
            "target_bpw"
        ),
        "base1_dir": args.base1_dir,
        "base2_dir": args.base2_dir,
        "donor4_dir": args.donor4_dir,
        "tokenizer_dir": tokenizer_dir,
        "params": params,
        "base2_checkpoint_bytes": base_total,
        "base2_bpw": bpw(base_total, params),
        "trit_high_count": args.trit_high_count,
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
        "# Generated by analyse/sensitivity_selector/select_aqlm_multibit.py",
        "# Policy: raw CSQ selector score; actual checkpoint bytes enforce each budget.",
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
            f"{run['name']}: target={run['target_bpw']:.4f} actual={run['bpw']:.4f} "
            f"promoted4={len(run['promoted_to_4bit'])} demoted1={len(run['demoted_to_1bit'])}"
        )
    print(f"Wrote multibit plan: {output_plan}")
    print(f"Wrote eval profile: {output_profile}")


if __name__ == "__main__":
    main()
