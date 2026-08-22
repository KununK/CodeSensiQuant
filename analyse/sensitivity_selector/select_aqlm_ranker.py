from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyse.sensitivity_selector.select_aqlm_mixed import (
    ALL_LINEAR,
    MLP_V,
    O,
    V,
    Candidate,
    Replacement,
    build_model_spec,
    estimate_candidate_bytes,
    infer_params,
    layer_list_text,
    local_weight_bytes,
    module_list_text,
    quote_bash,
    safetensors_layer_bytes,
    safetensors_layer_module_bytes,
)


@dataclass(frozen=True)
class RankUnit:
    kind: str
    layer: int
    modules: tuple[str, ...]
    group: str
    priority: int
    min_target_bpw: float = 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate continuous-budget code-sensitive mixed-AQLM allocations from a "
            "deterministic priority ranker."
        )
    )
    parser.add_argument("--base-dir", required=True, help="AQLM 1bit HF checkpoint.")
    parser.add_argument("--donor-dir", required=True, help="AQLM 2bit HF checkpoint.")
    parser.add_argument("--tokenizer-dir", default="", help="Tokenizer path; defaults to base-dir.")
    parser.add_argument(
        "--target-bpw",
        action="append",
        type=float,
        required=True,
        help="Target effective BPW. Repeat to generate multiple continuous-budget runs.",
    )
    parser.add_argument("--profile-name", required=True)
    parser.add_argument("--run-prefix", required=True)
    parser.add_argument("--output-profile", required=True)
    parser.add_argument("--output-plan", required=True)
    parser.add_argument(
        "--policy",
        default="code_sensitive_priority_ranker_v1",
        choices=("code_sensitive_priority_ranker_v1",),
    )
    parser.add_argument(
        "--allow-overshoot",
        type=float,
        default=0.0,
        help="Optional BPW overshoot tolerance when accepting the next priority unit.",
    )
    return parser.parse_args()


def layer_range(start: int, end: int) -> tuple[int, ...]:
    if end < start:
        raise ValueError(f"Invalid layer range: {start}-{end}")
    return tuple(range(start, end + 1))


def add_module_units(
    units: list[RankUnit],
    *,
    layers: tuple[int, ...],
    modules: tuple[str, ...],
    group: str,
    priority_start: int,
    min_target_bpw: float = 0.0,
) -> int:
    priority = priority_start
    for layer in layers:
        for module in modules:
            units.append(
                RankUnit(
                    kind="module",
                    layer=layer,
                    modules=(module,),
                    group=group,
                    priority=priority,
                    min_target_bpw=min_target_bpw,
                )
            )
            priority += 1
    return priority


def add_full_layer_units(
    units: list[RankUnit],
    *,
    layers: tuple[int, ...],
    group: str,
    priority_start: int,
    min_target_bpw: float = 0.0,
) -> int:
    priority = priority_start
    for layer in layers:
        units.append(
            RankUnit(
                kind="full_layer",
                layer=layer,
                modules=(),
                group=group,
                priority=priority,
                min_target_bpw=min_target_bpw,
            )
        )
        priority += 1
    return priority


def priority_units_v1() -> list[RankUnit]:
    units: list[RankUnit] = []
    priority = 0

    # Near-1bit anchor: a small middle-band v_proj restore gives the best gain at BPW ~= 2.60.
    priority = add_module_units(
        units,
        layers=layer_range(24, 32),
        modules=V,
        group="near1bit_mid_v_l24_l32",
        priority_start=priority,
    )
    priority = add_module_units(
        units,
        layers=layer_range(20, 23) + layer_range(33, 40),
        modules=V,
        group="near1bit_expand_v_l20_l40",
        priority_start=priority,
    )
    priority = add_module_units(
        units,
        layers=layer_range(16, 19) + layer_range(41, 44),
        modules=V,
        group="near1bit_expand_v_l16_l44",
        priority_start=priority,
    )

    # Mid-BPW anchor: core layers need all linear modules.
    priority = add_module_units(
        units,
        layers=layer_range(20, 40),
        modules=ALL_LINEAR,
        group="mid_core_l20_l40_all_linear",
        priority_start=priority,
    )
    priority = add_module_units(
        units,
        layers=layer_range(16, 19) + layer_range(41, 44),
        modules=MLP_V,
        group="mid_edge_l16_l19_l41_l44_mlp_v",
        priority_start=priority,
    )

    # High-mid anchor: broader edge MLP+V restores.
    priority = add_module_units(
        units,
        layers=layer_range(13, 15) + layer_range(45, 47),
        modules=MLP_V,
        group="highmid_edge_l13_l15_l45_l47_mlp_v",
        priority_start=priority,
        min_target_bpw=3.20,
    )

    # Near-2bit anchor: full layers L10-L47 plus early V/O.
    priority = add_full_layer_units(
        units,
        layers=layer_range(10, 47),
        group="near2bit_full_l10_l47",
        priority_start=priority,
        min_target_bpw=3.34,
    )
    priority = add_module_units(
        units,
        layers=layer_range(0, 9),
        modules=O + V,
        group="near2bit_early_l0_l9_o_v",
        priority_start=priority,
        min_target_bpw=3.45,
    )
    priority = add_full_layer_units(
        units,
        layers=tuple(range(9, -1, -1)),
        group="near2bit_expand_full_l9_l0",
        priority_start=priority,
        min_target_bpw=3.50,
    )
    return units


def selected_to_replacements(
    *,
    full_layers: set[int],
    selected_modules: set[tuple[int, str]],
) -> tuple[Replacement, ...]:
    replacements: list[Replacement] = []
    if selected_modules:
        grouped: dict[tuple[str, ...], list[int]] = {}
        by_layer: dict[int, set[str]] = {}
        for layer, module in selected_modules:
            if layer in full_layers:
                continue
            by_layer.setdefault(layer, set()).add(module)
        for layer, modules in by_layer.items():
            ordered_modules = tuple(module for module in ALL_LINEAR if module in modules)
            if ordered_modules:
                grouped.setdefault(ordered_modules, []).append(layer)
        for modules, layers in sorted(grouped.items(), key=lambda item: module_list_text(item[0])):
            replacements.append(Replacement(tuple(sorted(layers)), modules))

    if full_layers:
        replacements.append(Replacement(tuple(sorted(full_layers))))

    return tuple(replacements)


def current_candidate(
    *,
    name: str,
    description: str,
    selected_units: list[dict[str, Any]],
    full_layers: set[int],
    selected_modules: set[tuple[int, str]],
) -> Candidate:
    return Candidate(
        name=name,
        family="ranker",
        description=description,
        expected_wt=0.0,
        replacements=selected_to_replacements(
            full_layers=full_layers,
            selected_modules=selected_modules,
        ),
    )


def next_unit_delta_bytes(
    unit: RankUnit,
    *,
    full_layers: set[int],
    selected_modules: set[tuple[int, str]],
    base_layer_bytes: dict[int, int],
    donor_layer_bytes: dict[int, int],
    base_module_bytes: dict[tuple[int, str], int],
    donor_module_bytes: dict[tuple[int, str], int],
) -> int:
    if unit.kind == "module":
        key = (unit.layer, unit.modules[0])
        if unit.layer in full_layers or key in selected_modules:
            return 0
        return donor_module_bytes[key] - base_module_bytes[key]

    if unit.layer in full_layers:
        return 0

    current = base_layer_bytes[unit.layer]
    for module in ALL_LINEAR:
        key = (unit.layer, module)
        if key in selected_modules:
            current += donor_module_bytes[key] - base_module_bytes[key]
    return donor_layer_bytes[unit.layer] - current


def apply_unit(
    unit: RankUnit,
    *,
    full_layers: set[int],
    selected_modules: set[tuple[int, str]],
) -> None:
    if unit.kind == "module":
        if unit.layer not in full_layers:
            selected_modules.add((unit.layer, unit.modules[0]))
        return
    full_layers.add(unit.layer)
    for module in ALL_LINEAR:
        selected_modules.discard((unit.layer, module))


def select_for_target(
    *,
    target_bpw: float,
    units: list[RankUnit],
    base_total: int,
    params: int,
    base_layer_bytes: dict[int, int],
    donor_layer_bytes: dict[int, int],
    base_module_bytes: dict[tuple[int, str], int],
    donor_module_bytes: dict[tuple[int, str], int],
    overshoot_bpw: float,
) -> dict[str, Any]:
    full_layers: set[int] = set()
    selected_modules: set[tuple[int, str]] = set()
    selected_units: list[dict[str, Any]] = []
    current_bytes = base_total
    target_bytes = int(target_bpw * params / 8)
    max_bytes = int((target_bpw + overshoot_bpw) * params / 8)

    for unit in sorted(units, key=lambda item: item.priority):
        if target_bpw + 1e-9 < unit.min_target_bpw:
            continue
        delta = next_unit_delta_bytes(
            unit,
            full_layers=full_layers,
            selected_modules=selected_modules,
            base_layer_bytes=base_layer_bytes,
            donor_layer_bytes=donor_layer_bytes,
            base_module_bytes=base_module_bytes,
            donor_module_bytes=donor_module_bytes,
        )
        if delta <= 0:
            continue
        if current_bytes + delta > max_bytes:
            continue
        apply_unit(unit, full_layers=full_layers, selected_modules=selected_modules)
        current_bytes += delta
        selected_units.append(
            {
                "kind": unit.kind,
                "layer": unit.layer,
                "modules": list(unit.modules),
                "group": unit.group,
                "priority": unit.priority,
                "min_target_bpw": unit.min_target_bpw,
                "delta_bytes": delta,
                "bpw_after": current_bytes * 8 / params,
            }
        )
        if current_bytes >= target_bytes:
            break

    name = f"ranker-bpw{target_bpw:.4f}"
    candidate = current_candidate(
        name=name,
        description=f"Continuous priority-ranker allocation for target BPW {target_bpw:.4f}.",
        selected_units=selected_units,
        full_layers=full_layers,
        selected_modules=selected_modules,
    )
    return {
        "target_bpw": target_bpw,
        "candidate": candidate,
        "selected_units": selected_units,
        "full_layers": sorted(full_layers),
        "selected_modules": [
            {"layer": layer, "module": module} for layer, module in sorted(selected_modules)
        ],
    }


def main() -> None:
    args = parse_args()
    tokenizer_dir = args.tokenizer_dir or args.base_dir

    base_total = local_weight_bytes(args.base_dir)
    params = infer_params(args.base_dir)
    base_layer_bytes = safetensors_layer_bytes(args.base_dir)
    donor_layer_bytes = safetensors_layer_bytes(args.donor_dir)
    base_module_bytes = safetensors_layer_module_bytes(args.base_dir)
    donor_module_bytes = safetensors_layer_module_bytes(args.donor_dir)
    units = priority_units_v1()

    selected: list[dict[str, Any]] = []
    for target_bpw in sorted(set(args.target_bpw)):
        item = select_for_target(
            target_bpw=target_bpw,
            units=units,
            base_total=base_total,
            params=params,
            base_layer_bytes=base_layer_bytes,
            donor_layer_bytes=donor_layer_bytes,
            base_module_bytes=base_module_bytes,
            donor_module_bytes=donor_module_bytes,
            overshoot_bpw=args.allow_overshoot,
        )
        candidate = item["candidate"]
        checkpoint_bytes = estimate_candidate_bytes(
            candidate,
            base_total,
            base_layer_bytes,
            donor_layer_bytes,
            base_module_bytes,
            donor_module_bytes,
        )
        item.update(
            {
                "name": candidate.name,
                "family": candidate.family,
                "description": candidate.description,
                "checkpoint_bytes": checkpoint_bytes,
                "checkpoint_gib": checkpoint_bytes / 1024**3,
                "bpw": checkpoint_bytes * 8 / params,
                "replacements": [
                    {"layers": list(replacement.layers), "modules": list(replacement.modules)}
                    for replacement in candidate.replacements
                ],
                "model": build_model_spec(candidate, args.base_dir, args.donor_dir, tokenizer_dir),
            }
        )
        del item["candidate"]
        selected.append(item)

    output_plan = {
        "policy": args.policy,
        "base_dir": args.base_dir,
        "donor_dir": args.donor_dir,
        "tokenizer_dir": tokenizer_dir,
        "params": params,
        "targets": sorted(set(args.target_bpw)),
        "priority_units": [
            {
                "kind": unit.kind,
                "layer": unit.layer,
                "modules": list(unit.modules),
                "group": unit.group,
                "priority": unit.priority,
                "min_target_bpw": unit.min_target_bpw,
            }
            for unit in units
        ],
        "selected": selected,
    }

    output_plan_path = Path(args.output_plan)
    output_plan_path.parent.mkdir(parents=True, exist_ok=True)
    output_plan_path.write_text(
        json.dumps(output_plan, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    lines = [
        "#!/usr/bin/env bash",
        "",
        f"PROFILE_NAME={quote_bash(args.profile_name)}",
        "",
        "# Generated by analyse/sensitivity_selector/select_aqlm_ranker.py",
        f"# Policy: {args.policy}",
        f"# Plan: {args.output_plan}",
        "# Format:",
        "#   run_name|model|dtype|quantization",
        "RUN_SPECS=(",
    ]
    for item in selected:
        run_name = f"{args.run_prefix}-target{item['target_bpw']:.4f}-{item['name']}"
        lines.append("  " + quote_bash(f"{run_name}|{item['model']}|auto|none"))
        lines.append(
            f"  # selected_bpw={item['bpw']:.4f} selected_units={len(item['selected_units'])} "
            f"description={item['description']}"
        )
    lines.append(")")
    lines.append("")

    output_profile_path = Path(args.output_profile)
    output_profile_path.parent.mkdir(parents=True, exist_ok=True)
    output_profile_path.write_text("\n".join(lines), encoding="utf-8")

    for item in selected:
        print(
            f"target={item['target_bpw']:.4f} -> bpw={item['bpw']:.4f} "
            f"units={len(item['selected_units'])}"
        )
    print(f"Wrote ranker plan: {output_plan_path}")
    print(f"Wrote eval profile: {output_profile_path}")


if __name__ == "__main__":
    main()
