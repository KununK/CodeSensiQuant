from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyse.sensitivity_selector.select_aqlm_mixed import (
    ALL_LINEAR,
    MLP,
    O,
    V,
    V_O,
    Candidate,
    Replacement,
    build_model_spec,
    estimate_candidate_bytes,
    infer_params,
    local_weight_bytes,
    module_list_text,
    quote_bash,
    safetensors_layer_bytes,
    safetensors_layer_module_bytes,
)


@dataclass(frozen=True)
class ModuleUnit:
    layer: int
    module: str
    delta_bytes: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate simple non-oracle baseline selectors for mixed-AQLM comparison."
    )
    parser.add_argument("--base-dir", required=True, help="AQLM 1bit HF checkpoint.")
    parser.add_argument("--donor-dir", required=True, help="AQLM 2bit HF checkpoint.")
    parser.add_argument("--tokenizer-dir", default="", help="Tokenizer path; defaults to base-dir.")
    parser.add_argument(
        "--target-bpw",
        action="append",
        type=float,
        default=[],
        help="Target effective BPW. Repeat to generate multiple budgets.",
    )
    parser.add_argument(
        "--target-plan",
        default="",
        help="Optional selector plan JSON whose physical target BPWs should be reused.",
    )
    parser.add_argument("--profile-name", required=True)
    parser.add_argument("--run-prefix", required=True)
    parser.add_argument("--output-profile", required=True)
    parser.add_argument("--output-plan", required=True)
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Backward-compatible single random seed. Prefer --random-seed for multi-seed runs.",
    )
    parser.add_argument(
        "--random-seed",
        action="append",
        type=int,
        default=[],
        help="Random seed for random_modules. Repeat for multiple random controls.",
    )
    parser.add_argument(
        "--random-trial-labels", action="store_true",
        help="Number random controls by trial (0, 1, ...), retaining the actual seed in each name and plan.",
    )
    parser.add_argument("--experiment-tag", default="", help="Recorded batch identity; does not change the RNG.")
    parser.add_argument("--target-decimals", type=int, choices=(2, 4), default=4,
                        help="Target precision in run names; does not round the allocation budget.")
    parser.add_argument(
        "--strategy",
        action="append",
        choices=(
            "contiguous_from_tail",
            "uniform_window",
            "module_naive_mlp_first",
            "random_modules",
        ),
        default=[],
        help="Baseline strategy. Repeat to select multiple strategies. Defaults to all.",
    )
    return parser.parse_args()


def layer_list_text(layers: tuple[int, ...]) -> str:
    if not layers:
        return ""
    ranges: list[str] = []
    start = prev = layers[0]
    for layer in layers[1:]:
        if layer == prev + 1:
            prev = layer
            continue
        ranges.append(f"{start}-{prev}" if start != prev else str(start))
        start = prev = layer
    ranges.append(f"{start}-{prev}" if start != prev else str(start))
    return ",".join(ranges)


def module_priority_rank(strategy: str, module: str) -> int:
    if strategy == "module_naive_mlp_first":
        order = MLP + V_O + ("self_attn.q_proj", "self_attn.k_proj")
    else:
        order = ALL_LINEAR
    return order.index(module)


def center_out_layers(num_layers: int) -> list[int]:
    center = (num_layers - 1) / 2
    return sorted(range(num_layers), key=lambda layer: (abs(layer - center), layer))


def selected_keys_to_replacements(selected: set[tuple[int, str]]) -> tuple[Replacement, ...]:
    by_layer: dict[int, set[str]] = {}
    for layer, module in selected:
        by_layer.setdefault(layer, set()).add(module)

    replacements: list[Replacement] = []
    full_layers = tuple(sorted(layer for layer, modules in by_layer.items() if modules == set(ALL_LINEAR)))
    if full_layers:
        replacements.append(Replacement(full_layers))

    grouped: dict[tuple[str, ...], list[int]] = {}
    for layer, modules in by_layer.items():
        if modules == set(ALL_LINEAR):
            continue
        module_tuple = tuple(module for module in ALL_LINEAR if module in modules)
        if module_tuple:
            grouped.setdefault(module_tuple, []).append(layer)

    for modules, layers in sorted(grouped.items(), key=lambda item: module_list_text(item[0])):
        replacements.append(Replacement(tuple(sorted(layers)), modules))
    return tuple(replacements)


def greedy_select(units: list[ModuleUnit], budget_bytes: int) -> set[tuple[int, str]]:
    selected: set[tuple[int, str]] = set()
    used = 0
    for unit in units:
        if unit.delta_bytes <= 0:
            continue
        if used + unit.delta_bytes > budget_bytes:
            continue
        selected.add((unit.layer, unit.module))
        used += unit.delta_bytes
    return selected


def random_modules_candidate(
    *,
    target_bpw: float,
    target_budget: int,
    units: list[ModuleUnit],
    seed: int,
) -> Candidate:
    rng = random.Random(f"{seed}:{target_bpw:.6f}")
    shuffled = list(units)
    rng.shuffle(shuffled)
    selected = greedy_select(shuffled, target_budget)
    return Candidate(
        name=f"baseline-random-modules-seed{seed}",
        family="baseline-random",
        description=f"Randomly restore layer/module units under target BPW {target_bpw:.4f}.",
        expected_wt=0.0,
        replacements=selected_keys_to_replacements(selected),
    )


def resolve_target_bpws(args: argparse.Namespace) -> list[float]:
    targets = list(args.target_bpw)
    if args.target_plan:
        plan = json.loads(Path(args.target_plan).read_text(encoding="utf-8"))
        targets.extend(float(value) for value in plan.get("targets", []))
    targets = sorted(set(targets))
    if not targets:
        raise ValueError("Provide at least one --target-bpw or --target-plan")
    return targets


def contiguous_from_tail_candidate(
    *,
    target_bpw: float,
    target_budget: int,
    layer_deltas: dict[int, int],
    num_layers: int,
) -> Candidate:
    selected: list[int] = []
    used = 0
    for layer in range(num_layers - 1, -1, -1):
        delta = layer_deltas[layer]
        if delta <= 0:
            continue
        if used + delta > target_budget:
            break
        selected.append(layer)
        used += delta

    layers = tuple(sorted(selected))
    return Candidate(
        name=f"baseline-contiguous-from-tail-l{layer_list_text(layers)}",
        family="baseline-contiguous-from-tail",
        description=(
            f"Restore full layers from the tail backward under target BPW {target_bpw:.4f}."
        ),
        expected_wt=0.0,
        replacements=(Replacement(layers),) if layers else (),
    )


def uniform_window_candidate(
    *,
    target_bpw: float,
    target_budget: int,
    layer_deltas: dict[int, int],
    num_layers: int,
) -> Candidate:
    best_layers: tuple[int, ...] = ()
    best_delta = -1
    center = (num_layers - 1) / 2
    best_center_distance = float("inf")
    for start in range(num_layers):
        total = 0
        for end in range(start, num_layers):
            total += layer_deltas[end]
            if total > target_budget:
                break
            layers = tuple(range(start, end + 1))
            center_distance = abs(((start + end) / 2) - center)
            if (
                len(layers) > len(best_layers)
                or (len(layers) == len(best_layers) and total > best_delta)
                or (
                    len(layers) == len(best_layers)
                    and total == best_delta
                    and center_distance < best_center_distance
                )
            ):
                best_layers = layers
                best_delta = total
                best_center_distance = center_distance

    return Candidate(
        name=f"baseline-uniform-window-l{layer_list_text(best_layers)}",
        family="baseline-uniform-window",
        description=(
            f"Restore the largest center-preferred contiguous full-layer window under target BPW {target_bpw:.4f}."
        ),
        expected_wt=0.0,
        replacements=(Replacement(best_layers),) if best_layers else (),
    )


def module_prior_candidate(
    *,
    strategy: str,
    target_bpw: float,
    target_budget: int,
    units: list[ModuleUnit],
    num_layers: int,
) -> Candidate:
    center_order = {layer: rank for rank, layer in enumerate(center_out_layers(num_layers))}
    ordered = sorted(
        units,
        key=lambda unit: (
            module_priority_rank(strategy, unit.module),
            center_order[unit.layer],
            unit.layer,
        ),
    )
    selected = greedy_select(ordered, target_budget)
    name = "baseline-module-naive-mlp-first"
    family = "baseline-module-naive"
    description = "Restore modules using fixed MLP-first priority under the target BPW."
    return Candidate(
        name=name,
        family=family,
        description=f"{description} Target BPW {target_bpw:.4f}.",
        expected_wt=0.0,
        replacements=selected_keys_to_replacements(selected),
    )


def evaluate_candidate(
    *,
    candidate: Candidate,
    target_bpw: float,
    base_dir: str,
    donor_dir: str,
    tokenizer_dir: str,
    params: int,
    base_total: int,
    base_layer_bytes: dict[int, int],
    donor_layer_bytes: dict[int, int],
    base_module_bytes: dict[tuple[int, str], int],
    donor_module_bytes: dict[tuple[int, str], int],
) -> dict[str, Any]:
    checkpoint_bytes = estimate_candidate_bytes(
        candidate,
        base_total,
        base_layer_bytes,
        donor_layer_bytes,
        base_module_bytes,
        donor_module_bytes,
    )
    return {
        "name": candidate.name,
        "family": candidate.family,
        "description": candidate.description,
        "target_bpw": target_bpw,
        "checkpoint_bytes": checkpoint_bytes,
        "checkpoint_gib": checkpoint_bytes / 1024**3,
        "bpw": checkpoint_bytes * 8 / params,
        "replacements": [
            {
                "layers": list(replacement.layers),
                "modules": list(replacement.modules),
            }
            for replacement in candidate.replacements
        ],
        "model": build_model_spec(candidate, base_dir, donor_dir, tokenizer_dir),
    }


def make_baseline_items(args: argparse.Namespace) -> dict[str, Any]:
    tokenizer_dir = args.tokenizer_dir or args.base_dir
    strategies = args.strategy or [
        "contiguous_from_tail",
        "uniform_window",
        "module_naive_mlp_first",
        "random_modules",
    ]
    random_seeds = sorted(set(args.random_seed or ([args.seed] if args.seed != 0 else [0, 1, 2])))

    base_total = local_weight_bytes(args.base_dir)
    params = infer_params(args.base_dir)
    base_layer_bytes = safetensors_layer_bytes(args.base_dir)
    donor_layer_bytes = safetensors_layer_bytes(args.donor_dir)
    base_module_bytes = safetensors_layer_module_bytes(args.base_dir)
    donor_module_bytes = safetensors_layer_module_bytes(args.donor_dir)
    num_layers = len(base_layer_bytes)

    units = [
        ModuleUnit(layer, module, donor_module_bytes[(layer, module)] - base_module_bytes[(layer, module)])
        for layer in range(num_layers)
        for module in ALL_LINEAR
    ]
    layer_deltas = {
        layer: donor_layer_bytes[layer] - base_layer_bytes[layer]
        for layer in range(num_layers)
    }

    targets = resolve_target_bpws(args)
    digits = getattr(args, "target_decimals", 4)
    if len({f"{target:.{digits}f}" for target in targets}) != len(targets):
        raise ValueError("Targets collide at the requested run-name precision")
    selected: list[dict[str, Any]] = []
    for target_bpw in targets:
        target_bytes = int(target_bpw * params / 8)
        target_budget = max(target_bytes - base_total, 0)
        for strategy in strategies:
            if strategy == "random_modules":
                for trial, random_seed in enumerate(random_seeds):
                    candidate = random_modules_candidate(
                        target_bpw=target_bpw,
                        target_budget=target_budget,
                        units=units,
                        seed=random_seed,
                    )
                    if getattr(args, "random_trial_labels", False):
                        candidate = Candidate(
                            name=f"baseline-random-modules-trial{trial}-seed{random_seed}",
                            family=candidate.family, description=candidate.description,
                            expected_wt=candidate.expected_wt, replacements=candidate.replacements,
                        )
                    item = evaluate_candidate(
                        candidate=candidate,
                        target_bpw=target_bpw,
                        base_dir=args.base_dir,
                        donor_dir=args.donor_dir,
                        tokenizer_dir=tokenizer_dir,
                        params=params,
                        base_total=base_total,
                        base_layer_bytes=base_layer_bytes,
                        donor_layer_bytes=donor_layer_bytes,
                        base_module_bytes=base_module_bytes,
                        donor_module_bytes=donor_module_bytes,
                    )
                    item.update(random_trial=trial, random_seed=random_seed,
                                rng_seed=f"{random_seed}:{target_bpw:.6f}")
                    selected.append(item)
                continue
            elif strategy == "contiguous_from_tail":
                candidate = contiguous_from_tail_candidate(
                    target_bpw=target_bpw,
                    target_budget=target_budget,
                    layer_deltas=layer_deltas,
                    num_layers=num_layers,
                )
            elif strategy == "uniform_window":
                candidate = uniform_window_candidate(
                    target_bpw=target_bpw,
                    target_budget=target_budget,
                    layer_deltas=layer_deltas,
                    num_layers=num_layers,
                )
            elif strategy == "module_naive_mlp_first":
                candidate = module_prior_candidate(
                    strategy=strategy,
                    target_bpw=target_bpw,
                    target_budget=target_budget,
                    units=units,
                    num_layers=num_layers,
                )
            else:
                raise ValueError(f"Unsupported baseline strategy: {strategy}")
            selected.append(
                evaluate_candidate(
                    candidate=candidate,
                    target_bpw=target_bpw,
                    base_dir=args.base_dir,
                    donor_dir=args.donor_dir,
                    tokenizer_dir=tokenizer_dir,
                    params=params,
                    base_total=base_total,
                    base_layer_bytes=base_layer_bytes,
                    donor_layer_bytes=donor_layer_bytes,
                    base_module_bytes=base_module_bytes,
                    donor_module_bytes=donor_module_bytes,
                )
            )

    return {
        "policy": "baseline_selectors_v1",
        "base_dir": args.base_dir,
        "donor_dir": args.donor_dir,
        "tokenizer_dir": tokenizer_dir,
        "params": params,
        "targets": targets,
        "strategies": strategies,
        "random_seeds": random_seeds,
        "random_trial_labels": getattr(args, "random_trial_labels", False),
        "experiment_tag": getattr(args, "experiment_tag", ""),
        "target_decimals": digits,
        "selected": selected,
    }


def write_profile(plan: dict[str, Any], args: argparse.Namespace) -> None:
    digits = plan.get("target_decimals", 4)
    lines = [
        "#!/usr/bin/env bash",
        "",
        f"PROFILE_NAME={quote_bash(args.profile_name)}",
        "",
        "# Generated by analyse/sensitivity_selector/select_aqlm_baselines.py",
        "# Policy: baseline_selectors_v1",
        f"# Plan: {args.output_plan}",
        "# Format:",
        "#   run_name|model|dtype|quantization",
        "RUN_SPECS=(",
    ]

    used_names: dict[str, int] = {}
    if plan.get("experiment_tag"):
        lines.insert(-1, f"# Experiment batch: {plan['experiment_tag']}")
    if plan.get("random_trial_labels"):
        lines.insert(-1, "# Trial numbers are display indices, not RNG seeds; actual seeds are retained in run names.")
    for item in plan["selected"]:
        count = used_names.get(item["name"], 0)
        used_names[item["name"]] = count + 1
        suffix = item["name"] if count == 0 else f"{item['name']}-dup{count + 1}"
        run_name = f"{args.run_prefix}-target{item['target_bpw']:.{digits}f}-{suffix}"
        lines.append("  " + quote_bash(f"{run_name}|{item['model']}|auto|none"))
        if "random_seed" in item:
            lines.append(f"  # random_trial={item['random_trial']} actual_seed={item['random_seed']} "
                         f"rng_seed={item['rng_seed']}")
        if digits == 2:
            lines.append(f"  # target_bpw={item['target_bpw']:.2f} estimated_bpw={item['bpw']:.6f} family={item['family']}")
        else:
            lines.append(
                f"  # selected_bpw={item['bpw']:.4f} "
                f"family={item['family']} description={item['description']}"
            )
    lines.append(")")
    lines.append("")

    output_profile = Path(args.output_profile)
    output_profile.parent.mkdir(parents=True, exist_ok=True)
    output_profile.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    plan = make_baseline_items(args)

    output_plan = Path(args.output_plan)
    output_plan.parent.mkdir(parents=True, exist_ok=True)
    output_plan.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    write_profile(plan, args)

    for item in plan["selected"]:
        print(
            f"target={item['target_bpw']:.{plan['target_decimals']}f} {item['name']} "
            f"estimated_bpw={item['bpw']:.6f} family={item['family']}"
        )
    print(f"Wrote baseline selector plan: {output_plan}")
    print(f"Wrote eval profile: {args.output_profile}")


if __name__ == "__main__":
    main()
