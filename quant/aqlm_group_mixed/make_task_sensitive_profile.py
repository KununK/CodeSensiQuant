from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


ALL_LINEAR_MODULES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
EDGE_MODULES = (
    "self_attn.v_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate an MBPP+ exploration profile for strong AQLM windows, "
            "core group pruning, and task-sensitive coarse group/module candidates."
        )
    )
    parser.add_argument("--scores", required=True, help="AQLM group score JSON.")
    parser.add_argument("--plan-dir", required=True, help="Directory for generated plan JSONs.")
    parser.add_argument("--output", required=True, help="Output eval profile.")
    parser.add_argument("--profile-name", default="qwen25_coder_14b_instruct_aqlm_task_sensitive")
    parser.add_argument(
        "--run-prefix",
        default="qwen25-coder-14b-instruct-aqlm-task-sensitive",
    )
    parser.add_argument(
        "--base-dir",
        default="quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-1bit-1x8-magicoder-hf",
    )
    parser.add_argument(
        "--donor-dir",
        default="quant/outputs/aqlm/qwen-qwen2.5-coder-14b-instruct-aqlm-2bit-1x16-magicoder-hf",
    )
    parser.add_argument("--tokenizer-dir", default="", help="Defaults to --base-dir.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--core-fractions",
        default="0.85,0.95",
        help="Comma-separated fractions for core-only group pruning.",
    )
    parser.add_argument(
        "--strong-windows",
        default="12-44,14-46,16-47,12-47",
        help="Comma-separated layer windows for mixed-aqlm strong-window sanity checks.",
    )
    return parser.parse_args()


def load_scores(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        scores = json.load(f)
    if not isinstance(scores, dict) or not isinstance(scores.get("entries"), list):
        raise ValueError(f"Invalid score JSON: {path}")
    return scores


def quote_bash(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def entry_key(entry: dict[str, Any]) -> tuple[int, str]:
    return int(entry["layer"]), str(entry["module"])


def is_core_entry(entry: dict[str, Any]) -> bool:
    layer, module = entry_key(entry)
    return 20 <= layer <= 40 and module in ALL_LINEAR_MODULES


def is_edge_entry(entry: dict[str, Any]) -> bool:
    layer, module = entry_key(entry)
    return (16 <= layer <= 19 or 41 <= layer <= 44) and module in EDGE_MODULES


def groups_for_entry(entry: dict[str, Any]) -> list[dict[str, Any]]:
    groups = entry.get("groups")
    if not isinstance(groups, list):
        raise ValueError(f"Score entry is missing groups: {entry}")
    return groups


def selected_entry(entry: dict[str, Any], groups: list[int], score_sum: float | None = None) -> dict[str, Any] | None:
    groups = sorted(set(int(group) for group in groups))
    if not groups:
        return None
    result = {
        "layer": int(entry["layer"]),
        "module": str(entry["module"]),
        "group_size": int(entry["group_size"]),
        "groups": groups,
        "selected_group_count": len(groups),
    }
    if score_sum is not None:
        result["score_sum"] = score_sum
    return result


def full_entry(entry: dict[str, Any]) -> dict[str, Any]:
    groups = groups_for_entry(entry)
    return selected_entry(
        entry,
        [int(group["group"]) for group in groups],
        sum(float(group["score"]) for group in groups),
    )


def partial_entry(
    entry: dict[str, Any],
    fraction: float,
    strategy: str,
    rng: random.Random,
) -> dict[str, Any] | None:
    groups = list(groups_for_entry(entry))
    if not 0 < fraction <= 1:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    count = round(len(groups) * fraction)
    count = max(1, min(count, len(groups)))
    if strategy == "random":
        chosen = rng.sample(groups, count)
    elif strategy == "top":
        chosen = sorted(groups, key=lambda item: float(item["score"]), reverse=True)[:count]
    elif strategy == "low":
        chosen = sorted(groups, key=lambda item: float(item["score"]))[:count]
    else:
        raise ValueError(f"Unsupported strategy: {strategy}")
    return selected_entry(
        entry,
        [int(group["group"]) for group in chosen],
        sum(float(group["score"]) for group in chosen),
    )


def build_plan(
    *,
    scores: dict[str, Any],
    entries: list[dict[str, Any]],
    label: str,
    strategy: str,
    family: str,
    seed: int | None = None,
    notes: str = "",
) -> dict[str, Any]:
    selected = [entry for entry in entries if entry is not None]
    selected_groups = sum(int(entry["selected_group_count"]) for entry in selected)
    return {
        "schema": "codesensiquant.aqlm_group_mixed_plan.v1",
        "base": scores.get("base"),
        "donor": scores.get("donor"),
        "scores": scores.get("scores_path", ""),
        "strategy": strategy,
        "selection_scope": family,
        "family": family,
        "label": label,
        "seed": seed if strategy == "random" else None,
        "requested_num_groups": selected_groups,
        "selected_num_groups": selected_groups,
        "group_size": scores.get("group_size"),
        "notes": notes,
        "entries": selected,
    }


def write_plan(path: Path, plan: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2)


def frontier_entries(scores: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        entry
        for entry in scores["entries"]
        if is_core_entry(entry) or is_edge_entry(entry)
    ]


def make_core_prune_plan(
    scores: dict[str, Any],
    fraction: float,
    strategy: str,
    seed: int,
) -> dict[str, Any]:
    rng = random.Random(seed)
    entries: list[dict[str, Any]] = []
    for entry in frontier_entries(scores):
        if is_edge_entry(entry):
            entries.append(full_entry(entry))
        elif is_core_entry(entry):
            entries.append(partial_entry(entry, fraction, strategy, rng))
    label = f"core-{strategy}-{int(round(fraction * 100)):02d}pct-edge-full"
    return build_plan(
        scores=scores,
        entries=entries,
        label=label,
        strategy=strategy,
        family="core-prune-edge-full",
        seed=seed,
        notes=(
            "Edge layers 16-19,41-44 keep MLP+v full; core layers 20-40 "
            f"keep {fraction:.2%} of all-linear output groups."
        ),
    )


def make_drop_module_type_plan(scores: dict[str, Any], module: str, region: str) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    for entry in frontier_entries(scores):
        layer, entry_module = entry_key(entry)
        drop = False
        if region == "core":
            drop = 20 <= layer <= 40 and entry_module == module
        elif region == "edge":
            drop = (16 <= layer <= 19 or 41 <= layer <= 44) and entry_module == module
        elif region == "frontier":
            drop = entry_module == module
        else:
            raise ValueError(f"Unsupported region: {region}")
        if not drop:
            entries.append(full_entry(entry))
    label = f"drop-{region}-{module.replace('.', '-')}"
    return build_plan(
        scores=scores,
        entries=entries,
        label=label,
        strategy="task-candidate",
        family="drop-module-type",
        notes=f"Full frontier plan with {module} removed in {region} region.",
    )


def make_drop_band_plan(scores: dict[str, Any], label: str, start: int, end: int) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    for entry in frontier_entries(scores):
        layer, _ = entry_key(entry)
        if not (start <= layer <= end):
            entries.append(full_entry(entry))
    return build_plan(
        scores=scores,
        entries=entries,
        label=f"drop-band-{label}",
        strategy="task-candidate",
        family="drop-layer-band",
        notes=f"Full frontier plan with layers {start}-{end} removed from the frontier.",
    )


def mixed_aqlm_spec(base_dir: str, donor_dir: str, tokenizer: str, layers: str) -> str:
    return (
        "mixed-aqlm:"
        f"base={base_dir};"
        f"donor={donor_dir};"
        f"tokenizer={tokenizer};"
        f"layers={layers}"
    )


def mixed_aqlm_group_spec(base_dir: str, donor_dir: str, tokenizer: str, plan: Path) -> str:
    return (
        "mixed-aqlm-group:"
        f"base={base_dir};"
        f"donor={donor_dir};"
        f"plan={plan};"
        f"tokenizer={tokenizer}"
    )


def plan_label(plan: dict[str, Any]) -> str:
    label = plan.get("label")
    groups = plan.get("selected_num_groups")
    if label and groups:
        return f"{label}-n{groups}"
    return str(label or "group-plan")


def main() -> None:
    args = parse_args()
    scores_path = Path(args.scores)
    scores = load_scores(scores_path)
    scores["scores_path"] = str(scores_path)
    plan_dir = Path(args.plan_dir)
    tokenizer = args.tokenizer_dir or args.base_dir

    run_specs: list[tuple[str, str]] = []

    for window in [item.strip() for item in args.strong_windows.split(",") if item.strip()]:
        run_name = f"{args.run_prefix}-strong-window-l{window.replace('-', '-l')}-2bit"
        run_specs.append((run_name, mixed_aqlm_spec(args.base_dir, args.donor_dir, tokenizer, window)))

    fractions = [float(item.strip()) for item in args.core_fractions.split(",") if item.strip()]
    generated_plans: list[tuple[str, Path]] = []
    for fraction in fractions:
        for strategy in ("top", "random"):
            plan = make_core_prune_plan(scores, fraction, strategy, args.seed)
            plan_path = plan_dir / f"qwen25-coder-14b-{plan_label(plan)}.json"
            write_plan(plan_path, plan)
            generated_plans.append((plan_label(plan), plan_path))

    # Coarse task-sensitive candidates.  Evaluate these on MBPP+ and rank by
    # accuracy drop to decide which region/module should be protected.
    for module in ("self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
        for region in ("core", "edge"):
            if region == "edge" and module not in EDGE_MODULES:
                continue
            plan = make_drop_module_type_plan(scores, module, region)
            plan_path = plan_dir / f"qwen25-coder-14b-{plan_label(plan)}.json"
            write_plan(plan_path, plan)
            generated_plans.append((plan_label(plan), plan_path))

    for label, start, end in (
        ("edge-left-16-19", 16, 19),
        ("core-left-20-24", 20, 24),
        ("core-mid-25-34", 25, 34),
        ("core-right-35-40", 35, 40),
        ("edge-right-41-44", 41, 44),
    ):
        plan = make_drop_band_plan(scores, label, start, end)
        plan_path = plan_dir / f"qwen25-coder-14b-{plan_label(plan)}.json"
        write_plan(plan_path, plan)
        generated_plans.append((plan_label(plan), plan_path))

    for label, plan_path in generated_plans:
        run_specs.append(
            (
                f"{args.run_prefix}-{label}",
                mixed_aqlm_group_spec(args.base_dir, args.donor_dir, tokenizer, plan_path),
            )
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "#!/usr/bin/env bash",
        "",
        f"PROFILE_NAME={quote_bash(args.profile_name)}",
        "",
        "# Format:",
        "#   run_name|model|dtype|quantization",
        "# Intended for fast exploration with eval/batch/run_mbppplus.sh.",
        "RUN_SPECS=(",
    ]
    for run_name, model in run_specs:
        lines.append(f"  {quote_bash(f'{run_name}|{model}|auto|none')}")
    lines.append(")")
    lines.append("")
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote profile: {output}")
    print(f"Wrote {len(generated_plans)} group plans to {plan_dir}")
    print(f"Run specs: {len(run_specs)}")


if __name__ == "__main__":
    main()
