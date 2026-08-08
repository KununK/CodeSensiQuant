from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select AQLM output-channel groups from a group score JSON."
    )
    parser.add_argument(
        "--scores",
        required=True,
        help="Input from quant/aqlm_group_mixed/score_groups.py.",
    )
    parser.add_argument("--output", required=True, help="Output group mixed plan JSON.")
    parser.add_argument(
        "--strategy",
        choices=("top", "low", "random"),
        default="top",
        help="Group selection strategy.",
    )
    parser.add_argument(
        "--selection-scope",
        choices=("global", "per-module"),
        default="global",
        help=(
            "global selects the best groups across all modules; per-module first "
            "allocates the budget proportionally to each module, then selects within modules."
        ),
    )
    parser.add_argument(
        "--num-groups",
        type=int,
        help="Total groups to select. Required unless --module-fraction is set.",
    )
    parser.add_argument(
        "--module-fraction",
        type=float,
        help=(
            "Optional fraction of every module to select. This sets --num-groups "
            "to round(total_groups * fraction) and is intended for per-module plans."
        ),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--min-groups-per-module",
        type=int,
        default=0,
        help="Optional floor before global selection. Useful for smoke plans.",
    )
    return parser.parse_args()


def flatten_scores(scores: dict[str, Any]) -> list[dict[str, Any]]:
    flat: list[dict[str, Any]] = []
    for entry in scores["entries"]:
        for group in entry["groups"]:
            flat.append(
                {
                    "layer": int(entry["layer"]),
                    "module": str(entry["module"]),
                    "group_size": int(entry["group_size"]),
                    "out_features": int(entry["out_features"]),
                    "group": int(group["group"]),
                    "start": int(group["start"]),
                    "end": int(group["end"]),
                    "score": float(group["score"]),
                    "mean_score": float(group["mean_score"]),
                }
            )
    return flat


def resolve_num_groups(args: argparse.Namespace, flat: list[dict[str, Any]]) -> int:
    if args.module_fraction is not None:
        if not 0 < args.module_fraction <= 1:
            raise ValueError("--module-fraction must be in (0, 1]")
        derived = round(len(flat) * args.module_fraction)
        if args.num_groups is not None and args.num_groups != derived:
            raise ValueError(
                f"--num-groups={args.num_groups} conflicts with "
                f"--module-fraction derived count {derived}"
            )
        args.num_groups = derived
    if args.num_groups is None:
        raise ValueError("--num-groups is required unless --module-fraction is set")
    if args.num_groups <= 0:
        raise ValueError("--num-groups must be positive")
    if args.num_groups > len(flat):
        raise ValueError(f"Requested {args.num_groups} groups but only {len(flat)} are available")
    return args.num_groups


def group_by_module(flat: list[dict[str, Any]]) -> dict[tuple[int, str, int], list[dict[str, Any]]]:
    by_module: defaultdict[tuple[int, str, int], list[dict[str, Any]]] = defaultdict(list)
    for item in flat:
        by_module[(item["layer"], item["module"], item["group_size"])].append(item)
    return dict(by_module)


def allocate_module_quotas(
    by_module: dict[tuple[int, str, int], list[dict[str, Any]]],
    num_groups: int,
) -> dict[tuple[int, str, int], int]:
    total_available = sum(len(items) for items in by_module.values())
    quotas: dict[tuple[int, str, int], int] = {}
    remainders: list[tuple[float, int, str, int, tuple[int, str, int]]] = []

    for key, items in by_module.items():
        exact = len(items) * num_groups / total_available
        quota = int(exact)
        quotas[key] = quota
        layer, module, group_size = key
        remainders.append((exact - quota, layer, module, group_size, key))

    remaining = num_groups - sum(quotas.values())
    for _, _, _, _, key in sorted(remainders, reverse=True)[:remaining]:
        quotas[key] += 1
    return quotas


def select_groups(args: argparse.Namespace, flat: list[dict[str, Any]]) -> list[dict[str, Any]]:
    num_groups = resolve_num_groups(args, flat)
    if args.selection_scope == "per-module" and args.min_groups_per_module > 0:
        raise ValueError("--min-groups-per-module is only supported with --selection-scope global")

    if args.selection_scope == "per-module":
        rng = random.Random(args.seed)
        selected: list[dict[str, Any]] = []
        by_module = group_by_module(flat)
        quotas = allocate_module_quotas(by_module, num_groups)
        for key, items in by_module.items():
            quota = quotas[key]
            if quota == 0:
                continue
            if args.strategy == "random":
                selected.extend(rng.sample(items, quota))
            else:
                selected.extend(
                    sorted(items, key=lambda x: x["score"], reverse=args.strategy == "top")[:quota]
                )
        return selected

    selected: list[dict[str, Any]] = []
    remaining = list(flat)
    if args.min_groups_per_module > 0:
        by_module: defaultdict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
        for item in remaining:
            by_module[(item["layer"], item["module"])].append(item)
        for items in by_module.values():
            items.sort(key=lambda x: x["score"], reverse=args.strategy != "low")
            selected.extend(items[: args.min_groups_per_module])
        selected_keys = {(x["layer"], x["module"], x["group"]) for x in selected}
        remaining = [
            x for x in remaining if (x["layer"], x["module"], x["group"]) not in selected_keys
        ]

    need = num_groups - len(selected)
    if need < 0:
        raise ValueError(
            f"--min-groups-per-module selected {len(selected)} groups, above --num-groups={num_groups}"
        )
    if args.strategy == "random":
        rng = random.Random(args.seed)
        selected.extend(rng.sample(remaining, need))
    else:
        selected.extend(
            sorted(remaining, key=lambda x: x["score"], reverse=args.strategy == "top")[:need]
        )
    return selected


def build_plan(scores: dict[str, Any], selected: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    grouped: defaultdict[tuple[int, str, int], list[dict[str, Any]]] = defaultdict(list)
    for item in selected:
        grouped[(item["layer"], item["module"], item["group_size"])].append(item)

    entries = []
    for (layer, module, group_size), items in sorted(grouped.items()):
        groups = sorted({item["group"] for item in items})
        entries.append(
            {
                "layer": layer,
                "module": module,
                "group_size": group_size,
                "groups": groups,
                "selected_group_count": len(groups),
                "score_sum": sum(item["score"] for item in items),
            }
        )

    return {
        "schema": "codesensiquant.aqlm_group_mixed_plan.v1",
        "base": scores.get("base"),
        "donor": scores.get("donor"),
        "scores": args.scores,
        "strategy": args.strategy,
        "selection_scope": args.selection_scope,
        "module_fraction": args.module_fraction,
        "seed": args.seed if args.strategy == "random" else None,
        "requested_num_groups": args.num_groups,
        "selected_num_groups": len(selected),
        "group_size": scores.get("group_size"),
        "entries": entries,
    }


def main() -> None:
    args = parse_args()
    with Path(args.scores).open("r", encoding="utf-8") as f:
        scores = json.load(f)
    flat = flatten_scores(scores)
    selected = select_groups(args, flat)
    plan = build_plan(scores, selected, args)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2)
    print(f"Wrote AQLM group mixed plan: {output}")
    print(f"Selected groups: {plan['selected_num_groups']} across {len(plan['entries'])} modules")


if __name__ == "__main__":
    main()
