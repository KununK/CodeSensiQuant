from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyse.sensitivity_selector.export_labels import (  # noqa: E402
    ALL_LINEAR,
    layer_bucket,
    module_kind,
    module_param_count,
    module_role,
    selected_modules_for_item,
)
from analyse.sensitivity_selector.select_aqlm_mixed import (  # noqa: E402
    infer_params,
    local_weight_bytes,
    safetensors_layer_module_bytes,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a unified layer/module training table from oracle selector labels, "
            "ranker plans, baseline selector plans, and hidden-state probe scores."
        )
    )
    parser.add_argument("--oracle-plan", required=True, help="Code-sensitive oracle selector plan JSON.")
    parser.add_argument("--ranker-plan", required=True, help="Continuous priority ranker plan JSON.")
    parser.add_argument("--baseline-plan", required=True, help="Baseline selector plan JSON.")
    parser.add_argument(
        "--probe-metrics",
        action="append",
        default=[],
        help="Probe metrics JSON path or glob. Repeat for multiple metrics groups.",
    )
    parser.add_argument(
        "--calibration-features",
        default="",
        help="Optional module calibration feature JSON from analyse/calibration_selector/collect_module_features.py.",
    )
    parser.add_argument("--output", required=True, help="Output JSONL training table.")
    parser.add_argument("--model-name", default="Qwen2.5-Coder-14B-Instruct")
    parser.add_argument("--base-bit", type=int, default=1)
    parser.add_argument("--donor-bit", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_calibration_features(path: str | Path) -> dict[tuple[int, str], dict[str, float]]:
    data = read_json(path)
    result: dict[tuple[int, str], dict[str, float]] = {}
    for item in data.get("features", []):
        key = (int(item["layer"]), str(item["module"]))
        result[key] = {
            str(name): float(value)
            for name, value in item.get("features", {}).items()
            if isinstance(value, (int, float)) and math.isfinite(float(value))
        }
    return result


def load_config(base_dir: str) -> dict[str, Any]:
    with (Path(base_dir) / "config.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def expand_paths(patterns: list[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        matched = [Path(item) for item in glob.glob(pattern)]
        paths.extend(matched or [Path(pattern)])
    unique = sorted({path.resolve(): path for path in paths}.values())
    missing = [str(path) for path in unique if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing probe metrics files: {missing}")
    return unique


def selected_keys(item: dict[str, Any]) -> set[tuple[int, str]]:
    return set(selected_modules_for_item(item).keys())


def item_by_target(plan: dict[str, Any]) -> dict[float, dict[str, Any]]:
    result: dict[float, dict[str, Any]] = {}
    for item in plan.get("selected", []):
        target = float(item["target_bpw"])
        result[target] = item
    return result


def build_ranker_priority(plan: dict[str, Any]) -> dict[tuple[int, str], dict[str, Any]]:
    priority: dict[tuple[int, str], dict[str, Any]] = {}
    for unit in plan.get("priority_units", []):
        modules = unit.get("modules") or ALL_LINEAR
        for module in modules:
            key = (int(unit["layer"]), str(module))
            existing = priority.get(key)
            unit_priority = int(unit["priority"])
            if existing is None or unit_priority < int(existing["ranker_priority"]):
                priority[key] = {
                    "ranker_priority": unit_priority,
                    "ranker_group": str(unit.get("group", "")),
                    "ranker_min_target_bpw": float(unit.get("min_target_bpw") or 0.0),
                }
    return priority


def selected_unit_order(item: dict[str, Any]) -> dict[tuple[int, str], dict[str, Any]]:
    result: dict[tuple[int, str], dict[str, Any]] = {}
    for order, unit in enumerate(item.get("selected_units", [])):
        modules = unit.get("modules") or ALL_LINEAR
        for module in modules:
            key = (int(unit["layer"]), str(module))
            result[key] = {
                "ranker_selected_order": order,
                "ranker_selected_group": str(unit.get("group", "")),
                "ranker_selected_delta_bytes": int(unit.get("delta_bytes") or 0),
            }
    return result


def baseline_features_by_target(plan: dict[str, Any]) -> dict[float, dict[tuple[int, str], dict[str, float]]]:
    grouped: dict[float, list[dict[str, Any]]] = defaultdict(list)
    for item in plan.get("selected", []):
        grouped[float(item["target_bpw"])].append(item)

    result: dict[float, dict[tuple[int, str], dict[str, float]]] = {}
    for target, items in grouped.items():
        per_key: dict[tuple[int, str], dict[str, float]] = {
            (layer, module): {
                "baseline_selected_rate": 0.0,
                "baseline_tail_selected": 0.0,
                "baseline_window_selected": 0.0,
                "baseline_naive_selected": 0.0,
                "baseline_random_selected_rate": 0.0,
            }
            for layer in range(48)
            for module in ALL_LINEAR
        }
        random_count = 0
        for item in items:
            family = str(item.get("family") or "")
            keys = selected_keys(item)
            is_random = family == "baseline-random"
            if is_random:
                random_count += 1
            for key, features in per_key.items():
                selected = 1.0 if key in keys else 0.0
                features["baseline_selected_rate"] += selected / max(len(items), 1)
                if family == "baseline-contiguous-from-tail":
                    features["baseline_tail_selected"] = selected
                elif family == "baseline-uniform-window":
                    features["baseline_window_selected"] = selected
                elif family == "baseline-module-naive":
                    features["baseline_naive_selected"] = selected
                elif is_random:
                    features["baseline_random_selected_rate"] += selected
        if random_count:
            for features in per_key.values():
                features["baseline_random_selected_rate"] /= random_count
        result[target] = per_key
    return result


def metric_bucket(path: Path) -> str:
    name = path.name
    if "midbit" in name:
        return "midbit"
    if "lowbit" in name:
        return "lowbit"
    return "generic"


def probe_scores(paths: list[Path]) -> dict[int, dict[str, float]]:
    values: dict[int, dict[str, list[float]]] = {
        layer: {
            "probe_lowbit_auc": [],
            "probe_midbit_auc": [],
            "probe_generic_auc": [],
        }
        for layer in range(48)
    }
    best_counts: dict[int, float] = defaultdict(float)
    for path in paths:
        metrics = read_json(path)
        bucket = metric_bucket(path)
        auc_key = f"probe_{bucket}_auc"
        layers = metrics.get("layers", [])
        best = max(
            layers,
            key=lambda row: (-1.0 if row.get("val_auc") is None else float(row["val_auc"])),
        )
        best_counts[int(best["layer"])] += 1.0
        for row in layers:
            auc = row.get("val_auc")
            if auc is None:
                auc = 0.5
            values[int(row["layer"])][auc_key].append(float(auc))

    result: dict[int, dict[str, float]] = {}
    for layer, layer_values in values.items():
        features: dict[str, float] = {}
        for key, vals in layer_values.items():
            if not vals:
                features[f"{key}_mean"] = 0.5
                features[f"{key}_max"] = 0.5
                continue
            features[f"{key}_mean"] = sum(vals) / len(vals)
            features[f"{key}_max"] = max(vals)
        features["probe_best_layer_count"] = best_counts.get(layer, 0.0)
        result[layer] = features
    return result


def module_features(layer: int, module: str, total_layers: int, cfg: dict[str, Any]) -> dict[str, Any]:
    role = module_role(module)
    return {
        "layer_norm_pos": layer / max(total_layers - 1, 1),
        "layer_bucket": layer_bucket(layer, total_layers),
        "is_early_layer": layer <= 9,
        "is_left_edge": 13 <= layer <= 19,
        "is_core": 20 <= layer <= 40,
        "is_core_left": 20 <= layer <= 24,
        "is_core_mid": 25 <= layer <= 34,
        "is_core_right": 35 <= layer <= 40,
        "is_right_edge": 41 <= layer <= 47,
        "module_kind": module_kind(module),
        "module_role": role,
        "is_q_proj": role == "q_proj",
        "is_k_proj": role == "k_proj",
        "is_v_proj": role == "v_proj",
        "is_o_proj": role == "o_proj",
        "is_gate_proj": role == "gate_proj",
        "is_up_proj": role == "up_proj",
        "is_down_proj": role == "down_proj",
        "module_param_count": module_param_count(module, cfg),
    }


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists; pass --overwrite: {output}")

    oracle_plan = read_json(args.oracle_plan)
    ranker_plan = read_json(args.ranker_plan)
    baseline_plan = read_json(args.baseline_plan)
    cfg = load_config(oracle_plan["base_dir"])
    total_layers = int(cfg["num_hidden_layers"])
    params = int(oracle_plan.get("params") or infer_params(oracle_plan["base_dir"]))
    base_total = local_weight_bytes(oracle_plan["base_dir"])
    base_bpw = base_total * 8 / params

    base_module_bytes = safetensors_layer_module_bytes(oracle_plan["base_dir"])
    donor_module_bytes = safetensors_layer_module_bytes(oracle_plan["donor_dir"])
    ranker_by_target = item_by_target(ranker_plan)
    ranker_priority = build_ranker_priority(ranker_plan)
    baseline_by_target = baseline_features_by_target(baseline_plan)
    probe_by_layer = probe_scores(expand_paths(args.probe_metrics)) if args.probe_metrics else {}
    calibration_by_key = (
        load_calibration_features(args.calibration_features)
        if args.calibration_features
        else {}
    )

    rows: list[dict[str, Any]] = []
    for item in oracle_plan.get("selected", []):
        target = float(item["target_bpw"])
        oracle_selected = selected_keys(item)
        ranker_item = ranker_by_target.get(target, {})
        ranker_selected = selected_keys(ranker_item) if ranker_item else set()
        ranker_order = selected_unit_order(ranker_item) if ranker_item else {}
        baseline_features = baseline_by_target.get(target, {})

        for layer in range(total_layers):
            for module in ALL_LINEAR:
                key = (layer, module)
                delta_bytes = donor_module_bytes[key] - base_module_bytes[key]
                delta_bpw = delta_bytes * 8 / params
                features = module_features(layer, module, total_layers, cfg)
                features.update(probe_by_layer.get(layer, {}))
                features.update(baseline_features.get(key, {}))
                features.update(calibration_by_key.get(key, {}))
                priority_meta = ranker_priority.get(key, {})
                selected_order_meta = ranker_order.get(key, {})
                features.update(
                    {
                        "target_bpw": target,
                        "target_budget_bpw": max(target - base_bpw, 0.0),
                        "base_bpw": base_bpw,
                        "module_delta_bytes": delta_bytes,
                        "module_delta_bpw": delta_bpw,
                        "module_delta_mib": delta_bytes / 1024**2,
                        "ranker_selected": key in ranker_selected,
                        "ranker_priority": priority_meta.get("ranker_priority", 9999),
                        "ranker_priority_norm": min(
                            float(priority_meta.get("ranker_priority", 9999)) / 336.0,
                            1.0,
                        ),
                        "ranker_min_target_bpw": priority_meta.get("ranker_min_target_bpw", 0.0),
                        "ranker_group": priority_meta.get("ranker_group", "none"),
                        "ranker_selected_order": selected_order_meta.get("ranker_selected_order", 9999),
                        "ranker_selected_order_norm": min(
                            float(selected_order_meta.get("ranker_selected_order", 9999)) / 336.0,
                            1.0,
                        ),
                    }
                )
                selected = key in oracle_selected
                rows.append(
                    {
                        "model": args.model_name,
                        "policy": "learnable_selector_table_v1",
                        "oracle_policy": oracle_plan.get("policy", ""),
                        "target_bpw": target,
                        "oracle_selected_bpw": item.get("bpw"),
                        "layer": layer,
                        "module": module,
                        "selected": selected,
                        "bit": args.donor_bit if selected else args.base_bit,
                        "base_bit": args.base_bit,
                        "donor_bit": args.donor_bit,
                        "family": item.get("family"),
                        "source_candidate": item.get("name"),
                        "expected_wt": item.get("expected_wt"),
                        "features": features,
                    }
                )

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    selected_count = sum(1 for row in rows if row["selected"])
    print(f"Wrote learnable selector table: {output}")
    print(f"Rows: {len(rows)} selected={selected_count} unselected={len(rows) - selected_count}")
    print(f"Targets: {sorted({row['target_bpw'] for row in rows})}")
    if args.probe_metrics:
        print(f"Probe metrics: {len(expand_paths(args.probe_metrics))}")
    if args.calibration_features:
        print(f"Calibration feature rows: {len(calibration_by_key)}")


if __name__ == "__main__":
    main()
