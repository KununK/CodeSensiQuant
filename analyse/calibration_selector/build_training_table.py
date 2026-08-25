from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyse.learnable_selector.build_training_table import (  # noqa: E402
    load_config,
    module_features,
    read_json,
    selected_keys,
)
from analyse.sensitivity_selector.export_labels import ALL_LINEAR  # noqa: E402
from analyse.sensitivity_selector.select_aqlm_mixed import (  # noqa: E402
    infer_params,
    local_weight_bytes,
    safetensors_layer_module_bytes,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build module-level selector training rows from oracle labels plus "
            "calibration behavior features."
        )
    )
    parser.add_argument("--oracle-plan", required=True)
    parser.add_argument("--calibration-features", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-name", default="Qwen2.5-Coder-14B-Instruct")
    parser.add_argument("--base-bit", type=int, default=1)
    parser.add_argument("--donor-bit", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_calibration_features(path: str | Path) -> dict[tuple[int, str], dict[str, float]]:
    data = read_json(path)
    result: dict[tuple[int, str], dict[str, float]] = {}
    for item in data.get("features", []):
        key = (int(item["layer"]), str(item["module"]))
        result[key] = {
            str(name): float(value)
            for name, value in item.get("features", {}).items()
            if isinstance(value, (int, float))
        }
    return result


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists; pass --overwrite: {output}")

    oracle_plan = read_json(args.oracle_plan)
    cfg = load_config(oracle_plan["base_dir"])
    total_layers = int(cfg["num_hidden_layers"])
    params = int(oracle_plan.get("params") or infer_params(oracle_plan["base_dir"]))
    base_total = local_weight_bytes(oracle_plan["base_dir"])
    base_bpw = base_total * 8 / params
    base_module_bytes = safetensors_layer_module_bytes(oracle_plan["base_dir"])
    donor_module_bytes = safetensors_layer_module_bytes(oracle_plan["donor_dir"])
    calib_by_key = load_calibration_features(args.calibration_features)

    rows: list[dict[str, Any]] = []
    missing_calib = 0
    for item in oracle_plan.get("selected", []):
        target = float(item["target_bpw"])
        oracle_selected = selected_keys(item)
        for layer in range(total_layers):
            for module in ALL_LINEAR:
                key = (layer, module)
                delta_bytes = donor_module_bytes[key] - base_module_bytes[key]
                features = module_features(layer, module, total_layers, cfg)
                features.update(
                    {
                        "target_bpw": target,
                        "target_budget_bpw": max(target - base_bpw, 0.0),
                        "base_bpw": base_bpw,
                        "module_delta_bytes": delta_bytes,
                        "module_delta_bpw": delta_bytes * 8 / params,
                        "module_delta_mib": delta_bytes / 1024**2,
                    }
                )
                calib_features = calib_by_key.get(key)
                if calib_features is None:
                    missing_calib += 1
                else:
                    features.update(calib_features)
                selected = key in oracle_selected
                rows.append(
                    {
                        "model": args.model_name,
                        "policy": "calibration_selector_table_v1",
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
    print(f"Wrote calibration selector table: {output}")
    print(f"Rows: {len(rows)} selected={selected_count} unselected={len(rows) - selected_count}")
    print(f"Calibration feature rows: {len(calib_by_key)} missing row uses: {missing_calib}")


if __name__ == "__main__":
    main()
