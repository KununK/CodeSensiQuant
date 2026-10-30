from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyse.calibration_selector.build_training_table import load_calibration_features  # noqa: E402
from analyse.learnable_selector.build_training_table import load_config, module_features  # noqa: E402
from analyse.sensitivity_selector.export_labels import ALL_LINEAR, module_param_count  # noqa: E402
from analyse.sensitivity_selector.select_aqlm_mixed import (  # noqa: E402
    infer_params,
    local_weight_bytes,
    safetensors_layer_module_bytes,
)


DEFAULT_SELECTOR_BASE_BPW = 2.5853
DEFAULT_SELECTOR_DONOR_BPW = 3.6699
DEFAULT_SELECTOR_REFERENCE_PARAMS = 14_769_689_600
SELECTOR_REFERENCE_CONFIG = {
    "hidden_size": 5120,
    "intermediate_size": 13824,
    "num_attention_heads": 40,
    "num_key_value_heads": 8,
    "head_dim": 128,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build an unlabeled module table for zero-shot calibration-selector inference "
            "on a target model."
        )
    )
    parser.add_argument("--base-dir", required=True, help="Target-model AQLM 1-bit HF checkpoint.")
    parser.add_argument("--donor-dir", required=True, help="Target-model AQLM 2-bit HF checkpoint.")
    parser.add_argument("--calibration-features", required=True, help="Target-model drift feature JSON.")
    parser.add_argument(
        "--selector-target-bpw",
        action="append",
        type=float,
        required=True,
        help=(
            "A source-model BPW anchor used to condition the frozen selector. Repeat for multiple "
            "budgets. It is mapped to the same base-to-donor budget fraction on the target model."
        ),
    )
    parser.add_argument("--selector-base-bpw", type=float, default=DEFAULT_SELECTOR_BASE_BPW)
    parser.add_argument("--selector-donor-bpw", type=float, default=DEFAULT_SELECTOR_DONOR_BPW)
    parser.add_argument(
        "--selector-reference-params",
        type=int,
        default=DEFAULT_SELECTOR_REFERENCE_PARAMS,
        help="Parameter count of the model used to train the frozen selector.",
    )
    parser.add_argument("--model-name", default="Meta-Llama-3-8B-Instruct")
    parser.add_argument("--base-bit", type=int, default=1)
    parser.add_argument("--donor-bit", type=int, default=2)
    parser.add_argument("--output", required=True, help="Output JSONL inference table.")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def budget_fraction(target_bpw: float, base_bpw: float, donor_bpw: float) -> float:
    span = donor_bpw - base_bpw
    if span <= 0:
        raise ValueError(f"selector donor BPW must exceed base BPW: {base_bpw} >= {donor_bpw}")
    fraction = (target_bpw - base_bpw) / span
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(
            f"selector target BPW {target_bpw} is outside [{base_bpw}, {donor_bpw}]"
        )
    return fraction


def mapped_target_bpw(base_bpw: float, donor_bpw: float, fraction: float) -> float:
    if donor_bpw <= base_bpw:
        raise ValueError(f"target donor BPW must exceed base BPW: {base_bpw} >= {donor_bpw}")
    return base_bpw + fraction * (donor_bpw - base_bpw)


def validate_module_costs(
    base_module_bytes: dict[tuple[int, str], int],
    donor_module_bytes: dict[tuple[int, str], int],
    total_layers: int,
) -> None:
    expected = {(layer, module) for layer in range(total_layers) for module in ALL_LINEAR}
    missing_base = sorted(expected - set(base_module_bytes))
    missing_donor = sorted(expected - set(donor_module_bytes))
    if missing_base or missing_donor:
        raise ValueError(
            "AQLM checkpoints do not expose all expected module tensors: "
            f"missing_base={missing_base[:5]} missing_donor={missing_donor[:5]}"
        )


def build_rows(
    *,
    model_name: str,
    cfg: dict[str, Any],
    params: int,
    target_base_bpw: float,
    target_donor_bpw: float,
    selector_base_bpw: float,
    selector_donor_bpw: float,
    selector_targets: list[float],
    selector_reference_params: int,
    base_module_bytes: dict[tuple[int, str], int],
    donor_module_bytes: dict[tuple[int, str], int],
    calibration_features: dict[tuple[int, str], dict[str, float]],
    base_bit: int,
    donor_bit: int,
) -> tuple[list[dict[str, Any]], list[dict[str, float]]]:
    total_layers = int(cfg["num_hidden_layers"])
    validate_module_costs(base_module_bytes, donor_module_bytes, total_layers)

    expected = {(layer, module) for layer in range(total_layers) for module in ALL_LINEAR}
    missing_calibration = sorted(expected - set(calibration_features))
    if missing_calibration:
        raise ValueError(
            f"Calibration features are missing {len(missing_calibration)} modules, "
            f"starting with {missing_calibration[:5]}"
        )

    rows: list[dict[str, Any]] = []
    mappings: list[dict[str, float]] = []
    for selector_target in sorted(set(selector_targets)):
        fraction = budget_fraction(selector_target, selector_base_bpw, selector_donor_bpw)
        allocation_target = mapped_target_bpw(target_base_bpw, target_donor_bpw, fraction)
        mappings.append(
            {
                "selector_target_bpw": selector_target,
                "budget_fraction": fraction,
                "allocation_target_bpw": allocation_target,
            }
        )
        for layer in range(total_layers):
            for module in ALL_LINEAR:
                key = (layer, module)
                delta_bytes = donor_module_bytes[key] - base_module_bytes[key]
                if delta_bytes <= 0:
                    raise ValueError(f"Non-positive donor cost delta for layer={layer} module={module}")
                features = module_features(layer, module, total_layers, cfg)
                features.update(calibration_features[key])
                module_delta_bpw = delta_bytes * 8 / params
                features.update(
                    {
                        # Keep selector conditioning in the Qwen training domain.
                        "selector_target_bpw": selector_target,
                        "selector_target_budget_bpw": selector_target - selector_base_bpw,
                        # Keep physical allocation and module costs in the target-model domain.
                        "target_bpw": allocation_target,
                        "target_budget_bpw": allocation_target - target_base_bpw,
                        "base_bpw": target_base_bpw,
                        "donor_bpw": target_donor_bpw,
                        "budget_fraction": fraction,
                        "module_delta_bytes": delta_bytes,
                        "module_delta_bpw": module_delta_bpw,
                        "module_delta_mib": delta_bytes / 1024**2,
                        # The frozen selector was standardized on Qwen 14B.
                        # Keep target-model relative cost but remove absolute
                        # 8B-vs-14B size shifts from the selector input.
                        "selector_module_param_count": module_param_count(
                            module, SELECTOR_REFERENCE_CONFIG
                        ),
                        "selector_module_delta_mib": (
                            module_delta_bpw * selector_reference_params / 8 / 1024**2
                        ),
                    }
                )
                rows.append(
                    {
                        "model": model_name,
                        "policy": "calibration_selector_zero_shot_v1",
                        "target_bpw": allocation_target,
                        "selector_target_bpw": selector_target,
                        "budget_fraction": fraction,
                        "layer": layer,
                        "module": module,
                        # Placeholder only. Scoring never consumes this field.
                        "selected": False,
                        "bit": base_bit,
                        "base_bit": base_bit,
                        "donor_bit": donor_bit,
                        "family": "zero-shot-cross-model",
                        "source_candidate": None,
                        "expected_wt": None,
                        "features": features,
                    }
                )
    return rows, mappings


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists; pass --overwrite: {output}")

    cfg = load_config(args.base_dir)
    donor_cfg = load_config(args.donor_dir)
    compatibility_keys = (
        "model_type",
        "num_hidden_layers",
        "hidden_size",
        "intermediate_size",
        "num_attention_heads",
        "num_key_value_heads",
        "vocab_size",
    )
    mismatched = [key for key in compatibility_keys if cfg.get(key) != donor_cfg.get(key)]
    if mismatched:
        raise ValueError(f"Base and donor configs differ in: {mismatched}")

    params = infer_params(args.base_dir)
    base_total = local_weight_bytes(args.base_dir)
    donor_total = local_weight_bytes(args.donor_dir)
    target_base_bpw = base_total * 8 / params
    target_donor_bpw = donor_total * 8 / params
    base_module_bytes = safetensors_layer_module_bytes(args.base_dir)
    donor_module_bytes = safetensors_layer_module_bytes(args.donor_dir)
    calibration_features = load_calibration_features(args.calibration_features)

    rows, mappings = build_rows(
        model_name=args.model_name,
        cfg=cfg,
        params=params,
        target_base_bpw=target_base_bpw,
        target_donor_bpw=target_donor_bpw,
        selector_base_bpw=args.selector_base_bpw,
        selector_donor_bpw=args.selector_donor_bpw,
        selector_targets=args.selector_target_bpw,
        selector_reference_params=args.selector_reference_params,
        base_module_bytes=base_module_bytes,
        donor_module_bytes=donor_module_bytes,
        calibration_features=calibration_features,
        base_bit=args.base_bit,
        donor_bit=args.donor_bit,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    metadata = {
        "kind": "calibration_selector_inference_table_v1",
        "model": args.model_name,
        "base_dir": args.base_dir,
        "donor_dir": args.donor_dir,
        "calibration_features": args.calibration_features,
        "params": params,
        "num_layers": int(cfg["num_hidden_layers"]),
        "modules_per_layer": len(ALL_LINEAR),
        "target_base_bpw": target_base_bpw,
        "target_donor_bpw": target_donor_bpw,
        "selector_base_bpw": args.selector_base_bpw,
        "selector_donor_bpw": args.selector_donor_bpw,
        "selector_reference_params": args.selector_reference_params,
        "target_mappings": mappings,
        "rows": len(rows),
        "labels": "placeholder_only",
    }
    metadata_path = output.with_suffix(output.suffix + ".meta.json")
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote zero-shot selector inference table: {output}")
    print(f"Wrote metadata: {metadata_path}")
    print(f"Target model anchors: base={target_base_bpw:.4f} donor={target_donor_bpw:.4f}")
    for mapping in mappings:
        print(
            f"selector_target={mapping['selector_target_bpw']:.4f} "
            f"fraction={mapping['budget_fraction']:.6f} "
            f"allocation_target={mapping['allocation_target_bpw']:.4f}"
        )


if __name__ == "__main__":
    main()
