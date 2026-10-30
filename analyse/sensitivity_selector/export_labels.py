from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ALL_LINEAR = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)

# Structural bands were learned on a 48-layer Qwen model. Express them in
# that reference coordinate system so other model depths can be mapped by
# normalized layer position without changing any original Qwen feature.
STRUCTURE_REFERENCE_LAYERS = 48


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export layer/module oracle labels from a sensitivity-selector plan."
    )
    parser.add_argument("--plan", required=True, help="Selector plan JSON.")
    parser.add_argument("--output", required=True, help="Output JSONL label file.")
    parser.add_argument(
        "--model-name",
        default="Qwen2.5-Coder-14B-Instruct",
        help="Model label written into each JSONL row.",
    )
    parser.add_argument(
        "--base-bit",
        type=int,
        default=1,
        help="Bit label for unselected base modules.",
    )
    parser.add_argument(
        "--donor-bit",
        type=int,
        default=2,
        help="Bit label for selected donor modules.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output if it already exists.",
    )
    return parser.parse_args()


def load_config(base_dir: str) -> dict[str, Any]:
    config_path = Path(base_dir) / "config.json"
    with config_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def module_kind(module: str) -> str:
    return "mlp" if module.startswith("mlp.") else "attention"


def module_role(module: str) -> str:
    return module.split(".")[-1]


def module_param_count(module: str, cfg: dict[str, Any]) -> int:
    hidden = int(cfg["hidden_size"])
    intermediate = int(cfg["intermediate_size"])
    num_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg.get("num_key_value_heads", num_heads))
    head_dim = int(cfg.get("head_dim", hidden // num_heads))
    kv_hidden = num_kv_heads * head_dim

    if module in {"self_attn.q_proj", "self_attn.o_proj"}:
        return hidden * hidden
    if module in {"self_attn.k_proj", "self_attn.v_proj"}:
        return hidden * kv_hidden
    if module in {"mlp.gate_proj", "mlp.up_proj"}:
        return hidden * intermediate
    if module == "mlp.down_proj":
        return intermediate * hidden
    raise ValueError(f"Unknown module: {module}")


def layer_bucket(layer: int, total_layers: int) -> str:
    frac = layer / max(total_layers - 1, 1)
    if frac < 0.25:
        return "early"
    if frac < 0.5:
        return "early_mid"
    if frac < 0.75:
        return "late_mid"
    return "late"


def reference_layer_position(
    layer: int,
    total_layers: int,
    reference_layers: int = STRUCTURE_REFERENCE_LAYERS,
) -> float:
    if total_layers <= 0:
        raise ValueError(f"total_layers must be positive, got {total_layers}")
    if layer < 0 or layer >= total_layers:
        raise ValueError(f"layer {layer} is outside [0, {total_layers})")
    if reference_layers <= 0:
        raise ValueError(f"reference_layers must be positive, got {reference_layers}")
    if total_layers == 1 or reference_layers == 1:
        return 0.0
    return layer * (reference_layers - 1) / (total_layers - 1)


def structure_layer_features(layer: int, total_layers: int) -> dict[str, Any]:
    reference_layer = reference_layer_position(layer, total_layers)
    return {
        "layer_norm_pos": layer / max(total_layers - 1, 1),
        "layer_bucket": layer_bucket(layer, total_layers),
        "reference_layer_pos": reference_layer,
        # Half-integer boundaries preserve the original 48-layer checks and
        # assign other depths to the nearest reference layer.
        "is_early_layer": reference_layer < 9.5,
        "is_left_edge": 12.5 <= reference_layer < 19.5,
        "is_core": 19.5 <= reference_layer < 40.5,
        "is_core_left": 19.5 <= reference_layer < 24.5,
        "is_core_mid": 24.5 <= reference_layer < 34.5,
        "is_core_right": 34.5 <= reference_layer < 40.5,
        "is_right_edge": reference_layer >= 40.5,
    }


def selected_modules_for_item(item: dict[str, Any]) -> dict[tuple[int, str], dict[str, Any]]:
    selected: dict[tuple[int, str], dict[str, Any]] = {}
    for replacement in item.get("replacements", []):
        layers = [int(layer) for layer in replacement.get("layers", [])]
        modules = tuple(str(module) for module in replacement.get("modules", []))
        is_full_layer = not modules
        selected_modules = ALL_LINEAR if is_full_layer else modules
        for layer in layers:
            for module in selected_modules:
                selected[(layer, module)] = {
                    "selected_full_layer": is_full_layer,
                    "replacement_modules": list(modules),
                }
    return selected


def row_for(
    *,
    model_name: str,
    item: dict[str, Any],
    layer: int,
    module: str,
    total_layers: int,
    cfg: dict[str, Any],
    selected_meta: dict[str, Any] | None,
    base_bit: int,
    donor_bit: int,
) -> dict[str, Any]:
    selected = selected_meta is not None
    role = module_role(module)
    return {
        "model": model_name,
        "policy": item.get("policy", "code_sensitive_v1"),
        "target_bpw": item.get("target_bpw"),
        "selected_bpw": item.get("bpw"),
        "budget_gap": (
            float(item["target_bpw"]) - float(item["bpw"])
            if item.get("target_bpw") is not None and item.get("bpw") is not None
            else None
        ),
        "layer": layer,
        "module": module,
        "selected": selected,
        "bit": donor_bit if selected else base_bit,
        "base_bit": base_bit,
        "donor_bit": donor_bit,
        "family": item.get("family"),
        "source_candidate": item.get("name"),
        "expected_wt": item.get("expected_wt"),
        "description": item.get("description"),
        "selected_full_layer": bool(selected_meta and selected_meta.get("selected_full_layer")),
        "features": {
            **structure_layer_features(layer, total_layers),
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
        },
    }


def main() -> None:
    args = parse_args()
    plan_path = Path(args.plan)
    output_path = Path(args.output)
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists; pass --overwrite to replace: {output_path}")

    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    cfg = load_config(plan["base_dir"])
    total_layers = int(cfg["num_hidden_layers"])

    rows: list[dict[str, Any]] = []
    for item in plan.get("selected", []):
        item = dict(item)
        item["policy"] = plan.get("policy", "")
        selected_by_key = selected_modules_for_item(item)
        for layer in range(total_layers):
            for module in ALL_LINEAR:
                rows.append(
                    row_for(
                        model_name=args.model_name,
                        item=item,
                        layer=layer,
                        module=module,
                        total_layers=total_layers,
                        cfg=cfg,
                        selected_meta=selected_by_key.get((layer, module)),
                        base_bit=args.base_bit,
                        donor_bit=args.donor_bit,
                    )
                )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    selected_count = sum(1 for row in rows if row["selected"])
    print(f"Wrote {len(rows)} labels to {output_path}")
    print(f"Selected labels: {selected_count}; unselected labels: {len(rows) - selected_count}")


if __name__ == "__main__":
    main()
