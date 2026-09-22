from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from .adapters import ArchitectureAdapter


@dataclass(frozen=True)
class ModuleDecision:
    layer: int
    module: str
    bit: int
    score: float
    priority: float
    loss_weight: float
    delta_bytes: int


@dataclass(frozen=True)
class Allocation:
    target_bpw: float
    selected_bpw: float
    base_bpw: float
    parameter_count: int
    checkpoint_bytes: int
    decisions: tuple[ModuleDecision, ...]

    @property
    def selected(self) -> set[tuple[int, str]]:
        return {(row.layer, row.module) for row in self.decisions if row.bit == 2}

    def layer_bits(self, layer: int) -> dict[str, int]:
        return {row.module: row.bit for row in self.decisions if row.layer == layer}

    def layer_loss_weights(self, layer: int) -> dict[str, float]:
        return {row.module: row.loss_weight for row in self.decisions if row.layer == layer and row.bit == 2}

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "csq_module_allocation_v1",
            "allocation_policy": "score_over_sqrt_delta_bytes",
            "target_bpw": self.target_bpw,
            "selected_bpw": self.selected_bpw,
            "base_bpw": self.base_bpw,
            "parameter_count": self.parameter_count,
            "checkpoint_bytes": self.checkpoint_bytes,
            "modules": [row.__dict__ for row in self.decisions],
        }


def _read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _drift_by_key(path: str | Path) -> dict[tuple[int, str], dict[str, float]]:
    data = _read_json(path)
    rows = data.get("features")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Drift file has no module features: {path}")
    result = {}
    for row in rows:
        result[(int(row["layer"]), str(row["module"]))] = {
            str(key): float(value)
            for key, value in row.get("features", {}).items()
            if isinstance(value, (int, float)) and math.isfinite(float(value))
        }
    return result


def _layer_bucket(layer: int, total_layers: int) -> str:
    frac = layer / max(total_layers - 1, 1)
    if frac < 0.25:
        return "early"
    if frac < 0.5:
        return "early_mid"
    if frac < 0.75:
        return "late_mid"
    return "late"


def _structure_features(layer: int, module: str, total_layers: int, param_count: int) -> dict[str, float]:
    role = module.rsplit(".", 1)[-1]
    kind = "mlp" if module.startswith("mlp.") else "attention"
    bucket = _layer_bucket(layer, total_layers)
    result: dict[str, float] = {
        "layer_norm_pos": layer / max(total_layers - 1, 1),
        "module_param_log10": math.log10(max(param_count, 1)),
        "is_early_layer": float(layer <= 9),
        "is_left_edge": float(13 <= layer <= 19),
        "is_core": float(20 <= layer <= 40),
        "is_core_left": float(20 <= layer <= 24),
        "is_core_mid": float(25 <= layer <= 34),
        "is_core_right": float(35 <= layer <= 40),
        "is_right_edge": float(41 <= layer <= 47),
    }
    for name in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
        result[f"is_{name}"] = float(role == name)
        result[f"module_role={name}"] = float(role == name)
    for name in ("attention", "mlp"):
        result[f"module_kind={name}"] = float(kind == name)
    for name in ("early", "early_mid", "late_mid", "late"):
        result[f"layer_bucket={name}"] = float(bucket == name)
    return result


def _quantized_weight_bytes(linear: nn.Linear, nbits: int, *, in_group_size: int = 8) -> int:
    out_features, in_features = linear.weight.shape
    if in_features % in_group_size:
        raise ValueError(f"in_features={in_features} is not divisible by group size {in_group_size}")
    code_bytes = 1 if nbits <= 8 else 2 if nbits <= 16 else 4
    codes = int(out_features) * (int(in_features) // in_group_size) * code_bytes
    codebooks = (2**nbits) * in_group_size * linear.weight.element_size()
    scales = int(out_features) * linear.weight.element_size()
    return codes + codebooks + scales


def _score(features: dict[str, float], model: dict[str, Any]) -> float:
    state = model["state"]
    feature_names = model["feature_names"]
    values = torch.tensor([features.get(name, 0.0) for name in feature_names], dtype=torch.float32)
    weight = torch.tensor(state["weight"], dtype=torch.float32)
    bias = torch.tensor(state["bias"], dtype=torch.float32)
    mean = torch.tensor(state["mean"], dtype=torch.float32)
    std = torch.tensor(state["std"], dtype=torch.float32).clamp_min(1e-6)
    return float(torch.sigmoid(((values - mean) / std) @ weight + bias).item())


def _allocation_priority(score: float, delta_bytes: int) -> float:
    return float(score) / math.sqrt(max(int(delta_bytes), 1))


def allocate_modules(
    *,
    model: nn.Module,
    adapter: ArchitectureAdapter,
    drift_path: str | Path,
    selector_model_path: str | Path,
    target_bpw: float,
    base_nbits: int = 8,
    sensitive_nbits: int = 16,
    in_group_size: int = 8,
) -> Allocation:
    drift = _drift_by_key(drift_path)
    selector_model = _read_json(selector_model_path)
    linears = list(adapter.iter_linears(model))
    expected = {(layer, name) for layer, name, _ in linears}
    missing = sorted(expected - set(drift))
    if missing:
        raise ValueError(f"Drift is missing {len(missing)} modules; first missing entries: {missing[:5]}")

    params = sum(parameter.numel() for parameter in model.parameters())
    source_bytes = sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())
    linear_source_bytes = sum(linear.weight.numel() * linear.weight.element_size() for _, _, linear in linears)
    base_total = source_bytes - linear_source_bytes
    rows: list[dict[str, Any]] = []
    total_layers = len(adapter.layers(model))
    for layer, module_name, linear in linears:
        base_bytes = _quantized_weight_bytes(linear, base_nbits, in_group_size=in_group_size)
        sensitive_bytes = _quantized_weight_bytes(linear, sensitive_nbits, in_group_size=in_group_size)
        base_total += base_bytes
        delta = sensitive_bytes - base_bytes
        features = _structure_features(layer, module_name, total_layers, linear.weight.numel())
        features.update(drift[(layer, module_name)])
        features.update(
            {
                "target_bpw": float(target_bpw),
                "module_delta_bytes": float(delta),
                "module_delta_bpw": delta * 8.0 / params,
                "module_delta_mib": delta / 1024**2,
                "module_delta_mib_log10": math.log10(max(delta / 1024**2, 1e-6)),
            }
        )
        rows.append({"layer": layer, "module": module_name, "delta": delta, "features": features})

    base_bpw = base_total * 8.0 / params
    for row in rows:
        row["features"]["base_bpw"] = base_bpw
        row["features"]["target_budget_bpw"] = max(float(target_bpw) - base_bpw, 0.0)
        row["score"] = _score(row["features"], selector_model)
        row["priority"] = _allocation_priority(row["score"], row["delta"])

    target_bytes = int(float(target_bpw) * params / 8.0)
    remaining = max(target_bytes - base_total, 0)
    selected_keys: set[tuple[int, str]] = set()
    used = 0
    # Keep the validated mixed-checkpoint policy: sensitivity per square-root cost.
    # Python's stable sort preserves the adapter's layer/module order for exact ties.
    ordered = sorted(rows, key=lambda row: (row["priority"], row["score"]), reverse=True)
    selected_order = []
    for row in ordered:
        if used + row["delta"] > remaining:
            continue
        key = (row["layer"], row["module"])
        selected_keys.add(key)
        selected_order.append(key)
        used += row["delta"]

    rank_weight = {
        key: (1.0 if len(selected_order) <= 1 else 1.0 - 0.5 * index / (len(selected_order) - 1))
        for index, key in enumerate(selected_order)
    }
    decisions = tuple(
        ModuleDecision(
            layer=int(row["layer"]),
            module=str(row["module"]),
            bit=2 if (row["layer"], row["module"]) in selected_keys else 1,
            score=float(row["score"]),
            priority=float(row["priority"]),
            loss_weight=float(rank_weight.get((row["layer"], row["module"]), 0.0)),
            delta_bytes=int(row["delta"]),
        )
        for row in sorted(rows, key=lambda row: (row["layer"], row["module"]))
    )
    checkpoint_bytes = base_total + used
    return Allocation(
        target_bpw=float(target_bpw),
        selected_bpw=checkpoint_bytes * 8.0 / params,
        base_bpw=base_bpw,
        parameter_count=params,
        checkpoint_bytes=checkpoint_bytes,
        decisions=decisions,
    )


def uniform_allocation(*, model: nn.Module, adapter: ArchitectureAdapter, bit: int) -> Allocation:
    params = sum(parameter.numel() for parameter in model.parameters())
    source_bytes = sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())
    linears = list(adapter.iter_linears(model))
    linear_source_bytes = sum(linear.weight.numel() * linear.weight.element_size() for _, _, linear in linears)
    total = source_bytes - linear_source_bytes
    decisions = []
    nbits = 8 if bit == 1 else 16
    for layer, module_name, linear in linears:
        total += _quantized_weight_bytes(linear, nbits)
        decisions.append(ModuleDecision(layer, module_name, bit, 0.0, 0.0, 0.0, 0))
    bpw = total * 8.0 / params
    return Allocation(bpw, bpw, bpw, params, total, tuple(decisions))
