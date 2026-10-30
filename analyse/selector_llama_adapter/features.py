from __future__ import annotations

import math
import statistics
from collections import defaultdict
from typing import Any


MODULE_ROLES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

CALIBRATION_SIGNALS = (
    "delta_rel_mse",
    "delta_cosine_distance",
    "delta_rms_ratio",
    "delta_abs_mean_ratio",
    "output_rms_shift_ratio",
    "input_rms",
    "input_abs_mean",
    "input_outlier_frac",
    "base_output_rms",
    "base_output_abs_mean",
    "base_output_outlier_frac",
)

BANNED_SOURCE_FEATURES = (
    "is_core",
    "is_core_left",
    "is_core_mid",
    "is_core_right",
    "is_left_edge",
    "is_right_edge",
    "is_early_layer",
    "layer_bucket",
    "ranker_",
    "baseline_",
    "probe_",
    "calib_calls",
    "calib_elem_count",
    "calib_token_count",
)


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _safe_ratio(numerator: float, denominator: float) -> float:
    return numerator / max(abs(denominator), 1e-12)


def selector_target(row: dict[str, Any]) -> float:
    return _finite(row.get("selector_target_bpw", row["target_bpw"]))


def module_role(row: dict[str, Any]) -> str:
    role = str(row.get("features", {}).get("module_role", ""))
    if not role:
        role = str(row["module"]).rsplit(".", 1)[-1]
    if role not in MODULE_ROLES:
        raise ValueError(f"Unsupported module role: {role!r}")
    return role


def calibration_primitives(row: dict[str, Any]) -> dict[str, float]:
    f = row["features"]
    base_rms = _finite(f.get("calib_base_output_rms"))
    donor_rms = _finite(f.get("calib_donor_output_rms"))
    base_abs_mean = _finite(f.get("calib_base_output_abs_mean"))
    return {
        "delta_rel_mse": _finite(f.get("calib_delta_rel_mse")),
        "delta_cosine_distance": max(0.0, 1.0 - _finite(f.get("calib_delta_cosine"), 1.0)),
        "delta_rms_ratio": _safe_ratio(_finite(f.get("calib_delta_rms")), base_rms),
        "delta_abs_mean_ratio": _safe_ratio(
            _finite(f.get("calib_delta_abs_mean")), base_abs_mean
        ),
        "output_rms_shift_ratio": _safe_ratio(abs(donor_rms - base_rms), base_rms),
        "input_rms": _finite(f.get("calib_input_rms")),
        "input_abs_mean": _finite(f.get("calib_input_abs_mean")),
        "input_outlier_frac": _finite(f.get("calib_input_outlier_frac")),
        "base_output_rms": base_rms,
        "base_output_abs_mean": base_abs_mean,
        "base_output_outlier_frac": _finite(f.get("calib_base_output_outlier_frac")),
    }


def _average_rank_percentiles(values: list[float]) -> list[float]:
    if len(values) <= 1:
        return [0.0] * len(values)
    ordered = sorted(range(len(values)), key=lambda index: values[index])
    result = [0.0] * len(values)
    cursor = 0
    while cursor < len(ordered):
        end = cursor + 1
        value = values[ordered[cursor]]
        while end < len(ordered) and values[ordered[end]] == value:
            end += 1
        average_rank = (cursor + end - 1) / 2.0
        percentile = 2.0 * average_rank / (len(values) - 1) - 1.0
        for position in range(cursor, end):
            result[ordered[position]] = percentile
        cursor = end
    return result


def _robust_zscores(values: list[float], clip: float = 5.0) -> list[float]:
    if not values:
        return []
    median = statistics.median(values)
    mad = statistics.median(abs(value - median) for value in values)
    scale = 1.4826 * mad
    if scale <= 1e-12:
        return [0.0] * len(values)
    return [max(-clip, min(clip, (value - median) / scale)) for value in values]


def _assign_transforms(
    feature_dicts: list[dict[str, float]],
    indices: list[int],
    values: list[float],
    prefix: str,
) -> None:
    ranks = _average_rank_percentiles(values)
    robust_z = _robust_zscores(values)
    for index, rank, zscore in zip(indices, ranks, robust_z, strict=True):
        feature_dicts[index][f"{prefix}_rank"] = rank
        feature_dicts[index][f"{prefix}_robust_z"] = zscore


def build_adapter_feature_dicts(
    rows: list[dict[str, Any]],
    *,
    selector_base_bpw: float,
    selector_donor_bpw: float,
) -> list[dict[str, float]]:
    if selector_donor_bpw <= selector_base_bpw:
        raise ValueError("selector_donor_bpw must exceed selector_base_bpw")

    feature_dicts: list[dict[str, float]] = []
    primitives: list[dict[str, float]] = []
    roles: list[str] = []
    target_groups: dict[float, list[int]] = defaultdict(list)

    for index, row in enumerate(rows):
        f = row["features"]
        role = module_role(row)
        target = selector_target(row)
        budget_fraction = (target - selector_base_bpw) / (
            selector_donor_bpw - selector_base_bpw
        )
        layer_position = _finite(f.get("layer_norm_pos"))
        delta_bytes = max(_finite(f.get("module_delta_bytes")), 0.0)
        param_count = max(
            _finite(f.get("module_param_count", f.get("selector_module_param_count"))), 0.0
        )
        item = {
            "budget_fraction": max(0.0, min(1.0, budget_fraction)),
            "layer_norm_pos": max(0.0, min(1.0, layer_position)),
        }
        for candidate_role in MODULE_ROLES:
            item[f"module_role={candidate_role}"] = 1.0 if role == candidate_role else 0.0
        feature_dicts.append(item)
        primitives.append(calibration_primitives(row))
        roles.append(role)
        target_groups[target].append(index)
        # Stored temporarily and converted to target-relative ranks below.
        item["_delta_bytes"] = delta_bytes
        item["_param_count"] = param_count

    for indices in target_groups.values():
        _assign_transforms(
            feature_dicts,
            indices,
            [feature_dicts[index]["_delta_bytes"] for index in indices],
            "module_cost_global",
        )
        _assign_transforms(
            feature_dicts,
            indices,
            [feature_dicts[index]["_param_count"] for index in indices],
            "module_param_global",
        )
        for signal in CALIBRATION_SIGNALS:
            _assign_transforms(
                feature_dicts,
                indices,
                [primitives[index][signal] for index in indices],
                f"calib_global::{signal}",
            )

        for role in MODULE_ROLES:
            role_indices = [index for index in indices if roles[index] == role]
            if not role_indices:
                continue
            for signal in CALIBRATION_SIGNALS:
                _assign_transforms(
                    feature_dicts,
                    role_indices,
                    [primitives[index][signal] for index in role_indices],
                    f"calib_role::{signal}",
                )

    for item in feature_dicts:
        item.pop("_delta_bytes")
        item.pop("_param_count")
    return feature_dicts


def feature_names(feature_dicts: list[dict[str, float]]) -> list[str]:
    names = sorted({name for item in feature_dicts for name in item})
    banned = [name for name in names if any(token in name for token in BANNED_SOURCE_FEATURES)]
    if banned:
        raise AssertionError(f"Adapter feature contract contains banned source features: {banned}")
    return names


def build_matrix(
    rows: list[dict[str, Any]],
    *,
    selector_base_bpw: float,
    selector_donor_bpw: float,
    names: list[str] | None = None,
):
    import torch

    dicts = build_adapter_feature_dicts(
        rows,
        selector_base_bpw=selector_base_bpw,
        selector_donor_bpw=selector_donor_bpw,
    )
    resolved_names = feature_names(dicts) if names is None else names
    matrix = torch.tensor(
        [[item.get(name, 0.0) for name in resolved_names] for item in dicts],
        dtype=torch.float32,
    )
    return matrix, resolved_names
