from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

try:
    import torch
except ModuleNotFoundError:  # Comparison/plotting does not require PyTorch.
    torch = None  # type: ignore[assignment]


@dataclass
class HessianErrorAccumulator:
    """Accumulate INT4-to-INT2 reconstruction damage on source activations."""

    calls: int = 0
    elements: int = 0
    tokens: int = 0
    source_energy_sum: float = 0.0
    int2_error_sum: float = 0.0
    int4_error_sum: float = 0.0
    int2_int4_delta_sum: float = 0.0
    call_damage_rel_sum: float = 0.0
    call_damage_rel_sq_sum: float = 0.0

    def update(
        self,
        source_output: torch.Tensor,
        int2_output: torch.Tensor,
        int4_output: torch.Tensor,
        *,
        tokens: int,
    ) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required to accumulate Hessian errors")
        if source_output.shape != int2_output.shape or source_output.shape != int4_output.shape:
            raise ValueError(
                "Module output shape mismatch: "
                f"source={tuple(source_output.shape)}, int2={tuple(int2_output.shape)}, "
                f"int4={tuple(int4_output.shape)}"
            )

        source = source_output.detach().float()
        int2 = int2_output.detach().to(device=source.device, dtype=torch.float32)
        int4 = int4_output.detach().to(device=source.device, dtype=torch.float32)
        values = torch.stack(
            (
                source.square().sum(),
                (source - int2).square().sum(),
                (source - int4).square().sum(),
                (int2 - int4).square().sum(),
            )
        ).cpu()
        source_energy, int2_error, int4_error, int2_int4_delta = (
            float(value.item()) for value in values
        )
        call_damage_rel = (int2_error - int4_error) / max(source_energy, 1e-30)

        self.calls += 1
        self.elements += source.numel()
        self.tokens += int(tokens)
        self.source_energy_sum += source_energy
        self.int2_error_sum += int2_error
        self.int4_error_sum += int4_error
        self.int2_int4_delta_sum += int2_int4_delta
        self.call_damage_rel_sum += call_damage_rel
        self.call_damage_rel_sq_sum += call_damage_rel * call_damage_rel

    def as_dict(self) -> dict[str, float | int]:
        if self.calls == 0 or self.elements == 0:
            raise ValueError("No module observations were accumulated")

        source_energy = max(self.source_energy_sum, 1e-30)
        int2_error = max(self.int2_error_sum, 1e-30)
        damage = self.int2_error_sum - self.int4_error_sum
        call_mean = self.call_damage_rel_sum / self.calls
        call_variance = max(
            self.call_damage_rel_sq_sum / self.calls - call_mean * call_mean,
            0.0,
        )
        call_std = math.sqrt(call_variance)
        return {
            "calls": self.calls,
            "elements": self.elements,
            "tokens": self.tokens,
            "source_output_mse": self.source_energy_sum / self.elements,
            "int2_hessian_mse": self.int2_error_sum / self.elements,
            "int4_hessian_mse": self.int4_error_sum / self.elements,
            "hessian_degradation_damage_mse": damage / self.elements,
            "int2_relative_hessian_error": self.int2_error_sum / source_energy,
            "int4_relative_hessian_error": self.int4_error_sum / source_energy,
            "relative_hessian_degradation_damage": damage / source_energy,
            "hessian_damage_fraction_of_int2_error": damage / int2_error,
            "int2_int4_delta_mse": self.int2_int4_delta_sum / self.elements,
            "call_relative_damage_mean": call_mean,
            "call_relative_damage_std": call_std,
            "call_relative_damage_sem": call_std / math.sqrt(self.calls),
        }


def aggregate_accumulators(
    accumulators: Iterable[HessianErrorAccumulator],
) -> HessianErrorAccumulator:
    result = HessianErrorAccumulator()
    for item in accumulators:
        result.calls += item.calls
        result.elements += item.elements
        result.tokens += item.tokens
        result.source_energy_sum += item.source_energy_sum
        result.int2_error_sum += item.int2_error_sum
        result.int4_error_sum += item.int4_error_sum
        result.int2_int4_delta_sum += item.int2_int4_delta_sum
        result.call_damage_rel_sum += item.call_damage_rel_sum
        result.call_damage_rel_sq_sum += item.call_damage_rel_sq_sum
    return result


def average_ranks(values: list[float], *, descending: bool) -> list[float]:
    """Return one-based average ranks, preserving ties."""

    order = sorted(range(len(values)), key=lambda i: values[i], reverse=descending)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = (start + 1 + end) / 2.0
        for position in range(start, end):
            ranks[order[position]] = rank
        start = end
    return ranks


def pearson_correlation(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or len(left) < 2:
        raise ValueError("Correlation inputs must have the same length >= 2")
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    numerator = sum((x - left_mean) * (y - right_mean) for x, y in zip(left, right))
    left_norm = math.sqrt(sum((x - left_mean) ** 2 for x in left))
    right_norm = math.sqrt(sum((y - right_mean) ** 2 for y in right))
    if left_norm == 0 or right_norm == 0:
        return float("nan")
    return numerator / (left_norm * right_norm)


def spearman_correlation(left: list[float], right: list[float]) -> float:
    return pearson_correlation(
        average_ranks(left, descending=False),
        average_ranks(right, descending=False),
    )


def kendall_tau_b(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or len(left) < 2:
        raise ValueError("Correlation inputs must have the same length >= 2")
    concordant = 0
    discordant = 0
    left_ties = 0
    right_ties = 0
    for i in range(len(left)):
        for j in range(i + 1, len(left)):
            left_delta = left[i] - left[j]
            right_delta = right[i] - right[j]
            if left_delta == 0 and right_delta == 0:
                continue
            if left_delta == 0:
                left_ties += 1
            elif right_delta == 0:
                right_ties += 1
            elif left_delta * right_delta > 0:
                concordant += 1
            else:
                discordant += 1
    denominator = math.sqrt(
        (concordant + discordant + left_ties)
        * (concordant + discordant + right_ties)
    )
    if denominator == 0:
        return float("nan")
    return (concordant - discordant) / denominator
