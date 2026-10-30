from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Hashable

import torch


MODEL_KIND = "causal_calibration_selector_v2"
ROBUST_SCORE_FIELD = "causal_rank_score"


def mean_and_sample_std(values: list[float]) -> tuple[float, float]:
    if not values:
        raise ValueError("Cannot summarize an empty value sequence")
    mean = math.fsum(values) / len(values)
    std = (
        math.sqrt(
            math.fsum((value - mean) ** 2 for value in values) / (len(values) - 1)
        )
        if len(values) > 1
        else 0.0
    )
    return mean, std


def percentile_ranks(values: list[float]) -> list[float]:
    if not values:
        raise ValueError("Cannot rank an empty value sequence")
    if not all(math.isfinite(value) for value in values):
        raise FloatingPointError("Cannot rank non-finite values")
    if len(values) == 1:
        return [0.5]
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        average_rank = (start + end - 1) / 2
        percentile = average_rank / (len(values) - 1)
        for index in order[start:end]:
            ranks[index] = percentile
        start = end
    return ranks


def _pearson(values_a: list[float], values_b: list[float]) -> float:
    if len(values_a) != len(values_b) or not values_a:
        raise ValueError("Correlation inputs must be non-empty and equal length")
    mean_a = math.fsum(values_a) / len(values_a)
    mean_b = math.fsum(values_b) / len(values_b)
    centered_a = [value - mean_a for value in values_a]
    centered_b = [value - mean_b for value in values_b]
    denominator = math.sqrt(
        math.fsum(value * value for value in centered_a)
        * math.fsum(value * value for value in centered_b)
    )
    if denominator == 0:
        return 0.0
    return math.fsum(a * b for a, b in zip(centered_a, centered_b)) / denominator


def robust_rank_aggregate(
    gain_by_key: dict[Hashable, list[float]],
) -> tuple[dict[Hashable, dict[str, Any]], dict[str, Any]]:
    if not gain_by_key:
        raise ValueError("No module gains were provided")
    keys = list(gain_by_key)
    sample_counts = {len(gain_by_key[key]) for key in keys}
    if len(sample_counts) != 1 or next(iter(sample_counts)) == 0:
        raise ValueError("All modules must have the same non-zero sample count")
    sample_count = next(iter(sample_counts))
    rank_values = {key: [] for key in keys}
    for sample_index in range(sample_count):
        sample_gains = [gain_by_key[key][sample_index] for key in keys]
        sample_ranks = percentile_ranks(sample_gains)
        for key, rank in zip(keys, sample_ranks):
            rank_values[key].append(rank)

    aggregates: dict[Hashable, dict[str, Any]] = {}
    for key in keys:
        values = rank_values[key]
        score, std = mean_and_sample_std(values)
        raw_values = gain_by_key[key]
        sorted_raw = sorted(raw_values)
        middle = len(sorted_raw) // 2
        median = (
            sorted_raw[middle]
            if len(sorted_raw) % 2
            else (sorted_raw[middle - 1] + sorted_raw[middle]) / 2
        )
        aggregates[key] = {
            ROBUST_SCORE_FIELD: score,
            "causal_rank_std": std,
            "causal_rank_stderr": std / math.sqrt(sample_count),
            "causal_rank_top_quartile_fraction": (
                sum(value >= 0.75 for value in values) / sample_count
            ),
            "predicted_kl_gain_median": median,
            "predicted_kl_gain_samples": list(raw_values),
            "causal_rank_samples": values,
        }

    stability: dict[str, Any] = {"sample_count": sample_count}
    if sample_count >= 4:
        split = sample_count // 2
        first_scores = [
            math.fsum(rank_values[key][:split]) / split for key in keys
        ]
        second_count = sample_count - split
        second_scores = [
            math.fsum(rank_values[key][split:]) / second_count for key in keys
        ]
        stability["split_index"] = split
        stability["spearman"] = _pearson(
            percentile_ranks(first_scores), percentile_ranks(second_scores)
        )
        stability["top_overlap"] = {}
        for top_k in (10, 20, 50, 100):
            if top_k > len(keys):
                continue
            first_top = set(
                sorted(range(len(keys)), key=first_scores.__getitem__, reverse=True)[:top_k]
            )
            second_top = set(
                sorted(range(len(keys)), key=second_scores.__getitem__, reverse=True)[:top_k]
            )
            overlap = len(first_top & second_top)
            stability["top_overlap"][str(top_k)] = {
                "overlap": overlap,
                "jaccard": overlap / (2 * top_k - overlap),
            }
    return aggregates, stability


@dataclass
class DirectionalStats:
    name: str = ""
    calls: int = 0
    token_count: int = 0
    element_count: int = 0
    gain_sum: float = 0.0
    grad_norm_sum: float = 0.0
    delta_norm_sum: float = 0.0
    cosine_sum: float = 0.0
    grad_rms_sum: float = 0.0
    delta_rms_sum: float = 0.0
    gain_values: list[float] | None = None

    def __post_init__(self) -> None:
        if self.gain_values is None:
            self.gain_values = []

    def merge(self, other: "DirectionalStats") -> None:
        if self.name and other.name and self.name != other.name:
            raise ValueError(f"Cannot merge statistics for {self.name} and {other.name}")
        self.calls += other.calls
        self.token_count += other.token_count
        self.element_count += other.element_count
        self.gain_sum += other.gain_sum
        self.grad_norm_sum += other.grad_norm_sum
        self.delta_norm_sum += other.delta_norm_sum
        self.cosine_sum += other.cosine_sum
        self.grad_rms_sum += other.grad_rms_sum
        self.delta_rms_sum += other.delta_rms_sum
        self.gain_values.extend(other.gain_values)

    def add(
        self,
        gradient: torch.Tensor,
        delta: torch.Tensor,
        *,
        gradient_rescale: float = 1.0,
    ) -> None:
        if not math.isfinite(gradient_rescale) or gradient_rescale <= 0:
            raise ValueError("gradient_rescale must be finite and positive")
        grad = gradient.detach().to(dtype=torch.float64) * gradient_rescale
        direction = delta.detach().to(dtype=torch.float64)
        # Module outputs contain millions of elements. Accumulating their dot
        # products in FP32 can overflow even when every element is finite.
        dot = torch.sum(grad * direction)
        grad_norm = torch.linalg.vector_norm(grad)
        delta_norm = torch.linalg.vector_norm(direction)
        denom = max(float(grad_norm * delta_norm), 1e-20)
        gain = -float(dot)
        grad_rms = math.sqrt(float(torch.sum(grad.square(), dtype=torch.float64)) / grad.numel())
        delta_rms = math.sqrt(
            float(torch.sum(direction.square(), dtype=torch.float64)) / direction.numel()
        )
        scalars = {
            "gain": gain,
            "gradient_norm": float(grad_norm),
            "donor_delta_norm": float(delta_norm),
            "gradient_rms": grad_rms,
            "donor_delta_rms": delta_rms,
        }
        non_finite = [name for name, value in scalars.items() if not math.isfinite(value)]
        if non_finite:
            raise FloatingPointError(
                f"Non-finite directional statistic for {self.name or 'unknown module'}; "
                f"fields={','.join(non_finite)}"
            )
        self.calls += 1
        self.token_count += leading_token_count(direction)
        self.element_count += direction.numel()
        self.gain_sum += gain
        self.gain_values.append(gain)
        self.grad_norm_sum += float(grad_norm)
        self.delta_norm_sum += float(delta_norm)
        self.cosine_sum += -float(dot) / denom
        self.grad_rms_sum += grad_rms
        self.delta_rms_sum += delta_rms

    def summary(self) -> dict[str, float | int]:
        denom = max(self.calls, 1)
        if not all(math.isfinite(value) for value in self.gain_values):
            raise FloatingPointError("Non-finite predicted KL gain in collected samples")
        gain_mean, gain_std = mean_and_sample_std(self.gain_values)
        return {
            "calls": self.calls,
            "token_count": self.token_count,
            "element_count": self.element_count,
            "predicted_kl_gain": gain_mean,
            "predicted_kl_gain_std": gain_std,
            "predicted_kl_gain_stderr": gain_std / math.sqrt(denom),
            "predicted_kl_gain_positive_fraction": (
                sum(value > 0 for value in self.gain_values) / denom
            ),
            "predicted_kl_gain_per_token": self.gain_sum / max(self.token_count, 1),
            "gradient_norm": self.grad_norm_sum / denom,
            "donor_delta_norm": self.delta_norm_sum / denom,
            "gradient_delta_gain_cosine": self.cosine_sum / denom,
            "gradient_rms": self.grad_rms_sum / denom,
            "donor_delta_rms": self.delta_rms_sum / denom,
        }


def leading_token_count(tensor: torch.Tensor) -> int:
    if tensor.ndim >= 2:
        return int(tensor.reshape(-1, tensor.shape[-1]).shape[0])
    return int(tensor.numel())


def tensor_output(value: Any) -> torch.Tensor | None:
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, (tuple, list)) and value and isinstance(value[0], torch.Tensor):
        return value[0]
    return None


def build_directional_hook(
    donor_module: torch.nn.Module,
    stats: DirectionalStats,
    *,
    gradient_rescale: float = 1.0,
) -> Any:
    def hook(_module: torch.nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
        if not inputs or not isinstance(inputs[0], torch.Tensor):
            return
        base_output = tensor_output(output)
        if base_output is None or not base_output.requires_grad:
            raise RuntimeError(
                "Base module output does not require gradients. "
                "Ensure input gradients are enabled on the base model."
            )
        with torch.no_grad():
            donor_output = tensor_output(donor_module(inputs[0].detach()))
        if donor_output is None or donor_output.shape != base_output.shape:
            raise ValueError("Base/donor module outputs are not shape-compatible")
        delta = donor_output.detach() - base_output.detach()
        base_output.register_hook(
            lambda gradient: stats.add(
                gradient,
                delta,
                gradient_rescale=gradient_rescale,
            )
        )

    return hook


def teacher_kl_loss(
    base_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if base_logits.shape != teacher_logits.shape:
        raise ValueError(
            f"Teacher/base logits differ: {teacher_logits.shape} vs {base_logits.shape}"
        )
    # The final position has no next token in the calibration window.
    base = base_logits[:, :-1].float() / temperature
    teacher = teacher_logits[:, :-1].float() / temperature
    teacher_log_probs = torch.log_softmax(teacher, dim=-1)
    base_log_probs = torch.log_softmax(base, dim=-1)
    token_kl = torch.sum(
        teacher_log_probs.exp() * (teacher_log_probs - base_log_probs), dim=-1
    )
    token_mask = attention_mask[:, 1:].to(token_kl.dtype)
    loss = torch.sum(token_kl * token_mask) / token_mask.sum().clamp(min=1)
    return loss * (temperature**2)


def utility_score(predicted_gain: float, delta_bytes: int, cost_power: float) -> float:
    if delta_bytes <= 0:
        return -math.inf
    if not math.isfinite(predicted_gain):
        return -math.inf
    cost_mib = delta_bytes / 1024**2
    return predicted_gain / (cost_mib**cost_power)


def allocate_by_utility(
    rows: list[dict[str, Any]],
    score_by_key: dict[tuple[int, str], float],
    *,
    budget_bytes: int,
) -> tuple[set[tuple[int, str]], list[dict[str, Any]]]:
    ordered = sorted(
        rows,
        key=lambda row: (
            score_by_key[(int(row["layer"]), str(row["module"]))],
            -int(row["features"].get("module_delta_bytes", 0)),
        ),
        reverse=True,
    )
    selected: set[tuple[int, str]] = set()
    selected_rows: list[dict[str, Any]] = []
    used_bytes = 0
    for row in ordered:
        key = (int(row["layer"]), str(row["module"]))
        delta_bytes = int(row["features"].get("module_delta_bytes", 0))
        if delta_bytes <= 0 or used_bytes + delta_bytes > budget_bytes:
            continue
        selected.add(key)
        used_bytes += delta_bytes
        selected_rows.append(
            {
                "layer": key[0],
                "module": key[1],
                "utility_score": score_by_key[key],
                "delta_bytes": delta_bytes,
                "used_bytes": used_bytes,
            }
        )
    return selected, selected_rows

