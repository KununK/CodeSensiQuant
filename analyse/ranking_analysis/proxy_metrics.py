from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class ModuleMoments:
    """Compact activation and output-gradient moments for one linear module."""

    calls: int = 0
    input_tokens: int = 0
    gradient_calls: int = 0
    gradient_tokens: int = 0
    input_abs_sum: torch.Tensor | None = None
    input_square_sum: torch.Tensor | None = None
    gradient_square_sum: torch.Tensor | None = None

    def update_input(self, inputs: torch.Tensor) -> None:
        flat = inputs.detach().reshape(-1, inputs.shape[-1]).float()
        abs_sum = flat.abs().sum(dim=0).cpu().double()
        square_sum = flat.square().sum(dim=0).cpu().double()
        self.input_abs_sum = _add(self.input_abs_sum, abs_sum)
        self.input_square_sum = _add(self.input_square_sum, square_sum)
        self.calls += 1
        self.input_tokens += flat.shape[0]

    def update_gradient(self, gradient: torch.Tensor) -> None:
        flat = gradient.detach().reshape(-1, gradient.shape[-1]).float()
        square_sum = flat.square().sum(dim=0).cpu().double()
        self.gradient_square_sum = _add(self.gradient_square_sum, square_sum)
        self.gradient_calls += 1
        self.gradient_tokens += flat.shape[0]

    def input_abs_mean(self) -> torch.Tensor:
        self._validate_inputs()
        return self.input_abs_sum / self.input_tokens  # type: ignore[operator]

    def input_square_mean(self) -> torch.Tensor:
        self._validate_inputs()
        return self.input_square_sum / self.input_tokens  # type: ignore[operator]

    def gradient_square_mean(self) -> torch.Tensor:
        if self.gradient_square_sum is None or self.gradient_tokens == 0:
            raise ValueError("No output-gradient observations were accumulated")
        return self.gradient_square_sum / self.gradient_tokens

    def _validate_inputs(self) -> None:
        if self.input_abs_sum is None or self.input_square_sum is None or self.input_tokens == 0:
            raise ValueError("No input activation observations were accumulated")


def _add(current: torch.Tensor | None, update: torch.Tensor) -> torch.Tensor:
    if current is None:
        return update.clone()
    if current.shape != update.shape:
        raise ValueError(f"Moment shape changed from {tuple(current.shape)} to {tuple(update.shape)}")
    current.add_(update)
    return current


def proxy_error_sums(
    source_weight: torch.Tensor,
    quantized_weight: torch.Tensor,
    moments: ModuleMoments,
    *,
    include_fisher: bool,
    chunk_rows: int = 512,
) -> dict[str, float]:
    """Compute activation- and factorized-Fisher-weighted weight errors."""

    if source_weight.shape != quantized_weight.shape:
        raise ValueError(
            f"Weight shape mismatch: source={tuple(source_weight.shape)}, "
            f"quantized={tuple(quantized_weight.shape)}"
        )
    if source_weight.ndim != 2:
        raise ValueError(f"Expected a matrix, got shape={tuple(source_weight.shape)}")
    if chunk_rows <= 0:
        raise ValueError("chunk_rows must be positive")

    device = source_weight.device
    input_abs_square = moments.input_abs_mean().to(device=device, dtype=torch.float32).square()
    input_square = moments.input_square_mean().to(device=device, dtype=torch.float32)
    if input_abs_square.numel() != source_weight.shape[1]:
        raise ValueError("Input moment width does not match linear in_features")

    gradient_square = None
    if include_fisher:
        gradient_square = moments.gradient_square_mean().to(device=device, dtype=torch.float32)
        if gradient_square.numel() != source_weight.shape[0]:
            raise ValueError("Gradient moment width does not match linear out_features")

    activation_error = 0.0
    activation_source = 0.0
    fisher_error = 0.0
    fisher_source = 0.0
    for start in range(0, source_weight.shape[0], chunk_rows):
        end = min(start + chunk_rows, source_weight.shape[0])
        source = source_weight[start:end].float()
        quantized = quantized_weight[start:end].to(device=device, dtype=torch.float32)
        error_square = (source - quantized).square()
        source_square = source.square()
        activation_error += float((error_square * input_abs_square.unsqueeze(0)).sum().item())
        activation_source += float((source_square * input_abs_square.unsqueeze(0)).sum().item())
        if gradient_square is not None:
            fisher_weight = gradient_square[start:end].unsqueeze(1) * input_square.unsqueeze(0)
            fisher_error += float((error_square * fisher_weight).sum().item())
            fisher_source += float((source_square * fisher_weight).sum().item())

    result = {
        "activation_error_sum": activation_error,
        "activation_source_sum": activation_source,
    }
    if include_fisher:
        result.update(
            {
                "fisher_error_sum": fisher_error,
                "fisher_source_sum": fisher_source,
            }
        )
    return result


def derived_damage_metrics(
    int2: dict[str, float],
    int4: dict[str, float],
    *,
    prefix: str,
    denominator: float,
) -> dict[str, float]:
    error_key = f"{prefix}_error_sum"
    error2 = int2[error_key]
    error4 = int4[error_key]
    damage = error2 - error4
    return {
        f"int2_{prefix}_error": error2,
        f"int4_{prefix}_error": error4,
        f"{prefix}_degradation_damage": damage,
        f"relative_{prefix}_degradation_damage": damage / max(denominator, 1e-30),
        f"{prefix}_damage_fraction_of_int2_error": damage / max(error2, 1e-30),
    }
