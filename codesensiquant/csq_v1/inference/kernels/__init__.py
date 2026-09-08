from __future__ import annotations

from typing import Callable, Optional

import torch


def get_forward_pass_kernel(
    codebooks: torch.Tensor,
    optimize_for_training: bool,
) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]], torch.Tensor]:
    if optimize_for_training:
        from .dequantization import dequantize_gemm

        return dequantize_gemm
    if codebooks.device.type == "cuda":
        try:
            from .triton import triton_matmul

            return triton_matmul
        except (ImportError, RuntimeError):
            pass
    from .dequantization import dequantize_gemm

    return dequantize_gemm


def get_backward_pass_kernel(codebooks: torch.Tensor, optimize_for_training: bool) -> Callable:
    forward = get_forward_pass_kernel(codebooks.transpose(2, 3), optimize_for_training)

    def backward(
        grad_output: torch.Tensor,
        codes: torch.Tensor,
        codebooks: torch.Tensor,
        scales: torch.Tensor,
        bias: Optional[torch.Tensor],
    ) -> torch.Tensor:
        del bias
        return forward(
            grad_output.contiguous(),
            codes.transpose(0, 1).contiguous(),
            codebooks.transpose(2, 3).contiguous(),
            scales.transpose(0, 1).transpose(2, 3).contiguous(),
            None,
        )

    return backward
