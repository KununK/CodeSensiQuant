from typing import Optional

import torch
import torch.nn.functional as F
from ...backend.utils import _dequantize_weight


def unpack_int_data(data: torch.Tensor, nbits: int) -> torch.Tensor:
    if data.dtype == torch.int8:
        return data.to(torch.int16).remainder(2**nbits).to(torch.int64)
    if data.dtype == torch.int16:
        return data.to(torch.int32).remainder(2**nbits).to(torch.int64)
    return data.to(torch.int64).remainder(2**nbits)


def dequantize_gemm(
    input: torch.Tensor,  #  [..., in_features]
    codes: torch.IntTensor,  #  [num_out_groups, num_in_groups, num_codebooks]
    codebooks: torch.Tensor,  #  [num_codebooks, codebook_size, out_group_size, in_group_size]
    scales: torch.Tensor,  #  [num_out_groups, 1, 1, 1]
    bias: Optional[torch.Tensor],
) -> torch.Tensor:
    dequantized_weight = _dequantize_weight(
        unpack_int_data(codes, codebooks.shape[1].bit_length() - 1),
        codebooks,
        scales,
    )
    return F.linear(input, dequantized_weight, bias)
