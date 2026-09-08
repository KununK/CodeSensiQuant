from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from .adapters import get_nested_module, set_nested_module
from .backend.aq import QuantizedLinear, QuantizedWeight


LAYER_STATE_FORMAT = "codesensiquant-layer-state-v1"


def quant_config_from_args(args: Any) -> dict[str, Any]:
    return {
        "out_group_size": int(args.out_group_size),
        "in_group_size": int(args.in_group_size),
        "num_codebooks": int(args.num_codebooks),
        "codebook_value_nbits": int(args.codebook_value_nbits),
        "codebook_value_num_groups": int(args.codebook_value_num_groups),
        "scale_nbits": int(args.scale_nbits),
        "base_nbits_per_codebook": int(args.csq_base_nbits_per_codebook),
        "sensitive_nbits_per_codebook": int(args.csq_sensitive_nbits_per_codebook),
    }


def make_layer_payload(
    *, layer: nn.Module, layer_index: int, module_bits: dict[str, int], quant_config: dict[str, Any]
) -> dict[str, Any]:
    return {
        "format": LAYER_STATE_FORMAT,
        "layer_index": int(layer_index),
        "module_bits": dict(sorted(module_bits.items())),
        "quant_config": quant_config,
        "state_dict": layer.state_dict(),
    }


def _empty_quantized_weight(linear: nn.Linear, bit: int, config: dict[str, Any]) -> QuantizedWeight:
    nbits = (
        int(config["sensitive_nbits_per_codebook"])
        if bit == 2
        else int(config["base_nbits_per_codebook"])
    )
    out_features, in_features = linear.weight.shape
    in_group = int(config["in_group_size"])
    out_group = int(config["out_group_size"])
    num_codebooks = int(config["num_codebooks"])
    dtype, device = linear.weight.dtype, linear.weight.device
    result = QuantizedWeight.__new__(QuantizedWeight)
    nn.Module.__init__(result)
    result.out_features, result.in_features = int(out_features), int(in_features)
    result.out_group_size, result.in_group_size = out_group, in_group
    result.num_codebooks, result.nbits_per_codebook = num_codebooks, nbits
    result.codebook_size = 2**nbits
    result.codebook_value_nbits = int(config["codebook_value_nbits"])
    result.codebook_value_num_groups = int(config["codebook_value_num_groups"])
    result.codebook_value_clusters = None
    result.scale_nbits = int(config["scale_nbits"])
    result.scales_are_lossless = True
    result.straight_through_gradient = None
    result.scales_clusters = result.scales_indices = None
    result.codebooks = nn.Parameter(
        torch.empty(num_codebooks, 2**nbits, out_group, in_group, dtype=dtype, device=device)
    )
    result.codes = nn.Parameter(
        torch.empty(out_features // out_group, in_features // in_group, num_codebooks, dtype=torch.int32, device=device),
        requires_grad=False,
    )
    result.codes_storage = None
    scale_shape = (out_features // out_group, 1, 1, 1)
    result.scales = nn.Parameter(torch.empty(*scale_shape, dtype=dtype, device=device))
    return result


def materialize_training_linears(
    layer: nn.Module, module_bits: dict[str, int], quant_config: dict[str, Any]
) -> nn.Module:
    for name, bit in module_bits.items():
        linear = get_nested_module(layer, name)
        quantized = _empty_quantized_weight(linear, int(bit), quant_config)
        set_nested_module(layer, name, QuantizedLinear(quantized, linear.bias))
    return layer


def load_layer_payload(layer: nn.Module, payload: dict[str, Any]) -> nn.Module:
    if payload.get("format") != LAYER_STATE_FORMAT:
        raise ValueError(f"Unsupported layer payload: {payload.get('format')}")
    materialize_training_linears(layer, payload["module_bits"], payload["quant_config"])
    layer.load_state_dict(payload["state_dict"], strict=True)
    return layer


def signed_code_dtype(nbits: int) -> torch.dtype:
    if nbits <= 8:
        return torch.int8
    if nbits <= 16:
        return torch.int16
    if nbits <= 32:
        return torch.int32
    raise ValueError(f"Unsupported code width: {nbits}")


def pack_codes(codes: torch.Tensor, nbits: int) -> torch.Tensor:
    values = codes.detach().to(torch.int64).clone()
    values[values >= 2 ** (nbits - 1)] -= 2**nbits
    return values.to(signed_code_dtype(nbits))
