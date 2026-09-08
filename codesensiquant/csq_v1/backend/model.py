from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedModel


QWEN2_MODEL_TYPES = ("qwen2", "csq_qwen2")


@contextmanager
def suspend_nn_inits():
    """Avoid redundant random initialization before pretrained weights are loaded."""

    def skip(*_args: Any, **_kwargs: Any) -> None:
        return None

    saved = torch.nn.init.kaiming_uniform_, torch.nn.init.uniform_, torch.nn.init.normal_
    torch.nn.init.kaiming_uniform_ = torch.nn.init.uniform_ = torch.nn.init.normal_ = skip
    try:
        yield
    finally:
        torch.nn.init.kaiming_uniform_, torch.nn.init.uniform_, torch.nn.init.normal_ = saved


def get_model(
    model_path: str,
    load_quantized: None = None,
    dtype: str | torch.dtype = "auto",
    device_map: None = None,
    attn_implementation: str | None = None,
    trust_remote_code: bool = False,
) -> PreTrainedModel:
    """Load the FP source model on CPU for sequential, block-wise quantization."""
    if load_quantized is not None:
        raise ValueError("CSQ source loading does not accept an already quantized checkpoint")
    if device_map is not None:
        raise ValueError("CSQ v1 manages block placement itself; device_map must be None")
    if dtype == "auto":
        config = AutoConfig.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        dtype = getattr(config, "torch_dtype", None) or "auto"
    elif isinstance(dtype, str):
        dtype = getattr(torch, dtype)

    model_kwargs: dict[str, Any] = {}
    if attn_implementation is not None:
        model_kwargs["attn_implementation"] = attn_implementation
    with suspend_nn_inits():
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=trust_remote_code,
            dtype=dtype,
            device_map=None,
            low_cpu_mem_usage=True,
            **model_kwargs,
        )
    if model.config.model_type not in QWEN2_MODEL_TYPES:
        raise ValueError(
            f"Unsupported source architecture {model.config.model_type!r}; CSQ v1 currently supports Qwen2/Qwen2.5"
        )
    print("Source model loaded successfully", flush=True)
    return model


def get_layers(model: nn.Module) -> nn.ModuleList:
    if model.config.model_type not in QWEN2_MODEL_TYPES:
        raise ValueError(f"Unsupported source architecture: {model.config.model_type!r}")
    return model.model.layers


def find_sublayers(
    module: nn.Module,
    layers: tuple[type[nn.Module], ...] = (nn.Linear,),
) -> dict[str, nn.Module]:
    return {name: layer for name, layer in module.named_modules() if isinstance(layer, layers)}


def get_sequential_groups(model: nn.Module) -> list[list[str]]:
    if model.config.model_type not in QWEN2_MODEL_TYPES:
        raise ValueError(f"Unsupported source architecture: {model.config.model_type!r}")
    return [
        ["self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj"],
        ["self_attn.o_proj"],
        ["mlp.up_proj", "mlp.gate_proj"],
        ["mlp.down_proj"],
    ]


def save_not_quantized_weights(model: nn.Module, save_dir: str) -> None:
    layer_parameters = {parameter for layer in get_layers(model) for parameter in layer.parameters()}
    state = {
        name: parameter
        for name, parameter in model.named_parameters()
        if parameter not in layer_parameters
    }
    torch.save(state, os.path.join(save_dir, "not_quantized_weights.pt"))
