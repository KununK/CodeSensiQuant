from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch.nn as nn


QWEN2_LINEAR_MODULES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)


def get_nested_module(root: nn.Module, path: str) -> nn.Module:
    current = root
    for part in path.split("."):
        current = getattr(current, part)
    return current


def set_nested_module(root: nn.Module, path: str, value: nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], value)


@dataclass(frozen=True)
class ArchitectureAdapter:
    name: str
    model_types: tuple[str, ...]
    linear_modules: tuple[str, ...]

    def layers(self, model: nn.Module) -> nn.ModuleList:
        return model.model.layers

    def iter_linears(self, model: nn.Module) -> Iterable[tuple[int, str, nn.Linear]]:
        for layer_index, layer in enumerate(self.layers(model)):
            for module_name in self.linear_modules:
                module = get_nested_module(layer, module_name)
                if not isinstance(module, nn.Linear):
                    raise TypeError(
                        f"Expected nn.Linear at layer {layer_index} {module_name}, "
                        f"got {type(module).__name__}"
                    )
                yield layer_index, module_name, module


QWEN2_ADAPTER = ArchitectureAdapter(
    name="qwen2",
    model_types=("qwen2", "csq_qwen2"),
    linear_modules=QWEN2_LINEAR_MODULES,
)

ADAPTERS = (QWEN2_ADAPTER,)


def resolve_adapter(model_or_config: nn.Module) -> ArchitectureAdapter:
    config = getattr(model_or_config, "config", model_or_config)
    model_type = str(getattr(config, "model_type", "")).lower()
    for adapter in ADAPTERS:
        if model_type in adapter.model_types:
            return adapter
    supported = sorted({item for adapter in ADAPTERS for item in adapter.model_types})
    raise ValueError(f"Unsupported architecture {model_type!r}; supported model types: {supported}")
