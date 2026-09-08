from __future__ import annotations

from typing import Any

from transformers import Qwen2Config, Qwen2ForCausalLM

from .adapters import get_nested_module, set_nested_module
from .inference import QuantizedLinear


class CSQConfig(Qwen2Config):
    model_type = "csq_qwen2"

    def __init__(self, csq_quantization: dict[str, Any] | None = None, **kwargs: Any):
        self.csq_quantization = csq_quantization or {}
        super().__init__(**kwargs)


class CSQForCausalLM(Qwen2ForCausalLM):
    config_class = CSQConfig

    def __init__(self, config: CSQConfig):
        super().__init__(config)
        quant = config.csq_quantization
        common = quant.get("common", {})
        for full_name, module_config in quant.get("modules", {}).items():
            if not full_name.startswith("model.layers."):
                raise ValueError(f"Invalid CSQ module path: {full_name}")
            parts = full_name.split(".")
            layer_index = int(parts[2])
            local_name = ".".join(parts[3:])
            layer = self.model.layers[layer_index]
            linear = get_nested_module(layer, local_name)
            replacement = QuantizedLinear(
                in_features=int(linear.in_features),
                out_features=int(linear.out_features),
                in_group_size=int(common["in_group_size"]),
                out_group_size=int(common["out_group_size"]),
                num_codebooks=int(common["num_codebooks"]),
                nbits_per_codebook=int(module_config["nbits_per_codebook"]),
                bias=linear.bias is not None,
                device=linear.weight.device,
                dtype=linear.weight.dtype,
            )
            set_nested_module(layer, local_name, replacement)
