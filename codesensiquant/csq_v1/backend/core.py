from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn
from tqdm.auto import trange
from transformers import PreTrainedModel

from .engine import AQEngine
from .model import find_sublayers, get_layers
from .utils import block_hidden_states


@torch.no_grad()
def get_inps(
    model: PreTrainedModel,
    data: Sequence,
    model_seqlen: int,
    devices: Sequence[torch.device],
    offload_activations: bool,
) -> tuple[Sequence[torch.Tensor], dict[str, Any]]:
    """Capture inputs and forward arguments received by the first transformer block."""
    if len(devices) != 1:
        raise NotImplementedError("CSQ v1 currently quantizes on one device")
    print("catching layer inputs from data", flush=True)
    layers = get_layers(model)
    storage_device = torch.device("cpu") if offload_activations else devices[0]
    if isinstance(data, torch.Tensor) and data.shape[0] == 1:
        count = data.numel() // model_seqlen
        data = [data[:, index * model_seqlen : (index + 1) * model_seqlen] for index in range(count)]
    normalized_data = []
    for sample in data:
        if isinstance(sample, (list, tuple)):
            sample = sample[0]
        if not isinstance(sample, torch.Tensor):
            raise TypeError(f"Unsupported calibration sample: {type(sample).__name__}")
        normalized_data.append(sample)
    data = normalized_data
    if not data or not all(sample.shape[1] == model_seqlen for sample in data):
        raise ValueError(f"Calibration samples must all have sequence length {model_seqlen}")

    embeddings = model.get_input_embeddings()
    embedding_device = embeddings.weight.device
    layer_device = next(layers[0].parameters()).device
    rotary = getattr(getattr(model, "model", None), "rotary_emb", None)
    rotary_device = None
    if rotary is not None:
        rotary_tensors = list(rotary.parameters()) + list(rotary.buffers())
        rotary_device = rotary_tensors[0].device if rotary_tensors else torch.device("cpu")
        rotary.to(devices[0])
    embeddings.to(devices[0])
    layers[0] = layers[0].to(devices[0])
    dtype = next(model.parameters()).dtype
    captured = torch.zeros(
        len(data), model_seqlen, model.config.hidden_size, dtype=dtype, device=storage_device,
        pin_memory=offload_activations,
    )
    cache: dict[str, Any] = {
        "index": 0,
        "attention_mask": None,
        "position_ids": None,
        "position_embeddings": None,
    }

    class CaptureComplete(Exception):
        pass

    class Catcher(nn.Module):
        def __init__(self, module: nn.Module):
            super().__init__()
            self.module = module

        def forward(self, hidden_states: torch.Tensor, **kwargs: Any) -> None:
            captured[cache["index"]].copy_(hidden_states[0].to(storage_device), non_blocking=True)
            cache["index"] += 1
            cache["attention_mask"] = kwargs.get("attention_mask")
            cache["position_ids"] = kwargs.get("position_ids")
            cache["position_embeddings"] = kwargs.get("position_embeddings")
            raise CaptureComplete()

    layers[0] = Catcher(layers[0])
    try:
        for sample in data:
            sample = sample.to(devices[0])
            try:
                model(sample, attention_mask=torch.ones_like(sample), use_cache=False)
            except CaptureComplete:
                pass
    finally:
        layers[0] = layers[0].module
        layers[0].to(layer_device)
        embeddings.to(embedding_device)
        if rotary is not None and rotary_device is not None:
            rotary.to(rotary_device)
        torch.cuda.empty_cache()
    if cache["index"] != len(data):
        raise RuntimeError(f"Captured {cache['index']} of {len(data)} calibration samples")
    return [captured], {
        "attention_mask": cache["attention_mask"],
        "position_ids": cache["position_ids"],
        "position_embeddings": cache["position_embeddings"],
    }


@torch.no_grad()
def init_aq_engines(
    layer: nn.Module,
    names: Sequence[str],
    inps_tensor: torch.Tensor,
    outs_tensor: torch.Tensor,
    **forward_args: Any,
) -> dict[str, AQEngine]:
    """Accumulate input second moments and original outputs for selected linear modules."""
    device = next(layer.parameters()).device
    all_sublayers = find_sublayers(layer)
    subset = {name: all_sublayers[name] for name in names}
    if not subset:
        raise ValueError("No linear modules selected for quantization")
    handlers = {name: AQEngine(module) for name, module in subset.items()}
    by_module = {handler.layer: handler for handler in handlers.values()}
    for module in list(layer.modules()):
        for child_name, child in list(module.named_children()):
            if child in by_module:
                setattr(module, child_name, _InputAccumulator(child, by_module[child]))
    try:
        for index in trange(len(inps_tensor), desc="calc outs before quantization", leave=False):
            output = block_hidden_states(layer(inps_tensor[index].to(device).unsqueeze(0), **forward_args))
            outs_tensor[index].copy_(output.reshape_as(outs_tensor[index]), non_blocking=True)
    finally:
        for module in list(layer.modules()):
            for child_name, child in list(module.named_children()):
                if isinstance(child, _InputAccumulator):
                    setattr(module, child_name, child.wrapped_layer)
    return handlers


class _InputAccumulator(nn.Module):
    def __init__(self, layer: nn.Module, handler: AQEngine):
        super().__init__()
        self.wrapped_layer = layer
        self.handler = handler

    def forward(self, inputs: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        self.handler.add_batch(inputs)
        return self.wrapped_layer(inputs, *args, **kwargs)


@torch.no_grad()
def update_outs(
    layer: nn.Module,
    inps_tensor: torch.Tensor,
    outs_tensor: torch.Tensor,
    compute_mse: bool,
    **forward_args: Any,
) -> list[float]:
    """Propagate calibration activations through a quantized block."""
    device = next(layer.parameters()).device
    losses = []
    for index in trange(len(inps_tensor), desc="calc outs after quantization", leave=False):
        output = block_hidden_states(layer(inps_tensor[index].to(device).unsqueeze(0), **forward_args))
        output = output.reshape_as(outs_tensor[index])
        if compute_mse:
            target = outs_tensor[index].to(device)
            loss = (output - target).float().square().mean()
            loss /= output.float().square().mean().clamp(min=1e-6)
            losses.append(loss.item())
        outs_tensor[index].copy_(output, non_blocking=True)
    return losses
