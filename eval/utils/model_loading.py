from __future__ import annotations

import gc
from pathlib import Path
from typing import Any, Callable

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MIXED_GPTQ_PREFIX = "mixed-gptq:"
VPTQ_PREFIX = "vptq:"


def is_mixed_gptq_spec(model_name: str) -> bool:
    return model_name.startswith(MIXED_GPTQ_PREFIX)


def is_vptq_spec(model_name: str) -> bool:
    return model_name.startswith(VPTQ_PREFIX)


def parse_vptq_spec(model_name: str) -> str:
    if not is_vptq_spec(model_name):
        raise ValueError(f"Not a VPTQ spec: {model_name}")
    checkpoint = model_name[len(VPTQ_PREFIX) :].strip()
    if not checkpoint:
        raise ValueError("vptq spec must include a checkpoint path or repo ID")
    return checkpoint


def parse_layer_list(value: str) -> list[int]:
    layers: list[int] = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_text, end_text = part.split("-", 1)
            start = int(start_text)
            end = int(end_text)
            if end < start:
                raise ValueError(f"Invalid descending layer range: {part}")
            layers.extend(range(start, end + 1))
        else:
            layers.append(int(part))
    deduped = sorted(set(layers))
    if not deduped:
        raise ValueError("mixed-gptq layers must not be empty")
    return deduped


def parse_mixed_gptq_spec(model_name: str) -> dict[str, Any]:
    if not is_mixed_gptq_spec(model_name):
        raise ValueError(f"Not a mixed GPTQ spec: {model_name}")

    raw = model_name[len(MIXED_GPTQ_PREFIX) :]
    fields: dict[str, str] = {}
    for part in raw.split(";"):
        if not part:
            continue
        if "=" not in part:
            raise ValueError(
                "mixed-gptq spec items must be key=value pairs separated by ';': "
                f"{model_name}"
            )
        key, value = part.split("=", 1)
        fields[key.strip()] = value.strip()

    missing = {"base", "donor", "layers"} - set(fields)
    if missing:
        raise ValueError(f"mixed-gptq spec missing required fields: {sorted(missing)}")

    return {
        "base": fields["base"],
        "donor": fields["donor"],
        "layers": parse_layer_list(fields["layers"]),
        "tokenizer": fields.get("tokenizer", fields["base"]),
        "label": fields.get("label", ""),
        "backend": fields.get("backend", "triton"),
    }


def _resolve_model_path(path: str) -> str:
    local_path = Path(path)
    if local_path.exists():
        return str(local_path)
    return path


def _transformer_layers(model: Any) -> Any:
    candidates = (
        ("model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
    )
    for parent_name, layers_name in candidates:
        parent = getattr(model, parent_name, None)
        if parent is not None and hasattr(parent, layers_name):
            return getattr(parent, layers_name)
    raise ValueError("Could not locate transformer block list on model")


def _load_plain_model(model_name: str, model_kwargs: dict[str, Any]) -> Any:
    with torch.no_grad():
        return AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)


def _load_vptq_model(model_name: str, model_kwargs: dict[str, Any]) -> Any:
    from vptq.layers.model_base import (
        AutoModelForCausalLM as VPTQAutoModelForCausalLM,
    )

    kwargs = {
        "device_map": model_kwargs.get("device_map", "auto"),
        "trust_remote_code": model_kwargs.get("trust_remote_code", False),
    }
    dtype = model_kwargs.get("dtype", "auto")
    if dtype != "auto":
        kwargs["dtype"] = dtype
    with torch.no_grad():
        return VPTQAutoModelForCausalLM.from_pretrained(model_name, **kwargs)


def _load_gptq_model(model_name: str, model_kwargs: dict[str, Any], backend: str) -> Any:
    from gptqmodel import BACKEND, GPTQModel

    wrapper = GPTQModel.load(
        model_name,
        backend=BACKEND(backend),
        dtype=model_kwargs.get("dtype", "auto"),
        device_map=model_kwargs.get("device_map", "auto"),
        trust_remote_code=model_kwargs.get("trust_remote_code", False),
    )
    return wrapper.model


def _load_mixed_gptq_model(spec: dict[str, Any], model_kwargs: dict[str, Any]) -> Any:
    base_name = _resolve_model_path(spec["base"])
    donor_name = _resolve_model_path(spec["donor"])
    layers_to_restore = spec["layers"]
    backend = spec["backend"]

    base_model = _load_gptq_model(base_name, model_kwargs, backend)
    donor_model = _load_gptq_model(donor_name, model_kwargs, backend)

    base_layers = _transformer_layers(base_model)
    donor_layers = _transformer_layers(donor_model)
    if len(base_layers) != len(donor_layers):
        raise ValueError(
            f"Base/donor layer count mismatch: {len(base_layers)} vs {len(donor_layers)}"
        )

    for layer in layers_to_restore:
        if layer < 0 or layer >= len(base_layers):
            raise ValueError(f"Layer index {layer} out of range 0..{len(base_layers) - 1}")
        base_layers[layer] = donor_layers[layer]

    base_model.config.codesensiquant_mixed_gptq = {
        "base": spec["base"],
        "donor": spec["donor"],
        "layers": layers_to_restore,
        "backend": backend,
        "strategy": "restore_transformer_blocks_from_donor",
    }

    del donor_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return base_model


def load_model_and_tokenizer_from_config(
    cfg: dict[str, Any],
    dtypes: dict[str, Any],
    build_quantization_config: Callable[[dict[str, Any]], Any | None],
) -> tuple[Any, Any]:
    model_cfg = cfg["model"]
    model_name = model_cfg["name_or_path"]
    mixed_spec = (
        parse_mixed_gptq_spec(model_name) if is_mixed_gptq_spec(model_name) else None
    )
    vptq_checkpoint = (
        parse_vptq_spec(model_name) if is_vptq_spec(model_name) else None
    )
    tokenizer_name = (
        mixed_spec["tokenizer"]
        if mixed_spec
        else vptq_checkpoint
        if vptq_checkpoint
        else model_name
    )
    tokenizer_name = _resolve_model_path(tokenizer_name)

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name,
        trust_remote_code=model_cfg.get("trust_remote_code", False),
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict[str, Any] = {
        "dtype": dtypes[model_cfg.get("dtype", "auto")],
        "device_map": model_cfg.get("device_map", "auto"),
        "trust_remote_code": model_cfg.get("trust_remote_code", False),
        "low_cpu_mem_usage": True,
    }
    quantization_config = build_quantization_config(cfg)
    if quantization_config is not None:
        if mixed_spec is not None or vptq_checkpoint is not None:
            raise ValueError("mixed-gptq and vptq specs must use quantization.type=none")
        model_kwargs["quantization_config"] = quantization_config

    if vptq_checkpoint is not None:
        model = _load_vptq_model(_resolve_model_path(vptq_checkpoint), model_kwargs)
    elif mixed_spec is None:
        model = _load_plain_model(_resolve_model_path(model_name), model_kwargs)
    else:
        model = _load_mixed_gptq_model(mixed_spec, model_kwargs)

    model.requires_grad_(False)
    model.eval()
    return model, tokenizer
