from __future__ import annotations

import gc
import json
import re
from pathlib import Path
from typing import Any, Callable

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer


MIXED_GPTQ_PREFIX = "mixed-gptq:"
MIXED_AQLM_PREFIX = "mixed-aqlm:"
MIXED_AQLM_GROUP_PREFIX = "mixed-aqlm-group:"
VPTQ_PREFIX = "vptq:"


def is_mixed_gptq_spec(model_name: str) -> bool:
    return model_name.startswith(MIXED_GPTQ_PREFIX)


def is_mixed_aqlm_spec(model_name: str) -> bool:
    return model_name.startswith(MIXED_AQLM_PREFIX)


def is_mixed_aqlm_group_spec(model_name: str) -> bool:
    return model_name.startswith(MIXED_AQLM_GROUP_PREFIX)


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
        raise ValueError("mixed model layers must not be empty")
    return deduped


def parse_module_list(value: str) -> list[str] | None:
    value = value.strip()
    if not value or value == "all":
        return None

    modules = []
    for part in value.split(","):
        module = part.strip()
        if not module:
            continue
        modules.append(module)

    deduped = sorted(set(modules))
    if not deduped:
        raise ValueError("mixed model modules must not be empty")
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
        if key.strip() in fields:
            raise ValueError(f"Duplicate mixed-gptq field: {key.strip()}")
        fields[key.strip()] = value.strip()

    if not fields.get("base"):
        raise ValueError("mixed-gptq spec requires a nonempty base")
    for key in fields:
        if key not in {"base", "tokenizer", "label", "backend"} and not re.fullmatch(
                r"(?:donor|layers|modules)\d*", key):
            raise ValueError(f"Unknown mixed-gptq field: {key}")
        if key.startswith("modules"):
            suffix = key[len("modules"):]
            if not all(fields.get(prefix + suffix) for prefix in ("donor", "layers")):
                raise ValueError(f"mixed-gptq {key} requires matching donor/layers")
    # A base-only spec pins the same GPTQ backend for uniform-bit baselines.
    replacement_fields = any(re.fullmatch(r"(?:donor|layers|modules)\d*", key) for key in fields)
    if replacement_fields:
        try:
            result = parse_mixed_aqlm_spec(MIXED_AQLM_PREFIX + raw)
        except ValueError as exc:
            raise ValueError(str(exc).replace("mixed-aqlm", "mixed-gptq")) from exc
    else:
        result = {"base": fields["base"], "donor": fields["base"], "layers": [],
                  "replacements": [], "tokenizer": fields.get("tokenizer", fields["base"]),
                  "label": fields.get("label", "")}
    result["backend"] = fields.get("backend", "triton")
    return result


def parse_mixed_aqlm_spec(model_name: str) -> dict[str, Any]:
    if not is_mixed_aqlm_spec(model_name):
        raise ValueError(f"Not a mixed AQLM spec: {model_name}")

    raw = model_name[len(MIXED_AQLM_PREFIX) :]
    fields: dict[str, str] = {}
    for part in raw.split(";"):
        if not part:
            continue
        if "=" not in part:
            raise ValueError(
                "mixed-aqlm spec items must be key=value pairs separated by ';': "
                f"{model_name}"
            )
        key, value = part.split("=", 1)
        fields[key.strip()] = value.strip()

    missing = {"base"} - set(fields)
    if missing:
        raise ValueError(f"mixed-aqlm spec missing required fields: {sorted(missing)}")

    replacements: list[dict[str, Any]] = []

    suffixes: list[str] = []
    if "donor" in fields or "layers" in fields:
        suffixes.append("")
    numbered_suffix_set: set[str] = set()
    for key in fields:
        for prefix in ("donor", "layers"):
            match = re.fullmatch(rf"{prefix}(\d+)", key)
            if match:
                numbered_suffix_set.add(match.group(1))
    numbered_suffixes = sorted(numbered_suffix_set, key=int)
    suffixes.extend(numbered_suffixes)

    for suffix in suffixes:
        if suffix == "":
            donor_key = "donor"
            layers_key = "layers"
            modules_key = "modules"
            label = fields.get("label", "donor")
        else:
            donor_key = f"donor{suffix}"
            layers_key = f"layers{suffix}"
            modules_key = f"modules{suffix}"
            label = suffix
        if donor_key not in fields and layers_key not in fields:
            continue
        missing_replacement = {donor_key, layers_key} - set(fields)
        if missing_replacement:
            raise ValueError(
                f"mixed-aqlm replacement {suffix} missing required fields: {sorted(missing_replacement)}"
            )
        modules = parse_module_list(fields.get(modules_key, fields.get("modules", "")))
        replacements.append(
            {
                "label": label,
                "donor": fields[donor_key],
                "layers": parse_layer_list(fields[layers_key]),
                "modules": modules,
            }
        )

    if not replacements:
        raise ValueError(
            "mixed-aqlm spec must include donor/layers or donorN/layersN replacement fields"
        )

    union_layers = sorted({layer for item in replacements for layer in item["layers"]})
    return {
        "base": fields["base"],
        "donor": replacements[0]["donor"],
        "layers": union_layers,
        "replacements": replacements,
        "tokenizer": fields.get("tokenizer", fields["base"]),
        "label": fields.get("label", ""),
    }


def parse_mixed_aqlm_group_spec(model_name: str) -> dict[str, Any]:
    if not is_mixed_aqlm_group_spec(model_name):
        raise ValueError(f"Not a group-mixed AQLM spec: {model_name}")

    raw = model_name[len(MIXED_AQLM_GROUP_PREFIX) :]
    fields: dict[str, str] = {}
    for part in raw.split(";"):
        if not part:
            continue
        if "=" not in part:
            raise ValueError(
                "mixed-aqlm-group spec items must be key=value pairs separated by ';': "
                f"{model_name}"
            )
        key, value = part.split("=", 1)
        fields[key.strip()] = value.strip()

    missing = {"base", "donor", "plan"} - set(fields)
    if missing:
        raise ValueError(f"mixed-aqlm-group spec missing required fields: {sorted(missing)}")

    return {
        "base": fields["base"],
        "donor": fields["donor"],
        "plan": fields["plan"],
        "tokenizer": fields.get("tokenizer", fields["base"]),
        "label": fields.get("label", ""),
    }


def _resolve_model_path(path: str) -> str:
    local_path = Path(path)
    try:
        if local_path.exists():
            return str(local_path)
    except OSError:
        # Virtual model specs and long remote identifiers are not filesystem paths.
        pass
    return path


def _is_local_csq_checkpoint(path: str) -> bool:
    config_path = Path(path) / "config.json"
    try:
        if not config_path.is_file():
            return False
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    csq_config = config.get("csq_quantization")
    return isinstance(csq_config, dict) and str(csq_config.get("format", "")).startswith(
        "codesensiquant-"
    )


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


def _get_nested_module(module: Any, module_path: str) -> Any:
    current = module
    for part in module_path.split("."):
        if not hasattr(current, part):
            raise ValueError(f"Could not locate module path {module_path!r}")
        current = getattr(current, part)
    return current


def _set_nested_module(module: Any, module_path: str, replacement: Any) -> None:
    parent_path, _, leaf_name = module_path.rpartition(".")
    parent = _get_nested_module(module, parent_path) if parent_path else module
    if not hasattr(parent, leaf_name):
        raise ValueError(f"Could not locate module path {module_path!r}")
    setattr(parent, leaf_name, replacement)


def _module_device(module: Any) -> torch.device:
    for tensor in list(module.parameters(recurse=False)) + list(module.buffers(recurse=False)):
        return tensor.device
    for tensor in list(module.parameters()) + list(module.buffers()):
        return tensor.device
    return torch.device("cpu")


class OutputChannelGroupMixedLinear(nn.Module):
    """Use donor output channels for selected groups and base channels elsewhere."""

    def __init__(
        self,
        base_module: nn.Module,
        donor_module: nn.Module,
        channels: list[int],
    ) -> None:
        super().__init__()
        if not channels:
            raise ValueError("OutputChannelGroupMixedLinear requires at least one channel")
        self.base_module = base_module
        self.donor_module = donor_module.to(_module_device(base_module))
        self.in_features = getattr(base_module, "in_features", None)
        self.out_features = getattr(base_module, "out_features", None)
        self.bias = getattr(base_module, "bias", None)
        self.register_buffer("channels", torch.tensor(sorted(set(channels)), dtype=torch.long))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        base_output = self.base_module(inputs)
        donor_output = self.donor_module(inputs)
        channels = self.channels.to(base_output.device)
        mixed_output = base_output.clone()
        mixed_output[..., channels] = donor_output[..., channels].to(mixed_output.dtype)
        return mixed_output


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


def _restore_transformer_blocks(
    base_model: Any,
    donor_model: Any,
    layers_to_restore: list[int],
    modules_to_restore: list[str] | None = None,
) -> None:
    base_layers = _transformer_layers(base_model)
    donor_layers = _transformer_layers(donor_model)
    if len(base_layers) != len(donor_layers):
        raise ValueError(
            f"Base/donor layer count mismatch: {len(base_layers)} vs {len(donor_layers)}"
        )

    for layer in layers_to_restore:
        if layer < 0 or layer >= len(base_layers):
            raise ValueError(f"Layer index {layer} out of range 0..{len(base_layers) - 1}")
        if modules_to_restore is None:
            base_layers[layer] = donor_layers[layer]
            continue
        for module_name in modules_to_restore:
            _set_nested_module(
                base_layers[layer],
                module_name,
                _get_nested_module(donor_layers[layer], module_name),
            )


def _cleanup_donor_model(donor_model: Any) -> None:
    del donor_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _module_paths_overlap(left: str, right: str) -> bool:
    return left == right or left.startswith(f"{right}.") or right.startswith(f"{left}.")


def _has_cross_donor_replacement_overlap(
    resolved_replacements: list[tuple[str, dict[str, Any]]],
) -> bool:
    full_layer_donor: dict[int, str] = {}
    module_donors_by_layer: dict[int, list[tuple[str, str]]] = {}

    for donor_name, replacement in resolved_replacements:
        modules = replacement.get("modules")
        for layer in replacement["layers"]:
            if modules is None:
                previous_full_donor = full_layer_donor.get(layer)
                if previous_full_donor is not None and previous_full_donor != donor_name:
                    return True
                for _, previous_module_donor in module_donors_by_layer.get(layer, []):
                    if previous_module_donor != donor_name:
                        return True
                full_layer_donor[layer] = donor_name
                continue

            previous_full_donor = full_layer_donor.get(layer)
            if previous_full_donor is not None and previous_full_donor != donor_name:
                return True
            layer_module_donors = module_donors_by_layer.setdefault(layer, [])
            for module_name in modules:
                for previous_module_name, previous_module_donor in layer_module_donors:
                    if (
                        previous_module_donor != donor_name
                        and _module_paths_overlap(module_name, previous_module_name)
                    ):
                        return True
                layer_module_donors.append((module_name, donor_name))

    return False


def _load_mixed_gptq_model(spec: dict[str, Any], model_kwargs: dict[str, Any]) -> Any:
    base_name = _resolve_model_path(spec["base"])
    layers_to_restore = spec["layers"]
    backend = spec["backend"]

    base_model = _load_gptq_model(base_name, model_kwargs, backend)
    replacements = spec.get("replacements", [
        {"donor": spec["donor"], "layers": layers_to_restore, "modules": None}])
    resolved = [(_resolve_model_path(item["donor"]), item) for item in replacements]
    if _has_cross_donor_replacement_overlap(resolved):
        groups = [[entry] for entry in resolved]
    else:
        grouped: dict[str, list[tuple[str, dict[str, Any]]]] = {}
        for entry in resolved:
            grouped.setdefault(entry[0], []).append(entry)
        groups = list(grouped.values())
    for group in groups:
        donor_model = _load_gptq_model(group[0][0], model_kwargs, backend)
        for _, replacement in group:
            _restore_transformer_blocks(base_model, donor_model, replacement["layers"],
                                        replacement.get("modules"))
        del donor_model
        # GPTQModel/Accelerate can leave cycles. Collect only after dropping the
        # caller's reference, otherwise unselected donor weights stay on CUDA.
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    base_model.config.codesensiquant_mixed_gptq = {
        "base": spec["base"],
        "donor": spec["donor"],
        "layers": layers_to_restore,
        "replacements": replacements,
        "backend": backend,
        "strategy": "restore_transformer_blocks_or_modules_from_donor",
    }

    return base_model


def _load_mixed_aqlm_model(spec: dict[str, Any], model_kwargs: dict[str, Any]) -> Any:
    base_name = _resolve_model_path(spec["base"])

    base_model = _load_plain_model(base_name, model_kwargs)

    strategy = "restore_transformer_blocks_or_modules_from_grouped_donors"
    resolved_replacements = [
        (_resolve_model_path(replacement["donor"]), replacement)
        for replacement in spec["replacements"]
    ]

    if _has_cross_donor_replacement_overlap(resolved_replacements):
        strategy = "restore_transformer_blocks_or_modules_from_sequential_donors"
        for donor_name, replacement in resolved_replacements:
            donor_model = _load_plain_model(donor_name, model_kwargs)
            _restore_transformer_blocks(
                base_model,
                donor_model,
                replacement["layers"],
                replacement.get("modules"),
            )
            _cleanup_donor_model(donor_model)
    else:
        replacements_by_donor: dict[str, list[dict[str, Any]]] = {}
        for donor_name, replacement in resolved_replacements:
            replacements_by_donor.setdefault(donor_name, []).append(replacement)

        for donor_name, replacements in replacements_by_donor.items():
            donor_model = _load_plain_model(donor_name, model_kwargs)
            for replacement in replacements:
                _restore_transformer_blocks(
                    base_model,
                    donor_model,
                    replacement["layers"],
                    replacement.get("modules"),
                )
            _cleanup_donor_model(donor_model)

    base_model.config.codesensiquant_mixed_aqlm = {
        "base": spec["base"],
        "donor": spec["donor"],
        "layers": spec["layers"],
        "replacements": spec["replacements"],
        "strategy": strategy,
    }

    return base_model


def _channels_from_group_entry(entry: dict[str, Any], out_features: int) -> list[int]:
    if "channels" in entry:
        channels = [int(channel) for channel in entry["channels"]]
    else:
        group_size = int(entry["group_size"])
        channels = []
        for group in entry.get("groups", []):
            group = int(group)
            start = group * group_size
            end = min(start + group_size, out_features)
            if start >= out_features:
                raise ValueError(
                    f"Group {group} with group_size={group_size} starts beyond out_features={out_features}"
                )
            channels.extend(range(start, end))

    deduped = sorted(set(channels))
    if not deduped:
        raise ValueError(f"Group plan entry has no channels: {entry}")
    if deduped[0] < 0 or deduped[-1] >= out_features:
        raise ValueError(
            f"Group plan channel range {deduped[0]}..{deduped[-1]} out of 0..{out_features - 1}"
        )
    return deduped


def _load_group_plan(plan_path: str) -> list[dict[str, Any]]:
    path = Path(_resolve_model_path(plan_path))
    with path.open("r", encoding="utf-8") as f:
        plan = json.load(f)
    if isinstance(plan, dict):
        entries = plan.get("entries")
    else:
        entries = plan
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"mixed-aqlm-group plan must contain a non-empty entries list: {plan_path}")
    return entries


def _load_mixed_aqlm_group_model(spec: dict[str, Any], model_kwargs: dict[str, Any]) -> Any:
    base_name = _resolve_model_path(spec["base"])
    donor_name = _resolve_model_path(spec["donor"])
    entries = _load_group_plan(spec["plan"])

    base_model = _load_plain_model(base_name, model_kwargs)
    donor_model = _load_plain_model(donor_name, model_kwargs)
    base_layers = _transformer_layers(base_model)
    donor_layers = _transformer_layers(donor_model)

    applied: list[dict[str, Any]] = []
    for entry in entries:
        layer = int(entry["layer"])
        module_name = str(entry["module"])
        if layer < 0 or layer >= len(base_layers):
            raise ValueError(f"Layer index {layer} out of range 0..{len(base_layers) - 1}")
        base_module = _get_nested_module(base_layers[layer], module_name)
        donor_module = _get_nested_module(donor_layers[layer], module_name)
        out_features = int(getattr(base_module, "out_features"))
        channels = _channels_from_group_entry(entry, out_features)
        _set_nested_module(
            base_layers[layer],
            module_name,
            OutputChannelGroupMixedLinear(base_module, donor_module, channels),
        )
        applied.append(
            {
                "layer": layer,
                "module": module_name,
                "num_channels": len(channels),
                "out_features": out_features,
            }
        )

    base_model.config.codesensiquant_mixed_aqlm_group = {
        "base": spec["base"],
        "donor": spec["donor"],
        "plan": spec["plan"],
        "applied": applied,
        "strategy": "restore_output_channel_groups_from_donor",
    }

    _cleanup_donor_model(donor_model)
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
    mixed_aqlm_spec = (
        parse_mixed_aqlm_spec(model_name) if is_mixed_aqlm_spec(model_name) else None
    )
    mixed_aqlm_group_spec = (
        parse_mixed_aqlm_group_spec(model_name)
        if is_mixed_aqlm_group_spec(model_name)
        else None
    )
    if sum(x is not None for x in (mixed_spec, mixed_aqlm_spec, mixed_aqlm_group_spec)) > 1:
        raise ValueError("A model spec cannot use more than one mixed model prefix")
    vptq_checkpoint = (
        parse_vptq_spec(model_name) if is_vptq_spec(model_name) else None
    )
    tokenizer_name = (
        mixed_spec["tokenizer"]
        if mixed_spec
        else mixed_aqlm_spec["tokenizer"]
        if mixed_aqlm_spec
        else mixed_aqlm_group_spec["tokenizer"]
        if mixed_aqlm_group_spec
        else vptq_checkpoint
        if vptq_checkpoint
        else model_name
    )
    tokenizer_name = _resolve_model_path(tokenizer_name)
    virtual_model_spec = any(
        item is not None
        for item in (mixed_spec, mixed_aqlm_spec, mixed_aqlm_group_spec, vptq_checkpoint)
    )
    resolved_model_name = model_name if virtual_model_spec else _resolve_model_path(model_name)
    trust_remote_code = bool(model_cfg.get("trust_remote_code", False)) or (
        not virtual_model_spec and _is_local_csq_checkpoint(resolved_model_name)
    )

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name,
        trust_remote_code=trust_remote_code,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict[str, Any] = {
        "dtype": dtypes[model_cfg.get("dtype", "auto")],
        "device_map": model_cfg.get("device_map", "auto"),
        "trust_remote_code": trust_remote_code,
        "low_cpu_mem_usage": True,
    }
    quantization_config = build_quantization_config(cfg)
    if quantization_config is not None:
        if (
            mixed_spec is not None
            or mixed_aqlm_spec is not None
            or mixed_aqlm_group_spec is not None
            or vptq_checkpoint is not None
        ):
            raise ValueError("mixed and vptq specs must use quantization.type=none")
        model_kwargs["quantization_config"] = quantization_config

    if vptq_checkpoint is not None:
        model = _load_vptq_model(_resolve_model_path(vptq_checkpoint), model_kwargs)
    elif mixed_spec is not None:
        model = _load_mixed_gptq_model(mixed_spec, model_kwargs)
    elif mixed_aqlm_spec is not None:
        model = _load_mixed_aqlm_model(mixed_aqlm_spec, model_kwargs)
    elif mixed_aqlm_group_spec is not None:
        model = _load_mixed_aqlm_group_model(mixed_aqlm_group_spec, model_kwargs)
    else:
        model = _load_plain_model(resolved_model_name, model_kwargs)

    model.requires_grad_(False)
    model.eval()
    return model, tokenizer
