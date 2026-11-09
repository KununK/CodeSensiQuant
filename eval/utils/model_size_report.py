from __future__ import annotations

import argparse
import csv
import fnmatch
import gc
import json
import math
import os
import re
import subprocess
from pathlib import Path
from typing import Any

import torch
from accelerate import init_empty_weights
from huggingface_hub import HfApi
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM

from model_loading import (
    _is_local_csq_checkpoint,
    is_mixed_aqlm_group_spec,
    is_mixed_aqlm_spec,
    is_mixed_gptq_spec,
    is_vptq_spec,
    parse_mixed_aqlm_group_spec,
    load_model_and_tokenizer_from_config,
    parse_mixed_aqlm_spec,
    parse_mixed_gptq_spec,
    parse_vptq_spec,
)


DTYPE_BITS = {
    "fp32": 32,
    "float32": 32,
    "fp16": 16,
    "float16": 16,
    "bf16": 16,
    "bfloat16": 16,
}

TORCH_DTYPES = {
    "auto": "auto",
    "fp32": torch.float32,
    "float32": torch.float32,
    "fp16": torch.float16,
    "float16": torch.float16,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
}

TORCH_DTYPE_BITS = {
    torch.float32: 32,
    torch.float16: 16,
    torch.bfloat16: 16,
    torch.float64: 64,
}

WEIGHT_SUFFIXES = (".safetensors", ".bin")

SAFETENSORS_DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

TRANSFORMER_BLOCK_MODULES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
    "input_layernorm",
    "post_attention_layernorm",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Report parameter count, checkpoint weight size, and effective bits per weight "
            "for CodeSensiQuant eval profile entries."
        )
    )
    parser.add_argument(
        "--profile",
        action="append",
        default=[],
        help="Eval profile shell file containing RUN_SPECS entries. Can be repeated.",
    )
    parser.add_argument(
        "--spec",
        action="append",
        default=[],
        help="Single run spec: run_name|model|dtype|quantization. Can be repeated.",
    )
    parser.add_argument(
        "--run-name-glob",
        action="append",
        default=[],
        help="Only include run names matching this shell glob. Can be repeated, e.g. '*bnb*'.",
    )
    parser.add_argument(
        "--measure-runtime-load",
        action="store_true",
        help=(
            "Actually load each selected model and measure registered tensor storage plus CUDA memory. "
            "Use --run-name-glob to avoid accidentally loading every profile entry."
        ),
    )
    parser.add_argument(
        "--device-map",
        default="auto",
        help="device_map used only with --measure-runtime-load. Default: auto.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional CSV output path. Parent directories are created automatically.",
    )
    parser.add_argument(
        "--json-output",
        default=None,
        help="Optional JSON output path. Parent directories are created automatically.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Do not query the Hugging Face Hub. Remote checkpoint size may be unavailable.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Pass trust_remote_code=True when loading model configs.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop at the first model that cannot be inspected.",
    )
    return parser.parse_args()


def parse_profile(path: str | Path) -> list[str]:
    profile = Path(path).resolve()
    if not profile.is_file():
        raise FileNotFoundError(f"Eval profile not found: {profile}")

    loader = r"""
set -e
source "$1" >/dev/null
if ! declare -p RUN_SPECS >/dev/null 2>&1; then
  printf 'Profile does not define RUN_SPECS: %s\n' "$1" >&2
  exit 2
fi
printf '%s\0' "${RUN_SPECS[@]}"
"""
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-c", loader, "model_size_report", str(profile)],
        check=False,
        capture_output=True,
    )
    if result.returncode != 0:
        error = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Failed to load eval profile {profile}: {error}")

    specs = [item.decode("utf-8") for item in result.stdout.split(b"\0") if item]
    invalid = [spec for spec in specs if spec.count("|") != 3]
    if invalid:
        raise ValueError(
            f"Profile {profile} contains {len(invalid)} invalid RUN_SPECS entries; "
            f"first invalid entry: {invalid[0]!r}"
        )
    return specs


def parse_spec(spec: str) -> dict[str, str]:
    parts = spec.split("|")
    if len(parts) != 4:
        raise ValueError(f"Invalid spec {spec!r}; expected run_name|model|dtype|quantization")
    run_name, model, dtype, quantization = [part.strip() for part in parts]
    if not run_name or not model or not dtype or not quantization:
        raise ValueError(f"Invalid empty field in spec: {spec!r}")
    return {
        "run_name": run_name,
        "model": model,
        "dtype": dtype,
        "quantization": quantization,
    }


def should_include_run(run_name: str, patterns: list[str]) -> bool:
    if not patterns:
        return True
    return any(fnmatch.fnmatch(run_name, pattern) for pattern in patterns)


def is_local_model(model: str) -> bool:
    return Path(model).expanduser().exists()


def resolve_local_path_for_report(path: str) -> str:
    local_path = Path(path).expanduser()
    return str(local_path) if local_path.exists() else path


def is_weight_file(filename: str) -> bool:
    name = Path(filename).name
    lower = name.lower()
    if lower.endswith(".safetensors"):
        return True
    if lower.startswith("pytorch_model") and lower.endswith(".bin"):
        return True
    if lower.startswith("model") and lower.endswith(".bin"):
        return True
    return False


def local_weight_files(model_path: str | Path) -> list[Path]:
    """Prefer the HF index over duplicate native-format checkpoint files."""
    root = Path(model_path).expanduser()
    if not root.exists():
        return []
    if root.is_file():
        return [root] if is_weight_file(root.name) else []
    for filename in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        index = root / filename
        if index.is_file():
            files = [root / name for name in sorted(set(json.loads(index.read_text())["weight_map"].values()))]
            if any(not path.is_file() for path in files):
                raise FileNotFoundError(f"Incomplete HF checkpoint index: {index}")
            return files
    return sorted(path for path in root.rglob("*") if path.is_file() and is_weight_file(path.name))


def local_weight_bytes(model_path: str | Path) -> int | None:
    files = local_weight_files(model_path)
    return sum(path.stat().st_size for path in files) if files else None


def safetensors_layer_bytes(model_path: str | Path) -> dict[int, int] | None:
    root = Path(model_path).expanduser()
    if not root.exists():
        return None
    files = [path for path in local_weight_files(root) if path.suffix == ".safetensors"]
    if not files:
        return None

    by_layer: dict[int, int] = {}
    layer_pattern = re.compile(r"^model\.layers\.(\d+)\.")
    for path in files:
        with safe_open(path, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                match = layer_pattern.match(key)
                if not match:
                    continue
                tensor_slice = handle.get_slice(key)
                dtype = tensor_slice.get_dtype()
                dtype_bytes = SAFETENSORS_DTYPE_BYTES.get(dtype)
                if dtype_bytes is None:
                    raise ValueError(f"Unsupported safetensors dtype {dtype!r} in {path}:{key}")
                numel = 1
                for dim in tensor_slice.get_shape():
                    numel *= int(dim)
                layer = int(match.group(1))
                by_layer[layer] = by_layer.get(layer, 0) + numel * dtype_bytes
    return by_layer


def safetensors_layer_module_bytes(
    model_path: str | Path,
) -> dict[tuple[int, str], int] | None:
    root = Path(model_path).expanduser()
    if not root.exists():
        return None
    files = [path for path in local_weight_files(root) if path.suffix == ".safetensors"]
    if not files:
        return None

    by_module: dict[tuple[int, str], int] = {}
    layer_pattern = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
    for path in files:
        with safe_open(path, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                match = layer_pattern.match(key)
                if not match:
                    continue
                rest = match.group(2)
                module_name = None
                for candidate in TRANSFORMER_BLOCK_MODULES:
                    if rest.startswith(candidate + "."):
                        module_name = candidate
                        break
                if module_name is None:
                    continue

                tensor_slice = handle.get_slice(key)
                dtype = tensor_slice.get_dtype()
                dtype_bytes = SAFETENSORS_DTYPE_BYTES.get(dtype)
                if dtype_bytes is None:
                    raise ValueError(f"Unsupported safetensors dtype {dtype!r} in {path}:{key}")
                numel = 1
                for dim in tensor_slice.get_shape():
                    numel *= int(dim)
                layer = int(match.group(1))
                module_key = (layer, module_name)
                by_module[module_key] = by_module.get(module_key, 0) + numel * dtype_bytes
    return by_module


def cached_local_weight_bytes(model: str, caches: dict[str, Any]) -> int | None:
    cache = caches.setdefault("local_weight_bytes", {})
    if model not in cache:
        cache[model] = local_weight_bytes(model)
    return cache[model]


def cached_layer_bytes(model: str, caches: dict[str, Any]) -> dict[int, int] | None:
    cache = caches.setdefault("safetensors_layer_bytes", {})
    if model not in cache:
        cache[model] = safetensors_layer_bytes(model)
    return cache[model]


def cached_layer_module_bytes(
    model: str,
    caches: dict[str, Any],
) -> dict[tuple[int, str], int] | None:
    cache = caches.setdefault("safetensors_layer_module_bytes", {})
    if model not in cache:
        cache[model] = safetensors_layer_module_bytes(model)
    return cache[model]


def mixed_checkpoint_bytes(
    spec: dict[str, Any],
    caches: dict[str, Any],
    label: str,
) -> tuple[int | None, str]:
    base = spec["base"]
    replacements = spec.get("replacements") or [
        {"donor": spec["donor"], "layers": spec["layers"]}
    ]
    donors = [replacement["donor"] for replacement in replacements]
    if not is_local_model(base) or any(not is_local_model(donor) for donor in donors):
        return None, f"{label}_remote_unavailable"

    base_total = cached_local_weight_bytes(base, caches)
    if base_total is None:
        return None, f"{label}_base_weight_unavailable"

    base_layers = cached_layer_bytes(base, caches)
    donor_layers_by_path = {
        donor: cached_layer_bytes(donor, caches)
        for donor in dict.fromkeys(donors)
    }
    if base_layers is None or any(layers is None for layers in donor_layers_by_path.values()):
        return None, f"{label}_layer_tensor_unavailable"

    current_layer_bytes = dict(base_layers)
    needs_module_bytes = any(replacement.get("modules") for replacement in replacements)
    current_module_bytes: dict[tuple[int, str], int] = {}
    donor_modules_by_path: dict[str, dict[tuple[int, str], int] | None] = {}
    if needs_module_bytes:
        base_modules = cached_layer_module_bytes(base, caches)
        donor_modules_by_path = {
            donor: cached_layer_module_bytes(donor, caches)
            for donor in dict.fromkeys(donors)
        }
        if base_modules is None or any(
            modules is None for modules in donor_modules_by_path.values()
        ):
            return None, f"{label}_module_tensor_unavailable"
        current_module_bytes = dict(base_modules)

    total = base_total
    try:
        for replacement in replacements:
            donor_layers = donor_layers_by_path[replacement["donor"]]
            if donor_layers is None:
                return None, f"{label}_layer_tensor_unavailable"
            for layer in replacement["layers"]:
                modules = replacement.get("modules")
                if not modules:
                    total -= current_layer_bytes[layer]
                    total += donor_layers[layer]
                    current_layer_bytes[layer] = donor_layers[layer]
                    if needs_module_bytes:
                        donor_modules = donor_modules_by_path[replacement["donor"]]
                        if donor_modules is None:
                            return None, f"{label}_module_tensor_unavailable"
                        for module_name in TRANSFORMER_BLOCK_MODULES:
                            module_key = (layer, module_name)
                            if module_key in donor_modules:
                                current_module_bytes[module_key] = donor_modules[module_key]
                    continue

                donor_modules = donor_modules_by_path[replacement["donor"]]
                if donor_modules is None:
                    return None, f"{label}_module_tensor_unavailable"
                for module_name in modules:
                    module_key = (layer, module_name)
                    current_bytes = current_module_bytes[module_key]
                    donor_bytes = donor_modules[module_key]
                    delta = donor_bytes - current_bytes
                    total += delta
                    current_layer_bytes[layer] += delta
                    current_module_bytes[module_key] = donor_bytes
    except KeyError as exc:
        return None, f"{label}_missing_tensor_{exc.args[0]}"

    return total, f"{label}_checkpoint_size_estimate"


def mixed_gptq_checkpoint_bytes(
    spec: dict[str, Any],
    caches: dict[str, Any],
) -> tuple[int | None, str]:
    # Budget packed tensor storage, not safetensors JSON headers. Keep historical
    # AQLM file-size accounting unchanged.
    paths = {spec["base"], spec["donor"]} | {
        item["donor"] for item in spec.get("replacements", [])}
    tensor_cache = caches.setdefault("gptq_tensor_bytes", {})
    for model in paths:
        if not is_local_model(model):
            return None, "mixed_gptq_remote_unavailable"
        if model not in tensor_cache:
            total = 0
            files = sorted(Path(model).rglob("*.safetensors"))
            if not files:
                return None, "mixed_gptq_tensor_unavailable"
            for path in files:
                with safe_open(path, framework="pt", device="cpu") as handle:
                    for key in handle.keys():
                        view = handle.get_slice(key)
                        total += math.prod(view.get_shape()) * SAFETENSORS_DTYPE_BYTES[view.get_dtype()]
            tensor_cache[model] = total
    local_caches = dict(caches)
    local_caches["local_weight_bytes"] = tensor_cache
    total, source = mixed_checkpoint_bytes(spec, local_caches, "mixed_gptq")
    return total, "mixed_gptq_packed_tensor_bytes" if total is not None else source


def mixed_aqlm_checkpoint_bytes(
    spec: dict[str, Any],
    caches: dict[str, Any],
) -> tuple[int | None, str]:
    return mixed_checkpoint_bytes(spec, caches, "mixed_aqlm")


def _load_group_plan_entries(plan_path: str) -> list[dict[str, Any]]:
    path = Path(plan_path)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        plan = json.load(f)
    entries = plan.get("entries") if isinstance(plan, dict) else plan
    return entries if isinstance(entries, list) else []


def mixed_aqlm_group_checkpoint_bytes(
    spec: dict[str, Any],
    caches: dict[str, Any],
) -> tuple[int | None, str]:
    base = spec["base"]
    donor = spec["donor"]
    if not is_local_model(base) or not is_local_model(donor):
        return None, "mixed_aqlm_group_remote_unavailable"

    base_total = cached_local_weight_bytes(base, caches)
    if base_total is None:
        return None, "mixed_aqlm_group_base_weight_unavailable"
    base_modules = cached_layer_module_bytes(base, caches)
    donor_modules = cached_layer_module_bytes(donor, caches)
    if base_modules is None or donor_modules is None:
        return None, "mixed_aqlm_group_module_tensor_unavailable"

    entries = _load_group_plan_entries(resolve_local_path_for_report(spec["plan"]))
    if not entries:
        return None, "mixed_aqlm_group_plan_unavailable"

    total = float(base_total)
    try:
        for entry in entries:
            layer = int(entry["layer"])
            module = str(entry["module"])
            module_key = (layer, module)
            base_bytes = base_modules[module_key]
            donor_bytes = donor_modules[module_key]
            out_features = int(entry.get("out_features") or 0)
            if out_features <= 0:
                group_size = int(entry["group_size"])
                max_group = max(int(group) for group in entry.get("groups", []))
                out_features = (max_group + 1) * group_size
            selected_channels = 0
            if "channels" in entry:
                selected_channels = len(set(int(channel) for channel in entry["channels"]))
            else:
                group_size = int(entry["group_size"])
                for group in entry.get("groups", []):
                    start = int(group) * group_size
                    end = min(start + group_size, out_features)
                    selected_channels += max(end - start, 0)
            fraction = min(max(selected_channels / max(out_features, 1), 0.0), 1.0)
            total += (donor_bytes - base_bytes) * fraction
    except (KeyError, ValueError, TypeError) as exc:
        return None, f"mixed_aqlm_group_plan_error_{type(exc).__name__}"

    return int(total), "mixed_aqlm_group_checkpoint_size_estimate"


def remote_weight_bytes(model_id: str) -> int | None:
    api = HfApi(endpoint=os.environ.get("HF_ENDPOINT"))
    info = api.model_info(model_id, files_metadata=True)
    total = 0
    matched = False
    for sibling in info.siblings:
        name = getattr(sibling, "rfilename", "")
        size = getattr(sibling, "size", None)
        if name and size is not None and is_weight_file(name):
            total += int(size)
            matched = True
    return total if matched else None


def bytes_to_gib(value: int | float | None) -> float | None:
    if value is None:
        return None
    return float(value) / 1024**3


def format_optional_float(value: float | None, digits: int = 4) -> str:
    if value is None or math.isnan(value):
        return ""
    return f"{value:.{digits}f}"


def config_torch_dtype_name(config: Any) -> str:
    dtype = getattr(config, "torch_dtype", None)
    if dtype is None:
        return ""
    return str(dtype).replace("torch.", "")


def dtype_bits_from_config(config: Any) -> int | None:
    dtype = getattr(config, "torch_dtype", None)
    return TORCH_DTYPE_BITS.get(dtype)


def vptq_nominal_bits(config: Any) -> float | None:
    qcfg = getattr(config, "quantization_config", None)
    if not isinstance(qcfg, dict) or qcfg.get("quant_method") != "vptq":
        return None

    layer_bits: set[float] = set()
    for layer_config in qcfg.get("config_for_layers", {}).values():
        vector_lens = layer_config.get("vector_lens", [])
        num_centroids = layer_config.get("num_centroids", [])
        num_res_centroids = layer_config.get("num_res_centroids", [])
        for index, vector_len in enumerate(vector_lens):
            if not isinstance(vector_len, int) or vector_len <= 0:
                continue
            centroid_count = num_centroids[index] if index < len(num_centroids) else -1
            residual_count = (
                num_res_centroids[index] if index < len(num_res_centroids) else -1
            )
            bits = 0
            if isinstance(centroid_count, int) and centroid_count > 1:
                bits += math.ceil(math.log2(centroid_count))
            if isinstance(residual_count, int) and residual_count > 1:
                bits += math.ceil(math.log2(residual_count))
            if bits:
                layer_bits.add(bits / vector_len)

    return layer_bits.pop() if len(layer_bits) == 1 else None


def nominal_bits(dtype: str, quantization: str, config: Any) -> float | None:
    quantization = quantization.lower()
    dtype = dtype.lower()

    csq_config = getattr(config, "csq_quantization", None)
    if isinstance(csq_config, dict) and csq_config.get("selected_bpw") is not None:
        return float(csq_config["selected_bpw"])

    if quantization == "bnb_int8":
        return 8
    if quantization == "bnb_nf4":
        return 4

    qcfg = getattr(config, "quantization_config", None)
    if isinstance(qcfg, dict):
        if qcfg.get("quant_method") == "vptq":
            return vptq_nominal_bits(config)
        bits = qcfg.get("bits")
        if bits is not None:
            try:
                return int(bits)
            except (TypeError, ValueError):
                pass

    if dtype == "auto":
        return dtype_bits_from_config(config)
    return DTYPE_BITS.get(dtype)


def count_parameters_from_config(config: Any, trust_remote_code: bool) -> int:
    csq_config = getattr(config, "csq_quantization", None)
    if isinstance(csq_config, dict) and csq_config.get("dense_num_parameters") is not None:
        return int(csq_config["dense_num_parameters"])
    with init_empty_weights():
        empty_model = AutoModelForCausalLM.from_config(
            config,
            trust_remote_code=trust_remote_code,
        )
    return int(sum(parameter.numel() for parameter in empty_model.parameters()))


def load_config(model: str, trust_remote_code: bool, local_files_only: bool) -> Any:
    return AutoConfig.from_pretrained(
        model,
        trust_remote_code=trust_remote_code,
        local_files_only=local_files_only if not is_local_model(model) else False,
    )


def runtime_weight_bytes_estimate(
    params: int,
    dtype: str,
    quantization: str,
    config: Any,
    checkpoint_bytes: int | None,
) -> tuple[int | None, str]:
    quantization = quantization.lower()
    dtype = dtype.lower()

    csq_config = getattr(config, "csq_quantization", None)
    if isinstance(csq_config, dict) and str(csq_config.get("format", "")).startswith("codesensiquant-"):
        if checkpoint_bytes is not None:
            return checkpoint_bytes, "csq_checkpoint_size"
        return None, "csq_checkpoint_unavailable"

    if quantization in {"bnb_int8", "bnb_nf4"}:
        bits = nominal_bits(dtype, quantization, config)
        if bits is None:
            return None, "bnb_lower_bound"
        return int(params * bits / 8), "bnb_lower_bound_excludes_metadata"

    qcfg = getattr(config, "quantization_config", None)
    if isinstance(qcfg, dict) and qcfg.get("quant_method") == "vptq":
        if checkpoint_bytes is not None:
            return checkpoint_bytes, "vptq_checkpoint_size"
        return None, "vptq_checkpoint_unavailable"

    if isinstance(qcfg, dict) and qcfg.get("bits") is not None:
        if checkpoint_bytes is not None:
            return checkpoint_bytes, "quantized_checkpoint_size"
        bits = nominal_bits(dtype, quantization, config)
        if bits is not None:
            return int(params * bits / 8), "quantized_nominal_lower_bound"
        return None, "quantized_unknown"

    bits = nominal_bits(dtype, quantization, config)
    if bits is None:
        return None, "unknown_dtype"
    return int(params * bits / 8), "dtype_theoretical"


def build_runtime_quantization_config(quantization: str) -> Any | None:
    quantization = quantization.lower()
    if quantization == "none":
        return None

    from transformers import BitsAndBytesConfig

    if quantization == "bnb_int8":
        return BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=6.0)
    if quantization == "bnb_nf4":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
    raise ValueError(f"Unsupported runtime quantization for measurement: {quantization}")


def unique_tensor_storage_bytes(model: Any) -> int:
    seen: set[tuple[int, int]] = set()
    total = 0
    tensors = list(model.parameters()) + list(model.buffers())
    for tensor in tensors:
        if tensor.device.type == "meta":
            continue
        try:
            storage = tensor.untyped_storage()
            key = (storage.data_ptr(), storage.nbytes())
            nbytes = storage.nbytes()
        except RuntimeError:
            key = (tensor.data_ptr(), tensor.numel() * tensor.element_size())
            nbytes = tensor.numel() * tensor.element_size()
        if key in seen:
            continue
        seen.add(key)
        total += int(nbytes)
    return total


def measure_runtime_load(
    spec: dict[str, str],
    trust_remote_code: bool,
    local_files_only: bool,
    device_map: str,
) -> dict[str, Any]:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        before_allocated = torch.cuda.memory_allocated()
    else:
        before_allocated = None

    model_kwargs: dict[str, Any] = {
        "device_map": device_map,
        "trust_remote_code": trust_remote_code,
        "local_files_only": local_files_only
        if not is_mixed_gptq_spec(spec["model"])
        and not is_mixed_aqlm_spec(spec["model"])
        and not is_mixed_aqlm_group_spec(spec["model"])
        and not is_vptq_spec(spec["model"])
        and not is_local_model(spec["model"])
        else False,
    }
    dtype = TORCH_DTYPES.get(spec["dtype"].lower())
    if dtype is None:
        raise ValueError(f"Unsupported dtype for runtime measurement: {spec['dtype']}")
    model_kwargs["dtype"] = dtype

    if (
        is_mixed_gptq_spec(spec["model"])
        or is_mixed_aqlm_spec(spec["model"])
        or is_mixed_aqlm_group_spec(spec["model"])
        or is_vptq_spec(spec["model"])
    ):
        if spec["quantization"].lower() != "none":
            raise ValueError("mixed and vptq specs must use quantization=none")

        cfg = {
            "model": {
                "name_or_path": spec["model"],
                "dtype": spec["dtype"],
                "device_map": device_map,
                "trust_remote_code": trust_remote_code,
            },
            "quantization": {"type": "none"},
        }

        def no_quantization_config(_: dict[str, Any]) -> Any | None:
            return None

        with torch.no_grad():
            model, tokenizer = load_model_and_tokenizer_from_config(
                cfg,
                TORCH_DTYPES,
                no_quantization_config,
            )
        del tokenizer
    else:
        quantization_config = build_runtime_quantization_config(spec["quantization"])
        if quantization_config is not None:
            model_kwargs["quantization_config"] = quantization_config

        with torch.no_grad():
            model = AutoModelForCausalLM.from_pretrained(spec["model"], **model_kwargs)
        model.eval()

    tensor_bytes = unique_tensor_storage_bytes(model)
    hf_device_map = getattr(model, "hf_device_map", None)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        after_allocated = torch.cuda.memory_allocated()
        peak_allocated = torch.cuda.max_memory_allocated()
        cuda_delta = after_allocated - int(before_allocated or 0)
    else:
        after_allocated = None
        peak_allocated = None
        cuda_delta = None

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "runtime_loaded_tensor_storage_bytes": tensor_bytes,
        "runtime_loaded_tensor_storage_gib": bytes_to_gib(tensor_bytes),
        "cuda_memory_allocated_delta_bytes": cuda_delta,
        "cuda_memory_allocated_delta_gib": bytes_to_gib(cuda_delta),
        "cuda_peak_memory_allocated_bytes": peak_allocated,
        "cuda_peak_memory_allocated_gib": bytes_to_gib(peak_allocated),
        "hf_device_map": json.dumps(hf_device_map, ensure_ascii=False, sort_keys=True)
        if hf_device_map is not None
        else "",
    }


def report_one(
    spec: dict[str, str],
    trust_remote_code: bool,
    local_files_only: bool,
    caches: dict[str, Any],
    measure_runtime_load_enabled: bool,
    device_map: str,
) -> dict[str, Any]:
    model = spec["model"]
    mixed_spec = parse_mixed_gptq_spec(model) if is_mixed_gptq_spec(model) else None
    mixed_aqlm_spec = parse_mixed_aqlm_spec(model) if is_mixed_aqlm_spec(model) else None
    mixed_aqlm_group_spec = (
        parse_mixed_aqlm_group_spec(model) if is_mixed_aqlm_group_spec(model) else None
    )
    mixed_any_spec = mixed_spec or mixed_aqlm_spec or mixed_aqlm_group_spec
    mixed_kind = (
        "mixed_gptq"
        if mixed_spec is not None
        else "mixed_aqlm"
        if mixed_aqlm_spec is not None
        else "mixed_aqlm_group"
        if mixed_aqlm_group_spec is not None
        else ""
    )
    vptq_checkpoint = parse_vptq_spec(model) if is_vptq_spec(model) else None
    inspection_model = (
        mixed_any_spec["base"]
        if mixed_any_spec is not None
        else vptq_checkpoint
        if vptq_checkpoint is not None
        else model
    )
    effective_trust_remote_code = trust_remote_code or _is_local_csq_checkpoint(
        resolve_local_path_for_report(inspection_model)
    )

    if inspection_model not in caches:
        config = load_config(inspection_model, effective_trust_remote_code, local_files_only)
        params = count_parameters_from_config(config, effective_trust_remote_code)
        caches[inspection_model] = {"config": config, "params": params}
    else:
        config = caches[inspection_model]["config"]
        params = caches[inspection_model]["params"]

    if mixed_spec is not None:
        checkpoint_bytes, size_source = mixed_gptq_checkpoint_bytes(mixed_spec, caches)
    elif mixed_aqlm_spec is not None:
        checkpoint_bytes, size_source = mixed_aqlm_checkpoint_bytes(mixed_aqlm_spec, caches)
    elif mixed_aqlm_group_spec is not None:
        checkpoint_bytes, size_source = mixed_aqlm_group_checkpoint_bytes(
            mixed_aqlm_group_spec,
            caches,
        )
    elif is_local_model(inspection_model):
        checkpoint_bytes = cached_local_weight_bytes(inspection_model, caches)
        size_source = "local_files"
    elif local_files_only:
        checkpoint_bytes = None
        size_source = "unavailable_local_files_only"
    else:
        checkpoint_bytes = remote_weight_bytes(inspection_model)
        size_source = "hf_metadata"

    if mixed_any_spec is not None:
        runtime_bytes = checkpoint_bytes
        runtime_kind = size_source
    else:
        runtime_bytes, runtime_kind = runtime_weight_bytes_estimate(
            params=params,
            dtype=spec["dtype"],
            quantization=spec["quantization"],
            config=config,
            checkpoint_bytes=checkpoint_bytes,
        )

    qcfg = getattr(config, "quantization_config", None)
    qcfg_bits = qcfg.get("bits") if isinstance(qcfg, dict) else None
    qcfg_method = qcfg.get("quant_method") if isinstance(qcfg, dict) else None

    checkpoint_bpw = None
    if checkpoint_bytes is not None and params > 0:
        checkpoint_bpw = 8 * checkpoint_bytes / params

    runtime_bpw = None
    if runtime_bytes is not None and params > 0:
        runtime_bpw = 8 * runtime_bytes / params

    row = {
        **spec,
        "mixed_kind": mixed_kind,
        "mixed_base": mixed_any_spec["base"] if mixed_any_spec is not None else "",
        "mixed_donor": ",".join(
            dict.fromkeys(
                replacement["donor"]
                for replacement in (
                    mixed_any_spec.get("replacements")
                    or [{"donor": mixed_any_spec["donor"]}]
                )
            )
        )
        if mixed_any_spec is not None
        else "",
        "mixed_layers": ",".join(str(x) for x in mixed_any_spec.get("layers", []))
        if mixed_any_spec is not None and mixed_any_spec.get("layers") is not None
        else "",
        "mixed_modules": ",".join(
            dict.fromkeys(
                module
                for replacement in (mixed_any_spec.get("replacements") or [])
                for module in (replacement.get("modules") or ["<full-layer>"])
            )
        )
        if mixed_any_spec is not None
        else "",
        "mixed_gptq_base": mixed_spec["base"] if mixed_spec is not None else "",
        "mixed_gptq_donor": mixed_spec["donor"] if mixed_spec is not None else "",
        "mixed_gptq_layers": ",".join(str(x) for x in mixed_spec["layers"])
        if mixed_spec is not None
        else "",
        "mixed_group_plan": mixed_aqlm_group_spec["plan"]
        if mixed_aqlm_group_spec is not None
        else "",
        "params": params,
        "params_b": params / 1e9,
        "nominal_bits": nominal_bits(spec["dtype"], spec["quantization"], config),
        "config_torch_dtype": config_torch_dtype_name(config),
        "quant_config_bits": qcfg_bits,
        "quant_method": qcfg_method,
        "checkpoint_weight_bytes": checkpoint_bytes,
        "checkpoint_weight_gib": bytes_to_gib(checkpoint_bytes),
        "checkpoint_effective_bpw": checkpoint_bpw,
        "checkpoint_size_source": size_source,
        "runtime_weight_estimate_bytes": runtime_bytes,
        "runtime_weight_estimate_gib": bytes_to_gib(runtime_bytes),
        "runtime_effective_bpw_estimate": runtime_bpw,
        "runtime_estimate_kind": runtime_kind,
    }
    if measure_runtime_load_enabled:
        row.update(
            measure_runtime_load(
                spec,
                trust_remote_code=effective_trust_remote_code,
                local_files_only=local_files_only,
                device_map=device_map,
            )
        )
        loaded_bytes = row.get("runtime_loaded_tensor_storage_bytes")
        if loaded_bytes is not None and params > 0:
            row["runtime_loaded_tensor_storage_bpw"] = 8 * int(loaded_bytes) / params
    return row


def write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "run_name",
        "model",
        "dtype",
        "quantization",
        "mixed_kind",
        "mixed_base",
        "mixed_donor",
        "mixed_layers",
        "mixed_modules",
        "mixed_gptq_base",
        "mixed_gptq_donor",
        "mixed_gptq_layers",
        "mixed_group_plan",
        "params",
        "params_b",
        "nominal_bits",
        "config_torch_dtype",
        "quant_config_bits",
        "quant_method",
        "checkpoint_weight_gib",
        "checkpoint_effective_bpw",
        "checkpoint_size_source",
        "runtime_weight_estimate_gib",
        "runtime_effective_bpw_estimate",
        "runtime_estimate_kind",
        "runtime_loaded_tensor_storage_gib",
        "runtime_loaded_tensor_storage_bpw",
        "cuda_memory_allocated_delta_gib",
        "cuda_peak_memory_allocated_gib",
        "hf_device_map",
        "error",
    ]
    with output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            formatted = dict(row)
            for key in (
                "params_b",
                "checkpoint_weight_gib",
                "checkpoint_effective_bpw",
                "runtime_weight_estimate_gib",
                "runtime_effective_bpw_estimate",
                "runtime_loaded_tensor_storage_gib",
                "runtime_loaded_tensor_storage_bpw",
                "cuda_memory_allocated_delta_gib",
                "cuda_peak_memory_allocated_gib",
            ):
                formatted[key] = format_optional_float(formatted.get(key), 4)
            writer.writerow({key: formatted.get(key, "") for key in fieldnames})


def print_markdown(rows: list[dict[str, Any]]) -> None:
    headers = [
        "run_name",
        "params(B)",
        "nominal_bits",
        "ckpt GiB",
        "ckpt bpw",
        "runtime GiB est.",
        "runtime bpw est.",
        "loaded tensor GiB",
        "loaded tensor bpw",
        "CUDA delta GiB",
        "CUDA peak GiB",
        "runtime kind",
        "error",
    ]
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        values = [
            row["run_name"],
            format_optional_float(row.get("params_b"), 3),
            "" if row.get("nominal_bits") is None else str(row["nominal_bits"]),
            format_optional_float(row.get("checkpoint_weight_gib"), 3),
            format_optional_float(row.get("checkpoint_effective_bpw"), 3),
            format_optional_float(row.get("runtime_weight_estimate_gib"), 3),
            format_optional_float(row.get("runtime_effective_bpw_estimate"), 3),
            format_optional_float(row.get("runtime_loaded_tensor_storage_gib"), 3),
            format_optional_float(row.get("runtime_loaded_tensor_storage_bpw"), 3),
            format_optional_float(row.get("cuda_memory_allocated_delta_gib"), 3),
            format_optional_float(row.get("cuda_peak_memory_allocated_gib"), 3),
            str(row.get("runtime_estimate_kind", "")),
            str(row.get("error", "")),
        ]
        print("| " + " | ".join(values) + " |")


def error_row(spec: dict[str, str], exc: Exception) -> dict[str, Any]:
    return {
        **spec,
        "mixed_kind": "",
        "mixed_base": "",
        "mixed_donor": "",
        "mixed_layers": "",
        "mixed_modules": "",
        "mixed_gptq_base": "",
        "mixed_gptq_donor": "",
        "mixed_gptq_layers": "",
        "mixed_group_plan": "",
        "params": None,
        "params_b": None,
        "nominal_bits": None,
        "config_torch_dtype": "",
        "quant_config_bits": None,
        "quant_method": None,
        "checkpoint_weight_bytes": None,
        "checkpoint_weight_gib": None,
        "checkpoint_effective_bpw": None,
        "checkpoint_size_source": "error",
        "runtime_weight_estimate_bytes": None,
        "runtime_weight_estimate_gib": None,
        "runtime_effective_bpw_estimate": None,
        "runtime_estimate_kind": "error",
        "runtime_loaded_tensor_storage_bytes": None,
        "runtime_loaded_tensor_storage_gib": None,
        "runtime_loaded_tensor_storage_bpw": None,
        "cuda_memory_allocated_delta_bytes": None,
        "cuda_memory_allocated_delta_gib": None,
        "cuda_peak_memory_allocated_bytes": None,
        "cuda_peak_memory_allocated_gib": None,
        "hf_device_map": "",
        "error": f"{type(exc).__name__}: {exc}",
    }


def main() -> None:
    args = parse_args()
    raw_specs: list[str] = []
    for profile in args.profile:
        raw_specs.extend(parse_profile(profile))
    raw_specs.extend(args.spec)
    if not raw_specs:
        raise SystemExit("Provide at least one --profile or --spec.")

    caches: dict[str, Any] = {}
    rows = []
    for spec_text in raw_specs:
        spec = parse_spec(spec_text)
        if not should_include_run(spec["run_name"], args.run_name_glob):
            continue
        try:
            rows.append(
                report_one(
                    spec,
                    trust_remote_code=bool(args.trust_remote_code),
                    local_files_only=bool(args.local_files_only),
                    caches=caches,
                    measure_runtime_load_enabled=bool(args.measure_runtime_load),
                    device_map=str(args.device_map),
                )
            )
        except Exception as exc:
            if args.fail_fast:
                raise
            rows.append(error_row(spec, exc))

    print_markdown(rows)

    if args.output:
        write_csv(args.output, rows)
    if args.json_output:
        output = Path(args.json_output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
