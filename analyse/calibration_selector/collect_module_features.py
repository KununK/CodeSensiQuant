from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyse.sensitivity_selector.export_labels import ALL_LINEAR  # noqa: E402


DTYPES = {
    "auto": "auto",
    "fp16": torch.float16,
    "float16": torch.float16,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp32": torch.float32,
    "float32": torch.float32,
}


@dataclass
class RunningStats:
    calls: int = 0
    elem_count: int = 0
    token_count: int = 0
    values: dict[str, float] = field(default_factory=dict)

    def add(self, metrics: dict[str, float], *, elems: int, tokens: int) -> None:
        self.calls += 1
        self.elem_count += int(elems)
        self.token_count += int(tokens)
        for key, value in metrics.items():
            if math.isfinite(value):
                self.values[key] = self.values.get(key, 0.0) + float(value)

    def mean(self) -> dict[str, float]:
        denom = max(self.calls, 1)
        result = {key: value / denom for key, value in sorted(self.values.items())}
        result["calib_calls"] = float(self.calls)
        result["calib_elem_count"] = float(self.elem_count)
        result["calib_token_count"] = float(self.token_count)
        return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Collect module-level calibration features from a low-bit base model and "
            "a higher-bit donor model."
        )
    )
    parser.add_argument("--base", required=True, help="Low-bit base checkpoint.")
    parser.add_argument("--donor", required=True, help="Higher-bit donor checkpoint.")
    parser.add_argument("--backend", choices=("hf", "gptq"), default="hf")
    parser.add_argument("--gptq-backend", default="triton")
    parser.add_argument("--calibration", required=True, help="Tokenized calibration .pth.")
    parser.add_argument("--output", required=True, help="Output feature JSON.")
    parser.add_argument("--num-samples", type=int, default=16)
    parser.add_argument("--tokens-per-sample", type=int, default=512)
    parser.add_argument("--dtype", default="auto", choices=sorted(DTYPES))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--modules",
        default=",".join(ALL_LINEAR),
        help="Comma-separated module list. Defaults to all Qwen linear modules.",
    )
    parser.add_argument(
        "--layer-range",
        default="",
        help="Optional inclusive layer range, e.g. 20-40. Defaults to all layers.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def dtype_arg(value: str) -> Any:
    return DTYPES[value]


def load_model(path: str, dtype: str, trust_remote_code: bool, device: torch.device) -> Any:
    model = AutoModelForCausalLM.from_pretrained(
        path,
        torch_dtype=dtype_arg(dtype),
        low_cpu_mem_usage=True,
        trust_remote_code=trust_remote_code,
    )
    model.to(device)
    model.eval()
    return model


def transformer_layers(model: Any) -> Any:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise AttributeError("Could not locate transformer layers on model.")


def get_nested_module(module: torch.nn.Module, path: str) -> torch.nn.Module:
    current: torch.nn.Module = module
    for part in path.split("."):
        current = getattr(current, part)
    return current


def parse_modules(value: str) -> list[str]:
    modules = [item.strip() for item in value.split(",") if item.strip()]
    if not modules:
        raise ValueError("--modules must contain at least one module")
    unknown = sorted(set(modules) - set(ALL_LINEAR))
    if unknown:
        raise ValueError(f"Unsupported modules: {unknown}")
    return modules


def parse_layer_range(value: str, total_layers: int) -> list[int]:
    if not value.strip():
        return list(range(total_layers))
    if "-" in value:
        start_text, end_text = value.split("-", 1)
        start = int(start_text)
        end = int(end_text)
    else:
        start = end = int(value)
    if start < 0 or end >= total_layers or end < start:
        raise ValueError(f"Invalid layer range {value!r} for {total_layers} layers")
    return list(range(start, end + 1))


def load_calibration(path: str | Path) -> list[Any]:
    data = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(data, dict):
        if "data" in data:
            data = data["data"]
        elif "input_ids" in data:
            data = data["input_ids"]
    if isinstance(data, torch.Tensor):
        return [row.unsqueeze(0) if row.ndim == 1 else row for row in data]
    if not isinstance(data, list):
        raise TypeError(f"Unsupported calibration object: {type(data)}")
    return data


def sample_to_input_ids(sample: Any) -> torch.Tensor:
    if isinstance(sample, torch.Tensor):
        tensor = sample
    elif isinstance(sample, dict):
        tensor = sample.get("input_ids")
        if tensor is None:
            raise KeyError("Calibration dict sample missing input_ids")
    elif isinstance(sample, (list, tuple)) and sample:
        tensor = sample[0]
    else:
        raise TypeError(f"Unsupported calibration sample: {type(sample)}")
    if not isinstance(tensor, torch.Tensor):
        tensor = torch.tensor(tensor, dtype=torch.long)
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 2:
        raise ValueError(f"Expected input_ids rank 2, got shape={tuple(tensor.shape)}")
    return tensor.to(torch.long)


def tensor_stats(prefix: str, tensor: torch.Tensor) -> dict[str, float]:
    x = tensor.detach().float()
    abs_x = x.abs()
    rms = torch.sqrt(torch.mean(x.square())).item()
    outlier_threshold = 6.0 * max(rms, 1e-12)
    return {
        f"{prefix}_abs_mean": float(abs_x.mean().item()),
        f"{prefix}_rms": float(rms),
        f"{prefix}_abs_max": float(abs_x.max().item()),
        f"{prefix}_outlier_frac": float((abs_x > outlier_threshold).float().mean().item()),
    }


def compare_tensors(base_out: torch.Tensor, donor_out: torch.Tensor) -> dict[str, float]:
    base = base_out.detach().float()
    donor = donor_out.detach().float()
    delta = donor - base
    base_energy = base.square().mean().item()
    donor_energy = donor.square().mean().item()
    mse = delta.square().mean().item()
    flat_base = base.reshape(-1, base.shape[-1])
    flat_donor = donor.reshape(-1, donor.shape[-1])
    cosine = torch.nn.functional.cosine_similarity(flat_base, flat_donor, dim=-1, eps=1e-8).mean().item()
    return {
        "calib_delta_abs_mean": float(delta.abs().mean().item()),
        "calib_delta_rms": float(torch.sqrt(torch.mean(delta.square())).item()),
        "calib_delta_mse": float(mse),
        "calib_delta_rel_mse": float(mse / max(base_energy, 1e-12)),
        "calib_delta_cosine": float(cosine),
        "calib_base_output_energy": float(base_energy),
        "calib_donor_output_energy": float(donor_energy),
    }


def leading_token_count(tensor: torch.Tensor) -> int:
    if tensor.ndim >= 2:
        return int(tensor.reshape(-1, tensor.shape[-1]).shape[0])
    return int(tensor.numel())


def build_hook(
    *,
    layer: int,
    module_name: str,
    donor_module: torch.nn.Module,
    stats: dict[tuple[int, str], RunningStats],
) -> Any:
    key = (layer, module_name)

    def hook(_module: torch.nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
        if not inputs:
            return
        input_tensor = inputs[0]
        if isinstance(output, (tuple, list)):
            base_output = output[0]
        else:
            base_output = output
        if not isinstance(input_tensor, torch.Tensor) or not isinstance(base_output, torch.Tensor):
            return
        with torch.no_grad():
            donor_output = donor_module(input_tensor)
            if isinstance(donor_output, (tuple, list)):
                donor_output = donor_output[0]
        metrics: dict[str, float] = {}
        metrics.update(tensor_stats("calib_input", input_tensor))
        metrics.update(tensor_stats("calib_base_output", base_output))
        metrics.update(tensor_stats("calib_donor_output", donor_output))
        metrics.update(compare_tensors(base_output, donor_output))
        if not all(math.isfinite(value) for value in metrics.values()):
            raise FloatingPointError(f"Non-finite calibration features: layer={layer} module={module_name}")
        stats[key].add(metrics, elems=base_output.numel(), tokens=leading_token_count(base_output))

    return hook


@torch.no_grad()
def collect(args: argparse.Namespace) -> dict[str, Any]:
    output = Path(args.output)
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists; pass --overwrite: {output}")

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    backend = getattr(args, "backend", "hf")
    if backend == "gptq":
        from eval.utils.model_loading import _load_gptq_model

        kwargs = {"dtype": dtype_arg(args.dtype), "trust_remote_code": args.trust_remote_code,
                  "device_map": {"": str(device)}}
        base = _load_gptq_model(args.base, kwargs, args.gptq_backend).eval()
        donor = _load_gptq_model(args.donor, kwargs, args.gptq_backend).eval()
    else:
        base = load_model(args.base, args.dtype, args.trust_remote_code, device)
        donor = load_model(args.donor, args.dtype, args.trust_remote_code, device)
    base.requires_grad_(False)
    donor.requires_grad_(False)
    base_layers = transformer_layers(base)
    donor_layers = transformer_layers(donor)
    modules = parse_modules(args.modules)
    layers = parse_layer_range(args.layer_range, len(base_layers))

    stats: dict[tuple[int, str], RunningStats] = {
        (layer, module): RunningStats() for layer in layers for module in modules
    }
    handles = []
    for layer in layers:
        for module_name in modules:
            base_module = get_nested_module(base_layers[layer], module_name)
            donor_module = get_nested_module(donor_layers[layer], module_name)
            handles.append(
                base_module.register_forward_hook(
                    build_hook(
                        layer=layer,
                        module_name=module_name,
                        donor_module=donor_module,
                        stats=stats,
                    )
                )
            )

    samples = load_calibration(args.calibration)[: args.num_samples]
    token_counts: list[int] = []
    try:
        for sample in tqdm(samples, desc="Collecting calibration module features"):
            input_ids = sample_to_input_ids(sample)[:, : args.tokens_per_sample].to(device)
            attention_mask = torch.ones_like(input_ids, device=device)
            token_counts.append(int(attention_mask.sum().item()))
            base(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()

    feature_items = []
    for (layer, module), running in sorted(stats.items()):
        item = {
            "layer": layer,
            "module": module,
            "features": running.mean(),
        }
        feature_items.append(item)

    return {
        "kind": "module_calibration_features_v1",
        "backend": backend,
        "gptq_backend": getattr(args, "gptq_backend", None) if backend == "gptq" else None,
        "base": args.base,
        "donor": args.donor,
        "calibration": args.calibration,
        "dtype": args.dtype,
        "device": str(device),
        "num_samples_requested": args.num_samples,
        "num_samples_used": len(samples),
        "tokens_per_sample": args.tokens_per_sample,
        "token_counts": token_counts,
        "layers": layers,
        "modules": modules,
        "features": feature_items,
    }


def main() -> None:
    args = parse_args()
    data = collect(args)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote calibration module features: {output}")
    print(f"Modules: {len(data['features'])}; samples={data['num_samples_used']}")


if __name__ == "__main__":
    main()
