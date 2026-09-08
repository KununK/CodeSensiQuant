from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM

from .adapters import get_nested_module, resolve_adapter


DTYPES = {"auto": "auto", "float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


@dataclass
class RunningStats:
    calls: int = 0
    elem_count: int = 0
    token_count: int = 0
    sums: dict[str, float] = field(default_factory=dict)

    def add(self, metrics: dict[str, float], tensor: torch.Tensor) -> None:
        self.calls += 1
        self.elem_count += tensor.numel()
        self.token_count += int(tensor.reshape(-1, tensor.shape[-1]).shape[0])
        for name, value in metrics.items():
            if math.isfinite(value):
                self.sums[name] = self.sums.get(name, 0.0) + value

    def result(self) -> dict[str, float]:
        denominator = max(self.calls, 1)
        values = {name: value / denominator for name, value in sorted(self.sums.items())}
        values.update(
            {
                "calib_calls": float(self.calls),
                "calib_elem_count": float(self.elem_count),
                "calib_token_count": float(self.token_count),
            }
        )
        return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect raw 1bit-to-2bit module drift for CSQ.")
    parser.add_argument("--standard-1bit", required=True, help="Converted CSQ standard-1bit HF checkpoint.")
    parser.add_argument("--standard-2bit", required=True, help="Converted CSQ standard-2bit HF checkpoint.")
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--num-samples", type=int, default=32)
    parser.add_argument("--tokens-per-sample", type=int, default=1024)
    parser.add_argument("--dtype", choices=tuple(DTYPES), default="auto")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _load_samples(path: str | Path) -> list[Any]:
    data = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(data, dict):
        data = data.get("data", data.get("input_ids", data))
    if isinstance(data, torch.Tensor):
        return [row.unsqueeze(0) if row.ndim == 1 else row for row in data]
    if not isinstance(data, list):
        raise TypeError(f"Unsupported calibration object: {type(data).__name__}")
    return data


def _input_ids(sample: Any) -> torch.Tensor:
    if isinstance(sample, torch.Tensor):
        tensor = sample
    elif isinstance(sample, dict):
        tensor = sample["input_ids"]
    elif isinstance(sample, (list, tuple)):
        tensor = sample[0]
    else:
        raise TypeError(f"Unsupported sample: {type(sample).__name__}")
    tensor = torch.as_tensor(tensor, dtype=torch.long)
    return tensor.unsqueeze(0) if tensor.ndim == 1 else tensor


def _stats(prefix: str, tensor: torch.Tensor) -> dict[str, float]:
    value = tensor.detach().float()
    absolute = value.abs()
    rms = value.square().mean().sqrt().item()
    return {
        f"{prefix}_abs_mean": absolute.mean().item(),
        f"{prefix}_rms": rms,
        f"{prefix}_abs_max": absolute.max().item(),
        f"{prefix}_outlier_frac": (absolute > 6.0 * max(rms, 1e-12)).float().mean().item(),
    }


def _compare(base: torch.Tensor, donor: torch.Tensor) -> dict[str, float]:
    base, donor = base.detach().float(), donor.detach().float()
    delta = donor - base
    base_energy, donor_energy = base.square().mean().item(), donor.square().mean().item()
    mse = delta.square().mean().item()
    return {
        "calib_delta_abs_mean": delta.abs().mean().item(),
        "calib_delta_rms": delta.square().mean().sqrt().item(),
        "calib_delta_mse": mse,
        "calib_delta_rel_mse": mse / max(base_energy, 1e-12),
        "calib_delta_cosine": F.cosine_similarity(
            base.reshape(-1, base.shape[-1]), donor.reshape(-1, donor.shape[-1]), dim=-1, eps=1e-8
        ).mean().item(),
        "calib_base_output_energy": base_energy,
        "calib_donor_output_energy": donor_energy,
    }


@torch.no_grad()
def main() -> None:
    args = parse_args()
    output = Path(args.output)
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists; pass --overwrite: {output}")
    device = torch.device(args.device)
    load_args = {
        "dtype": DTYPES[args.dtype],
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    base = AutoModelForCausalLM.from_pretrained(args.standard_1bit, **load_args).to(device).eval()
    donor = AutoModelForCausalLM.from_pretrained(args.standard_2bit, **load_args).to(device).eval()
    adapter = resolve_adapter(base)
    if resolve_adapter(donor).name != adapter.name:
        raise ValueError("Standard checkpoints use different architectures")
    base_layers, donor_layers = adapter.layers(base), adapter.layers(donor)
    running = {
        (layer, module): RunningStats()
        for layer in range(len(base_layers))
        for module in adapter.linear_modules
    }
    handles = []
    for layer in range(len(base_layers)):
        for module_name in adapter.linear_modules:
            donor_module = get_nested_module(donor_layers[layer], module_name)

            def hook(_module: torch.nn.Module, inputs: tuple[Any, ...], result: Any, *, key=(layer, module_name), peer=donor_module) -> None:
                input_tensor = inputs[0]
                base_output = result[0] if isinstance(result, (tuple, list)) else result
                donor_output = peer(input_tensor)
                donor_output = donor_output[0] if isinstance(donor_output, (tuple, list)) else donor_output
                metrics = {}
                metrics.update(_stats("calib_input", input_tensor))
                metrics.update(_stats("calib_base_output", base_output))
                metrics.update(_stats("calib_donor_output", donor_output))
                metrics.update(_compare(base_output, donor_output))
                running[key].add(metrics, base_output)

            handles.append(get_nested_module(base_layers[layer], module_name).register_forward_hook(hook))
    samples = _load_samples(args.calibration)[: args.num_samples]
    token_counts = []
    try:
        for sample in tqdm(samples, desc="Collecting CSQ module drift"):
            ids = _input_ids(sample)[:, : args.tokens_per_sample].to(device)
            mask = torch.ones_like(ids)
            token_counts.append(int(mask.sum().item()))
            base(input_ids=ids, attention_mask=mask, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    payload = {
        "kind": "csq_module_drift_v1",
        "standard_1bit": args.standard_1bit,
        "standard_2bit": args.standard_2bit,
        "calibration": args.calibration,
        "num_samples_requested": args.num_samples,
        "num_samples_used": len(samples),
        "tokens_per_sample": args.tokens_per_sample,
        "token_counts": token_counts,
        "layers": list(range(len(base_layers))),
        "modules": list(adapter.linear_modules),
        "features": [
            {"layer": layer, "module": module, "features": stats.result()}
            for (layer, module), stats in sorted(running.items())
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote CSQ drift: {output} modules={len(payload['features'])}")


if __name__ == "__main__":
    main()
