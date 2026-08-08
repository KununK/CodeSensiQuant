from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM


ALL_LINEAR_MODULES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
MLP_V_MODULES = (
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
    "self_attn.v_proj",
)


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
    return sorted(set(layers))


def parse_modules(value: str) -> list[str]:
    modules = [part.strip() for part in value.split(",") if part.strip()]
    if not modules:
        raise ValueError("Module list must not be empty")
    return sorted(set(modules))


def expand_targets(args: argparse.Namespace) -> list[tuple[int, str]]:
    targets: set[tuple[int, str]] = set()
    if args.preset == "module_frontier":
        for layer in range(20, 41):
            for module in ALL_LINEAR_MODULES:
                targets.add((layer, module))
        for layer in list(range(16, 20)) + list(range(41, 45)):
            for module in MLP_V_MODULES:
                targets.add((layer, module))
    elif args.preset != "none":
        raise ValueError(f"Unsupported preset: {args.preset}")

    if args.layers:
        modules = parse_modules(args.modules)
        for layer in parse_layer_list(args.layers):
            for module in modules:
                targets.add((layer, module))

    if not targets:
        raise ValueError("No targets selected. Use --preset or --layers/--modules.")
    return sorted(targets)


def get_nested_module(module: Any, module_path: str) -> Any:
    current = module
    for part in module_path.split("."):
        current = getattr(current, part)
    return current


def transformer_layers(model: Any) -> Any:
    return model.model.layers


def module_path(layer: int, module: str) -> str:
    return f"model.layers.{layer}.{module}"


def load_calibration(path: Path, num_samples: int, tokens_per_sample: int | None) -> list[torch.Tensor]:
    data = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(data, list):
        raise ValueError(f"Calibration file must contain a list of tensors: {path}")
    samples: list[torch.Tensor] = []
    for item in data[:num_samples]:
        if not torch.is_tensor(item):
            raise ValueError(f"Calibration item is not a tensor: {type(item)}")
        if item.ndim != 2 or item.shape[0] != 1:
            raise ValueError(f"Calibration tensor must have shape [1, seqlen], got {tuple(item.shape)}")
        if tokens_per_sample is not None:
            item = item[:, :tokens_per_sample]
        samples.append(item.long())
    if not samples:
        raise ValueError("No calibration samples loaded")
    return samples


def group_scores_from_channel_scores(channel_scores: torch.Tensor, group_size: int) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    out_features = int(channel_scores.numel())
    for group, start in enumerate(range(0, out_features, group_size)):
        end = min(start + group_size, out_features)
        score = float(channel_scores[start:end].sum().item())
        groups.append(
            {
                "group": group,
                "start": start,
                "end": end,
                "score": score,
                "mean_score": score / max(end - start, 1),
            }
        )
    return groups


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Score AQLM output-channel groups by donor/base output difference on "
            "calibration activations."
        )
    )
    parser.add_argument("--base", required=True, help="AQLM base checkpoint, usually 1bit HF.")
    parser.add_argument("--donor", required=True, help="AQLM donor checkpoint, usually 2bit HF.")
    parser.add_argument("--calibration", required=True, help="Tokenized calibration .pth file.")
    parser.add_argument("--output", required=True, help="Output score JSON path.")
    parser.add_argument("--preset", default="module_frontier", help="Target preset: module_frontier or none.")
    parser.add_argument("--layers", default="", help="Optional extra layer list, e.g. 16-20,40.")
    parser.add_argument(
        "--modules",
        default=",".join(ALL_LINEAR_MODULES),
        help="Modules used with --layers.",
    )
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--tokens-per-sample", type=int, default=512)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    targets = expand_targets(args)
    target_set = set(targets)
    calibration = load_calibration(
        Path(args.calibration),
        num_samples=args.num_samples,
        tokens_per_sample=args.tokens_per_sample,
    )

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    dtype: str | torch.dtype = args.dtype
    if device.type == "cpu" and args.dtype == "auto":
        dtype = torch.float32
    model_kwargs = {
        "device_map": {"": str(device)},
        "low_cpu_mem_usage": True,
        "dtype": dtype,
    }
    print(f"Loading base model: {args.base}")
    base_model = AutoModelForCausalLM.from_pretrained(args.base, **model_kwargs).eval()
    print(f"Loading donor model: {args.donor}")
    donor_model = AutoModelForCausalLM.from_pretrained(args.donor, **model_kwargs).eval()
    base_model.requires_grad_(False)
    donor_model.requires_grad_(False)

    donor_layers = transformer_layers(donor_model)
    accum: dict[tuple[int, str], torch.Tensor] = {}
    token_counts: defaultdict[tuple[int, str], int] = defaultdict(int)
    handles = []

    def make_hook(layer: int, module_name: str):
        donor_module = get_nested_module(donor_layers[layer], module_name)
        key = (layer, module_name)

        def hook(_module: Any, inputs: tuple[torch.Tensor, ...], output_tensor: torch.Tensor) -> None:
            with torch.no_grad():
                donor_output = donor_module(inputs[0])
                diff = (donor_output.float() - output_tensor.float()).pow(2)
                reduce_dims = tuple(range(diff.ndim - 1))
                channel_scores = diff.sum(dim=reduce_dims).detach().cpu()
                if key not in accum:
                    accum[key] = channel_scores
                else:
                    accum[key] += channel_scores
                token_counts[key] += int(diff.numel() // diff.shape[-1])

        return hook

    for layer, module_name in targets:
        module = get_nested_module(transformer_layers(base_model)[layer], module_name)
        handles.append(module.register_forward_hook(make_hook(layer, module_name)))

    try:
        for input_ids in tqdm(calibration, desc="Scoring calibration samples"):
            with torch.no_grad():
                base_model(input_ids.to(device), use_cache=False)
    finally:
        for handle in handles:
            handle.remove()

    entries = []
    for layer, module_name in targets:
        key = (layer, module_name)
        if key not in accum:
            continue
        channel_scores = accum[key]
        entries.append(
            {
                "layer": layer,
                "module": module_name,
                "path": module_path(layer, module_name),
                "out_features": int(channel_scores.numel()),
                "num_tokens": int(token_counts[key]),
                "group_size": int(args.group_size),
                "groups": group_scores_from_channel_scores(channel_scores, args.group_size),
            }
        )

    result = {
        "schema": "codesensiquant.aqlm_group_scores.v1",
        "base": args.base,
        "donor": args.donor,
        "calibration": args.calibration,
        "preset": args.preset,
        "group_size": args.group_size,
        "num_samples": len(calibration),
        "tokens_per_sample": args.tokens_per_sample,
        "targets": len(targets),
        "entries": entries,
    }
    with output.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"Wrote AQLM group scores: {output}")


if __name__ == "__main__":
    main()
