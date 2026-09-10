#!/usr/bin/env python3
"""Measure GPTQ INT2-to-INT4 local Hessian reconstruction gains."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyse.hessian_sensitivity.metrics import (  # noqa: E402
    HessianErrorAccumulator,
    aggregate_accumulators,
    average_ranks,
)
from analyse.sensitivity_selector.export_labels import ALL_LINEAR  # noqa: E402


DTYPES: dict[str, Any] = {
    "auto": "auto",
    "fp16": torch.float16,
    "float16": torch.float16,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp32": torch.float32,
    "float32": torch.float32,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-model", default="Qwen/Qwen2.5-Coder-14B-Instruct")
    parser.add_argument(
        "--int2-model",
        default="quant/outputs/gptq/qwen-qwen2.5-coder-14b-instruct-gptq-int2-magicoder",
    )
    parser.add_argument(
        "--int4-model",
        default="quant/outputs/gptq/qwen-qwen2.5-coder-14b-instruct-gptq-int4-magicoder",
    )
    parser.add_argument(
        "--tokenizer",
        default=None,
        help="Tokenizer path. Defaults to --int2-model.",
    )
    parser.add_argument(
        "--output",
        default=(
            "analyse/hessian_sensitivity/cache/"
            "qwen25-coder-14b-gptq-int2-to-int4-magicoder-s32-t1024.json"
        ),
    )
    parser.add_argument("--num-samples", type=int, default=32)
    parser.add_argument("--tokens-per-sample", type=int, default=1024)
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="auto")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--gptq-backend", default="triton")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--modules", default=",".join(ALL_LINEAR))
    parser.add_argument("--layer-range", default="")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve_path(value: str) -> str:
    path = Path(value)
    if path.exists():
        return str(path.resolve())
    candidate = REPO_ROOT / path
    return str(candidate.resolve()) if candidate.exists() else value


def transformer_layers(model: Any) -> Any:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise AttributeError("Could not locate transformer layers on model")


def nested_module(module: torch.nn.Module, path: str) -> torch.nn.Module:
    current = module
    for part in path.split("."):
        if not hasattr(current, part):
            raise AttributeError(f"Could not locate module {path!r}")
        current = getattr(current, part)
    return current


def module_device(module: torch.nn.Module) -> torch.device:
    for tensor in list(module.parameters(recurse=False)) + list(module.buffers(recurse=False)):
        return tensor.device
    for tensor in list(module.parameters()) + list(module.buffers()):
        return tensor.device
    return torch.device("cpu")


def parse_modules(value: str) -> list[str]:
    modules = [item.strip() for item in value.split(",") if item.strip()]
    unknown = sorted(set(modules) - set(ALL_LINEAR))
    if not modules or unknown:
        raise ValueError(f"Invalid --modules; unknown={unknown}")
    return modules


def parse_layer_range(value: str, total_layers: int) -> list[int]:
    if not value:
        return list(range(total_layers))
    if "-" in value:
        start_text, end_text = value.split("-", 1)
        start, end = int(start_text), int(end_text)
    else:
        start = end = int(value)
    if start < 0 or end < start or end >= total_layers:
        raise ValueError(f"Invalid --layer-range {value!r} for {total_layers} layers")
    return list(range(start, end + 1))


def quantization_config(path: str) -> dict[str, Any]:
    config_path = Path(resolve_path(path)) / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    quant = config.get("quantization_config")
    if isinstance(quant, list):
        quant = quant[0] if quant else None
    if not isinstance(quant, dict):
        raise ValueError(f"Missing GPTQ quantization_config in {config_path}")
    return quant


def embedded_calibration_texts(int2_path: str, int4_path: str) -> tuple[list[str], str]:
    int2_quant = quantization_config(int2_path)
    int4_quant = quantization_config(int4_path)
    if int(int2_quant.get("bits", -1)) != 2 or int(int4_quant.get("bits", -1)) != 4:
        raise ValueError("Expected a GPTQ INT2 checkpoint and a GPTQ INT4 checkpoint")
    int2_texts = int2_quant.get("dataset")
    int4_texts = int4_quant.get("dataset")
    if not isinstance(int2_texts, list) or not all(isinstance(text, str) for text in int2_texts):
        raise ValueError("INT2 config does not contain its embedded calibration text list")
    if int2_texts != int4_texts:
        raise ValueError("INT2 and INT4 checkpoints were not quantized with identical calibration texts")
    digest = hashlib.sha256("\0".join(int2_texts).encode("utf-8")).hexdigest()
    return int2_texts, digest


def load_source_model(args: argparse.Namespace, device: torch.device) -> Any:
    return AutoModelForCausalLM.from_pretrained(
        resolve_path(args.source_model),
        dtype=DTYPES[args.dtype],
        device_map={"": str(device)},
        low_cpu_mem_usage=True,
        trust_remote_code=args.trust_remote_code,
    ).eval()


def load_gptq_model(path: str, args: argparse.Namespace, device: torch.device) -> Any:
    from gptqmodel import BACKEND, GPTQModel

    wrapper = GPTQModel.load(
        resolve_path(path),
        backend=BACKEND(args.gptq_backend),
        dtype=DTYPES[args.dtype],
        device_map={"": str(device)},
        trust_remote_code=args.trust_remote_code,
    )
    return wrapper.model.eval()


def peer_forward(peer: torch.nn.Module, inputs: torch.Tensor, output_device: torch.device) -> torch.Tensor:
    peer_input = inputs.to(module_device(peer))
    output = peer(peer_input)
    if isinstance(output, (tuple, list)):
        output = output[0]
    if not isinstance(output, torch.Tensor):
        raise TypeError(f"Expected tensor module output, got {type(output)}")
    return output.to(output_device)


def build_hook(
    int2_module: torch.nn.Module,
    int4_module: torch.nn.Module,
    accumulator: HessianErrorAccumulator,
) -> Any:
    def hook(_module: torch.nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
        if not inputs or not isinstance(inputs[0], torch.Tensor):
            return
        source_output = output[0] if isinstance(output, (tuple, list)) else output
        if not isinstance(source_output, torch.Tensor):
            return
        int2_output = peer_forward(int2_module, inputs[0], source_output.device)
        int4_output = peer_forward(int4_module, inputs[0], source_output.device)
        tokens = int(source_output.reshape(-1, source_output.shape[-1]).shape[0])
        accumulator.update(source_output, int2_output, int4_output, tokens=tokens)

    return hook


def add_rank(items: list[dict[str, Any]], score_key: str) -> None:
    ranks = average_ranks([float(item[score_key]) for item in items], descending=True)
    for item, rank in zip(items, ranks):
        item["hessian_rank"] = rank


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def collect(args: argparse.Namespace) -> dict[str, Any]:
    output_path = Path(args.output)
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists; pass --overwrite: {output_path}")
    if args.num_samples <= 0 or args.tokens_per_sample <= 0:
        raise ValueError("--num-samples and --tokens-per-sample must be positive")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    texts, calibration_sha256 = embedded_calibration_texts(args.int2_model, args.int4_model)
    texts = texts[: args.num_samples]
    tokenizer = AutoTokenizer.from_pretrained(
        resolve_path(args.tokenizer or args.int2_model),
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Loading source, GPTQ INT2, and GPTQ INT4 models ...", flush=True)
    source_model = load_source_model(args, device)
    int2_model = load_gptq_model(args.int2_model, args, device)
    int4_model = load_gptq_model(args.int4_model, args, device)
    source_layers = transformer_layers(source_model)
    int2_layers = transformer_layers(int2_model)
    int4_layers = transformer_layers(int4_model)
    if not (len(source_layers) == len(int2_layers) == len(int4_layers)):
        raise ValueError("Source, INT2, and INT4 layer counts differ")

    modules = parse_modules(args.modules)
    layers = parse_layer_range(args.layer_range, len(source_layers))
    accumulators = {
        (layer, module): HessianErrorAccumulator() for layer in layers for module in modules
    }
    parameter_counts: dict[tuple[int, str], int] = {}
    handles = []
    for layer in layers:
        for module_name in modules:
            source_module = nested_module(source_layers[layer], module_name)
            int2_module = nested_module(int2_layers[layer], module_name)
            int4_module = nested_module(int4_layers[layer], module_name)
            parameter_counts[(layer, module_name)] = sum(
                parameter.numel() for parameter in source_module.parameters()
            )
            handles.append(
                source_module.register_forward_hook(
                    build_hook(int2_module, int4_module, accumulators[(layer, module_name)])
                )
            )

    token_counts: list[int] = []
    try:
        for text in tqdm(texts, desc="Measuring full-Hessian local reconstruction"):
            encoded = tokenizer(
                text,
                return_tensors="pt",
                add_special_tokens=True,
                truncation=True,
                max_length=args.tokens_per_sample,
            )
            input_ids = encoded["input_ids"].to(device)
            attention_mask = encoded.get("attention_mask", torch.ones_like(input_ids)).to(device)
            token_counts.append(int(attention_mask.sum().item()))
            source_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()

    module_rows: list[dict[str, Any]] = []
    for (layer, module_name), accumulator in sorted(accumulators.items()):
        metrics = accumulator.as_dict()
        parameters = parameter_counts[(layer, module_name)]
        module_rows.append(
            {
                "layer": layer,
                "module": module_name,
                "parameters": parameters,
                **metrics,
                "relative_gain_per_million_parameters": (
                    float(metrics["relative_hessian_upgrade_gain"]) / (parameters / 1_000_000)
                ),
            }
        )
    add_rank(module_rows, "relative_hessian_upgrade_gain")

    layer_rows: list[dict[str, Any]] = []
    for layer in layers:
        layer_accumulator = aggregate_accumulators(
            accumulators[(layer, module_name)] for module_name in modules
        )
        metrics = layer_accumulator.as_dict()
        parameters = sum(parameter_counts[(layer, module_name)] for module_name in modules)
        layer_rows.append(
            {
                "layer": layer,
                "parameters": parameters,
                **metrics,
                "relative_gain_per_million_parameters": (
                    float(metrics["relative_hessian_upgrade_gain"]) / (parameters / 1_000_000)
                ),
            }
        )
    add_rank(layer_rows, "relative_hessian_upgrade_gain")

    return {
        "schema": "codesensiquant.hessian_sensitivity.v1",
        "formulation": {
            "primary_score": "relative_hessian_upgrade_gain",
            "definition": "(||(W-W2)X||_F^2-||(W-W4)X||_F^2)/||WX||_F^2",
            "equivalence": "||DeltaW X||_F^2 = Tr(DeltaW (X X^T) DeltaW^T)",
            "activation_source": "source_model",
        },
        "source_model": args.source_model,
        "int2_model": args.int2_model,
        "int4_model": args.int4_model,
        "gptq_backend": args.gptq_backend,
        "dtype": args.dtype,
        "device": str(device),
        "calibration": {
            "source": "embedded GPTQ calibration dataset",
            "sha256_all_256_texts": calibration_sha256,
            "num_samples_requested": args.num_samples,
            "num_samples_used": len(texts),
            "tokens_per_sample": args.tokens_per_sample,
            "token_counts": token_counts,
        },
        "layers": layer_rows,
        "modules": module_rows,
    }


def main() -> None:
    args = parse_args()
    result = collect(args)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_csv(output.with_suffix(".layers.csv"), result["layers"])
    write_csv(output.with_suffix(".modules.csv"), result["modules"])
    print(f"Wrote Hessian scores: {output}")
    print(f"Modules: {len(result['modules'])}; layers: {len(result['layers'])}")
    print("Layer Hessian ranking (1 = most sensitive):")
    print("rank  layer  relative_gain  recovery_fraction")
    for row in sorted(
        result["layers"], key=lambda item: (float(item["hessian_rank"]), int(item["layer"]))
    ):
        print(
            f"{float(row['hessian_rank']):4.1f}  L{int(row['layer']):02d}  "
            f"{float(row['relative_hessian_upgrade_gain']):13.8f}  "
            f"{float(row['hessian_error_recovery_fraction']):17.6f}"
        )


if __name__ == "__main__":
    main()
