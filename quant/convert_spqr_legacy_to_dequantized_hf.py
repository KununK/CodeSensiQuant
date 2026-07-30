from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Iterable

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig, AutoTokenizer

QUANTIZED_MODULES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert a SpQR legacy output directory to a plain HF checkpoint with dequantized quantized weights."
    )
    parser.add_argument("--model", required=True, help="Base HF model path or repo id.")
    parser.add_argument("--legacy-path", required=True, help="SpQR legacy quantization output directory.")
    parser.add_argument("--spqr-repo", default="/data/vlm/jlk/Quant/SpQR", help="Local SpQR repo path for modelutils.py.")
    parser.add_argument("--output-dir", required=True, help="Output HF checkpoint directory.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--save-tokenizer", action="store_true")
    parser.add_argument(
        "--fill-missing-from-base",
        action="store_true",
        help="For smoke partial quantization, copy missing quantized layer weights from the base model.",
    )
    return parser.parse_args()


def load_base_index(model_path: Path) -> tuple[dict[str, str], dict[str, list[str]]]:
    index_path = model_path / "model.safetensors.index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"Expected sharded safetensors index at {index_path}")
    weight_map = json.loads(index_path.read_text())["weight_map"]
    by_file: dict[str, list[str]] = {}
    for key, filename in weight_map.items():
        by_file.setdefault(filename, []).append(key)
    return weight_map, by_file


def load_base_tensors(model_path: Path, keys: Iterable[str], weight_map: dict[str, str]) -> dict[str, torch.Tensor]:
    wanted = set(keys)
    by_file: dict[str, list[str]] = {}
    for key in wanted:
        by_file.setdefault(weight_map[key], []).append(key)

    result: dict[str, torch.Tensor] = {}
    for filename, file_keys in by_file.items():
        with safe_open(model_path / filename, framework="pt", device="cpu") as handle:
            for key in file_keys:
                result[key] = tensor_data(handle.get_tensor(key))
    return result


def tensor_data(value: torch.Tensor) -> torch.Tensor:
    value = value.detach().cpu()
    if torch.is_floating_point(value):
        return value.half()
    return value


def quant_module_path(legacy: Path, layer_idx: int, module_name: str) -> Path:
    return legacy / str(layer_idx) / module_name


def main() -> None:
    args = parse_args()
    legacy = Path(args.legacy_path)
    output = Path(args.output_dir)
    model_path = Path(args.model)

    if output.exists():
        if not args.overwrite:
            raise FileExistsError(f"{output} exists. Pass --overwrite.")
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(Path(args.spqr_repo).resolve()))
    from modelutils import layer_weight_dequantization  # noqa: PLC0415

    config = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    num_layers = int(config.num_hidden_layers)
    weight_map, _ = load_base_index(model_path)

    non_quantized_path = legacy / "not_quantized_weights.pt"
    if not non_quantized_path.exists():
        raise FileNotFoundError(non_quantized_path)
    non_quantized = torch.load(non_quantized_path, map_location="cpu")

    shard_index: dict[str, str] = {}
    total_size = 0
    shard_count = num_layers + 1

    def save_shard(filename: str, shard: dict[str, torch.Tensor]) -> None:
        nonlocal total_size
        for key, tensor in shard.items():
            shard_index[key] = filename
            total_size += tensor.numel() * tensor.element_size()
        save_file(shard, output / filename, metadata={"format": "pt"})

    global_keys = [
        key
        for key in non_quantized
        if not key.startswith("model.layers.")
    ]
    global_shard = {key: tensor_data(non_quantized[key]) for key in global_keys}
    save_shard(f"model-00001-of-{shard_count:05d}.safetensors", global_shard)

    for layer_idx in range(num_layers):
        print(f"Converting layer {layer_idx}/{num_layers - 1}", flush=True)
        shard: dict[str, torch.Tensor] = {}
        layer_prefix = f"model.layers.{layer_idx}."

        for key, value in non_quantized.items():
            if key.startswith(layer_prefix):
                shard[key] = tensor_data(value)

        for module_name in QUANTIZED_MODULES:
            path = quant_module_path(legacy, layer_idx, module_name)
            weight_key = f"{layer_prefix}{module_name}.weight"
            if path.exists():
                quantized_params = torch.load(path, map_location="cpu")
                weight = layer_weight_dequantization(quantized_params)
                if torch.isnan(weight).any() or torch.isinf(weight).any():
                    raise FloatingPointError(f"NaN/Inf after dequantizing {path}")
                shard[weight_key] = weight.half().contiguous()
            elif args.fill_missing_from_base:
                shard.update(load_base_tensors(model_path, [weight_key], weight_map))
            else:
                raise FileNotFoundError(path)

        save_shard(f"model-{layer_idx + 2:05d}-of-{shard_count:05d}.safetensors", shard)

    index = {
        "metadata": {"total_size": total_size},
        "weight_map": shard_index,
    }
    (output / "model.safetensors.index.json").write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")

    config.torch_dtype = "float16"
    if hasattr(config, "quantization_config"):
        delattr(config, "quantization_config")
    config.save_pretrained(output)

    metadata = {
        "base_model": args.model,
        "legacy_path": str(legacy),
        "spqr_repo": str(Path(args.spqr_repo).resolve()),
        "checkpoint_kind": "spqr_dequantized_eval",
        "fill_missing_from_base": bool(args.fill_missing_from_base),
        "num_layers": num_layers,
        "num_tensors": len(shard_index),
        "total_size": total_size,
    }
    (output / "codesensiquant_spqr_dequantized_eval.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    if args.save_tokenizer:
        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, use_fast=False)
        tokenizer.save_pretrained(output)

    print(f"Wrote dequantized SpQR eval checkpoint: {output}")
    print(f"Saved tensors: {len(shard_index)}")
    print(f"Total tensor bytes: {total_size}")


if __name__ == "__main__":
    main()
