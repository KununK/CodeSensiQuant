from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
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
    parser = argparse.ArgumentParser(description="Convert SpQR optimized per-module files to a HF SpQR directory.")
    parser.add_argument("--model", required=True, help="Base HF model path or repo id.")
    parser.add_argument("--legacy-path", required=True, help="Original SpQR legacy output path with args.pt.")
    parser.add_argument("--optimized-per-layer", required=True, help="Output of convert_legacy_model_format.py --save_per_layer.")
    parser.add_argument("--output-dir", required=True, help="HF output directory.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--save-tokenizer", action="store_true")
    return parser.parse_args()


def tensor_data(value: torch.Tensor) -> torch.Tensor:
    value = value.detach().cpu()
    if torch.is_floating_point(value):
        return value.half()
    return value


def main() -> None:
    args = parse_args()
    optimized = Path(args.optimized_per_layer)
    legacy = Path(args.legacy_path)
    output = Path(args.output_dir)
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(f"{output} exists. Pass --overwrite.")
        if not output.is_dir():
            raise NotADirectoryError(output)
    output.mkdir(parents=True, exist_ok=True)

    quant_args = torch.load(legacy / "args.pt", map_location="cpu")
    config = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    num_layers = int(config.num_hidden_layers)

    state_dict: dict[str, torch.Tensor] = {}
    shapes: dict[str, int] = {}

    for layer_idx in range(num_layers):
        for module_name in QUANTIZED_MODULES:
            path = optimized / str(layer_idx) / module_name
            if not path.is_file():
                raise FileNotFoundError(path)
            module = torch.load(path, map_location="cpu", weights_only=False)
            prefix = f"model.layers.{layer_idx}.{module_name}"
            params = dict(module.named_parameters())
            for param_name in ("dense_weights", "row_offsets", "col_vals", "in_perm", "bias"):
                if param_name not in params:
                    continue
                tensor = tensor_data(params[param_name])
                state_dict[f"{prefix}.{param_name}"] = tensor
                if param_name in {"dense_weights", "row_offsets", "col_vals", "in_perm", "bias"}:
                    shapes[f"{prefix}.{param_name}.shape"] = tensor.shape[0]
            if f"{prefix}.in_perm.shape" not in shapes:
                shapes[f"{prefix}.in_perm.shape"] = 0

    non_quantized = torch.load(optimized / "not_quantized_weights.pt", map_location="cpu")
    for key, value in non_quantized.items():
        if key in state_dict:
            continue
        state_dict[key] = tensor_data(value)

    qcfg = {
        "quant_method": "spqr",
        "bits": int(quant_args["wbits"]),
        "beta1": int(quant_args["qq_groupsize"]),
        "beta2": int(quant_args["groupsize"]),
        "shapes": shapes,
        "modules_to_not_convert": ["lm_head"],
    }
    config.quantization_config = qcfg
    config.torch_dtype = "float16"
    config.save_pretrained(output)

    save_file(state_dict, output / "model.safetensors", metadata={"format": "pt"})

    if args.save_tokenizer:
        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, use_fast=False)
        tokenizer.save_pretrained(output)

    metadata = {
        "base_model": args.model,
        "legacy_path": str(legacy),
        "optimized_per_layer": str(optimized),
        "num_tensors": len(state_dict),
        "num_shapes": len(shapes),
        "quantization_config": qcfg,
    }
    (output / "codesensiquant_spqr_conversion.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Wrote HF SpQR directory: {output}")
    print(f"Saved tensors: {len(state_dict)}")
    print(f"Saved shapes: {len(shapes)}")


if __name__ == "__main__":
    main()
