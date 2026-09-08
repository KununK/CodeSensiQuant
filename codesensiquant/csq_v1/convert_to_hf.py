from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoConfig, AutoTokenizer, GenerationConfig

from .serialization import LAYER_STATE_FORMAT, pack_codes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert a CSQ training checkpoint to a compact HF checkpoint.")
    parser.add_argument("--model", required=True, help="Source Qwen2/Qwen2.5 model or config path.")
    parser.add_argument("--checkpoint", required=True, help="CSQ per-layer training checkpoint.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-shard-size-gib", type=float, default=2.0)
    parser.add_argument("--save-tokenizer", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _tensor_bytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def _write_shards(state: dict[str, torch.Tensor], output: Path, max_bytes: int) -> None:
    shards: list[dict[str, torch.Tensor]] = []
    current: dict[str, torch.Tensor] = {}
    current_bytes = 0
    for name, tensor in sorted(state.items()):
        tensor = tensor.detach().cpu().contiguous()
        size = _tensor_bytes(tensor)
        if current and current_bytes + size > max_bytes:
            shards.append(current)
            current, current_bytes = {}, 0
        current[name] = tensor
        current_bytes += size
    if current:
        shards.append(current)

    weight_map = {}
    total = len(shards)
    for index, shard in enumerate(shards, start=1):
        filename = f"model-{index:05d}-of-{total:05d}.safetensors" if total > 1 else "model.safetensors"
        save_file(shard, output / filename, metadata={"format": "pt"})
        weight_map.update({name: filename for name in shard})
    if total > 1:
        index = {"metadata": {"total_size": sum(_tensor_bytes(t) for t in state.values())}, "weight_map": weight_map}
        (output / "model.safetensors.index.json").write_text(
            json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


def main() -> None:
    args = parse_args()
    checkpoint = Path(args.checkpoint)
    output = Path(args.output_dir)
    if output.exists() and args.overwrite:
        shutil.rmtree(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty; pass --overwrite: {output}")
    output.mkdir(parents=True, exist_ok=True)

    metadata = json.loads((checkpoint / "metadata.json").read_text(encoding="utf-8"))
    allocation = json.loads((checkpoint / "allocation.json").read_text(encoding="utf-8"))
    state: dict[str, torch.Tensor] = {}
    non_quantized = torch.load(checkpoint / "not_quantized_weights.pt", map_location="cpu", weights_only=False)
    state.update({str(name): tensor for name, tensor in non_quantized.items()})
    modules: dict[str, dict[str, int]] = {}
    common = None
    num_layers = int(metadata["num_layers"])
    for layer_index in range(num_layers):
        payload = torch.load(checkpoint / f"{layer_index}.pth", map_location="cpu", weights_only=False)
        if payload.get("format") != LAYER_STATE_FORMAT:
            raise ValueError(f"Layer {layer_index} is not a CSQ v1 payload")
        common = payload["quant_config"]
        module_bits = {str(name): int(bit) for name, bit in payload["module_bits"].items()}
        for local_name, bit in module_bits.items():
            nbits = (
                int(common["sensitive_nbits_per_codebook"])
                if bit == 2
                else int(common["base_nbits_per_codebook"])
            )
            modules[f"model.layers.{layer_index}.{local_name}"] = {"bit": bit, "nbits_per_codebook": nbits}
        for name, tensor in payload["state_dict"].items():
            full_name = f"model.layers.{layer_index}.{name}"
            if ".quantized_weight." in full_name:
                full_name = full_name.replace(".quantized_weight.", ".")
                if full_name.endswith(".codes"):
                    local_name = name.split(".quantized_weight.", 1)[0]
                    bit = module_bits[local_name]
                    nbits = (
                        int(common["sensitive_nbits_per_codebook"])
                        if bit == 2
                        else int(common["base_nbits_per_codebook"])
                    )
                    tensor = pack_codes(tensor, nbits)
            state[full_name] = tensor

    config = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    config_dict = config.to_dict()
    config_dict.update(
        {
            "model_type": "csq_qwen2",
            "architectures": ["CSQForCausalLM"],
            "auto_map": {
                "AutoConfig": "configuration_csq.CSQConfig",
                "AutoModelForCausalLM": "modeling_csq.CSQForCausalLM",
            },
            "csq_quantization": {
                "format": "codesensiquant-hf-v1",
                "mode": metadata["mode"],
                "target_bpw": metadata.get("target_bpw"),
                "selected_bpw": metadata.get("selected_bpw"),
                "dense_num_parameters": int(allocation["parameter_count"]),
                "common": {
                    "in_group_size": int(common["in_group_size"]),
                    "out_group_size": int(common["out_group_size"]),
                    "num_codebooks": int(common["num_codebooks"]),
                },
                "modules": modules,
            },
        }
    )
    (output / "config.json").write_text(json.dumps(config_dict, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "configuration_csq.py").write_text(
        "from codesensiquant.csq_v1.hf import CSQConfig\n", encoding="utf-8"
    )
    (output / "modeling_csq.py").write_text(
        "from codesensiquant.csq_v1.hf import CSQForCausalLM\n", encoding="utf-8"
    )
    _write_shards(state, output, int(args.max_shard_size_gib * 1024**3))
    if args.save_tokenizer:
        AutoTokenizer.from_pretrained(args.model, trust_remote_code=True).save_pretrained(output)
        try:
            GenerationConfig.from_pretrained(args.model).save_pretrained(output)
        except OSError:
            pass
    (output / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote compact CSQ HF checkpoint: {output}")


if __name__ == "__main__":
    main()
