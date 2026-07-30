from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from transformers import AutoConfig, AutoTokenizer, AwqConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert llm-awq real-quant .pt to a local HF AWQ directory.")
    parser.add_argument("--model-path", required=True, help="Original HF model path or local snapshot path.")
    parser.add_argument("--quantized-model-path", required=True, help="llm-awq real quantized .pt state_dict path.")
    parser.add_argument("--output-dir", required=True, help="Output local HF directory.")
    parser.add_argument("--w-bit", type=int, default=4)
    parser.add_argument("--q-group-size", type=int, default=128)
    parser.add_argument("--no-zero-point", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--copy-weights", action="store_true", help="Copy weights instead of hard-linking when possible.")
    return parser.parse_args()


def link_or_copy(src: Path, dst: Path, copy_weights: bool) -> str:
    if copy_weights:
        shutil.copy2(src, dst)
        return "copy"
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy_fallback"


def main() -> None:
    args = parse_args()
    quantized = Path(args.quantized_model_path)
    if not quantized.is_file():
        raise FileNotFoundError(quantized)

    output = Path(args.output_dir)
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(f"{output} exists. Pass --overwrite to replace metadata/weights.")
        if not output.is_dir():
            raise NotADirectoryError(output)
    output.mkdir(parents=True, exist_ok=True)

    config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
    config.quantization_config = AwqConfig(
        bits=args.w_bit,
        group_size=args.q_group_size,
        zero_point=not args.no_zero_point,
        backend="llm-awq",
        version="gemv",
        modules_to_not_convert=["lm_head"],
    )
    config.save_pretrained(output)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=False, trust_remote_code=True)
    tokenizer.save_pretrained(output)

    dst = output / "pytorch_model.bin"
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    mode = link_or_copy(quantized, dst, copy_weights=args.copy_weights)

    metadata = {
        "source_model": args.model_path,
        "quantized_model_path": str(quantized),
        "weight_file": "pytorch_model.bin",
        "weight_link_mode": mode,
        "w_bit": args.w_bit,
        "q_group_size": args.q_group_size,
        "zero_point": not args.no_zero_point,
        "format": "llm-awq",
    }
    (output / "codesensiquant_awq_conversion.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote HF AWQ directory: {output}")
    print(f"Weights stored as {mode}: {dst}")


if __name__ == "__main__":
    main()
