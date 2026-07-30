#!/usr/bin/env python3
"""Convert VPTQ algorithm packed models to release-runtime layout.

The VPTQ algorithm branch writes a mostly release-compatible packed model, but
its layer configs include a few algorithm-only fields that collide with the
release loader. This converter creates a lightweight output directory with
symlinks to the original tensors and a sanitized config.json.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any


UNSUPPORTED_LAYER_KEYS = {
    "enable_proxy_error",
    "norm_dim",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert a VPTQ algorithm packed_model directory for release VPTQ runtime."
    )
    parser.add_argument("--input", required=True, help="Input algorithm packed_model directory.")
    parser.add_argument("--output", required=True, help="Output release-compatible directory.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--copy-large-files",
        action="store_true",
        help="Copy safetensors files instead of symlinking them.",
    )
    return parser.parse_args()


def sanitize_quant_config(config: dict[str, Any]) -> int:
    quant_config = config.get("quantization_config")
    if not isinstance(quant_config, dict):
        raise ValueError("config.json does not contain a quantization_config object")
    if quant_config.get("quant_method") != "vptq":
        raise ValueError(f"Expected quant_method=vptq, got {quant_config.get('quant_method')!r}")

    changed = 0
    config_for_layers = quant_config.get("config_for_layers")
    if not isinstance(config_for_layers, dict):
        raise ValueError("quantization_config.config_for_layers must be an object")

    for layer_config in config_for_layers.values():
        if not isinstance(layer_config, dict):
            continue
        for key in UNSUPPORTED_LAYER_KEYS:
            if key in layer_config:
                layer_config.pop(key)
                changed += 1
        if layer_config.get("indices_as_float") is None:
            layer_config["indices_as_float"] = False
            changed += 1
    return changed


def link_or_copy(src: Path, dst: Path, copy_large_files: bool) -> None:
    if src.name == "config.json":
        return
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy_large_files or src.suffix != ".safetensors":
        shutil.copy2(src, dst)
    else:
        os.symlink(src.resolve(), dst)


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input).resolve()
    output_dir = Path(args.output).resolve()

    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output already exists: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    for src in sorted(input_dir.iterdir()):
        if src.is_file() or src.is_symlink():
            link_or_copy(src, output_dir / src.name, args.copy_large_files)

    config_path = input_dir / "config.json"
    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)
    changed = sanitize_quant_config(config)
    config["codesensiquant_vptq_release_conversion"] = {
        "source": str(input_dir),
        "removed_layer_keys": sorted(UNSUPPORTED_LAYER_KEYS),
        "normalized_indices_as_float": True,
    }
    with (output_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2, sort_keys=False)
        f.write("\n")

    print(f"Wrote release-compatible VPTQ directory: {output_dir}")
    print(f"Sanitized {changed} layer config fields")


if __name__ == "__main__":
    main()
