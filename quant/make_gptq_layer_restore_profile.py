from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_layers(value: str, total_layers: int) -> list[int]:
    if value == "all":
        return list(range(total_layers))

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

    deduped = sorted(set(layers))
    for layer in deduped:
        if layer < 0 or layer >= total_layers:
            raise ValueError(f"Layer {layer} out of range 0..{total_layers - 1}")
    return deduped


def infer_num_layers(model_dir: Path) -> int:
    config_path = model_dir / "config.json"
    with config_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    num_layers = cfg.get("num_hidden_layers")
    if not isinstance(num_layers, int) or num_layers <= 0:
        raise ValueError(f"Could not infer num_hidden_layers from {config_path}")
    return num_layers


def quote_bash(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create an eval profile for mixed GPTQ layer replacement experiments."
    )
    parser.add_argument("--base-dir", required=True, help="Base GPTQ checkpoint directory.")
    parser.add_argument("--donor-dir", required=True, help="Donor GPTQ checkpoint directory.")
    parser.add_argument("--profile-name", required=True)
    parser.add_argument("--base-run-name", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--layers", default="all", help="Layer list/range, e.g. all, 0, 0-3, 0,3,7.")
    parser.add_argument("--tokenizer", default=None, help="Tokenizer source; defaults to --base-dir.")
    parser.add_argument(
        "--backend",
        default="triton",
        help="GPTQModel backend for both base and donor. Use the same backend to avoid mixed CUDA kernels.",
    )
    parser.add_argument(
        "--layer-run-suffix",
        default="restore-l{layer:02d}-int4",
        help="Run-name suffix template. Available field: {layer}.",
    )
    parser.add_argument(
        "--description",
        default="Each run loads the base checkpoint and replaces one transformer block from donor.",
        help="Comment written into the generated profile.",
    )
    args = parser.parse_args()

    base_dir = Path(args.base_dir)
    donor_dir = Path(args.donor_dir)
    total_layers = infer_num_layers(base_dir)
    layers = parse_layers(args.layers, total_layers)
    tokenizer = args.tokenizer or args.base_dir

    lines = [
        "#!/usr/bin/env bash",
        "",
        f"PROFILE_NAME={quote_bash(args.profile_name)}",
        "",
        "# Format:",
        "#   run_name|model|dtype|quantization",
        f"# {args.description}",
        "RUN_SPECS=(",
    ]
    for layer in layers:
        suffix = args.layer_run_suffix.format(layer=layer)
        run_name = f"{args.base_run_name}-{suffix}"
        spec = (
            "mixed-gptq:"
            f"base={args.base_dir};"
            f"donor={args.donor_dir};"
            f"tokenizer={tokenizer};"
            f"backend={args.backend};"
            f"layers={layer}"
        )
        lines.append(f"  {quote_bash(f'{run_name}|{spec}|auto|none')}")
    lines.append(")")
    lines.append("")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {output_path} with {len(layers)} runs")


if __name__ == "__main__":
    main()
