from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from safetensors import safe_open


SAFETENSORS_DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

ALL_LINEAR = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
MLP = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
MLP_V = MLP + ("self_attn.v_proj",)
MLP_O = MLP + ("self_attn.o_proj",)
MLP_V_O = MLP + ("self_attn.v_proj", "self_attn.o_proj")
V = ("self_attn.v_proj",)
O = ("self_attn.o_proj",)
V_O = ("self_attn.v_proj", "self_attn.o_proj")


@dataclass(frozen=True)
class Replacement:
    layers: tuple[int, ...]
    modules: tuple[str, ...] = ()


@dataclass(frozen=True)
class Candidate:
    name: str
    family: str
    description: str
    expected_wt: float
    replacements: tuple[Replacement, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select reproducible code-sensitive mixed-AQLM layer/module allocations "
            "for target BPW budgets."
        )
    )
    parser.add_argument("--base-dir", required=True, help="AQLM 1bit HF checkpoint.")
    parser.add_argument("--donor-dir", required=True, help="AQLM 2bit HF checkpoint.")
    parser.add_argument("--tokenizer-dir", default="", help="Tokenizer path; defaults to base-dir.")
    parser.add_argument(
        "--target-bpw",
        action="append",
        type=float,
        required=True,
        help="Target effective BPW. Repeat to generate multiple runs.",
    )
    parser.add_argument("--profile-name", required=True)
    parser.add_argument("--run-prefix", required=True)
    parser.add_argument("--output-profile", required=True)
    parser.add_argument("--output-plan", required=True)
    parser.add_argument(
        "--policy",
        default="code_sensitive_v1",
        choices=("code_sensitive_v1",),
        help="Selection policy. v1 encodes the current Qwen2.5-Coder-14B AQLM oracle findings.",
    )
    return parser.parse_args()


def layer_range(start: int, end: int) -> tuple[int, ...]:
    if end < start:
        raise ValueError(f"Invalid layer range: {start}-{end}")
    return tuple(range(start, end + 1))


def candidates_code_sensitive_v1() -> list[Candidate]:
    return [
        Candidate(
            name="aqlm-1bit-base",
            family="baseline",
            description="AQLM 1bit base, no 2bit restore.",
            expected_wt=11.84,
            replacements=(),
        ),
        Candidate(
            name="near1bit-l25-l29-v-2bit",
            family="near-1bit",
            description="Restore self_attn.v_proj in L25-L29.",
            expected_wt=13.19,
            replacements=(Replacement(layer_range(25, 29), V),),
        ),
        Candidate(
            name="near1bit-l24-l32-v-2bit",
            family="near-1bit",
            description="Restore self_attn.v_proj in L24-L32.",
            expected_wt=14.75,
            replacements=(Replacement(layer_range(24, 32), V),),
        ),
        Candidate(
            name="near1bit-l20-l40-v-2bit",
            family="near-1bit",
            description="Restore self_attn.v_proj in L20-L40.",
            expected_wt=16.51,
            replacements=(Replacement(layer_range(20, 40), V),),
        ),
        Candidate(
            name="near1bit-l16-l44-v-2bit",
            family="near-1bit",
            description="Restore self_attn.v_proj in L16-L44.",
            expected_wt=17.96,
            replacements=(Replacement(layer_range(16, 44), V),),
        ),
        Candidate(
            name="midbpw-l20-l40-all-linear-l16-l19-l41-l44-mlp-v",
            family="mid-BPW",
            description="Restore L20-L40 all-linear plus L16-L19,L41-L44 MLP+V.",
            expected_wt=63.55,
            replacements=(
                Replacement(layer_range(20, 40), ALL_LINEAR),
                Replacement(layer_range(16, 19) + layer_range(41, 44), MLP_V),
            ),
        ),
        Candidate(
            name="highmid-l20-l40-all-linear-l13-l19-l41-l47-mlp-v",
            family="high-mid",
            description="Restore L20-L40 all-linear plus L13-L19,L41-L47 MLP+V.",
            expected_wt=68.95,
            replacements=(
                Replacement(layer_range(20, 40), ALL_LINEAR),
                Replacement(layer_range(13, 19) + layer_range(41, 47), MLP_V),
            ),
        ),
        Candidate(
            name="highmid-l18-l43-all-linear-l14-l17-l44-l47-mlp-v-o",
            family="high-mid",
            description="Restore L18-L43 all-linear plus L14-L17,L44-L47 MLP+V+O.",
            expected_wt=68.95,
            replacements=(
                Replacement(layer_range(18, 43), ALL_LINEAR),
                Replacement(layer_range(14, 17) + layer_range(44, 47), MLP_V_O),
            ),
        ),
        Candidate(
            name="near2bit-l10-l47-2bit",
            family="near-2bit",
            description="Restore full transformer blocks L10-L47.",
            expected_wt=73.62,
            replacements=(Replacement(layer_range(10, 47)),),
        ),
        Candidate(
            name="near2bit-l10-l47-l0-l9-o",
            family="near-2bit",
            description="Restore full L10-L47 plus L0-L9 o_proj.",
            expected_wt=73.94,
            replacements=(Replacement(layer_range(10, 47)), Replacement(layer_range(0, 9), O)),
        ),
        Candidate(
            name="near2bit-l6-l47-2bit",
            family="near-2bit",
            description="Restore full transformer blocks L6-L47.",
            expected_wt=74.14,
            replacements=(Replacement(layer_range(6, 47)),),
        ),
        Candidate(
            name="near2bit-l4-l47-2bit",
            family="near-2bit",
            description="Restore full transformer blocks L4-L47.",
            expected_wt=74.77,
            replacements=(Replacement(layer_range(4, 47)),),
        ),
        Candidate(
            name="near2bit-l10-l47-l0-l9-v-o",
            family="near-2bit",
            description="Restore full L10-L47 plus L0-L9 v_proj,o_proj.",
            expected_wt=75.08,
            replacements=(Replacement(layer_range(10, 47)), Replacement(layer_range(0, 9), V_O)),
        ),
    ]


def quote_bash(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def layer_list_text(layers: tuple[int, ...]) -> str:
    if not layers:
        return ""
    ranges: list[str] = []
    start = prev = layers[0]
    for layer in layers[1:]:
        if layer == prev + 1:
            prev = layer
            continue
        ranges.append(f"{start}-{prev}" if start != prev else str(start))
        start = prev = layer
    ranges.append(f"{start}-{prev}" if start != prev else str(start))
    return ",".join(ranges)


def module_list_text(modules: tuple[str, ...]) -> str:
    return ",".join(modules)


def is_weight_file(path: Path) -> bool:
    return path.suffix in {".safetensors", ".bin"}


def local_weight_bytes(model_path: str | Path) -> int:
    root = Path(model_path).expanduser()
    if not root.exists():
        raise FileNotFoundError(f"Model path does not exist: {root}")
    files = [root] if root.is_file() else sorted(root.rglob("*"))
    total = sum(path.stat().st_size for path in files if path.is_file() and is_weight_file(path))
    if total <= 0:
        raise ValueError(f"No weight files found under {root}")
    return total


def safetensors_layer_bytes(model_path: str | Path) -> dict[int, int]:
    root = Path(model_path).expanduser()
    files = [root] if root.is_file() else sorted(root.rglob("*.safetensors"))
    if not files:
        raise ValueError(f"No safetensors files found under {root}")

    result: dict[int, int] = {}
    pattern = re.compile(r"^model\.layers\.(\d+)\.")
    for path in files:
        with safe_open(path, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                match = pattern.match(key)
                if not match:
                    continue
                result[int(match.group(1))] = result.get(int(match.group(1)), 0) + tensor_nbytes(
                    handle, key, path
                )
    return result


def safetensors_layer_module_bytes(model_path: str | Path) -> dict[tuple[int, str], int]:
    root = Path(model_path).expanduser()
    files = [root] if root.is_file() else sorted(root.rglob("*.safetensors"))
    if not files:
        raise ValueError(f"No safetensors files found under {root}")

    result: dict[tuple[int, str], int] = {}
    pattern = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
    for path in files:
        with safe_open(path, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                match = pattern.match(key)
                if not match:
                    continue
                rest = match.group(2)
                module = next((name for name in ALL_LINEAR if rest.startswith(name + ".")), None)
                if module is None:
                    continue
                item_key = (int(match.group(1)), module)
                result[item_key] = result.get(item_key, 0) + tensor_nbytes(handle, key, path)
    return result


def tensor_nbytes(handle: Any, key: str, path: Path) -> int:
    tensor_slice = handle.get_slice(key)
    dtype = tensor_slice.get_dtype()
    dtype_bytes = SAFETENSORS_DTYPE_BYTES.get(dtype)
    if dtype_bytes is None:
        raise ValueError(f"Unsupported safetensors dtype {dtype!r} in {path}:{key}")
    numel = 1
    for dim in tensor_slice.get_shape():
        numel *= int(dim)
    return numel * dtype_bytes


def infer_params(base_dir: str | Path) -> int:
    config_path = Path(base_dir).expanduser() / "config.json"
    with config_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    vocab_size = int(cfg["vocab_size"])
    hidden = int(cfg["hidden_size"])
    intermediate = int(cfg["intermediate_size"])
    num_layers = int(cfg["num_hidden_layers"])
    num_attention_heads = int(cfg["num_attention_heads"])
    num_key_value_heads = int(cfg.get("num_key_value_heads", num_attention_heads))
    if cfg.get("model_type") == "qwen3":
        # Qwen3 adds per-head Q/K norms and can use an explicit attention head size.
        head_dim = int(cfg.get("head_dim", hidden // num_attention_heads))
        q_hidden = num_attention_heads * head_dim
        kv_hidden = num_key_value_heads * head_dim
        linears = 2 * hidden * q_hidden + 2 * hidden * kv_hidden + 3 * hidden * intermediate
        biases = q_hidden + 2 * kv_hidden + hidden if cfg.get("attention_bias", False) else 0
        norms = 2 * hidden + 2 * head_dim
        embeddings = vocab_size * hidden * (1 if cfg.get("tie_word_embeddings", False) else 2)
        return embeddings + num_layers * (linears + biases + norms) + hidden
    head_dim = hidden // num_attention_heads
    kv_hidden = num_key_value_heads * head_dim

    embed = vocab_size * hidden
    lm_head = vocab_size * hidden
    per_layer_linear = (
        hidden * hidden  # q_proj
        + hidden * kv_hidden  # k_proj
        + hidden * kv_hidden  # v_proj
        + hidden * hidden  # o_proj
        + hidden * intermediate  # gate_proj
        + hidden * intermediate  # up_proj
        + intermediate * hidden  # down_proj
    )
    per_layer_norm = 2 * hidden
    final_norm = hidden
    return embed + lm_head + num_layers * (per_layer_linear + per_layer_norm) + final_norm


def estimate_candidate_bytes(
    candidate: Candidate,
    base_total: int,
    base_layer_bytes: dict[int, int],
    donor_layer_bytes: dict[int, int],
    base_module_bytes: dict[tuple[int, str], int],
    donor_module_bytes: dict[tuple[int, str], int],
) -> int:
    total = base_total
    current_layer_bytes = dict(base_layer_bytes)
    current_module_bytes = dict(base_module_bytes)

    for replacement in candidate.replacements:
        if not replacement.modules:
            for layer in replacement.layers:
                total -= current_layer_bytes[layer]
                total += donor_layer_bytes[layer]
                current_layer_bytes[layer] = donor_layer_bytes[layer]
                for module in ALL_LINEAR:
                    key = (layer, module)
                    if key in donor_module_bytes:
                        current_module_bytes[key] = donor_module_bytes[key]
            continue
        for layer in replacement.layers:
            for module in replacement.modules:
                key = (layer, module)
                delta = donor_module_bytes[key] - current_module_bytes[key]
                total += delta
                current_layer_bytes[layer] += delta
                current_module_bytes[key] = donor_module_bytes[key]
    return total


def build_model_spec(candidate: Candidate, base_dir: str, donor_dir: str, tokenizer_dir: str) -> str:
    if not candidate.replacements:
        return base_dir

    fields = ["mixed-aqlm:", f"base={base_dir};"]
    for idx, replacement in enumerate(candidate.replacements):
        suffix = "" if idx == 0 else str(idx + 1)
        fields.append(f"donor{suffix}={donor_dir};")
        fields.append(f"layers{suffix}={layer_list_text(replacement.layers)};")
        if replacement.modules:
            fields.append(f"modules{suffix}={module_list_text(replacement.modules)};")
    fields.append(f"tokenizer={tokenizer_dir}")
    return "".join(fields)


def choose_candidates(
    candidates: list[dict[str, Any]],
    targets: list[float],
) -> list[dict[str, Any]]:
    chosen: list[dict[str, Any]] = []
    for target in targets:
        eligible = [item for item in candidates if item["bpw"] <= target + 1e-9]
        if not eligible:
            eligible = [min(candidates, key=lambda item: item["bpw"])]
        best = max(eligible, key=lambda item: (item["expected_wt"], -item["bpw"]))
        item = dict(best)
        item["target_bpw"] = target
        chosen.append(item)
    return chosen


def main() -> None:
    args = parse_args()
    tokenizer_dir = args.tokenizer_dir or args.base_dir
    candidates = candidates_code_sensitive_v1()

    base_total = local_weight_bytes(args.base_dir)
    params = infer_params(args.base_dir)
    base_layer_bytes = safetensors_layer_bytes(args.base_dir)
    donor_layer_bytes = safetensors_layer_bytes(args.donor_dir)
    base_module_bytes = safetensors_layer_module_bytes(args.base_dir)
    donor_module_bytes = safetensors_layer_module_bytes(args.donor_dir)

    evaluated: list[dict[str, Any]] = []
    for candidate in candidates:
        checkpoint_bytes = estimate_candidate_bytes(
            candidate,
            base_total,
            base_layer_bytes,
            donor_layer_bytes,
            base_module_bytes,
            donor_module_bytes,
        )
        bpw = checkpoint_bytes * 8 / params
        evaluated.append(
            {
                "name": candidate.name,
                "family": candidate.family,
                "description": candidate.description,
                "expected_wt": candidate.expected_wt,
                "checkpoint_bytes": checkpoint_bytes,
                "checkpoint_gib": checkpoint_bytes / 1024**3,
                "bpw": bpw,
                "replacements": [
                    {
                        "layers": list(replacement.layers),
                        "modules": list(replacement.modules),
                    }
                    for replacement in candidate.replacements
                ],
                "model": build_model_spec(candidate, args.base_dir, args.donor_dir, tokenizer_dir),
            }
        )

    selected = choose_candidates(evaluated, sorted(set(args.target_bpw)))
    output_plan = {
        "policy": args.policy,
        "base_dir": args.base_dir,
        "donor_dir": args.donor_dir,
        "tokenizer_dir": tokenizer_dir,
        "params": params,
        "targets": sorted(set(args.target_bpw)),
        "selected": selected,
        "candidate_pool": sorted(evaluated, key=lambda item: item["bpw"]),
    }

    output_plan_path = Path(args.output_plan)
    output_plan_path.parent.mkdir(parents=True, exist_ok=True)
    output_plan_path.write_text(
        json.dumps(output_plan, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    lines = [
        "#!/usr/bin/env bash",
        "",
        f"PROFILE_NAME={quote_bash(args.profile_name)}",
        "",
        "# Generated by analyse/sensitivity_selector/select_aqlm_mixed.py",
        f"# Policy: {args.policy}",
        f"# Plan: {args.output_plan}",
        "# Format:",
        "#   run_name|model|dtype|quantization",
        "RUN_SPECS=(",
    ]
    used_names: dict[str, int] = {}
    for item in selected:
        count = used_names.get(item["name"], 0)
        used_names[item["name"]] = count + 1
        suffix = item["name"] if count == 0 else f"{item['name']}-dup{count + 1}"
        run_name = f"{args.run_prefix}-target{item['target_bpw']:.4f}-{suffix}"
        lines.append(
            "  "
            + quote_bash(
                f"{run_name}|{item['model']}|auto|none"
            )
        )
        lines.append(
            f"  # selected_bpw={item['bpw']:.4f} expected_wt={item['expected_wt']:.2f} "
            f"family={item['family']} description={item['description']}"
        )
    lines.append(")")
    lines.append("")

    output_profile_path = Path(args.output_profile)
    output_profile_path.parent.mkdir(parents=True, exist_ok=True)
    output_profile_path.write_text("\n".join(lines), encoding="utf-8")

    for item in selected:
        print(
            f"target={item['target_bpw']:.4f} -> {item['name']} "
            f"bpw={item['bpw']:.4f} expected_wt={item['expected_wt']:.2f}"
        )
    print(f"Wrote selector plan: {output_plan_path}")
    print(f"Wrote eval profile: {output_profile_path}")


if __name__ == "__main__":
    main()

