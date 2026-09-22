#!/usr/bin/env python3
"""Rank INT4-to-INT2 damage with activation and diagonal-Fisher proxies."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyse.ranking_analysis.collect_hessian import (  # noqa: E402
    load_gptq_model,
    load_source_model,
    nested_module,
    parse_layer_range,
    parse_modules,
    resolve_path,
    transformer_layers,
)
from analyse.ranking_analysis.data import load_manifest  # noqa: E402
from analyse.ranking_analysis.ranking_metrics import average_ranks  # noqa: E402
from analyse.ranking_analysis.proxy_metrics import (  # noqa: E402
    ModuleMoments,
    derived_damage_metrics,
    proxy_error_sums,
)
from analyse.sensitivity_selector.export_labels import ALL_LINEAR  # noqa: E402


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
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument(
        "--text-manifest",
        default="analyse/ranking_analysis/manifests/code_magicoder.json",
    )
    parser.add_argument("--text-split", default="calibration")
    parser.add_argument(
        "--output",
        default=(
            "analyse/ranking_analysis/outputs/code/activation-fisher-int4-to-int2-s32-t1024.json"
        ),
    )
    parser.add_argument("--num-samples", type=int, default=32)
    parser.add_argument("--tokens-per-sample", type=int, default=1024)
    parser.add_argument(
        "--dtype",
        choices=("auto", "fp16", "float16", "bf16", "bfloat16", "fp32", "float32"),
        default="auto",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--gptq-backend", default="triton")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--modules", default=",".join(ALL_LINEAR))
    parser.add_argument("--layer-range", default="")
    parser.add_argument("--score-chunk-rows", type=int, default=512)
    parser.add_argument("--skip-fisher", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def build_hook(moments: ModuleMoments, *, collect_fisher: bool) -> Any:
    def hook(_module: torch.nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
        if not inputs or not isinstance(inputs[0], torch.Tensor):
            return
        moments.update_input(inputs[0])
        if not collect_fisher:
            return
        source_output = output[0] if isinstance(output, (tuple, list)) else output
        if not isinstance(source_output, torch.Tensor):
            return
        if not source_output.requires_grad:
            raise RuntimeError("Source module output does not require gradients for Fisher collection")
        source_output.register_hook(lambda gradient: moments.update_gradient(gradient))

    return hook


def causal_lm_sum_loss(logits: torch.Tensor, input_ids: torch.Tensor) -> tuple[torch.Tensor, int]:
    shift_logits = logits[:, :-1, :].contiguous().float()
    shift_labels = input_ids[:, 1:].contiguous()
    token_count = shift_labels.numel()
    loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.shape[-1]),
        shift_labels.view(-1),
        reduction="sum",
    )
    return loss, token_count


def collect_source_moments(
    source_model: Any,
    tokenizer: Any,
    texts: list[str],
    *,
    layers: list[int],
    modules: list[str],
    device: torch.device,
    tokens_per_sample: int,
    collect_fisher: bool,
) -> tuple[dict[tuple[int, str], ModuleMoments], list[int], list[float]]:
    source_layers = transformer_layers(source_model)
    moments = {(layer, module): ModuleMoments() for layer in layers for module in modules}
    handles = []
    for layer in layers:
        for module_name in modules:
            handles.append(
                nested_module(source_layers[layer], module_name).register_forward_hook(
                    build_hook(moments[(layer, module_name)], collect_fisher=collect_fisher)
                )
            )

    if collect_fisher:
        source_model.requires_grad_(False)
        source_model.enable_input_require_grads()

    token_counts: list[int] = []
    nll_per_token: list[float] = []
    try:
        for text in tqdm(texts, desc="Collecting activation/Fisher moments"):
            encoded = tokenizer(
                text,
                return_tensors="pt",
                add_special_tokens=True,
                truncation=True,
                max_length=tokens_per_sample,
            )
            input_ids = encoded["input_ids"].to(device)
            attention_mask = encoded.get("attention_mask", torch.ones_like(input_ids)).to(device)
            token_counts.append(int(attention_mask.sum().item()))
            if collect_fisher:
                with torch.enable_grad():
                    output = source_model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        use_cache=False,
                    )
                    loss, loss_tokens = causal_lm_sum_loss(output.logits, input_ids)
                    nll_per_token.append(float(loss.detach().item()) / max(loss_tokens, 1))
                    loss.backward()
                del output, loss
            else:
                with torch.inference_mode():
                    source_model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        use_cache=False,
                    )
    finally:
        for handle in handles:
            handle.remove()
        if collect_fisher and hasattr(source_model, "disable_input_require_grads"):
            source_model.disable_input_require_grads()

    for key, item in moments.items():
        item.input_abs_mean()
        if collect_fisher:
            try:
                item.gradient_square_mean()
            except ValueError as exc:
                raise RuntimeError(f"Missing Fisher gradients for layer/module {key}") from exc
    return moments, token_counts, nll_per_token


def dequantized_weight(module: torch.nn.Module, source_weight: torch.Tensor) -> torch.Tensor:
    method = getattr(module, "dequantize_weight", None)
    if not callable(method):
        raise TypeError(f"{type(module).__name__} does not expose dequantize_weight()")
    weight = method()
    if not isinstance(weight, torch.Tensor):
        raise TypeError(f"dequantize_weight() returned {type(weight)}")
    in_features = getattr(module, "in_features", None)
    out_features = getattr(module, "out_features", None)
    if weight.shape == (in_features, out_features) and weight.T.shape == source_weight.shape:
        return weight.T
    if weight.shape == source_weight.shape:
        return weight
    raise ValueError(
        f"Cannot align dequantized shape {tuple(weight.shape)} with source "
        f"shape {tuple(source_weight.shape)}"
    )


@torch.inference_mode()
def score_quantized_model(
    source_model: Any,
    quantized_model: Any,
    moments: dict[tuple[int, str], ModuleMoments],
    *,
    layers: list[int],
    modules: list[str],
    include_fisher: bool,
    chunk_rows: int,
    description: str,
) -> tuple[dict[tuple[int, str], dict[str, float]], dict[tuple[int, str], int]]:
    source_layers = transformer_layers(source_model)
    quantized_layers = transformer_layers(quantized_model)
    if len(source_layers) != len(quantized_layers):
        raise ValueError("Source and quantized layer counts differ")

    scores: dict[tuple[int, str], dict[str, float]] = {}
    parameter_counts: dict[tuple[int, str], int] = {}
    keys = [(layer, module_name) for layer in layers for module_name in modules]
    for layer, module_name in tqdm(keys, desc=description):
        source_module = nested_module(source_layers[layer], module_name)
        quantized_module = nested_module(quantized_layers[layer], module_name)
        source_weight = getattr(source_module, "weight", None)
        if not isinstance(source_weight, torch.Tensor):
            raise TypeError(f"Source module L{layer}.{module_name} has no tensor weight")
        quantized_weight = dequantized_weight(quantized_module, source_weight)
        scores[(layer, module_name)] = proxy_error_sums(
            source_weight,
            quantized_weight,
            moments[(layer, module_name)],
            include_fisher=include_fisher,
            chunk_rows=chunk_rows,
        )
        parameter_counts[(layer, module_name)] = source_weight.numel()
        del quantized_weight
    return scores, parameter_counts


def add_rank(rows: list[dict[str, Any]], score_key: str, rank_key: str) -> None:
    ranks = average_ranks([float(row[score_key]) for row in rows], descending=True)
    for row, rank in zip(rows, ranks):
        row[rank_key] = rank


def combine_rows(
    int2_scores: dict[tuple[int, str], dict[str, float]],
    int4_scores: dict[tuple[int, str], dict[str, float]],
    moments: dict[tuple[int, str], ModuleMoments],
    parameter_counts: dict[tuple[int, str], int],
    *,
    layers: list[int],
    modules: list[str],
    include_fisher: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    module_rows: list[dict[str, Any]] = []
    for key in sorted(int2_scores):
        layer, module_name = key
        source_activation = int2_scores[key]["activation_source_sum"]
        row: dict[str, Any] = {
            "layer": layer,
            "module": module_name,
            "parameters": parameter_counts[key],
            "calls": moments[key].calls,
            "tokens": moments[key].input_tokens,
            **derived_damage_metrics(
                int2_scores[key], int4_scores[key],
                prefix="activation", denominator=source_activation,
            ),
            "activation_source_energy": source_activation,
        }
        if include_fisher:
            source_fisher = int2_scores[key]["fisher_source_sum"]
            row.update(
                derived_damage_metrics(
                    int2_scores[key], int4_scores[key],
                    prefix="fisher", denominator=source_fisher,
                )
            )
            row["fisher_source_energy"] = source_fisher
            row["gradient_calls"] = moments[key].gradient_calls
        parameters_million = parameter_counts[key] / 1_000_000
        row["activation_degradation_damage_per_million_parameters"] = (
            float(row["activation_degradation_damage"]) / parameters_million
        )
        if include_fisher:
            row["fisher_degradation_damage_per_million_parameters"] = (
                float(row["fisher_degradation_damage"]) / parameters_million
            )
        module_rows.append(row)

    add_rank(
        module_rows,
        "activation_degradation_damage_per_million_parameters",
        "activation_rank",
    )
    if include_fisher:
        add_rank(
            module_rows,
            "fisher_degradation_damage_per_million_parameters",
            "fisher_rank",
        )

    layer_rows: list[dict[str, Any]] = []
    by_key = {(int(row["layer"]), str(row["module"])): row for row in module_rows}
    for layer in layers:
        selected = [by_key[(layer, module_name)] for module_name in modules]
        row = {
            "layer": layer,
            "parameters": sum(int(item["parameters"]) for item in selected),
        }
        for prefix in ("activation", "fisher") if include_fisher else ("activation",):
            error2 = sum(float(item[f"int2_{prefix}_error"]) for item in selected)
            error4 = sum(float(item[f"int4_{prefix}_error"]) for item in selected)
            source = sum(float(item[f"{prefix}_source_energy"]) for item in selected)
            damage = error2 - error4
            row.update(
                {
                    f"int2_{prefix}_error": error2,
                    f"int4_{prefix}_error": error4,
                    f"{prefix}_degradation_damage": damage,
                    f"relative_{prefix}_degradation_damage": damage / max(source, 1e-30),
                    f"{prefix}_damage_fraction_of_int2_error": damage / max(error2, 1e-30),
                    f"{prefix}_source_energy": source,
                }
            )
            row[f"{prefix}_degradation_damage_per_million_parameters"] = (
                damage / (float(row["parameters"]) / 1_000_000)
            )
        layer_rows.append(row)
    add_rank(
        layer_rows,
        "activation_degradation_damage_per_million_parameters",
        "activation_rank",
    )
    if include_fisher:
        add_rank(
            layer_rows,
            "fisher_degradation_damage_per_million_parameters",
            "fisher_rank",
        )
    return module_rows, layer_rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect(args: argparse.Namespace) -> dict[str, Any]:
    output_path = Path(args.output)
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists; pass --overwrite: {output_path}")
    if args.num_samples <= 0 or args.tokens_per_sample <= 1:
        raise ValueError("--num-samples must be positive and --tokens-per-sample must exceed one")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    texts, text_metadata = load_manifest(args.text_manifest, args.text_split)
    texts = texts[: args.num_samples]
    tokenizer = AutoTokenizer.from_pretrained(
        resolve_path(args.tokenizer or args.int4_model),
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Loading source model ...", flush=True)
    source_model = load_source_model(args, device)
    source_layers = transformer_layers(source_model)
    modules = parse_modules(args.modules)
    layers = parse_layer_range(args.layer_range, len(source_layers))
    include_fisher = not args.skip_fisher
    moments, token_counts, nll_per_token = collect_source_moments(
        source_model,
        tokenizer,
        texts,
        layers=layers,
        modules=modules,
        device=device,
        tokens_per_sample=args.tokens_per_sample,
        collect_fisher=include_fisher,
    )

    quantized_scores: dict[str, dict[tuple[int, str], dict[str, float]]] = {}
    parameter_counts: dict[tuple[int, str], int] | None = None
    for label, path in (("int2", args.int2_model), ("int4", args.int4_model)):
        print(f"Loading GPTQ {label.upper()} model ...", flush=True)
        quantized_model = load_gptq_model(path, args, device)
        scores, counts = score_quantized_model(
            source_model,
            quantized_model,
            moments,
            layers=layers,
            modules=modules,
            include_fisher=include_fisher,
            chunk_rows=args.score_chunk_rows,
            description=f"Scoring {label.upper()} weight errors",
        )
        quantized_scores[label] = scores
        if parameter_counts is not None and parameter_counts != counts:
            raise ValueError("Parameter counts changed between INT2 and INT4")
        parameter_counts = counts
        del quantized_model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    assert parameter_counts is not None
    module_rows, layer_rows = combine_rows(
        quantized_scores["int2"],
        quantized_scores["int4"],
        moments,
        parameter_counts,
        layers=layers,
        modules=modules,
        include_fisher=include_fisher,
    )
    return {
        "schema": "codesensiquant.ranking.activation_fisher.v2",
        "direction": "int4_to_int2_degradation",
        "formulation": {
            "activation_primary_score": "activation_degradation_damage_per_million_parameters",
            "activation_definition": (
                "(sum_ij(mean_abs(X_j)^2*(W_ij-W2_ij)^2)-"
                "sum_ij(mean_abs(X_j)^2*(W_ij-W4_ij)^2))/"
                "(module_parameter_count/1e6)"
            ),
            "activation_interpretation": "AWQ-style input-channel activation magnitude proxy",
            "fisher_primary_score": (
                "fisher_degradation_damage_per_million_parameters" if include_fisher else None
            ),
            "fisher_definition": (
                "factorized diagonal Fisher F_ij=E[X_j^2]*E[(dL/dY_i)^2]; "
                "score=(sum(F*(W-W2)^2)-sum(F*(W-W4)^2))/"
                "(module_parameter_count/1e6)"
                if include_fisher else None
            ),
            "diagnostic_normalization": (
                "relative_*_degradation_damage divides by weighted source energy"
            ),
            "fisher_loss": "summed next-token cross entropy on source_model" if include_fisher else None,
        },
        "source_model": args.source_model,
        "int2_model": args.int2_model,
        "int4_model": args.int4_model,
        "gptq_backend": args.gptq_backend,
        "dtype": args.dtype,
        "device": str(device),
        "calibration": {
            **text_metadata,
            "num_samples_requested": args.num_samples,
            "num_samples_used": len(texts),
            "tokens_per_sample": args.tokens_per_sample,
            "token_counts": token_counts,
            "mean_source_nll": (
                sum(nll_per_token) / len(nll_per_token) if nll_per_token else None
            ),
        },
        "layers": layer_rows,
        "modules": module_rows,
    }


def print_ranking(result: dict[str, Any], score: str, rank: str, label: str) -> None:
    print(f"Layer {label} ranking (1 = most sensitive):")
    print("rank  layer  damage_per_Mparam  int2_error_fraction")
    for row in sorted(result["layers"], key=lambda item: (float(item[rank]), int(item["layer"]))):
        print(
            f"{float(row[rank]):4.1f}  L{int(row['layer']):02d}  "
            f"{float(row[score]):13.8f}  "
            f"{float(row[label.lower() + '_damage_fraction_of_int2_error']):19.6f}"
        )


def main() -> None:
    args = parse_args()
    result = collect(args)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_csv(output.with_suffix(".layers.csv"), result["layers"])
    write_csv(output.with_suffix(".modules.csv"), result["modules"])
    print(f"Wrote proxy scores: {output}")
    print(f"Modules: {len(result['modules'])}; layers: {len(result['layers'])}")
    print_ranking(
        result,
        "activation_degradation_damage_per_million_parameters",
        "activation_rank",
        "Activation",
    )
    if not args.skip_fisher:
        print_ranking(
            result,
            "fisher_degradation_damage_per_million_parameters",
            "fisher_rank",
            "Fisher",
        )


if __name__ == "__main__":
    main()
