from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM

from analyse.calibration_selector.collect_module_features import (
    DTYPES,
    get_nested_module,
    load_calibration,
    parse_layer_range,
    parse_modules,
    sample_to_input_ids,
    transformer_layers,
)
from analyse.causal_calibration_selector.core import (
    MODEL_KIND,
    ROBUST_SCORE_FIELD,
    DirectionalStats,
    build_directional_hook,
    robust_rank_aggregate,
    teacher_kl_loss,
)
from analyse.sensitivity_selector.export_labels import ALL_LINEAR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Estimate target-model module utility from the first-order reduction in "
            "teacher KL when a 1-bit module moves toward its 2-bit donor output."
        )
    )
    parser.add_argument("--teacher", required=True, help="Original FP16/BF16 teacher model.")
    parser.add_argument("--base", required=True, help="Low-bit base checkpoint, normally 1-bit.")
    parser.add_argument("--donor", required=True, help="Higher-bit donor checkpoint, normally 2-bit.")
    parser.add_argument("--calibration", required=True, help="Tokenized calibration .pth file.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--sample-offset", type=int, default=0)
    parser.add_argument("--tokens-per-sample", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument(
        "--backward-loss-scale",
        type=float,
        default=1.0,
        help=(
            "Initial KL scale for backward. Overflowing samples are retried with smaller "
            "scales, and directional gains are rescaled back automatically."
        ),
    )
    parser.add_argument("--backward-scale-factor", type=float, default=4.0)
    parser.add_argument("--backward-scale-retries", type=int, default=8)
    parser.add_argument("--dtype", default="auto", choices=sorted(DTYPES))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--modules", default=",".join(ALL_LINEAR))
    parser.add_argument("--layer-range", default="")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def dtype_arg(value: str) -> Any:
    return DTYPES[value]


def load_model(
    path: str,
    *,
    dtype: str,
    trust_remote_code: bool,
    device: torch.device,
) -> Any:
    model = AutoModelForCausalLM.from_pretrained(
        path,
        dtype=dtype_arg(dtype),
        low_cpu_mem_usage=True,
        trust_remote_code=trust_remote_code,
    )
    model.to(device)
    model.eval()
    model.config.use_cache = False
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def enable_base_input_gradients(model: Any) -> None:
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
        return

    embedding = model.get_input_embeddings()

    def require_grad(_module: Any, _inputs: Any, output: torch.Tensor) -> None:
        output.requires_grad_(True)

    embedding.register_forward_hook(require_grad)


def collect(args: argparse.Namespace) -> dict[str, Any]:
    output = Path(args.output)
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists; pass --overwrite: {output}")
    if args.num_samples <= 0 or args.sample_offset < 0 or args.tokens_per_sample < 2:
        raise ValueError(
            "num-samples must be positive, sample-offset non-negative, and "
            "tokens-per-sample >= 2"
        )
    if not 0 < args.backward_loss_scale <= 1:
        raise ValueError("backward-loss-scale must be in (0, 1]")
    if args.backward_scale_factor <= 1 or args.backward_scale_retries < 0:
        raise ValueError("backward-scale-factor must be > 1 and retries non-negative")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    print("Loading teacher model ...", flush=True)
    teacher = load_model(
        args.teacher,
        dtype=args.dtype,
        trust_remote_code=args.trust_remote_code,
        device=device,
    )
    print("Loading base model ...", flush=True)
    base = load_model(
        args.base,
        dtype=args.dtype,
        trust_remote_code=args.trust_remote_code,
        device=device,
    )
    print("Loading donor model ...", flush=True)
    donor = load_model(
        args.donor,
        dtype=args.dtype,
        trust_remote_code=args.trust_remote_code,
        device=device,
    )
    enable_base_input_gradients(base)

    base_layers = transformer_layers(base)
    donor_layers = transformer_layers(donor)
    if len(base_layers) != len(donor_layers):
        raise ValueError("Base and donor have different transformer depths")
    modules = parse_modules(args.modules)
    layers = parse_layer_range(args.layer_range, len(base_layers))
    stats = {
        (layer, module): DirectionalStats(name=f"layers.{layer}.{module}")
        for layer in layers
        for module in modules
    }
    module_pairs = {}
    for layer in layers:
        for module_name in modules:
            module_pairs[(layer, module_name)] = (
                get_nested_module(base_layers[layer], module_name),
                get_nested_module(donor_layers[layer], module_name),
            )

    all_samples = load_calibration(args.calibration)
    samples = all_samples[args.sample_offset : args.sample_offset + args.num_samples]
    if len(samples) != args.num_samples:
        raise ValueError(
            f"Requested samples [{args.sample_offset}, "
            f"{args.sample_offset + args.num_samples}), but calibration has {len(all_samples)}"
        )
    losses: list[float] = []
    token_counts: list[int] = []
    backward_scales_used: list[float] = []
    for local_index, sample in enumerate(
        tqdm(samples, desc="Collecting causal module utility")
    ):
        sample_index = args.sample_offset + local_index
        input_ids = sample_to_input_ids(sample)[:, : args.tokens_per_sample].to(device)
        attention_mask = torch.ones_like(input_ids, device=device)
        token_counts.append(int(attention_mask[:, 1:].sum()))
        with torch.no_grad():
            teacher_logits = teacher(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            ).logits

        scale = args.backward_loss_scale
        sample_stats: dict[tuple[int, str], DirectionalStats] | None = None
        loss_value: float | None = None
        last_error: FloatingPointError | None = None
        for attempt in range(args.backward_scale_retries + 1):
            attempt_stats = {
                key: DirectionalStats(name=running.name) for key, running in stats.items()
            }
            handles = []
            for key, (base_module, donor_module) in module_pairs.items():
                handles.append(
                    base_module.register_forward_hook(
                        build_directional_hook(
                            donor_module,
                            attempt_stats[key],
                            gradient_rescale=1.0 / scale,
                        )
                    )
                )
            try:
                base_logits = base(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                ).logits
                loss = teacher_kl_loss(
                    base_logits,
                    teacher_logits,
                    attention_mask,
                    temperature=args.temperature,
                )
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(f"Non-finite teacher KL: {float(loss)}")
                loss_value = float(loss.detach())
                (loss * scale).backward()
                if not any(item.grad_norm_sum > 0 for item in attempt_stats.values()):
                    raise FloatingPointError(
                        f"All module gradients underflowed to zero at loss scale {scale:.8g}"
                    )
                incomplete = [key for key, item in attempt_stats.items() if item.calls != 1]
                if incomplete:
                    raise RuntimeError(
                        f"Missing module gradients for sample {sample_index}: {incomplete[:3]}"
                    )
                sample_stats = attempt_stats
            except FloatingPointError as error:
                last_error = error
            finally:
                for handle in handles:
                    handle.remove()
                base.zero_grad(set_to_none=True)
                if "loss" in locals():
                    del loss
                if "base_logits" in locals():
                    del base_logits

            if sample_stats is not None:
                break
            if attempt == args.backward_scale_retries:
                raise FloatingPointError(
                    f"Calibration sample {sample_index} failed after "
                    f"{attempt + 1} backward scales; last error: {last_error}"
                ) from last_error
            next_scale = scale / args.backward_scale_factor
            tqdm.write(
                f"sample={sample_index} overflow at scale={scale:.8g}; "
                f"retrying scale={next_scale:.8g}"
            )
            scale = next_scale

        assert sample_stats is not None and loss_value is not None
        for key, sample_item in sample_stats.items():
            stats[key].merge(sample_item)
        losses.append(loss_value)
        backward_scales_used.append(scale)
        del teacher_logits
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    robust_features, split_half_stability = robust_rank_aggregate(
        {key: list(running.gain_values) for key, running in sorted(stats.items())}
    )
    features = []
    for (layer, module), running in sorted(stats.items()):
        if running.calls != len(samples):
            raise RuntimeError(
                f"Expected {len(samples)} gradients for layer={layer} module={module}, "
                f"got {running.calls}"
            )
        summary = running.summary()
        summary.update(robust_features[(layer, module)])
        features.append({"layer": layer, "module": module, "features": summary})
    return {
        "kind": MODEL_KIND,
        "objective": "first_order_teacher_kl_restoration",
        "task_labels_used": False,
        "teacher": args.teacher,
        "base": args.base,
        "donor": args.donor,
        "calibration": args.calibration,
        "dtype": args.dtype,
        "device": str(device),
        "temperature": args.temperature,
        "backward_loss_scale_initial": args.backward_loss_scale,
        "backward_scale_factor": args.backward_scale_factor,
        "backward_scale_retries": args.backward_scale_retries,
        "backward_loss_scales_used": backward_scales_used,
        "score_aggregation": "per_sample_module_percentile_rank_mean",
        "split_half_stability": split_half_stability,
        "num_samples_requested": args.num_samples,
        "num_samples_used": len(samples),
        "sample_offset": args.sample_offset,
        "tokens_per_sample": args.tokens_per_sample,
        "token_counts": token_counts,
        "teacher_kl_losses": losses,
        "teacher_kl_mean": sum(losses) / max(len(losses), 1),
        "cuda_peak_allocated_gib": (
            torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else None
        ),
        "cuda_peak_reserved_gib": (
            torch.cuda.max_memory_reserved(device) / 1024**3 if device.type == "cuda" else None
        ),
        "layers": layers,
        "modules": modules,
        "features": features,
    }


def main() -> None:
    args = parse_args()
    result = collect(args)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    gains = [item["features"]["predicted_kl_gain"] for item in result["features"]]
    robust_scores = [item["features"][ROBUST_SCORE_FIELD] for item in result["features"]]
    print(f"Wrote causal module utility: {output}")
    print(
        f"modules={len(gains)} samples={result['num_samples_used']} "
        f"teacher_kl={result['teacher_kl_mean']:.6g} "
        f"gain_range=[{min(gains):.6g}, {max(gains):.6g}] "
        f"rank_range=[{min(robust_scores):.6g}, {max(robust_scores):.6g}] "
        f"split_spearman={result['split_half_stability'].get('spearman', 'n/a')}"
    )


if __name__ == "__main__":
    main()

