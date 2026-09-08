from __future__ import annotations

import argparse
import copy
import json
import importlib.metadata
import os
import shutil
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import torch
import torch.nn as nn
from transformers import PreTrainedModel

from .adapters import resolve_adapter
from .backend.aq import QuantizedLinear
from .backend.core import get_inps, init_aq_engines, update_outs
from .backend.data import get_loaders
from .backend.finetune import finetune_groupwise
from .backend.model import find_sublayers, get_layers, get_model, get_sequential_groups, save_not_quantized_weights
from .backend.utils import using_tf32
from .selector import Allocation, allocate_modules, uniform_allocation
from .serialization import load_layer_payload, make_layer_payload, quant_config_from_args


DEFAULT_CONFIG = Path(__file__).with_name("configs") / "qwen25_coder_14b.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CodeSensiQuant v1 training-checkpoint quantizer.")
    parser.add_argument("--mode", required=True, choices=("standard-1bit", "standard-2bit", "code-sensitive"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--drift", default="", help="Required in code-sensitive mode; never generated implicitly.")
    parser.add_argument("--selector-model", default="", help="Required in code-sensitive mode.")
    parser.add_argument("--target-bpw", type=float, default=None, help="Required in code-sensitive mode.")
    parser.add_argument("--output-allocation", default="", help="Optional selector allocation JSON for inspection.")
    parser.add_argument("--lambda1", type=float, default=0.0, help="Sensitive module output-loss coefficient.")
    parser.add_argument("--lambda2", type=float, default=0.0, help="Sensitive module anchor-loss coefficient.")
    parser.add_argument("--dtype", choices=("auto", "float16", "bfloat16", "float32"), default="auto")
    parser.add_argument("--device", default=None)
    parser.add_argument("--nsamples", type=int, default=None)
    parser.add_argument("--model-seqlen", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _load_backend_args(cli: argparse.Namespace) -> argparse.Namespace:
    values = json.loads(Path(cli.config).read_text(encoding="utf-8"))
    args = argparse.Namespace(**values)
    args.model_path = cli.model
    args.dataset = cli.calibration
    args.save = str(Path(cli.output_dir).resolve())
    args.devices = [torch.device(cli.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))]
    args.dtype = cli.dtype
    args.resume = bool(cli.resume)
    args.num_codebooks = 1
    args.nbits_per_codebook = 8
    args.csq_base_nbits_per_codebook = 8
    args.csq_sensitive_nbits_per_codebook = 16
    args.skip_eval = True
    args.wandb = False
    args.mix_compression = False
    args.load = None
    args.no_quant = False
    args.new_eval = False
    args.on_save = None
    args.lambda1 = float(cli.lambda1)
    args.lambda2 = float(cli.lambda2)
    if cli.nsamples is not None:
        args.nsamples = int(cli.nsamples)
    if cli.model_seqlen is not None:
        args.model_seqlen = int(cli.model_seqlen)
    return args


def _set_child_module(root: nn.Module, target: nn.Module, replacement: nn.Module) -> None:
    for module in root.modules():
        for child_name, child in module.named_children():
            if child is target:
                setattr(module, child_name, replacement)
                return
    raise RuntimeError("Could not replace quantized submodule")


def _move(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(_move(item, device) for item in value)
    if isinstance(value, list):
        return [_move(item, device) for item in value]
    return value


@torch.no_grad()
def _ensure_position_embeddings(
    model: PreTrainedModel,
    inps: Sequence[torch.Tensor],
    forward_args: dict[str, Any],
    device: torch.device,
) -> None:
    if forward_args.get("position_embeddings") is not None:
        return
    rotary_emb = getattr(getattr(model, "model", None), "rotary_emb", None)
    if rotary_emb is None:
        return
    sample = inps[0][:1].to(device)
    position_ids = forward_args.get("position_ids")
    if position_ids is None:
        position_ids = torch.arange(sample.shape[1], device=device, dtype=torch.long).unsqueeze(0)
    else:
        position_ids = position_ids.to(device)
    rotary_tensors = list(rotary_emb.parameters()) + list(rotary_emb.buffers())
    original_device = rotary_tensors[0].device if rotary_tensors else torch.device("cpu")
    try:
        rotary_emb.to(device)
        forward_args["position_embeddings"] = rotary_emb(sample, position_ids)
    finally:
        rotary_emb.to(original_device)


def _resolve_allocation(cli: argparse.Namespace, model: nn.Module) -> Allocation:
    adapter = resolve_adapter(model)
    if cli.mode == "standard-1bit":
        return uniform_allocation(model=model, adapter=adapter, bit=1)
    if cli.mode == "standard-2bit":
        return uniform_allocation(model=model, adapter=adapter, bit=2)
    missing = [name for name, value in (("--drift", cli.drift), ("--selector-model", cli.selector_model)) if not value]
    if cli.target_bpw is None:
        missing.append("--target-bpw")
    if missing:
        raise ValueError(f"code-sensitive mode requires {', '.join(missing)}")
    if not Path(cli.drift).is_file():
        raise FileNotFoundError(
            f"Drift file not found: {cli.drift}. Run the explicit standard-1bit, standard-2bit, "
            "convert, and collect-drift stages first; code-sensitive mode will not create it automatically."
        )
    return allocate_modules(
        model=model,
        adapter=adapter,
        drift_path=cli.drift,
        selector_model_path=cli.selector_model,
        target_bpw=float(cli.target_bpw),
    )


def _validate_cli(cli: argparse.Namespace) -> None:
    if cli.resume and cli.overwrite:
        raise ValueError("--resume and --overwrite are mutually exclusive")
    if cli.lambda1 < 0 or cli.lambda2 < 0:
        raise ValueError("--lambda1 and --lambda2 must be non-negative")
    if cli.mode != "code-sensitive":
        if cli.lambda1 != 0.0 or cli.lambda2 != 0.0:
            raise ValueError("--lambda1 and --lambda2 are only valid in code-sensitive mode")
        return
    missing = [name for name, value in (("--drift", cli.drift), ("--selector-model", cli.selector_model)) if not value]
    if cli.target_bpw is None:
        missing.append("--target-bpw")
    if missing:
        raise ValueError(f"code-sensitive mode requires {', '.join(missing)}")
    if not Path(cli.drift).is_file():
        raise FileNotFoundError(
            f"Drift file not found: {cli.drift}. CSQ never creates missing drift inside code-sensitive mode."
        )
    if not Path(cli.selector_model).is_file():
        raise FileNotFoundError(f"Selector model not found: {cli.selector_model}")


@torch.no_grad()
def quantize_model(
    model: PreTrainedModel,
    data: Sequence,
    val_data: Optional[Sequence],
    args: argparse.Namespace,
    allocation: Allocation,
) -> None:
    print("\nStarting CSQ quantization ...", flush=True)
    inps, forward_args = get_inps(model, data, args.model_seqlen, args.devices, args.offload_activations)
    _ensure_position_embeddings(model, inps, forward_args, args.devices[0])
    outs = [torch.zeros_like(tensor, pin_memory=tensor.is_pinned()) for tensor in inps]
    if val_data:
        val_inps, _ = get_inps(model, val_data, args.model_seqlen, args.devices, args.offload_activations)
        val_outs = [torch.zeros_like(tensor, pin_memory=tensor.is_pinned()) for tensor in val_inps]
    else:
        val_inps = val_outs = None

    previous_use_cache = model.config.use_cache
    model.config.use_cache = False
    layers = get_layers(model)
    quant_config = quant_config_from_args(args)
    layer_bits_full: dict[str, int] = {}

    for layer_index in range(len(layers)):
        start = time.time()
        print(f"\n---------------- CSQ Layer {layer_index} of {len(layers)} ----------------", flush=True)
        original_device = next(layers[layer_index].parameters()).device
        original_dtype = next(layers[layer_index].parameters()).dtype
        layer = layers[layer_index].to(args.devices[0])
        forward_args = {name: _move(value, args.devices[0]) for name, value in forward_args.items()}
        source_layer = None

        layer_path = Path(args.save) / f"{layer_index}.pth"
        loaded = False
        if args.resume and layer_path.exists():
            payload = torch.load(layer_path, map_location=args.devices[0], weights_only=False)
            layer = load_layer_payload(layer, payload)
            current_bits = {str(name): int(bit) for name, bit in payload["module_bits"].items()}
            loaded = True
            print(f"Resumed layer {layer_index} from {layer_path}", flush=True)
        else:
            current_bits = allocation.layer_bits(layer_index)
            if allocation.layer_loss_weights(layer_index) and (args.lambda1 != 0.0 or args.lambda2 != 0.0):
                source_layer = copy.deepcopy(layer).eval()
                source_layer.requires_grad_(False)
            sequential = get_sequential_groups(model) if args.true_sequential else [list(find_sublayers(layer).keys())]
            quantized_names: set[str] = set()
            # Match AQLM: retain the original block's validation target across groups.
            if val_inps is not None and val_outs is not None:
                update_outs(layer, val_inps[0], val_outs[0], compute_mse=False, **forward_args)
            for names in sequential:
                handlers = init_aq_engines(layer, names, inps[0], outs[0], **forward_args)
                for name, handler in handlers.items():
                    bit = int(current_bits[name])
                    args.nbits_per_codebook = 16 if bit == 2 else 8
                    print(
                        f"CSQ quantizing layer={layer_index} module={name} bit={bit} "
                        f"nbits_per_codebook={args.nbits_per_codebook}",
                        flush=True,
                    )
                    quantized_weight = handler.quantize(args=args, verbose=True)
                    replacement = QuantizedLinear(quantized_weight, handler.layer.bias)
                    replacement.use_checkpoint = bool(args.use_checkpointing)
                    _set_child_module(layer, handler.layer, replacement)
                    quantized_names.add(name)
                del handlers

                aux_context = None
                selected_weights = {
                    name: weight
                    for name, weight in allocation.layer_loss_weights(layer_index).items()
                    if name in quantized_names
                }
                if selected_weights and (args.lambda1 != 0.0 or args.lambda2 != 0.0):
                    anchor_layer = copy.deepcopy(layer).eval()
                    anchor_layer.requires_grad_(False)
                    aux_context = {
                        "source_layer": source_layer.to(dtype=torch.float32),
                        "anchor_layer": anchor_layer.to(dtype=torch.float32),
                        "module_weights": selected_weights,
                        "lambda1": args.lambda1,
                        "lambda2": args.lambda2,
                    }
                layer = layer.to(dtype=torch.float32)
                with using_tf32(enabled=True):
                    layer = finetune_groupwise(
                        layer=layer,
                        train_inps=inps,
                        train_outs=outs,
                        args=args,
                        valid_inps=val_inps,
                        valid_outs=val_outs,
                        _csq_aux_context=aux_context,
                        **forward_args,
                    )
                layer = layer.to(dtype=original_dtype)
                del aux_context

            layer_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                make_layer_payload(
                    layer=layer,
                    layer_index=layer_index,
                    module_bits=current_bits,
                    quant_config=quant_config,
                ),
                layer_path,
            )
            print(f"Saved layer {layer_index}: {layer_path}", flush=True)

        for name, bit in current_bits.items():
            layer_bits_full[f"model.layers.{layer_index}.{name}"] = bit
        compute_mse = not (args.skip_out_loss or loaded)
        losses = update_outs(layer, inps[0], outs[0], compute_mse=compute_mse, **forward_args)
        if val_inps is not None and val_outs is not None:
            update_outs(layer, val_inps[0], val_outs[0], compute_mse=compute_mse, **forward_args)
        layers[layer_index] = layer.to(original_device)
        del layer, source_layer
        torch.cuda.empty_cache()
        inps, outs = outs, inps
        if val_inps is not None and val_outs is not None:
            val_inps, val_outs = val_outs, val_inps
        print({"layer": layer_index, "loss": sum(losses) / len(losses) if losses else None, "seconds": time.time() - start})

    torch.save(vars(args), Path(args.save) / "args.pt")
    save_not_quantized_weights(model, args.save)
    (Path(args.save) / "module_bit_allocation.json").write_text(
        json.dumps(layer_bits_full, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    model.config.use_cache = previous_use_cache


def main() -> None:
    cli = parse_args()
    _validate_cli(cli)
    output = Path(cli.output_dir)
    if output.exists() and any(output.iterdir()) and not cli.overwrite and not cli.resume:
        raise FileExistsError(f"Output directory is not empty; pass --resume or --overwrite: {output}")
    if output.exists() and cli.overwrite and not cli.resume:
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    args = _load_backend_args(cli)
    torch.set_num_threads(min(16, torch.get_num_threads()))
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    print("============ Load source model ============", flush=True)
    model = get_model(
        args.model_path,
        load_quantized=None,
        dtype=args.dtype,
        attn_implementation=args.attn_implementation,
        trust_remote_code=args.trust_remote_code,
    ).train(False)
    allocation = _resolve_allocation(cli, model)
    allocation_path = Path(cli.output_allocation) if cli.output_allocation else output / "allocation.json"
    allocation_path.parent.mkdir(parents=True, exist_ok=True)
    allocation_path.write_text(json.dumps(allocation.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    metadata = {
        "format": "codesensiquant-training-checkpoint-v1",
        "mode": cli.mode,
        "source_model": cli.model,
        "calibration": cli.calibration,
        "drift": cli.drift or None,
        "selector_model": cli.selector_model or None,
        "target_bpw": cli.target_bpw,
        "selected_bpw": allocation.selected_bpw,
        "base_bpw": allocation.base_bpw,
        "num_layers": len(resolve_adapter(model).layers(model)),
        "lambda1": cli.lambda1,
        "lambda2": cli.lambda2,
        "allocation": str(allocation_path),
        "resolved_dtype": str(next(model.parameters()).dtype),
        "environment": {
            "torch": torch.__version__,
            "transformers": importlib.metadata.version("transformers"),
            "cuda": torch.version.cuda,
            "device": str(args.devices[0]),
            "gpu": torch.cuda.get_device_name(args.devices[0]) if args.devices[0].type == "cuda" else None,
        },
    }
    (output / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"Resolved mode={cli.mode} target={cli.target_bpw} selected_bpw={allocation.selected_bpw:.4f} "
        f"2bit_modules={len(allocation.selected)} lambda1={cli.lambda1} lambda2={cli.lambda2}",
        flush=True,
    )
    if cli.dry_run:
        return

    data = get_loaders(
        args.dataset,
        nsamples=args.nsamples,
        seed=args.seed,
        model_path=args.model_path,
        seqlen=args.model_seqlen,
        use_fast_tokenizer=args.use_fast_tokenizer,
        trust_remote_code=args.trust_remote_code,
    )
    if args.val_size:
        indices = torch.randperm(len(data))
        val_data = [data[index] for index in indices[: args.val_size]]
        train_data = [data[index] for index in indices[args.val_size :]]
    else:
        train_data, val_data = data, None
    quantize_model(model, train_data, val_data, args, allocation)
    print(f"Wrote CSQ training checkpoint: {output}", flush=True)


if __name__ == "__main__":
    main()
