from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, GPTQConfig


DTYPES = {
    "auto": "auto",
    "fp32": torch.float32,
    "float32": torch.float32,
    "fp16": torch.float16,
    "float16": torch.float16,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
}

STREAMING_SHUFFLE_BUFFER_SIZE = 10_000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quantize a causal LM with GPTQ.")
    parser.add_argument("--config", default="quant/gptq_qwen25_coder_7b_instruct_magicoder.yaml")
    parser.add_argument(
        "--bits",
        default="all",
        help="Run one bit-width job, for example 4 or 8. Use 'all' for every YAML job.",
    )
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--calibration-only",
        action="store_true",
        help="Build calibration samples and exit without loading or quantizing the model.",
    )
    return parser.parse_args()


def infer_single_device_map(model: Any) -> dict[str, str]:
    for parameter in model.parameters():
        if parameter.device.type != "meta":
            return {"": str(parameter.device)}

    if torch.cuda.is_available():
        return {"": "cuda:0"}
    return {"": "cpu"}


def patch_optimum_gptq_missing_hf_device_map() -> None:
    try:
        from optimum.gptq.quantizer import GPTQQuantizer
    except ImportError:
        return

    original_pack_model = GPTQQuantizer.pack_model
    if getattr(original_pack_model, "_codesensiquant_hf_device_map_patch", False):
        return

    def patched_pack_model(self: Any, model: Any, quantizers: dict[str, Any]) -> Any:
        if not hasattr(model, "hf_device_map"):
            model.hf_device_map = infer_single_device_map(model)
            print(
                "[CodeSensiQuant] Patched missing model.hf_device_map for GPTQ packing: "
                f"{model.hf_device_map}"
            )
        return original_pack_model(self, model, quantizers)

    patched_pack_model._codesensiquant_hf_device_map_patch = True  # type: ignore[attr-defined]
    GPTQQuantizer.pack_model = patched_pack_model


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config must be a YAML mapping: {path}")
    return cfg


def apply_overrides(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    if args.num_samples is not None:
        cfg["calibration"]["num_samples"] = args.num_samples
    if args.overwrite:
        cfg["run"]["overwrite"] = True
    if args.output_dir is not None:
        if args.bits == "all":
            raise ValueError("--output-dir can only be used with a single --bits job.")
        for job in cfg["jobs"]:
            if str(job["bits"]) == str(args.bits):
                job["output_dir"] = args.output_dir
                job["name"] = Path(args.output_dir).name
                break
        else:
            raise ValueError(f"No job with bits={args.bits} exists in config.")
    return cfg


def validate_config(cfg: dict[str, Any]) -> None:
    for key in ("run", "model", "calibration", "quantization_defaults", "save", "jobs"):
        if key not in cfg:
            raise ValueError(f"Missing required config section: {key}")

    dtype = cfg["model"].get("dtype", "auto")
    if dtype not in DTYPES:
        raise ValueError(f"Unsupported model.dtype {dtype!r}; choose from {sorted(DTYPES)}")

    source = cfg["calibration"].get("source", "hf_dataset")
    if source not in {"hf_dataset", "jsonl"}:
        raise ValueError(
            f"Unsupported calibration.source {source!r}; choose 'hf_dataset' or 'jsonl'."
        )

    if not cfg["jobs"]:
        raise ValueError("Config must contain at least one GPTQ job.")

    for index, job in enumerate(cfg["jobs"]):
        if "bits" not in job:
            raise ValueError(f"jobs[{index}] must define bits.")
        try:
            bits = int(job["bits"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"jobs[{index}].bits must be an integer.") from exc
        if bits not in {2, 3, 4, 8}:
            raise ValueError(f"jobs[{index}].bits={bits} is unsupported for GPTQ.")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def selected_jobs(cfg: dict[str, Any], bits: str) -> list[dict[str, Any]]:
    if bits == "all":
        return cfg["jobs"]

    jobs = [job for job in cfg["jobs"] if str(job.get("bits")) == str(bits)]
    if not jobs:
        raise ValueError(f"No job with bits={bits} exists in config.")
    return jobs


def slugify_model_id(model_name_or_path: str) -> str:
    raw = str(model_name_or_path).strip().rstrip("/")
    if not raw:
        raise ValueError("model.name_or_path must not be empty.")

    if raw.startswith(("/", ".")):
        raw = Path(raw).name
    else:
        raw = raw.replace("/", "-")

    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", raw).strip("-._").lower()
    if not slug:
        raise ValueError(f"Could not derive a model slug from {model_name_or_path!r}.")
    return slug


def render_template(template: str, context: dict[str, Any], field_name: str) -> str:
    try:
        return str(template).format(**context)
    except KeyError as exc:
        raise KeyError(f"{field_name} references unknown template key: {exc}") from exc


def resolve_job(job: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    bits = int(job["bits"])
    save_cfg = cfg["save"]
    base_output_dir = str(save_cfg.get("base_output_dir", "quant/outputs/gptq"))
    context: dict[str, Any] = {
        "model": cfg["model"]["name_or_path"],
        "model_slug": slugify_model_id(cfg["model"]["name_or_path"]),
        "bits": bits,
        "precision": f"int{bits}",
        "base_output_dir": base_output_dir,
    }

    name_template = job.get("name") or save_cfg.get(
        "name_template", "{model_slug}-gptq-int{bits}-self"
    )
    name = render_template(name_template, context, "job.name")
    context["name"] = name

    output_dir_template = job.get("output_dir") or save_cfg.get(
        "output_dir_template", "{base_output_dir}/{name}"
    )
    output_dir = render_template(output_dir_template, context, "job.output_dir")

    resolved = dict(job)
    resolved["bits"] = bits
    resolved["name"] = name
    resolved["output_dir"] = output_dir
    resolved["model_slug"] = context["model_slug"]
    return resolved


def prepare_output_dir(output_dir: Path, overwrite: bool) -> None:
    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(
                f"{output_dir} already exists. Pass --overwrite or set run.overwrite=true."
            )
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)


def format_with_row(template: str, row: dict[str, Any]) -> str:
    try:
        return template.format(**row)
    except KeyError as exc:
        raise KeyError(f"Template references missing dataset column: {exc}") from exc


def row_to_text(row: dict[str, Any], tokenizer: Any, calib_cfg: dict[str, Any]) -> str:
    if calib_cfg.get("use_chat_template", True) and {
        "instruction",
        "response",
    }.issubset(row.keys()):
        messages = [
            {
                "role": "system",
                "content": calib_cfg.get("system_prompt", "You are a helpful assistant."),
            },
            {"role": "user", "content": format_with_row(calib_cfg["user_template"], row)},
            {
                "role": "assistant",
                "content": format_with_row(calib_cfg["assistant_template"], row),
            },
        ]
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )

    if calib_cfg.get("text_template"):
        return format_with_row(calib_cfg["text_template"], row)

    columns = calib_cfg.get("text_columns", [])
    values = [str(row[column]) for column in columns if column in row and row[column] is not None]
    if not values:
        raise ValueError(
            "Could not format calibration row. Set calibration.text_template or text_columns."
        )
    return "\n\n".join(values)


def load_hf_calibration_texts(tokenizer: Any, calib_cfg: dict[str, Any]) -> list[str]:
    dataset_kwargs: dict[str, Any] = {}
    if calib_cfg.get("name") is not None:
        dataset_kwargs["name"] = calib_cfg["name"]
    streaming = bool(calib_cfg.get("streaming", False))

    dataset = load_dataset(
        calib_cfg["path"],
        split=calib_cfg.get("split", "train"),
        streaming=streaming,
        **dataset_kwargs,
    )

    filter_cfg = calib_cfg.get("filter") or {}
    filter_column = filter_cfg.get("column")
    filter_values = set(filter_cfg.get("values") or [])
    if filter_column and filter_values:
        dataset = dataset.filter(lambda row: row.get(filter_column) in filter_values)

    if calib_cfg.get("shuffle", True):
        if streaming:
            dataset = dataset.shuffle(
                seed=int(calib_cfg.get("seed", 0)),
                buffer_size=STREAMING_SHUFFLE_BUFFER_SIZE,
            )
        else:
            dataset = dataset.shuffle(seed=int(calib_cfg.get("seed", 0)))

    num_samples = int(calib_cfg.get("num_samples", 128))
    texts: list[str] = []
    total = num_samples if streaming else min(num_samples, len(dataset))
    for row in tqdm(dataset, desc="Formatting calibration samples", total=total):
        text = row_to_text(dict(row), tokenizer, calib_cfg).strip()
        if text:
            texts.append(text)
        if len(texts) >= num_samples:
            break

    if not texts:
        raise ValueError("No calibration texts were produced.")
    return texts


def load_jsonl_calibration_texts(tokenizer: Any, calib_cfg: dict[str, Any]) -> list[str]:
    jsonl_path = calib_cfg.get("jsonl_path")
    if not jsonl_path:
        raise ValueError("calibration.jsonl_path is required when source=jsonl.")

    num_samples = int(calib_cfg.get("num_samples", 128))
    texts: list[str] = []
    with Path(jsonl_path).open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {jsonl_path}:{line_number}") from exc
            text = row_to_text(row, tokenizer, calib_cfg).strip()
            if text:
                texts.append(text)
            if len(texts) >= num_samples:
                break

    if not texts:
        raise ValueError("No calibration texts were produced.")
    return texts


def build_calibration_dataset(tokenizer: Any, cfg: dict[str, Any]) -> list[str]:
    calib_cfg = dict(cfg["calibration"])
    calib_cfg.setdefault("seed", cfg["run"].get("seed", 0))
    source = calib_cfg.get("source", "hf_dataset")

    if source == "hf_dataset":
        return load_hf_calibration_texts(tokenizer, calib_cfg)
    if source == "jsonl":
        return load_jsonl_calibration_texts(tokenizer, calib_cfg)

    raise ValueError(f"Unsupported calibration.source: {source}")


def make_gptq_config(bits: int, tokenizer: Any, dataset: list[str], cfg: dict[str, Any]) -> GPTQConfig:
    defaults = cfg["quantization_defaults"]
    kwargs: dict[str, Any] = {
        "bits": int(bits),
        "tokenizer": tokenizer,
        "dataset": dataset,
        "group_size": int(defaults.get("group_size", 128)),
        "damp_percent": float(defaults.get("damp_percent", 0.01)),
        "desc_act": bool(defaults.get("desc_act", False)),
        "act_group_aware": bool(defaults.get("act_group_aware", True)),
        "sym": bool(defaults.get("sym", True)),
        "true_sequential": bool(defaults.get("true_sequential", True)),
        "batch_size": int(defaults.get("batch_size", 1)),
        "model_seqlen": int(defaults.get("model_seqlen", 8192)),
        "max_input_length": int(defaults.get("max_input_length", 8192)),
        "cache_block_outputs": bool(defaults.get("cache_block_outputs", True)),
        "pad_token_id": tokenizer.pad_token_id,
    }
    if defaults.get("backend") is not None:
        kwargs["backend"] = defaults["backend"]
    return GPTQConfig(**kwargs)


def model_kwargs(cfg: dict[str, Any], gptq_config: GPTQConfig) -> dict[str, Any]:
    model_cfg = cfg["model"]
    kwargs: dict[str, Any] = {
        "dtype": DTYPES[model_cfg.get("dtype", "auto")],
        "device_map": model_cfg.get("device_map", "auto"),
        "trust_remote_code": model_cfg.get("trust_remote_code", False),
        "low_cpu_mem_usage": bool(model_cfg.get("low_cpu_mem_usage", True)),
        "quantization_config": gptq_config,
    }
    if model_cfg.get("max_memory") is not None:
        kwargs["max_memory"] = model_cfg["max_memory"]
    return kwargs


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def quantize_job(job: dict[str, Any], tokenizer: Any, dataset: list[str], cfg: dict[str, Any]) -> None:
    output_dir = Path(job["output_dir"])
    prepare_output_dir(output_dir, overwrite=bool(cfg["run"].get("overwrite", False)))

    resolved_cfg_path = output_dir / "quant_config.resolved.yaml"
    resolved_cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    sample_log = {
        "source": cfg["calibration"].get("source"),
        "num_samples": len(dataset),
        "samples": dataset[: int(cfg["run"].get("log_samples", 3))],
    }
    save_json(output_dir / "calibration_info.json", sample_log)

    gptq_config = make_gptq_config(job["bits"], tokenizer, dataset, cfg)
    patch_optimum_gptq_missing_hf_device_map()

    started = time.perf_counter()
    kwargs = model_kwargs(cfg, gptq_config)
    print(
        "Loading and quantizing "
        f"{cfg['model']['name_or_path']} with GPTQ int{job['bits']} "
        f"(device_map={kwargs.get('device_map')}, dtype={cfg['model'].get('dtype', 'auto')})"
    )
    with torch.no_grad():
        model = AutoModelForCausalLM.from_pretrained(
            cfg["model"]["name_or_path"],
            **kwargs,
        )
    model.requires_grad_(False)
    model.eval()

    if cfg["save"].get("move_to_cpu_before_save", False):
        model.to("cpu")

    model.save_pretrained(
        output_dir,
        safe_serialization=bool(cfg["save"].get("safe_serialization", True)),
        max_shard_size=cfg["save"].get("max_shard_size", "4GB"),
    )
    tokenizer.save_pretrained(output_dir)

    save_json(
        output_dir / "quant_summary.json",
        {
            "job": job,
            "base_model": cfg["model"]["name_or_path"],
            "seconds": time.perf_counter() - started,
        },
    )

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    cfg = apply_overrides(load_config(args.config), args)
    validate_config(cfg)
    seed_everything(int(cfg["run"].get("seed", 0)))

    tokenizer = AutoTokenizer.from_pretrained(
        cfg["model"]["name_or_path"],
        trust_remote_code=cfg["model"].get("trust_remote_code", False),
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = build_calibration_dataset(tokenizer, cfg)
    if args.calibration_only:
        print(
            json.dumps(
                {
                    "source": cfg["calibration"].get("source"),
                    "num_samples": len(dataset),
                    "first_sample_chars": len(dataset[0]) if dataset else 0,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return

    for job in selected_jobs(cfg, args.bits):
        resolved_job = resolve_job(job, cfg)
        print(f"===== GPTQ {resolved_job['bits']}-bit: {resolved_job['name']} =====")
        print(f"Output: {resolved_job['output_dir']}")
        quantize_job(resolved_job, tokenizer, dataset, cfg)


if __name__ == "__main__":
    main()
