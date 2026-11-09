from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Iterable

import torch
import yaml
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer


STREAMING_SHUFFLE_BUFFER_SIZE = 10_000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a fixed-length tokenized calibration .pth file for AQLM."
    )
    parser.add_argument(
        "--config",
        default="quant/gptq_qwen25_coder_14b_instruct_magicoder.yaml",
        help="GPTQ-style YAML whose model/calibration formatting should be reused.",
    )
    parser.add_argument(
        "--model",
        default="",
        help="Optional tokenizer/model path override, useful for an offline local snapshot.",
    )
    parser.add_argument("--output", required=True, help="Output .pth path.")
    parser.add_argument(
        "--num-samples",
        type=int,
        default=16,
        help="Number of fixed-length AQLM calibration sequences to write.",
    )
    parser.add_argument(
        "--source-samples",
        type=int,
        default=None,
        help="Maximum formatted source rows to consume before giving up. Defaults to num_samples * 8.",
    )
    parser.add_argument(
        "--model-seqlen",
        type=int,
        default=None,
        help="Sequence length. Defaults to quantization_defaults.model_seqlen from the YAML.",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--use-fast-tokenizer", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--no-eos-between-samples",
        action="store_true",
        help="Do not insert eos_token_id between formatted samples.",
    )
    return parser.parse_args()


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config must be a YAML mapping: {path}")
    return cfg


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
        raise ValueError("Could not format calibration row. Set text_template or text_columns.")
    return "\n\n".join(values)


def iter_hf_rows(calib_cfg: dict[str, Any], seed: int) -> Iterable[dict[str, Any]]:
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
            dataset = dataset.shuffle(seed=seed, buffer_size=STREAMING_SHUFFLE_BUFFER_SIZE)
        else:
            dataset = dataset.shuffle(seed=seed)

    for row in dataset:
        yield dict(row)


def iter_jsonl_rows(calib_cfg: dict[str, Any]) -> Iterable[dict[str, Any]]:
    jsonl_path = calib_cfg.get("jsonl_path")
    if not jsonl_path:
        raise ValueError("calibration.jsonl_path is required when source=jsonl.")

    with Path(jsonl_path).open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {jsonl_path}:{line_number}") from exc


def iter_formatted_texts(
    tokenizer: Any,
    calib_cfg: dict[str, Any],
    source_samples: int,
    seed: int,
) -> Iterable[str]:
    source = calib_cfg.get("source", "hf_dataset")
    if source == "hf_dataset":
        rows = iter_hf_rows(calib_cfg, seed)
    elif source == "jsonl":
        rows = iter_jsonl_rows(calib_cfg)
    else:
        raise ValueError(f"Unsupported calibration.source: {source}")

    for row in tqdm(rows, total=source_samples, desc="Formatting calibration rows"):
        text = row_to_text(row, tokenizer, calib_cfg).strip()
        if text:
            yield text
        source_samples -= 1
        if source_samples <= 0:
            break


def build_sequences(
    tokenizer: Any,
    texts: Iterable[str],
    num_samples: int,
    model_seqlen: int,
    add_eos_between_samples: bool,
) -> tuple[list[torch.Tensor], int, int]:
    eos_token_id = tokenizer.eos_token_id
    buffer: list[int] = []
    sequences: list[torch.Tensor] = []
    rows_used = 0

    for text in texts:
        rows_used += 1
        ids = tokenizer(text, add_special_tokens=False).input_ids
        if not ids:
            continue
        buffer.extend(ids)
        if add_eos_between_samples and eos_token_id is not None:
            buffer.append(eos_token_id)

        while len(buffer) >= model_seqlen and len(sequences) < num_samples:
            chunk = buffer[:model_seqlen]
            del buffer[:model_seqlen]
            sequences.append(torch.tensor(chunk, dtype=torch.long).unsqueeze(0))

        if len(sequences) >= num_samples:
            break

    return sequences, rows_used, len(buffer)


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"{output} already exists. Pass --overwrite to replace it.")
    output.parent.mkdir(parents=True, exist_ok=True)

    cfg = load_config(args.config)
    seed = int(args.seed if args.seed is not None else cfg.get("run", {}).get("seed", 0))
    random.seed(seed)
    torch.manual_seed(seed)

    model_cfg = cfg["model"]
    calib_cfg = dict(cfg["calibration"])
    add_eos_between_samples = calib_cfg.get("add_eos_between_samples", True)
    if not isinstance(add_eos_between_samples, bool):
        raise ValueError("calibration.add_eos_between_samples must be a boolean")
    add_eos_between_samples = add_eos_between_samples and not args.no_eos_between_samples
    model_seqlen = int(
        args.model_seqlen
        if args.model_seqlen is not None
        else cfg.get("quantization_defaults", {}).get("model_seqlen", 4096)
    )
    source_samples = int(args.source_samples or max(args.num_samples * 8, args.num_samples))

    model_path = args.model or model_cfg["name_or_path"]
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        use_fast=args.use_fast_tokenizer,
        trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
        local_files_only=bool(args.model),
    )

    texts = iter_formatted_texts(tokenizer, calib_cfg, source_samples, seed)
    sequences, rows_used, leftover_tokens = build_sequences(
        tokenizer=tokenizer,
        texts=texts,
        num_samples=args.num_samples,
        model_seqlen=model_seqlen,
        add_eos_between_samples=add_eos_between_samples,
    )

    if len(sequences) < args.num_samples:
        raise RuntimeError(
            f"Only built {len(sequences)} sequences, requested {args.num_samples}. "
            f"Increase --source-samples above {source_samples}."
        )

    torch.save(sequences, output)

    meta = {
        "config": str(args.config),
        "model": model_path,
        "calibration_source": calib_cfg.get("source", "hf_dataset"),
        "calibration_path": calib_cfg.get("path") or calib_cfg.get("jsonl_path"),
        "num_samples": len(sequences),
        "model_seqlen": model_seqlen,
        "rows_used": rows_used,
        "source_samples_limit": source_samples,
        "leftover_tokens": leftover_tokens,
        "seed": seed,
        "add_eos_between_samples": add_eos_between_samples,
        "formatting": calib_cfg,
        "shape": [list(sequence.shape) for sequence in sequences[:3]],
    }
    meta_path = output.with_suffix(output.suffix + ".meta.json")
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"Wrote {len(sequences)} AQLM calibration sequences to {output}")
    print(f"Wrote metadata to {meta_path}")


if __name__ == "__main__":
    main()
