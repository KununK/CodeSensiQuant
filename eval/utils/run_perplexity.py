from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from datasets import load_dataset
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model_loading import load_model_and_tokenizer_from_config


QUANTIZATION_TYPES = {"none", "bnb_int8", "bnb_nf4"}
DTYPES = {
    "auto": "auto",
    "fp32": torch.float32,
    "float32": torch.float32,
    "fp16": torch.float16,
    "float16": torch.float16,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate token-level perplexity on a text corpus.")
    parser.add_argument("--config", default="eval/utils/wikitext2_ppl.yaml")
    parser.add_argument("--model", default=None)
    parser.add_argument("--dtype", default=None, choices=sorted(DTYPES))
    parser.add_argument("--quantization", default=None, choices=sorted(QUANTIZATION_TYPES))
    parser.add_argument("--limit", type=int, default=None, help="Maximum number of token windows.")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Config must be a YAML mapping: {path}")
    return config


def apply_overrides(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    if args.model is not None:
        config["model"]["name_or_path"] = args.model
    if args.dtype is not None:
        config["model"]["dtype"] = args.dtype
    if args.quantization is not None:
        config.setdefault("quantization", {})["type"] = args.quantization
    if args.limit is not None:
        config["run"]["limit"] = args.limit
    if args.output_dir is not None:
        config["run"]["output_dir"] = args.output_dir
        config["run"]["name"] = Path(args.output_dir).name
    if args.no_resume:
        config["run"]["resume"] = False
    return config


def validate_config(config: dict[str, Any]) -> None:
    for section in ("run", "dataset", "model", "quantization", "perplexity"):
        if section not in config:
            raise ValueError(f"Missing required config section: {section}")
    dtype = config["model"].get("dtype", "auto")
    if dtype not in DTYPES:
        raise ValueError(f"Unsupported dtype {dtype!r}; choose from {sorted(DTYPES)}")
    quantization = config["quantization"].get("type", "none")
    if quantization not in QUANTIZATION_TYPES:
        raise ValueError(
            f"Unsupported quantization.type {quantization!r}; choose from {sorted(QUANTIZATION_TYPES)}"
        )
    sequence_length = int(config["perplexity"].get("sequence_length", 2048))
    stride = int(config["perplexity"].get("stride", sequence_length))
    if sequence_length < 2 or stride < 1 or stride > sequence_length:
        raise ValueError("perplexity requires sequence_length >= 2 and 1 <= stride <= sequence_length")
    limit = config["run"].get("limit")
    if limit is not None and int(limit) < 1:
        raise ValueError("run.limit must be positive or null")
    dataset = config["dataset"]
    if "text_manifest" not in dataset and "path" not in dataset:
        raise ValueError("dataset requires either path or text_manifest")


def dataset_identity(dataset_config: dict[str, Any]) -> dict[str, Any]:
    if "text_manifest" in dataset_config:
        return {
            "text_manifest": dataset_config["text_manifest"],
            "text_split": dataset_config.get("text_split", "ppl_heldout"),
            "add_special_tokens": bool(dataset_config.get("add_special_tokens", True)),
        }
    return {
        "path": dataset_config["path"],
        "name": dataset_config.get("name"),
        "split": dataset_config["split"],
        "add_special_tokens": bool(dataset_config.get("add_special_tokens", True)),
    }


def summary_matches_config(summary: dict[str, Any], config: dict[str, Any]) -> bool:
    dataset_config = config["dataset"]
    ppl_config = config["perplexity"]
    expected_dataset = dataset_identity(dataset_config)
    return (
        summary.get("schema") == "codesensiquant.perplexity.v1"
        and summary.get("model") == config["model"]["name_or_path"]
        and summary.get("dtype") == config["model"].get("dtype", "auto")
        and summary.get("quantization") == config["quantization"].get("type", "none")
        and summary.get("dataset") == expected_dataset
        and summary.get("sequence_length") == int(ppl_config.get("sequence_length", 2048))
        and summary.get("stride") == int(ppl_config.get("stride", 2048))
        and summary.get("limit") == config["run"].get("limit")
    )


def build_quantization_config(config: dict[str, Any]) -> Any | None:
    quantization = config.get("quantization", {}).get("type", "none")
    if quantization == "none":
        return None
    from transformers import BitsAndBytesConfig

    if quantization == "bnb_int8":
        return BitsAndBytesConfig(load_in_8bit=True)
    if quantization == "bnb_nf4":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
    raise ValueError(f"Unsupported quantization.type: {quantization}")


def input_device(model: Any) -> torch.device:
    embeddings = model.get_input_embeddings()
    if embeddings is not None and hasattr(embeddings, "weight"):
        return embeddings.weight.device
    return next(model.parameters()).device


def load_corpus(dataset_config: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    separator = dataset_config.get("separator", "\n\n")
    if "text_manifest" in dataset_config:
        from analyse.ranking_analysis.data import load_manifest

        texts, metadata = load_manifest(
            dataset_config["text_manifest"],
            dataset_config.get("text_split", "ppl_heldout"),
        )
        return separator.join(texts), metadata

    dataset = load_dataset(
        dataset_config["path"], dataset_config.get("name"), split=dataset_config["split"]
    )
    text_column = dataset_config.get("text_column", "text")
    if text_column not in dataset.column_names:
        raise ValueError(f"Dataset is missing text column {text_column!r}: {dataset.column_names}")
    texts = [str(text) for text in dataset[text_column]]
    return separator.join(texts), {"num_texts": len(texts)}


def evaluate_perplexity(
    model: Any,
    input_ids: torch.LongTensor,
    sequence_length: int,
    stride: int,
    limit: int | None = None,
    show_progress: bool = True,
) -> dict[str, Any]:
    total_tokens = int(input_ids.shape[-1])
    windows: list[tuple[int, int, int]] = []
    previous_end = 0
    for begin in range(0, max(total_tokens - 1, 0), stride):
        end = min(begin + sequence_length, total_tokens)
        target_length = end - previous_end
        if end - begin < 2 or target_length <= 0:
            break
        windows.append((begin, end, target_length))
        previous_end = end
        if end == total_tokens or (limit is not None and len(windows) >= limit):
            break
    if not windows:
        raise ValueError(f"Dataset has only {total_tokens} tokens; at least 2 are required")

    device = input_device(model)
    total_nll = 0.0
    evaluated_tokens = 0
    iterator = tqdm(windows, desc="Evaluating perplexity", disable=not show_progress)
    previous_use_cache = getattr(model.config, "use_cache", None)
    if previous_use_cache is not None:
        model.config.use_cache = False
    try:
        with torch.inference_mode():
            for begin, end, target_length in iterator:
                window = input_ids[:, begin:end].to(device)
                labels = window.clone()
                labels[:, :-target_length] = -100
                valid_tokens = int((labels[:, 1:] != -100).sum().item())
                if valid_tokens == 0:
                    continue
                outputs = model(input_ids=window, labels=labels, use_cache=False)
                loss = outputs.loss.float()
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss in token window [{begin}, {end})")
                total_nll += float(loss.item()) * valid_tokens
                evaluated_tokens += valid_tokens
    finally:
        if previous_use_cache is not None:
            model.config.use_cache = previous_use_cache
    if evaluated_tokens == 0:
        raise RuntimeError("No next-token labels were evaluated")
    mean_nll = total_nll / evaluated_tokens
    return {
        "ppl": math.exp(mean_nll),
        "mean_nll": mean_nll,
        "total_nll": total_nll,
        "evaluated_tokens": evaluated_tokens,
        "num_windows": len(windows),
        "dataset_tokens": total_tokens,
    }


def main() -> None:
    args = parse_args()
    config = apply_overrides(load_config(args.config), args)
    validate_config(config)
    output_dir = Path(config["run"]["output_dir"])
    summary_path = output_dir / "summary.json"
    if config["run"].get("resume", True) and summary_path.is_file():
        existing = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_matches_config(existing, config):
            print(f"Skip existing PPL result: {summary_path} ppl={existing['ppl']:.6f}")
            return
        print(f"Existing PPL result uses a different protocol; recomputing: {summary_path}")
    if output_dir.exists() and not config["run"].get("resume", True):
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.resolved.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )

    dataset_config = config["dataset"]
    corpus, corpus_metadata = load_corpus(dataset_config)

    started = time.time()
    model, tokenizer = load_model_and_tokenizer_from_config(config, DTYPES, build_quantization_config)
    encoded = tokenizer(
        corpus,
        return_tensors="pt",
        add_special_tokens=bool(dataset_config.get("add_special_tokens", True)),
    ).input_ids
    ppl_config = config["perplexity"]
    metrics = evaluate_perplexity(
        model=model,
        input_ids=encoded,
        sequence_length=int(ppl_config.get("sequence_length", 2048)),
        stride=int(ppl_config.get("stride", 2048)),
        limit=config["run"].get("limit"),
    )
    summary = {
        "schema": "codesensiquant.perplexity.v1",
        "run_name": config["run"]["name"],
        "model": config["model"]["name_or_path"],
        "dtype": config["model"].get("dtype", "auto"),
        "quantization": config["quantization"].get("type", "none"),
        "dataset": dataset_identity(dataset_config),
        "corpus_metadata": corpus_metadata,
        "sequence_length": int(ppl_config.get("sequence_length", 2048)),
        "stride": int(ppl_config.get("stride", 2048)),
        "limit": config["run"].get("limit"),
        "elapsed_seconds": time.time() - started,
        **metrics,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"PPL: {summary['ppl']:.6f} | mean_nll={summary['mean_nll']:.8f} "
        f"tokens={summary['evaluated_tokens']} windows={summary['num_windows']}"
    )
    print(f"Wrote PPL result: {summary_path}")


if __name__ == "__main__":
    main()
