#!/usr/bin/env python3
"""Prepare disjoint calibration and held-out PPL text manifests."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from datasets import load_dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyse.ranking_analysis.data import (  # noqa: E402
    build_manifest,
    deterministic_indices,
    embedded_gptq_texts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=("code", "math"), required=True)
    parser.add_argument(
        "--int2-model",
        default="quant/outputs/gptq/qwen-qwen2.5-coder-14b-instruct-gptq-int2-magicoder",
    )
    parser.add_argument(
        "--int4-model",
        default="quant/outputs/gptq/qwen-qwen2.5-coder-14b-instruct-gptq-int4-magicoder",
    )
    parser.add_argument("--calibration-samples", type=int, default=32)
    parser.add_argument("--ppl-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def code_texts(args: argparse.Namespace) -> tuple[list[str], dict, list[int]]:
    texts = embedded_gptq_texts(args.int2_model, args.int4_model, REPO_ROOT)
    return texts, {
        "kind": "embedded_gptq_calibration",
        "int2_model": args.int2_model,
        "int4_model": args.int4_model,
        "description": "Magicoder code texts embedded in both GPTQ checkpoints",
    }, list(range(len(texts)))


def math_texts(args: argparse.Namespace) -> tuple[list[str], dict, list[int]]:
    dataset = load_dataset("openai/gsm8k", "main", split="train")
    texts = [
        f"Question:\n{row['question'].strip()}\n\nAnswer:\n{row['answer'].strip()}"
        for row in dataset
    ]
    return texts, {
        "kind": "huggingface_dataset",
        "path": "openai/gsm8k",
        "name": "main",
        "split": "train",
        "format": "Question + full chain-of-thought answer",
    }, deterministic_indices(len(texts), args.seed)


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists; pass --overwrite: {output}")
    if args.calibration_samples <= 0:
        raise ValueError("--calibration-samples must be positive")

    texts, source, ordered_indices = code_texts(args) if args.domain == "code" else math_texts(args)
    remaining = len(texts) - args.calibration_samples
    ppl_samples = remaining if args.ppl_samples is None else args.ppl_samples
    if ppl_samples <= 0 or args.calibration_samples + ppl_samples > len(texts):
        raise ValueError(
            f"Invalid split sizes for {len(texts)} texts: "
            f"calibration={args.calibration_samples}, ppl={ppl_samples}"
        )
    calibration_indices = ordered_indices[: args.calibration_samples]
    ppl_indices = ordered_indices[
        args.calibration_samples : args.calibration_samples + ppl_samples
    ]
    manifest = build_manifest(
        domain=args.domain,
        source=source,
        all_texts=texts,
        calibration_indices=calibration_indices,
        ppl_indices=ppl_indices,
        seed=args.seed,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {output}: domain={args.domain} "
        f"calibration={len(calibration_indices)} ppl_heldout={len(ppl_indices)}"
    )


if __name__ == "__main__":
    main()
