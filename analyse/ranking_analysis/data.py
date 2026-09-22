from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any


SCHEMA = "codesensiquant.ranking_texts.v1"


def resolve_path(value: str | Path, repo_root: Path) -> Path:
    path = Path(value)
    if path.exists():
        return path.resolve()
    candidate = repo_root / path
    return candidate.resolve() if candidate.exists() else path


def text_digest(texts: list[str]) -> str:
    return hashlib.sha256("\0".join(texts).encode("utf-8")).hexdigest()


def quantization_config(checkpoint: str | Path, repo_root: Path) -> dict[str, Any]:
    config_path = resolve_path(checkpoint, repo_root) / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    quant = config.get("quantization_config")
    if isinstance(quant, list):
        quant = quant[0] if quant else None
    if not isinstance(quant, dict):
        raise ValueError(f"Missing GPTQ quantization_config in {config_path}")
    return quant


def embedded_gptq_texts(
    int2_checkpoint: str | Path,
    int4_checkpoint: str | Path,
    repo_root: Path,
) -> list[str]:
    int2 = quantization_config(int2_checkpoint, repo_root)
    int4 = quantization_config(int4_checkpoint, repo_root)
    if int(int2.get("bits", -1)) != 2 or int(int4.get("bits", -1)) != 4:
        raise ValueError("Expected GPTQ INT2 and INT4 checkpoints")
    texts2 = int2.get("dataset")
    texts4 = int4.get("dataset")
    if not isinstance(texts2, list) or not all(isinstance(item, str) for item in texts2):
        raise ValueError("INT2 config does not contain embedded calibration texts")
    if texts2 != texts4:
        raise ValueError("INT2 and INT4 checkpoints use different calibration texts")
    return texts2


def build_manifest(
    *,
    domain: str,
    source: dict[str, Any],
    all_texts: list[str],
    calibration_indices: list[int],
    ppl_indices: list[int],
    seed: int,
) -> dict[str, Any]:
    if set(calibration_indices) & set(ppl_indices):
        raise ValueError("Calibration and PPL held-out indices overlap")
    calibration = [all_texts[index] for index in calibration_indices]
    ppl_heldout = [all_texts[index] for index in ppl_indices]
    return {
        "schema": SCHEMA,
        "domain": domain,
        "seed": seed,
        "source": source,
        "source_size": len(all_texts),
        "source_sha256": text_digest(all_texts),
        "splits": {
            "calibration": {
                "indices": calibration_indices,
                "texts": calibration,
                "sha256": text_digest(calibration),
            },
            "ppl_heldout": {
                "indices": ppl_indices,
                "texts": ppl_heldout,
                "sha256": text_digest(ppl_heldout),
            },
        },
    }


def load_manifest(path: str | Path, split: str) -> tuple[list[str], dict[str, Any]]:
    manifest_path = Path(path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA:
        raise ValueError(f"Unsupported ranking text manifest: {manifest_path}")
    split_data = manifest.get("splits", {}).get(split)
    if not isinstance(split_data, dict):
        raise ValueError(f"Manifest has no split {split!r}: {manifest_path}")
    texts = split_data.get("texts")
    if not isinstance(texts, list) or not texts or not all(isinstance(item, str) for item in texts):
        raise ValueError(f"Manifest split {split!r} contains no valid texts")
    if text_digest(texts) != split_data.get("sha256"):
        raise ValueError(f"Manifest split checksum mismatch: {manifest_path}#{split}")
    metadata = {
        "manifest": str(manifest_path),
        "domain": manifest["domain"],
        "split": split,
        "sha256": split_data["sha256"],
        "source": manifest["source"],
        "indices": split_data.get("indices", []),
    }
    return texts, metadata


def deterministic_indices(size: int, seed: int) -> list[int]:
    indices = list(range(size))
    random.Random(seed).shuffle(indices)
    return indices

