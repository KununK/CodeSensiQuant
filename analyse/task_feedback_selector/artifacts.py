from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from analyse.task_feedback_selector.core import FEATURE_NAMES, MODEL_KIND, allocate, build_features, key
from analyse.task_feedback_selector.io import digest, file_digest, read_jsonl


def checkpoint_signature(directory: str) -> dict[str, Any]:
    root = Path(directory).resolve()
    files = sorted(root.glob("*.safetensors"))
    if not files or not (root / "config.json").is_file():
        raise ValueError(f"Expected a local HF safetensors checkpoint: {directory}")
    return {
        "path": str(root), "config_sha256": file_digest(root / "config.json"),
        "weight_files": [{"name": p.name, "bytes": p.stat().st_size,
                          "mtime_ns": p.stat().st_mtime_ns} for p in files],
    }


def load_inputs(
    *, table: str, adapter_model: str, causal_scores: str,
    base_dir: str, donor_dir: str, target_bpw: float,
) -> dict[str, Any]:
    from analyse.selector_llama_adapter.select import score_rows
    from analyse.sensitivity_selector.select_aqlm_mixed import (
        ALL_LINEAR, infer_params, local_weight_bytes, safetensors_layer_module_bytes,
    )

    rows = [row for row in read_jsonl(Path(table))
            if abs(float(row["target_bpw"]) - target_bpw) <= 1e-6]
    if not rows:
        raise ValueError(f"Target {target_bpw} is missing from the module table")
    if any(bool(row.get("selected")) or row.get("expected_wt") is not None for row in rows):
        raise ValueError("Only unlabeled inference tables may be used")
    rows.sort(key=key)
    cfg = json.loads((Path(base_dir) / "config.json").read_text())
    donor_cfg = json.loads((Path(donor_dir) / "config.json").read_text())
    for name in ("model_type", "hidden_size", "intermediate_size", "num_hidden_layers",
                 "num_attention_heads", "num_key_value_heads", "vocab_size"):
        if cfg.get(name) != donor_cfg.get(name):
            raise ValueError(f"Base/donor architecture mismatch: {name}")
    expected = {(layer, module) for layer in range(cfg["num_hidden_layers"]) for module in ALL_LINEAR}
    if len(rows) != len(expected) or {key(row) for row in rows} != expected:
        raise ValueError("Inference table must cover every supported layer/module exactly once")
    base_costs = safetensors_layer_module_bytes(base_dir)
    donor_costs = safetensors_layer_module_bytes(donor_dir)
    for row in rows:
        physical_cost = donor_costs[key(row)] - base_costs[key(row)]
        if physical_cost != int(row["features"]["module_delta_bytes"]):
            raise ValueError(f"Stale module cost for {key(row)}; regenerate the inference table")
    causal = json.loads(Path(causal_scores).read_text())
    if causal.get("kind") != "causal_calibration_selector_v2" or causal.get("task_labels_used") is not False:
        raise ValueError("Expected robust unlabeled causal scores")
    for field, directory in (("base", base_dir), ("donor", donor_dir)):
        if Path(causal[field]).resolve() != Path(directory).resolve():
            raise ValueError(f"Causal {field} checkpoint does not match the quantization inputs")
    causal_map = {key(item): float(item["features"]["causal_rank_score"])
                  for item in causal["features"]}
    if set(causal_map) != expected:
        raise ValueError("Causal features do not cover the target model")
    adapter = json.loads(Path(adapter_model).read_text())
    matrix = build_features(rows, score_rows(rows, adapter), [causal_map[key(row)] for row in rows])
    identity = {
        "table": str(Path(table).resolve()), "table_sha256": file_digest(table),
        "adapter_model": str(Path(adapter_model).resolve()), "adapter_sha256": file_digest(adapter_model),
        "causal_scores": str(Path(causal_scores).resolve()), "causal_sha256": file_digest(causal_scores),
        "base": checkpoint_signature(base_dir), "donor": checkpoint_signature(donor_dir),
        "target_bpw": target_bpw, "feature_names": list(FEATURE_NAMES),
    }
    return {"rows": rows, "matrix": matrix, "params": infer_params(base_dir),
            "base_bytes": local_weight_bytes(base_dir), "identity": identity,
            "fingerprint": digest(identity)}


def allocation_for(inputs: dict[str, Any], weights: list[float]) -> dict[str, Any]:
    return allocate(inputs["rows"], inputs["matrix"], weights, base_bytes=inputs["base_bytes"],
                    params=inputs["params"], target_bpw=inputs["identity"]["target_bpw"])


def export_item(allocation: dict[str, Any], *, base_dir: str, donor_dir: str) -> dict[str, Any]:
    from analyse.sensitivity_selector.select_aqlm_baselines import selected_keys_to_replacements
    from analyse.sensitivity_selector.select_aqlm_mixed import ALL_LINEAR, Candidate, Replacement, build_model_spec

    selected = {key(item) for item in allocation["selected_modules"]}
    # Empty module lists mean whole-block replacement, including donor LayerNorm.
    replacements = tuple(Replacement(r.layers, r.modules or ALL_LINEAR)
                         for r in selected_keys_to_replacements(selected))
    candidate = Candidate(name="task-feedback", family="task-feedback-selector",
                          description="MBPP full-train execution feedback adapted allocation",
                          expected_wt=0.0, replacements=replacements)
    return {
        **allocation, "name": candidate.name, "family": candidate.family,
        "replacements": [{"layers": list(r.layers), "modules": list(r.modules)}
                         for r in candidate.replacements],
        "model": build_model_spec(candidate, base_dir, donor_dir, base_dir),
    }


def check_frozen_model(model: dict[str, Any], inputs: dict[str, Any]) -> None:
    if model.get("kind") != MODEL_KIND or model.get("feature_names") != list(FEATURE_NAMES):
        raise ValueError("Unsupported task feedback ranker")
    if model.get("inputs_fingerprint") != inputs["fingerprint"]:
        raise ValueError("Ranker inputs/checkpoints changed; cannot replay the learned allocation")
