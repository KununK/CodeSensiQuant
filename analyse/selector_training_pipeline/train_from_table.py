from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch

from analyse.learnable_selector.train_learnable_selector import CALIB_META_FEATURES, build_matrix
from analyse.selector_training_pipeline.core import Catalog
from analyse.selector_training_pipeline.export import allocate_model
from analyse.selector_training_pipeline.learning import (
    ALLOCATOR, allocation_audit, fit, groups, matrix, predict_rows,
)
from analyse.selector_training_pipeline.run import QWEN_REGION_FEATURES, resolve
from analyse.sensitivity_selector.select_aqlm_mixed import quote_bash
from analyse.task_feedback_selector.artifacts import checkpoint_signature
from analyse.task_feedback_selector.io import digest, file_digest, read_jsonl, write_json


def prepare_features(rows: list[dict[str, Any]], catalog: Catalog) -> list[str]:
    if not rows:
        raise ValueError("Training table is empty")
    groups(rows, catalog)
    base_bpw = catalog.base_bytes * 8 / catalog.params
    for row in rows:
        features = row["features"]
        if "selector_target_bpw" in row or any(name.startswith("selector_") for name in features):
            raise ValueError("Use native-model features, not cross-model mapped inputs")
        expected = {"base_bpw": base_bpw, "target_bpw": row["target_bpw"],
                    "target_budget_bpw": row["target_bpw"] - base_bpw,
                    "module_delta_bpw": features["module_delta_bytes"] * 8 / catalog.params}
        for name, value in expected.items():
            if not math.isclose(float(features[name]), value, rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError(f"Stale training feature: {name}")
    _, _, names = build_matrix(rows, feature_groups=["budget_cost", "structure", "calibration"])
    names = [name for name in names if name not in QWEN_REGION_FEATURES | CALIB_META_FEATURES]
    matrix(rows, names)
    return names


def profile_text(profile_name: str, plan_path: Path, items: list[dict[str, Any]]) -> str:
    lines = ["#!/usr/bin/env bash", "", f"PROFILE_NAME={quote_bash(profile_name)}", "",
             "# MLP+BCE+ranking; same training and allocation implementation as Llama mlp_rank.",
             "# Source task feedback is development/training data, not an independent test.",
             f"# Plan: {plan_path}", "RUN_SPECS=("]
    for item in items:
        lines.append("  " + quote_bash(f"{item['run_name']}|{item['model']}|auto|none"))
        lines.append(f"  # target_bpw={item['target_bpw']:.4f} estimated_bpw={item['bpw']:.6f} "
                     f"modules={len(item['selected_modules'])} signature={item['signature']}")
    return "\n".join(lines + [")", ""])


def main() -> None:
    parser = argparse.ArgumentParser(description="Train only mlp_rank from an existing native-model label table.")
    parser.add_argument("--reference-plan", required=True, help="Frozen legacy plan containing table and checkpoint paths.")
    parser.add_argument("--output-dir", required=True, help="New training directory; original inputs are never modified.")
    parser.add_argument("--output-profile", required=True)
    parser.add_argument("--output-plan", required=True)
    parser.add_argument("--profile-name", required=True)
    parser.add_argument("--run-prefix", required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads <= 0:
        parser.error("--threads must be positive")
    if any(character in args.profile_name + args.run_prefix for character in "\n\r|;"):
        parser.error("Unsafe profile/run name")
    torch.set_num_threads(args.threads)
    reference_path = Path(resolve(args.reference_plan))
    reference = json.loads(reference_path.read_text())
    table_path, baseline_path = (Path(resolve(reference[key])) for key in ("table", "model_path"))
    baseline = json.loads(baseline_path.read_text())
    if Path(resolve(baseline["table"])) != table_path:
        raise ValueError("Reference model and reference plan use different training tables")
    catalog = Catalog.from_checkpoints(reference["base_dir"], reference["donor_dir"])
    if reference["params"] != catalog.params or reference["sort_by"] != "hybrid":
        raise ValueError("Expected the frozen score/sqrt(cost) plan with matching parameter count")
    rows = read_jsonl(table_path)
    names = prepare_features(rows, catalog)
    targets = sorted({float(row["target_bpw"]) for row in rows})
    old_items = {float(item["target_bpw"]): item for item in reference["selected"]}
    if set(targets) != set(old_items) or len(old_items) != len(reference["selected"]):
        raise ValueError("Training targets and frozen reference allocations must match exactly")
    for item in old_items.values():
        selected = {(int(entry["layer"]), str(entry["module"])) for entry in item["selected_modules"]}
        if len(selected) != len(item["selected_modules"]) or not math.isclose(
                catalog.weight_bytes(selected) * 8 / catalog.params, item["bpw"], rel_tol=0, abs_tol=1e-9):
            raise ValueError("Reference plan no longer matches checkpoint byte costs")
    output, profile_path, plan_path = (Path(resolve(value)) for value in
                                      (args.output_dir, args.output_profile, args.output_plan))
    if (output.exists() or profile_path.exists() or plan_path.exists()
            or profile_path == plan_path or output in (profile_path, plan_path)):
        raise FileExistsError("Use distinct, new output paths; existing artifacts are not overwritten")
    inputs = {"table": str(table_path), "table_sha256": file_digest(table_path),
              "reference_plan": str(reference_path), "reference_plan_sha256": file_digest(reference_path),
              "reference_model": str(baseline_path), "reference_model_sha256": file_digest(baseline_path),
              "checkpoints": {"base": checkpoint_signature(catalog.base_dir),
                              "donor": checkpoint_signature(catalog.donor_dir)},
              "feature_names": names, "excluded_features": sorted(QWEN_REGION_FEATURES | CALIB_META_FEATURES),
              "training": {"epochs": 1000, "lr": 0.01, "weight_decay": 0.001, "seed": 0},
              "implementation": {path.name: file_digest(path) for path in
                                 sorted(Path(__file__).parent.glob("*.py"))},
              "torch_version": torch.__version__, "threads": args.threads}
    print(f"CPU training mlp_rank: rows={len(rows)} features={len(names)} targets={targets}", flush=True)
    model = fit(rows, names, catalog, variant="mlp_rank", epochs=1000, lr=0.05, weight_decay=0.001, seed=0)
    scores = [score for score, _ in predict_rows(rows, model)]
    audit = allocation_audit(rows, scores, catalog)
    items = []
    for target in targets:
        item = allocate_model(rows, model, catalog, target)
        check = next(entry for entry in audit if entry["target_bpw"] == target)
        if check["signature"] != item["signature"]:
            raise ValueError("Exported allocation differs from training audit")
        old = {(int(entry["layer"]), str(entry["module"])) for entry in old_items[target]["selected_modules"]}
        new = {(entry["layer"], entry["module"]) for entry in item["selected_modules"]}
        item.update(variant="mlp_rank", name=f"mlp_rank-target{target:.4f}",
                    run_name=f"{args.run_prefix}-target{target:.4f}",
                    reference_logistic={"bpw": old_items[target]["bpw"], "modules": len(old),
                                        "common_modules": len(old & new), "removed": len(old - new),
                                        "added": len(new - old), "same_bitmap": old == new})
        items.append(item)
        print(f"target={target:.4f} estimated_bpw={item['bpw']:.6f} modules={len(new)} "
              f"training_FN={check['false_negative']} FP={check['false_positive']} "
              f"same_as_logistic={old == new}", flush=True)
    write_json(output / "inputs.json", inputs)
    write_json(output / "selector.json", model)
    write_json(output / "audit.json", {"allocation_audit": audit,
                                       "reference_logistic": [item["reference_logistic"] |
                                                              {"target_bpw": item["target_bpw"]} for item in items]})
    write_json(plan_path, {"policy": ALLOCATOR, "variant": "mlp_rank", "model_path": str(output / "selector.json"),
                           "model_sha256": file_digest(output / "selector.json"), "table": str(table_path),
                           "inputs_sha256": file_digest(output / "inputs.json"), "params": catalog.params,
                           "base_dir": catalog.base_dir, "donor_dir": catalog.donor_dir,
                           "targets": targets, "selected": items})
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    profile_path.write_text(profile_text(args.profile_name, plan_path, items), encoding="utf-8")
    write_json(output / "completed.json", {"inputs_sha256": file_digest(output / "inputs.json"),
                                           "model_sha256": digest(model), "plan_sha256": file_digest(plan_path),
                                           "profile_sha256": file_digest(profile_path)})
    print(f"Wrote {output / 'selector.json'}\nWrote {plan_path}\nWrote {profile_path}\nNo GPU evaluations started.")


if __name__ == "__main__":
    main()
