from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from analyse.learnable_selector.select_aqlm_learnable import template_rows
from analyse.selector_training_pipeline.core import Catalog
from analyse.selector_training_pipeline.learning import (
    ALLOCATOR, VARIANTS, catalog_digest, predict_rows, row_key,
)
from analyse.selector_training_pipeline.retrain import load_completed
from analyse.selector_training_pipeline.run import resolve
from analyse.sensitivity_selector.select_aqlm_mixed import quote_bash
from analyse.task_feedback_selector.io import digest, file_digest, write_json


def target_label(target: float, decimals: int, preserve_exact: bool = False) -> str:
    rounded = f"{target:.{decimals}f}"
    return repr(target) if preserve_exact and float(rounded) != target else rounded


def allocate_model(rows: list[dict[str, Any]], model: dict[str, Any], catalog: Catalog,
                   target: float) -> dict[str, Any]:
    templates = template_rows(rows, target)
    keys = [row_key(row) for row in templates]
    if len(keys) != len(set(keys)) or set(keys) != set(catalog.costs):
        raise ValueError("Export templates must cover every module exactly once")
    if any(row["features"]["module_delta_bytes"] != catalog.costs[row_key(row)] for row in templates):
        raise ValueError("Stale module costs in export templates")
    scores = {row_key(row): score for score, row in predict_rows(templates, model)}
    selected = catalog.allocate_scores(scores, target)
    item = catalog.item(selected)
    item.update(target_bpw=target, checkpoint_bytes=item["checkpoint_bytes_estimate"],
                checkpoint_gib=item["checkpoint_bytes_estimate"] / 1024**3)
    for module in item["selected_modules"]:
        key = row_key(module)
        module.update(score=scores[key], delta_bytes=catalog.costs[key])
    return item


def main() -> None:
    parser = argparse.ArgumentParser(description="Export fixed selector variants through the shared training allocator.")
    parser.add_argument("--source-run", required=True, help="Original completed feedback/training run.")
    parser.add_argument("--comparison-dir", required=True, help="CPU retrain output or full pipeline's variants/ directory.")
    parser.add_argument("--variant", action="append", choices=VARIANTS, help="Repeat as needed; default all three.")
    parser.add_argument("--target-bpw", action="append", type=float, required=True)
    parser.add_argument("--target-decimals", type=int, choices=(2, 4), default=4,
                        help="Target precision in run names; does not round scores or allocated BPW.")
    parser.add_argument("--preserve-exact-target-labels", action="store_true",
                        help="Keep full precision for historical targets that would otherwise be rounded in names.")
    parser.add_argument("--profile-name", required=True)
    parser.add_argument("--run-prefix", required=True)
    parser.add_argument("--output-profile", required=True)
    parser.add_argument("--output-plan", required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    source, directory = Path(resolve(args.source_run)), Path(resolve(args.comparison_dir))
    _, catalog, rows, _ = load_completed(source)
    comparison = json.loads((directory / "comparison.json").read_text())
    if (comparison["allocator"] != ALLOCATOR or comparison["training_rows_sha256"] != digest(rows)
            or comparison["catalog_sha256"] != catalog_digest(catalog)):
        raise ValueError("Comparison training inputs/allocator differ from source")
    targets = sorted(set(args.target_bpw))
    labels = {target: target_label(target, args.target_decimals, args.preserve_exact_target_labels) for target in targets}
    if len(set(labels.values())) != len(targets):
        raise ValueError("Targets collide at the requested run-name precision")
    variants = list(dict.fromkeys(args.variant or VARIANTS))
    output_profile, output_plan = Path(resolve(args.output_profile)), Path(resolve(args.output_plan))
    if output_plan == output_profile:
        raise ValueError("Plan and profile need different paths")
    if not args.overwrite and any(path.exists() for path in (output_profile, output_plan)):
        raise FileExistsError("Export exists; use new paths or explicit --overwrite")
    if any(character in args.run_prefix + args.profile_name for character in "\n\r|;"):
        raise ValueError("Unsafe profile/run name")
    oracle = json.loads((source / "oracle_labels.json").read_text())
    selected_items = []
    model_hashes = {}
    for variant in variants:
        path = directory / variant / "selector.json"
        model = json.loads(path.read_text())
        if digest(model) != comparison["variants"][variant]["model_sha256"]:
            raise ValueError(f"Frozen model changed: {variant}")
        model_hashes[variant] = file_digest(path)
        for target in targets:
            item = allocate_model(rows, model, catalog, target)
            label = labels[target]
            item.update(variant=variant, name=f"{variant}-target{label}",
                        run_name=f"{args.run_prefix}-{variant}-target{label}")
            item["matches_measured_oracle"] = [
                {"target_bpw": entry["target_bpw"], "passed": entry["feedback"]["passed"],
                 "evaluated": entry["feedback"]["evaluated"]}
                for entry in oracle["selected"] if entry["signature"] == item["signature"]]
            selected_items.append(item)
            print(f"{variant} target={label} estimated_bpw={item['bpw']:.6f} modules={len(item['selected_modules'])} "
                  f"matches_measured_oracle={bool(item['matches_measured_oracle'])}")
    plan = {"policy": ALLOCATOR, "source_run": str(source), "comparison_dir": str(directory),
            "comparison_sha256": file_digest(directory / "comparison.json"), "models_sha256": model_hashes,
            "params": catalog.params, "base_dir": catalog.base_dir, "donor_dir": catalog.donor_dir,
            "targets": targets, "target_decimals": args.target_decimals,
            "preserve_exact_target_labels": args.preserve_exact_target_labels,
            "variants": variants, "selected": selected_items}
    write_json(output_plan, plan)
    lines = ["#!/usr/bin/env bash", "", f"PROFILE_NAME={quote_bash(args.profile_name)}", "",
             "# Fixed selector variants; shared score/sqrt(cost) allocator.",
             "# All source 4data feedback is development/training data, not an independent test.",
             f"# Plan: {output_plan}", "RUN_SPECS=("]
    for item in selected_items:
        lines.append("  " + quote_bash(f"{item['run_name']}|{item['model']}|auto|none"))
        lines.append(f"  # target_bpw={labels[item['target_bpw']]} "
                     f"estimated_bpw={item['bpw']:.6f} modules={len(item['selected_modules'])} signature={item['signature']}")
    lines += [")", ""]
    output_profile.parent.mkdir(parents=True, exist_ok=True)
    output_profile.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {output_profile}\nWrote {output_plan}; no GPU tasks started.")


if __name__ == "__main__":
    main()
