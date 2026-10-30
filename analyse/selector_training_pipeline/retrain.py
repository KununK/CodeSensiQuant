from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from analyse.selector_training_pipeline.core import Catalog
from analyse.selector_training_pipeline.learning import train_variants
from analyse.selector_training_pipeline.run import feature_map, resolve, run_lock, training_rows
from analyse.task_feedback_selector.artifacts import checkpoint_signature
from analyse.task_feedback_selector.io import digest, file_digest, read_jsonl, write_json


def load_completed(source: Path) -> tuple[dict[str, Any], Catalog, list[dict[str, Any]], dict[str, Any]]:
    context = json.loads((source / "context.json").read_text())
    completed = json.loads((source / "completed.json").read_text())
    if completed["fingerprint"] != digest(context):
        raise ValueError("Completed source context fingerprint does not match")
    if completed["selector_sha256"] != file_digest(source / "selector.json"):
        raise ValueError("Completed source selector was modified")
    cfg = context["config"]
    for field in ("base_dir", "donor_dir"):
        if checkpoint_signature(cfg[field]) != context["checkpoints"][field]:
            raise ValueError(f"Checkpoint changed since feedback collection: {field}")
    catalog = Catalog.from_checkpoints(cfg["base_dir"], cfg["donor_dir"])
    data = json.loads((source / "calibration_features.json").read_text())
    calibration_context = json.loads((source / "calibration_context.json").read_text())
    if calibration_context != {"pipeline": completed["fingerprint"], "sha256": digest(data)}:
        raise ValueError("Calibration cache/context changed")
    calibration = feature_map(data, cfg, catalog)
    oracle = json.loads((source / "oracle_labels.json").read_text())
    search = json.loads((source / "search.json").read_text())
    # Verify labels against the saved measured candidate, rather than trusting a stale table.
    for winner in oracle["selected"]:
        candidates = [candidate for entry in search["budgets"] for candidate in entry["candidates"]
                      if entry["target_bpw"] == winner["target_bpw"]
                      and candidate["signature"] == winner["signature"]]
        if winner.get("trial") == -1:
            if winner["selected_modules"]:
                raise ValueError("Invalid baseline oracle")
        elif not candidates or any(winner[key] != candidates[0][key]
                                   for key in ("selected_modules", "feedback", "bpw")):
            raise ValueError("Oracle label does not match saved measured search feedback")
    rows = read_jsonl(source / "training_table.jsonl")
    if rows != training_rows(cfg, catalog, oracle, calibration):
        raise ValueError("Training table differs from saved oracle/calibration inputs")
    baseline = json.loads((source / "selector.json").read_text())
    if baseline["training_pipeline"]["fingerprint"] != completed["fingerprint"]:
        raise ValueError("Baseline selector belongs to another pipeline run")
    return cfg, catalog, rows, baseline


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU-only fixed three-way retraining from completed task feedback.")
    parser.add_argument("--source-run", required=True)
    parser.add_argument("--output-dir", required=True, help="New directory; never overwrite the source run.")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads <= 0:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    source, output = Path(resolve(args.source_run)), Path(resolve(args.output_dir))
    if output == source or output in source.parents or source in output.parents:
        parser.error("Use a separate output directory, not the source or its parent/child")
    cfg, catalog, rows, baseline = load_completed(source)
    with run_lock(output):
        if any(path.name != "pipeline.lock" for path in output.iterdir()):
            raise FileExistsError(f"Refuse to overwrite existing output: {output}")
        temporary = output / "training_table.jsonl.tmp"
        with temporary.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, allow_nan=False) + "\n")
        temporary.replace(output / "training_table.jsonl")
        inputs = {"source_run": str(source), "source_completed": json.loads((source / "completed.json").read_text()),
                  "source_artifacts": {name: file_digest(source / name) for name in (
                      "context.json", "selector.json", "training_table.jsonl", "oracle_labels.json",
                      "search.json", "calibration_features.json", "calibration_context.json")},
                  "base_dir": catalog.base_dir, "donor_dir": catalog.donor_dir,
                  "checkpoints": {field: checkpoint_signature(cfg[field]) for field in ("base_dir", "donor_dir")},
                  "training_table_sha256": file_digest(output / "training_table.jsonl"),
                  "training": {key: cfg[key] for key in ("epochs", "lr", "weight_decay", "seed")},
                  "implementation": {path.name: file_digest(path) for path in sorted(Path(__file__).parent.glob("*.py"))},
                  "torch_version": torch.__version__, "threads": args.threads}
        write_json(output / "inputs.json", inputs)
        comparison = train_variants(rows, catalog, baseline, output,
                                    **{key: cfg[key] for key in ("epochs", "lr", "weight_decay", "seed")})
        write_json(output / "completed.json", {"inputs_sha256": file_digest(output / "inputs.json"),
                                               "comparison_sha256": file_digest(output / "comparison.json"),
                                               "models": {name: item["model_sha256"]
                                                          for name, item in comparison["variants"].items()}})
        print(f"CPU comparison complete: {output / 'report.md'}; no GPU evaluations started.", flush=True)


if __name__ == "__main__":
    main()
