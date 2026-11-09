from __future__ import annotations

import argparse
import json
import math
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import yaml

from analyse.selector_training_pipeline.core import Catalog, layer_feedback, propose, score_key
from analyse.selector_training_pipeline.feedback import FeedbackRunner, run_command
from analyse.task_feedback_selector.artifacts import checkpoint_signature
from analyse.task_feedback_selector.io import digest, file_digest, write_json

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "selector_training_pipeline.v1"
# Do not carry Qwen's hand-selected layer regions into another model's classifier.
QWEN_REGION_FEATURES = {
    "is_core", "is_core_left", "is_core_mid", "is_core_right", "is_left_edge", "is_right_edge",
}
REQUIRED_CALIBRATION_FEATURES = {
    *(f"calib_{prefix}_{stat}" for prefix in ("input", "base_output", "donor_output")
      for stat in ("abs_mean", "rms", "abs_max", "outlier_frac")),
    "calib_delta_abs_mean", "calib_delta_rms", "calib_delta_mse", "calib_delta_rel_mse",
    "calib_delta_cosine", "calib_base_output_energy", "calib_donor_output_energy",
}


def resolve(path: str) -> str:
    value = Path(path).expanduser()
    return str((value if value.is_absolute() else ROOT / value).resolve())


@contextmanager
def run_lock(work: Path):
    import fcntl

    work.mkdir(parents=True, exist_ok=True)
    with (work / "pipeline.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another pipeline is still running in {work}") from None
        yield


def prepare(config_path: str, *, seed: int | None = None) -> tuple[dict[str, Any], Catalog]:
    from analyse.sensitivity_selector.select_aqlm_mixed import (
        ALL_LINEAR, infer_params, local_weight_bytes, safetensors_layer_bytes, safetensors_layer_module_bytes,
    )

    cfg = json.loads(Path(resolve(config_path)).read_text())
    if cfg.get("schema") != SCHEMA:
        raise ValueError(f"Expected config schema {SCHEMA}")
    cfg["seed"] = int(cfg.get("seed", 0) if seed is None else seed)
    for field in ("base_dir", "donor_dir", "calibration"):
        cfg[field] = resolve(cfg[field])
    if cfg.get("calibration_features"):
        cfg["calibration_features"] = resolve(cfg["calibration_features"])
    if any(";" in cfg[field] or "|" in cfg[field] for field in ("base_dir", "donor_dir")):
        raise ValueError("Checkpoint paths must not contain mixed-spec separators")
    low = json.loads((Path(cfg["base_dir"]) / "config.json").read_text())
    high = json.loads((Path(cfg["donor_dir"]) / "config.json").read_text())
    if low["model_type"] not in ("llama", "qwen2", "mistral"):
        raise ValueError("This version supports dense Llama/Qwen2/Mistral-family AQLM checkpoints")
    for model_cfg, bits in ((low, 8), (high, 16)):
        quant = model_cfg.get("quantization_config", {})
        if (quant.get("quant_method") != "aqlm" or quant.get("nbits_per_codebook") != bits
                or quant.get("num_codebooks") != 1 or quant.get("in_group_size") != 8
                or quant.get("out_group_size") != 1):
            raise ValueError("Expected standard AQLM 1x8 and 1x16 checkpoints with input group size 8")
    for filename in ("tokenizer.json", "tokenizer_config.json"):
        paths = [Path(cfg[field]) / filename for field in ("base_dir", "donor_dir")]
        if any(path.exists() for path in paths):
            if not all(path.is_file() for path in paths) or file_digest(paths[0]) != file_digest(paths[1]):
                raise ValueError(f"Base/donor tokenizers differ: {filename}")
    for field in ("model_type", "hidden_size", "intermediate_size", "num_hidden_layers", "vocab_size",
                  "num_attention_heads", "num_key_value_heads", "tie_word_embeddings"):
        if low.get(field) != high.get(field):
            raise ValueError(f"Checkpoint architecture mismatch: {field}")
    depth = int(low["num_hidden_layers"])
    expected = {(layer, module) for layer in range(depth) for module in ALL_LINEAR}
    low_modules = safetensors_layer_module_bytes(cfg["base_dir"])
    high_modules = safetensors_layer_module_bytes(cfg["donor_dir"])
    low_layers, high_layers = (safetensors_layer_bytes(cfg[field]) for field in ("base_dir", "donor_dir"))
    if set(low_modules) != expected or set(high_modules) != expected:
        raise ValueError("Checkpoints must contain every supported linear module")
    if set(low_layers) != set(range(depth)) or set(high_layers) != set(range(depth)):
        raise ValueError("Checkpoint transformer layers are incomplete")
    costs = {key: high_modules[key] - low_modules[key] for key in sorted(expected)}
    if any(cost <= 0 for cost in costs.values()):
        raise ValueError("Every donor linear module must have a positive byte delta")
    extra = {layer: high_layers[layer] - low_layers[layer]
             - sum(costs[(layer, module)] for module in ALL_LINEAR) for layer in range(depth)}
    catalog = Catalog(cfg["base_dir"], cfg["donor_dir"], infer_params(cfg["base_dir"]),
                      local_weight_bytes(cfg["base_dir"]), costs, extra)
    if len(cfg["training_budget_fractions"]) < 2:
        raise ValueError("Use at least two training budgets for budget-conditional supervision")
    catalog.budgets(cfg["training_budget_fractions"])
    if int(cfg.get("candidates_per_budget", 12)) < 8:
        raise ValueError("At least eight proposals per budget are required to cover the seed families")
    for field in ("feature_samples", "feature_tokens_per_sample", "epochs"):
        if int(cfg[field]) <= 0:
            raise ValueError(f"{field} must be positive")
    if not math.isfinite(float(cfg["lr"])) or float(cfg["lr"]) <= 0:
        raise ValueError("Learning rate must be positive and finite")
    if not math.isfinite(float(cfg["weight_decay"])) or float(cfg["weight_decay"]) < 0:
        raise ValueError("Weight decay must be finite and nonnegative")
    names = set()
    for task in cfg["tasks"]:
        if task["name"] in names or not task["name"].replace("_", "").isalnum():
            raise ValueError("Task names must be distinct filesystem-safe identifiers")
        names.add(task["name"])
        task["runner"], task["config"] = resolve(task["runner"]), resolve(task["config"])
        if not Path(task["runner"]).is_file() or int(task["expected_size"]) <= 0:
            raise ValueError("Invalid task runner or expected task count")
        task["resolved_config"] = yaml.safe_load(Path(task["config"]).read_text())
        if task["resolved_config"]["generation"].get("do_sample", False):
            raise ValueError("Use greedy generation for reproducible intervention comparisons")
    if not names:
        raise ValueError("At least one task suite is required")
    return cfg, catalog


def feature_map(data: dict[str, Any], cfg: dict[str, Any], catalog: Catalog) -> dict[tuple[int, str], dict[str, float]]:
    if data.get("kind") != "module_calibration_features_v1":
        raise ValueError("Unsupported calibration feature format")
    for field, key in (("base", "base_dir"), ("donor", "donor_dir"), ("calibration", "calibration")):
        if resolve(data[field]) != cfg[key]:
            raise ValueError(f"Calibration feature {field} does not match current inputs")
    if (data.get("num_samples_used") != cfg["feature_samples"]
            or data.get("tokens_per_sample") != cfg["feature_tokens_per_sample"]):
        raise ValueError("Calibration sample/token settings differ from the feature cache")
    result = {}
    for item in data["features"]:
        key = (int(item["layer"]), str(item["module"]))
        if key in result:
            raise ValueError("Duplicate calibration module")
        values = item["features"]
        if (not REQUIRED_CALIBRATION_FEATURES.issubset(values)
                or not all(math.isfinite(float(value)) for value in values.values())):
            raise ValueError(f"Missing or non-finite calibration feature: {key}")
        if int(values.get("calib_calls", -1)) != cfg["feature_samples"]:
            raise ValueError(f"Incomplete calibration module statistics: {key}")
        result[key] = values
    if set(result) != set(catalog.costs):
        raise ValueError("Calibration features must cover every layer/module exactly once")
    return result


def identity(cfg: dict[str, Any]) -> dict[str, Any]:
    from importlib.metadata import version

    modules = [ROOT / "analyse" / "selector_training_pipeline", ROOT / "eval" / "utils",
               ROOT / "analyse" / "learnable_selector", ROOT / "analyse" / "calibration_selector",
               ROOT / "analyse" / "sensitivity_selector", ROOT / "analyse" / "task_feedback_selector"]
    return {
        "config": cfg,
        "runtime": {"python": sys.version, **{name: version(name) for name in
                    ("torch", "transformers", "datasets", "aqlm", "safetensors")}},
        "checkpoints": {field: checkpoint_signature(cfg[field]) for field in ("base_dir", "donor_dir")},
        "tokenizers": {field: {p.name: file_digest(p) for p in sorted(Path(cfg[field]).glob("*.json"))}
                       for field in ("base_dir", "donor_dir")},
        "calibration_sha256": file_digest(cfg["calibration"]),
        "provided_feature_sha256": file_digest(cfg["calibration_features"]) if cfg.get("calibration_features") else None,
        "implementation": {str(p.relative_to(ROOT)): file_digest(p)
                           for directory in modules for p in sorted(directory.glob("*.py"))},
    }


def search_oracles(cfg: dict[str, Any], catalog: Catalog, ranking: list[dict[str, Any]],
                   calibration: dict[tuple[int, str], dict[str, float]], baseline_low: dict[str, Any],
                   runner: FeedbackRunner, work: Path, *, trials: int) -> dict[str, Any]:
    budgets = catalog.budgets(cfg["training_budget_fractions"])
    state_path = work / "search.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"budgets": [
        {**budget, "candidates": []} for budget in budgets]}
    for trial in range(trials):
        pending = []
        for entry in state["budgets"]:
            if len(entry["candidates"]) > trial:
                continue
            item = propose(catalog, ranking, calibration, entry["candidates"],
                           target_bpw=entry["target_bpw"], trial=trial, seed=cfg["seed"])
            name = f"combination-{item['signature'][:20]}"
            pending.append((entry, item, name))
        measured = runner.evaluate_many([{"name": name, "model": item["model"]} for _, item, name in pending])
        for entry, item, name in pending:
            item["feedback"] = measured[name]
            item["feedback_directory"] = str(work / "feedback" / name)
            entry["candidates"].append(item)
        write_json(state_path, state)
        print(f"Oracle search round {trial + 1}/{trials} complete", flush=True)
    selected = []
    for entry in state["budgets"]:
        empty = {**catalog.item(set()), "feedback": baseline_low, "name": "1bit-baseline",
                 "family": "baseline", "trial": -1, "target_bpw": entry["target_bpw"]}
        best = max([empty, *entry["candidates"]], key=score_key)
        if best["bpw"] > entry["target_bpw"] + 1e-9:
            raise ValueError("Oracle exceeded its budget")
        selected.append({**best, "expected_wt": best["feedback"]["pass_at_1"] * 100,
                         "training_budget_fraction": entry["fraction"]})
    plan = {"policy": "task_feedback_oracle_pipeline_v1", "base_dir": catalog.base_dir,
            "donor_dir": catalog.donor_dir, "params": catalog.params, "selected": selected}
    write_json(work / "oracle_labels.json", plan)
    return plan


def training_rows(cfg: dict[str, Any], catalog: Catalog, oracle: dict[str, Any],
                  calibration: dict[tuple[int, str], dict[str, float]]) -> list[dict[str, Any]]:
    from analyse.learnable_selector.build_training_table import module_features, selected_keys
    from analyse.learnable_selector.train_learnable_selector import CALIB_META_FEATURES

    model_cfg = json.loads((Path(catalog.base_dir) / "config.json").read_text())
    rows = []
    for item in oracle["selected"]:
        selected = selected_keys(item)
        for (layer, module), cost in sorted(catalog.costs.items()):
            features = module_features(layer, module, catalog.depth, model_cfg)
            for field in QWEN_REGION_FEATURES:
                features.pop(field, None)
            features.update({"target_bpw": item["target_bpw"], "base_bpw": catalog.base_bytes * 8 / catalog.params,
                             "target_budget_bpw": item["target_bpw"] - catalog.base_bytes * 8 / catalog.params,
                             "module_delta_bytes": cost, "module_delta_bpw": cost * 8 / catalog.params,
                             "module_delta_mib": cost / 1024**2})
            features.update({name: value for name, value in calibration[(layer, module)].items()
                             if name not in CALIB_META_FEATURES})
            rows.append({"model": cfg["model_name"], "policy": "task_feedback_oracle_table_v1",
                         "target_bpw": item["target_bpw"], "layer": layer, "module": module,
                         "selected": (layer, module) in selected, "features": features,
                         "source_candidate": item["name"], "expected_wt": item["expected_wt"],
                         "label_source": "membership_in_measured_oracle_combination"})
    return rows


def train_selector(cfg: dict[str, Any], catalog: Catalog, oracle: dict[str, Any],
                   calibration: dict[tuple[int, str], dict[str, float]], work: Path,
                   fingerprint: str) -> dict[str, Any]:
    import torch
    from analyse.learnable_selector.train_learnable_selector import (
        CALIB_META_FEATURES, build_matrix, leave_one_target_metrics, metrics, train_model,
    )

    rows = training_rows(cfg, catalog, oracle, calibration)
    positives = sum(row["selected"] for row in rows)
    if positives == 0 or positives == len(rows):
        raise ValueError("Oracle labels contain only one class; inspect search feedback rather than inventing labels")
    table_path = work / "training_table.jsonl"
    temporary = table_path.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, allow_nan=False) + "\n")
    temporary.replace(table_path)
    torch.manual_seed(cfg["seed"])
    groups = ["budget_cost", "structure", "calibration"]
    x, y, names = build_matrix(rows, feature_groups=groups)
    retained = [i for i, name in enumerate(names) if name not in QWEN_REGION_FEATURES]
    x, names = x[:, retained], [names[i] for i in retained]
    if not torch.isfinite(x).all():
        raise ValueError("Training features are not representable as finite float32 values")
    args = argparse.Namespace(epochs=cfg["epochs"], lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    state, scores = train_model(x, y, args)
    result = {
        "kind": "learnable_selector_logreg_v1", "table": str(table_path), "feature_groups": groups,
        "feature_names": names, "state": state, "train_metrics": metrics(scores, y),
        "leave_one_target_metrics": leave_one_target_metrics(rows, x, y, args),
        "num_rows": len(rows), "num_positive": positives, "seed": cfg["seed"],
        "training_pipeline": {"schema": SCHEMA, "fingerprint": fingerprint, "model": cfg["model_name"],
                              "task_feedback_used": [task["name"] for task in cfg["tasks"]],
                              "training_targets": [item["target_bpw"] for item in oracle["selected"]],
                              "replacement_policy": "partial_linears_else_whole_block",
                              "label_source": "membership_in_measured_oracle_combination",
                              "calibration_file": str(work / "calibration_features.json"),
                              "excluded_features": sorted(QWEN_REGION_FEATURES | CALIB_META_FEATURES),
                              "allocator_for_later_use": "score/sqrt(module_delta_bytes)"},
    }
    write_json(work / "selector.json", result)
    return result


def report(work: Path, preview: dict[str, Any], oracle: dict[str, Any], model: dict[str, Any]) -> None:
    lines = ["# Task Feedback Selector Training", "", f"- Model: {preview['model_name']}",
             "- Feedback: full configured task suites, used for development/training, not held-out evaluation.",
             "- Labels: membership in the best measured combination, not isolated module causal ground truth.",
             "- Search is bounded; its winner is not guaranteed to be globally optimal.",
             "- Model: one global budget-conditional logistic classifier; no LLM weights are trained.",
             "- LayerNorm: partial selections replace linears; all seven select the whole donor block.",
             "- BPW: checkpoint-byte estimate with tensor replacement deltas; not measured CUDA peak.",
             "- Region priors from Qwen and calibration bookkeeping features are excluded.", "",
             "| Training fraction | Target BPW | Oracle BPW | Selected modules | Solved / Total |", "| --- | --- | --- | --- | --- |"]
    for item in oracle["selected"]:
        lines.append(f"| {item['training_budget_fraction']:.2f} | {item['target_bpw']:.6f} | {item['bpw']:.6f} | "
                     f"{len(item['selected_modules'])} | {item['feedback']['passed']}/{item['feedback']['evaluated']} |")
    lines += ["", f"Training rows: {model['num_rows']}; positives: {model['num_positive']}.",
              f"Oracle-label imitation metrics: {json.dumps(model['train_metrics'])}",
              "These classification metrics do not measure downstream pass@1.", "",
              "Final output: `selector.json`. Internal oracle labels and feedback are retained for reproducibility.",
              "Profile generation, checkpoint composition and independent generalization evaluation are separate steps."]
    (work / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end target-model selector training from task feedback.")
    parser.add_argument("--config", default="analyse/selector_training_pipeline/configs/llama3_8b_code.json")
    parser.add_argument("--work-dir", default="")
    parser.add_argument("--gpus", default="", help="Distinct physical GPU IDs. Otherwise inherit CUDA_VISIBLE_DEVICES for one worker.")
    parser.add_argument("--workers-per-gpu", type=int, default=1,
                        help="Maximum concurrent evaluation processes per listed GPU (default: 1).")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plan-only", action="store_true", help="Validate local inputs and print budgets/workload; do not load models or datasets.")
    parser.add_argument("--smoke", action="store_true", help="Check baseline and three layer interventions on a small subset; do not train a selector.")
    parser.add_argument("--smoke-limit", type=int, default=2)
    args = parser.parse_args()
    if args.smoke_limit <= 0:
        parser.error("--smoke-limit must be positive")
    if args.workers_per_gpu <= 0:
        parser.error("--workers-per-gpu must be positive")
    if args.workers_per_gpu > 1 and not args.gpus:
        parser.error("Multiple workers per GPU require explicit --gpus")
    cfg, catalog = prepare(args.config)
    work = Path(resolve(args.work_dir or (cfg["work_dir"] + ("-smoke" if args.smoke else ""))))
    budgets = catalog.budgets(cfg["training_budget_fractions"])
    trials = int(cfg.get("candidates_per_budget", 12))
    preview = {"schema": SCHEMA, "model_name": cfg["model_name"], "layers": catalog.depth,
               "modules": len(catalog.costs), "base_bpw": catalog.base_bytes * 8 / catalog.params,
               "all_donor_blocks_bpw": catalog.weight_bytes(set(catalog.costs)) * 8 / catalog.params,
               "training_budgets": budgets, "layer_interventions": catalog.depth,
               "max_combination_proposals": trials * len(budgets),
               "max_distinct_model_evaluations": 2 + catalog.depth + trials * len(budgets),
               "tasks_per_model": sum(task["expected_size"] for task in cfg["tasks"]),
               "work_dir": str(work), "final_output": str(work / "selector.json"), "smoke": args.smoke}
    if cfg.get("calibration_features"):
        provided = json.loads(Path(cfg["calibration_features"]).read_text())
        feature_map(provided, cfg, catalog)
    provenance = identity(cfg)
    provenance.update(smoke=args.smoke, smoke_limit=args.smoke_limit if args.smoke else None)
    gpus: list[str | None] = args.gpus.split(",") if args.gpus else [None]
    if any(gpu is not None and (not gpu.isdigit() or not gpu) for gpu in gpus) or len(set(gpus)) != len(gpus):
        parser.error("--gpus must list distinct physical GPU IDs")
    # Start one slot on each card before using its second slot.
    gpus = gpus * args.workers_per_gpu
    initial_jobs = (1 if args.smoke else 2) + (min(3, catalog.depth) if args.smoke else catalog.depth)
    preview.update(worker_gpus=gpus, max_parallel_evaluations=len(gpus),
                   workers_per_gpu=args.workers_per_gpu,
                   initial_feedback_scheduling="shared_queue",
                   initial_feedback_jobs=initial_jobs,
                   max_initial_feedback_parallelism=min(len(gpus), initial_jobs),
                   max_baseline_parallelism=min(len(gpus), 1 if args.smoke else 2),
                   max_layer_parallelism=min(len(gpus), 3 if args.smoke else catalog.depth),
                   max_search_round_parallelism=min(len(gpus), len(budgets)))
    if args.plan_only:
        print(json.dumps(preview, indent=2))
        return
    with run_lock(work):
        execute(args, cfg, catalog, provenance, preview, gpus)


def execute(args: argparse.Namespace, cfg: dict[str, Any], catalog: Catalog,
            provenance: dict[str, Any], preview: dict[str, Any], gpus: list[str | None]) -> None:
    work = Path(preview["work_dir"])
    fingerprint = digest(provenance)
    context_path = work / "context.json"
    if context_path.exists():
        if not args.resume:
            raise FileExistsError(f"Existing run: {work}; use --resume or a new work directory")
        if json.loads(context_path.read_text()) != provenance:
            raise ValueError("Run inputs/config/code changed; refuse to mix feedback. Use a new work directory.")
    else:
        if any(path.name != "pipeline.lock" for path in work.iterdir()):
            raise FileExistsError(f"Nonempty directory without pipeline context: {work}")
        write_json(context_path, provenance)
    write_json(work / "preview.json", preview)
    runner = FeedbackRunner(ROOT, work, cfg["tasks"], fingerprint, dtype=cfg["dtype"], seed=cfg["seed"],
                            gpus=gpus, smoke_limit=args.smoke_limit if args.smoke else None)
    layers = sorted({0, catalog.depth // 2, catalog.depth - 1}) if args.smoke else list(range(catalog.depth))
    baseline_jobs = [{"name": "baseline-2bit", "model": catalog.donor_dir}]
    if not args.smoke:
        baseline_jobs.append({"name": "baseline-1bit", "model": catalog.base_dir})
    layer_jobs = [{"name": f"degrade-layer-{layer:03d}",
                   "model": f"mixed-aqlm:base={catalog.donor_dir};donor={catalog.base_dir};layers={layer};tokenizer={catalog.donor_dir}"}
                  for layer in layers]
    # Interventions need baseline results only for ranking, not for generation.
    measured = runner.evaluate_many([*baseline_jobs, *layer_jobs])
    baseline = {job["name"]: measured[job["name"]] for job in baseline_jobs}
    ranking = layer_feedback(baseline["baseline-2bit"], {layer: measured[f"degrade-layer-{layer:03d}"] for layer in layers})
    write_json(work / "layer_feedback.json", {"baseline": baseline, "ranking": ranking})
    if args.smoke:
        print(f"Smoke complete: inspect {work / 'layer_feedback.json'}; no selector trained.", flush=True)
        return
    feature_path = work / "calibration_features.json"
    if feature_path.exists():
        data = json.loads(feature_path.read_text())
    elif cfg.get("calibration_features"):
        data = json.loads(Path(cfg["calibration_features"]).read_text())
        write_json(feature_path, data)
    else:
        temporary = work / "calibration_features.pending.json"
        run_command([sys.executable, "-m", "analyse.calibration_selector.collect_module_features",
                     "--base", catalog.base_dir, "--donor", catalog.donor_dir,
                     "--calibration", cfg["calibration"], "--num-samples", str(cfg["feature_samples"]),
                     "--tokens-per-sample", str(cfg["feature_tokens_per_sample"]), "--dtype", cfg["dtype"],
                     "--device", "cuda:0", "--output", str(temporary), "--overwrite"],
                    work / "calibration.log", root=ROOT, gpu=gpus[0])
        data = json.loads(temporary.read_text())
        feature_map(data, cfg, catalog)
        write_json(feature_path, data)
        temporary.unlink()
    calibration = feature_map(data, cfg, catalog)
    feature_context = {"pipeline": fingerprint, "sha256": digest(data)}
    feature_context_path = work / "calibration_context.json"
    if feature_context_path.exists() and json.loads(feature_context_path.read_text()) != feature_context:
        raise ValueError("Internal calibration cache changed; refuse to reuse old search feedback")
    write_json(feature_context_path, feature_context)
    oracle = search_oracles(cfg, catalog, ranking, calibration, baseline["baseline-1bit"], runner, work,
                           trials=int(cfg.get("candidates_per_budget", 12)))
    model = train_selector(cfg, catalog, oracle, calibration, work, fingerprint)
    report(work, preview, oracle, model)
    from analyse.selector_training_pipeline.learning import train_variants

    train_variants(training_rows(cfg, catalog, oracle, calibration), catalog, model, work / "variants",
                   **{key: cfg[key] for key in ("epochs", "lr", "weight_decay", "seed")})
    write_json(work / "completed.json", {"fingerprint": fingerprint, "selector_sha256": file_digest(work / "selector.json")})
    print(f"Training complete: {work / 'selector.json'}\nReport: {work / 'report.md'}\n"
          f"Three-way allocator audit: {work / 'variants' / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
