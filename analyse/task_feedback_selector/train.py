from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

from analyse.task_feedback_selector.artifacts import allocation_for, load_inputs
from analyse.task_feedback_selector.core import (
    FEATURE_NAMES, MODEL_KIND, best_trials, feedback_key, key, propose_weights,
)
from analyse.task_feedback_selector.io import digest, write_json
from analyse.task_feedback_selector.prepare import validate_manifest


def write_report(path: Path, model: dict[str, Any], state: dict[str, Any]) -> None:
    lines = ["# Task Feedback Selector", "",
             "Labels: MBPP full train execution feedback, with evaluation overlaps removed.",
             "Training method: sequential search of a linear module ranker; validation selects a frozen finalist.",
             "No layer/module sweep or target-model 4data results are used.", "",
             f"- Target BPW: {model['target_bpw']:.7f}",
             f"- Selected BPW: {model['allocation']['bpw']:.7f}",
             f"- Modules: {len(model['allocation']['selected_modules'])}",
             f"- Adaptation/validation tasks: {state['settings']['train_size']}/{state['settings']['validation_size']}",
             f"- Winning trial: {model['selected_trial']}", "",
             "| Trial | Train Passed | Train Test Fraction | Validation Passed | BPW | Modules |",
             "| --- | --- | --- | --- | --- | --- |"]
    for trial in state["trials"]:
        if "train" not in trial:
            continue
        val = trial.get("validation", {}).get("passed", "")
        lines.append(f"| {trial['index']} | {trial['train']['passed']} | "
                     f"{trial['train']['test_pass_fraction']:.4f} | {val} | "
                     f"{trial['allocation']['bpw']:.7f} | {len(trial['allocation']['selected_modules'])} |")
    lines.extend(["", "## Learned Weights", "", "| Feature | Weight |", "| --- | --- |"])
    for name, weight in zip(FEATURE_NAMES, model["weights"], strict=True):
        lines.append(f"| {name} | {weight:.6f} |")
    lines.extend(["", "Validation is used for model selection and is not an unbiased final test.",
                  "The final 4data profile must be evaluated after the weights are frozen.", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit a module ranker from small MBPP execution feedback.")
    for name in ("manifest", "table", "adapter-model", "causal-scores", "base-dir", "donor-dir", "work-dir"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--target-bpw", required=True, type=float)
    parser.add_argument("--num-trials", type=int, default=24)
    parser.add_argument("--validation-finalists", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plan-only", action="store_true", help="Inspect features and seed allocations without GPU execution.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.num_trials < 5 or not 1 <= args.validation_finalists <= args.num_trials:
        raise ValueError("Use at least five trials and a positive finalist count no larger than num-trials")
    manifest = json.loads(Path(args.manifest).read_text())
    validate_manifest(manifest)
    inputs = load_inputs(table=args.table, adapter_model=args.adapter_model, causal_scores=args.causal_scores,
                         base_dir=args.base_dir, donor_dir=args.donor_dir, target_bpw=args.target_bpw)
    cfg = copy.deepcopy(manifest["evaluation_config"])
    cfg["model"]["dtype"] = args.dtype
    if cfg["generation"].get("do_sample") or cfg["execution"].get("include_challenge_tests"):
        raise ValueError("First version requires deterministic generation and the standard MBPP tests")
    settings = {"inputs_fingerprint": inputs["fingerprint"], "manifest": manifest["fingerprint"],
                "num_trials": args.num_trials, "validation_finalists": args.validation_finalists,
                "seed": args.seed, "dtype": args.dtype, "device": args.device,
                "evaluation_config": cfg, "train_size": len(manifest["train"]),
                "validation_size": len(manifest["validation"])}
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    state_path = work / "search.json"
    if args.plan_only:
        from analyse.task_feedback_selector.core import seed_weights

        seeds = [{"weights": weights, "allocation": allocation_for(inputs, weights)}
                 for weights in seed_weights()]
        write_json(work / "preview.json", {"settings": settings, "feature_names": list(FEATURE_NAMES),
                                          "seed_candidates": seeds})
        print(f"Wrote {work / 'preview.json'}; no models loaded and no task results used")
        return
    if state_path.exists():
        if not args.resume:
            raise FileExistsError(f"Search exists: {state_path}; use --resume")
        state = json.loads(state_path.read_text())
        if state["settings"] != settings:
            raise ValueError("Resume inputs/settings changed; use a separate work directory")
    else:
        state = {"settings": settings, "trials": []}
        write_json(state_path, state)
    from analyse.task_feedback_selector.evaluate import MixedEvaluator

    evaluator = MixedEvaluator(args.base_dir, args.donor_dir, cfg, args.device)
    def evaluate(partition: str, directory: Path, signature: str, *, baseline: bool = False):
        return evaluator.evaluate(manifest[partition], manifest["few_shots"], directory,
                                  {"search": digest(settings), "partition": partition,
                                   "allocation": signature}, donor_baseline=baseline)
    try:
        for partition in ("train", "validation"):
            if partition not in state.get("donor_baseline", {}):
                feedback = evaluate(partition, work / "baseline2bit" / partition, "donor", baseline=True)
                state.setdefault("donor_baseline", {})[partition] = feedback
                write_json(state_path, state)
        if state["donor_baseline"]["train"]["passed"] == 0:
            raise RuntimeError("2-bit baseline solves no adaptation tasks; inspect its outputs before searching")

        for index in range(args.num_trials):
            if index == len(state["trials"]):
                weights = propose_weights(index, state["trials"], args.seed)
                state["trials"].append({"index": index, "weights": weights,
                                        "allocation": allocation_for(inputs, weights)})
                write_json(state_path, state)
            trial = state["trials"][index]
            if "train" in trial:
                continue
            duplicate = next((old for old in state["trials"][:index]
                              if "train" in old and old["allocation"]["signature"] == trial["allocation"]["signature"]), None)
            if duplicate:
                trial["train"] = duplicate["train"]
                trial["reused_trial"] = duplicate["index"]
            else:
                evaluator.activate({key(row) for row in trial["allocation"]["selected_modules"]})
                trial["train"] = evaluate("train", work / "trials" / f"trial{index:03d}" / "train",
                                          trial["allocation"]["signature"])
            write_json(state_path, state)

        finalists = best_trials(state["trials"], args.validation_finalists)
        # Candidate proposals and finalist selection only inspect adaptation feedback.
        for trial in finalists:
            if "validation" not in trial:
                evaluator.activate({key(row) for row in trial["allocation"]["selected_modules"]})
                trial["validation"] = evaluate("validation", work / "trials" / f"trial{trial['index']:03d}" / "validation",
                                               trial["allocation"]["signature"])
                write_json(state_path, state)
        winner = max(finalists, key=lambda trial: (*feedback_key(trial["validation"]),
                                                   *feedback_key(trial["train"]), -trial["index"]))
        model = {
            "kind": MODEL_KIND, "feature_names": list(FEATURE_NAMES), "weights": winner["weights"],
            "training_method": "execution_feedback_sequential_coefficient_search",
            "task_labels_source": "disjoint_mbpp_full_train", "target_model_task_labels_used": True,
            "formal_test_results_used": False, "manifest_fingerprint": manifest["fingerprint"],
            "inputs_fingerprint": inputs["fingerprint"], "inputs": inputs["identity"],
            "target_bpw": args.target_bpw, "selected_trial": winner["index"],
            "allocation": winner["allocation"], "train_feedback": winner["train"],
            "validation_feedback": winner["validation"], "donor_baseline": state["donor_baseline"],
        }
        write_json(work / "selector.json", model)
        write_report(work / "report.md", model, state)
        print(f"Frozen selector: {work / 'selector.json'}; trial={winner['index']} "
              f"train={winner['train']['passed']}/{len(manifest['train'])} "
              f"validation={winner['validation']['passed']}/{len(manifest['validation'])}", flush=True)
    finally:
        evaluator.activate(set())


if __name__ == "__main__":
    main()
