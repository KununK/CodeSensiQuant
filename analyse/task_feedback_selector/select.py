from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path

from analyse.task_feedback_selector.artifacts import allocation_for, check_frozen_model, export_item, load_inputs
from analyse.task_feedback_selector.io import write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a frozen task-feedback selector as a 4data profile.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--profile-name", required=True)
    parser.add_argument("--run-prefix", required=True)
    parser.add_argument("--output-profile", required=True)
    parser.add_argument("--output-plan", required=True)
    args = parser.parse_args()
    model = json.loads(Path(args.model).read_text())
    source = model["inputs"]
    inputs = load_inputs(table=source["table"], adapter_model=source["adapter_model"],
                         causal_scores=source["causal_scores"], base_dir=source["base"]["path"],
                         donor_dir=source["donor"]["path"], target_bpw=model["target_bpw"])
    check_frozen_model(model, inputs)
    allocation = allocation_for(inputs, model["weights"])
    if allocation["signature"] != model["allocation"]["signature"]:
        raise ValueError("Frozen weights do not reproduce the trained allocation")
    item = export_item(allocation, base_dir=source["base"]["path"], donor_dir=source["donor"]["path"])
    plan = {"policy": model["kind"], "model_path": args.model, "targets": [model["target_bpw"]],
            "task_labels_source": model["task_labels_source"], "formal_test_results_used": False,
            "params": inputs["params"], "selected": [item]}
    write_json(args.output_plan, plan)
    run = f"{args.run_prefix}-target{model['target_bpw']:.4f}"
    run_spec = f"{run}|{item['model']}|auto|none"
    output = Path(args.output_profile)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join([
        "#!/usr/bin/env bash", "", f"PROFILE_NAME={shlex.quote(args.profile_name)}", "",
        "# Frozen MBPP full-train task feedback selector; no formal 4data labels used.",
        f"# Plan: {args.output_plan}", "RUN_SPECS=(",
        f"  {shlex.quote(run_spec)}",
        f"  # selected_bpw={item['bpw']:.7f} modules={len(item['selected_modules'])}", ")", "",
    ]), encoding="utf-8")
    print(f"Wrote {output}; target={model['target_bpw']:.7f} bpw={item['bpw']:.7f} "
          f"modules={len(item['selected_modules'])}")


if __name__ == "__main__":
    main()
