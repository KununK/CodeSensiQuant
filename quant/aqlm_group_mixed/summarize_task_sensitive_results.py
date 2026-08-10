from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any


RUN_SPEC_RE = re.compile(r'^\s*"([^"|]+)\|([^"|]+)\|([^"|]+)\|([^"|]+)"')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize task-sensitive AQLM exploration results."
    )
    parser.add_argument("--profile", required=True, help="Eval profile with RUN_SPECS.")
    parser.add_argument(
        "--output-root",
        default="eval/outputs/mbppplus",
        help="Dataset output root containing <run_name>/summary.json.",
    )
    parser.add_argument(
        "--size-csv",
        default="",
        help="Optional model_size_report CSV for BPW columns.",
    )
    parser.add_argument("--output-md", required=True, help="Output markdown table.")
    parser.add_argument("--sort", default="passed", choices=("passed", "bpw", "run_name"))
    return parser.parse_args()


def parse_profile(path: Path) -> list[dict[str, str]]:
    specs: list[dict[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        match = RUN_SPEC_RE.match(line)
        if not match:
            continue
        run_name, model, dtype, quantization = match.groups()
        specs.append(
            {
                "run_name": run_name,
                "model": model,
                "dtype": dtype,
                "quantization": quantization,
            }
        )
    if not specs:
        raise ValueError(f"No RUN_SPECS found in {path}")
    return specs


def parse_model_spec(model: str) -> dict[str, str]:
    if model.startswith("mixed-aqlm-group:"):
        result = {"kind": "mixed-aqlm-group"}
        payload = model.removeprefix("mixed-aqlm-group:")
    elif model.startswith("mixed-aqlm:"):
        result = {"kind": "mixed-aqlm"}
        payload = model.removeprefix("mixed-aqlm:")
    else:
        return {"kind": "plain"}

    for item in payload.split(";"):
        if "=" not in item:
            continue
        key, value = item.split("=", 1)
        result[key] = value
    return result


def load_plan_metadata(path: str) -> dict[str, Any]:
    if not path:
        return {}
    plan_path = Path(path)
    if not plan_path.exists():
        return {"plan_missing": str(path)}
    with plan_path.open("r", encoding="utf-8") as f:
        plan = json.load(f)
    if not isinstance(plan, dict):
        return {}
    return {
        "family": plan.get("family") or plan.get("selection_scope") or "",
        "strategy": plan.get("strategy") or "",
        "selected_num_groups": plan.get("selected_num_groups") or "",
        "notes": plan.get("notes") or "",
    }


def load_size_rows(path: str) -> dict[str, dict[str, str]]:
    if not path:
        return {}
    csv_path = Path(path)
    if not csv_path.exists():
        return {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        return {row["run_name"]: row for row in csv.DictReader(f)}


def load_summary(output_root: Path, run_name: str) -> dict[str, Any]:
    summary_path = output_root / run_name / "summary.json"
    if not summary_path.exists():
        return {"missing": str(summary_path)}
    with summary_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def pct(value: Any) -> str:
    if value is None or value == "":
        return ""
    return f"{float(value) * 100:.2f}"


def number(value: Any, digits: int = 4) -> str:
    if value is None or value == "":
        return ""
    return f"{float(value):.{digits}f}"


def status_counts(summary: dict[str, Any]) -> str:
    counts = summary.get("status_counts")
    if not isinstance(counts, dict):
        return ""
    return ", ".join(f"{key}:{value}" for key, value in sorted(counts.items()))


def make_row(
    spec: dict[str, str],
    output_root: Path,
    size_rows: dict[str, dict[str, str]],
) -> dict[str, Any]:
    model_info = parse_model_spec(spec["model"])
    plan_meta = load_plan_metadata(model_info.get("plan", ""))
    summary = load_summary(output_root, spec["run_name"])
    size = size_rows.get(spec["run_name"], {})
    return {
        "run_name": spec["run_name"],
        "kind": model_info.get("kind", ""),
        "family": plan_meta.get("family", "strong-window" if model_info.get("kind") == "mixed-aqlm" else ""),
        "strategy": plan_meta.get("strategy", ""),
        "selected_groups": plan_meta.get("selected_num_groups", ""),
        "layers": model_info.get("layers", ""),
        "bpw": size.get("checkpoint_effective_bpw") or size.get("runtime_effective_bpw_estimate") or "",
        "loaded_bpw": size.get("runtime_loaded_tensor_storage_bpw") or "",
        "passed": summary.get("passed", ""),
        "evaluated": summary.get("evaluated", ""),
        "pass_at_1": summary.get("pass_at_1", ""),
        "compile_success_rate": summary.get("compile_success_rate", ""),
        "avg_generation_seconds": summary.get("avg_generation_seconds", ""),
        "status_counts": status_counts(summary),
        "missing": summary.get("missing", ""),
    }


def sort_rows(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    if key == "passed":
        return sorted(
            rows,
            key=lambda row: (
                int(row["passed"] or -1),
                float(row["pass_at_1"] or -1),
                -float(row["bpw"] or 999),
            ),
            reverse=True,
        )
    if key == "bpw":
        return sorted(rows, key=lambda row: float(row["bpw"] or 999))
    return sorted(rows, key=lambda row: str(row["run_name"]))


def markdown_table(rows: list[dict[str, Any]]) -> str:
    headers = [
        "Run",
        "Family",
        "Strategy",
        "Groups",
        "Layers",
        "BPW",
        "Loaded BPW",
        "MBPP+",
        "Compile",
        "Gen s",
        "Status",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        mbpp = ""
        if row["passed"] != "" and row["evaluated"] != "":
            mbpp = f"{pct(row['pass_at_1'])} ({row['passed']}/{row['evaluated']})"
        elif row["missing"]:
            mbpp = f"missing: `{row['missing']}`"
        values = [
            f"`{row['run_name']}`",
            str(row["family"]),
            str(row["strategy"]),
            str(row["selected_groups"]),
            str(row["layers"]),
            number(row["bpw"], 4),
            number(row["loaded_bpw"], 4),
            mbpp,
            pct(row["compile_success_rate"]),
            number(row["avg_generation_seconds"], 2),
            str(row["status_counts"]),
        ]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    specs = parse_profile(Path(args.profile))
    size_rows = load_size_rows(args.size_csv)
    rows = [make_row(spec, Path(args.output_root), size_rows) for spec in specs]
    rows = sort_rows(rows, args.sort)

    output = Path(args.output_md)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(markdown_table(rows), encoding="utf-8")
    print(f"Wrote summary: {output}")


if __name__ == "__main__":
    main()
