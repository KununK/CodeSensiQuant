from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build code-sensitive probe labels from eval results. The default mode "
            "constructs hard labels for prompts that a reference model can solve: "
            "positive means a low-bit model fails and an optional higher-bit model recovers; "
            "negative means the low-bit model also passes."
        )
    )
    parser.add_argument(
        "--result",
        action="append",
        metavar="NAME:DATASET:OUTPUT_DIR",
        help=(
            "Named eval output directory containing results.jsonl. Repeat for ref/low/high "
            "models and optional plus datasets."
        ),
    )
    parser.add_argument(
        "--map-dataset",
        action="append",
        default=[],
        metavar="FROM=TO",
        help=(
            "Normalize a result dataset name before joining labels, e.g. "
            "humanevalplus=humaneval. Only overlapping task_ids are used."
        ),
    )
    parser.add_argument(
        "--reference",
        action="append",
        default=[],
        help="Named result that must pass for a row to be labelable. Repeat for stricter labels.",
    )
    parser.add_argument(
        "--low",
        action="append",
        default=[],
        help="Named low-bit result. Positive if any low result fails; negative if all low results pass.",
    )
    parser.add_argument(
        "--high",
        action="append",
        default=[],
        help="Named higher-bit result that must pass for positive recoverable labels.",
    )
    parser.add_argument(
        "--mode",
        choices=("quant_degradation", "recoverable_degradation"),
        default="recoverable_degradation",
        help=(
            "quant_degradation: ref passes and low fails. "
            "recoverable_degradation: ref passes, low fails, and high passes."
        ),
    )
    parser.add_argument("--label-name", default="", help="Optional label namespace stored in JSONL.")
    parser.add_argument("--output", required=True, help="Output JSONL labels.")
    parser.add_argument("--overwrite", action="store_true")

    # Backward-compatible shortcut kept for old one-off commands.
    parser.add_argument(
        "--dataset-result",
        action="append",
        metavar="DATASET:BASE_DIR:DONOR_DIR",
        help=argparse.SUPPRESS,
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def read_results(output_dir: str | Path) -> dict[str, dict[str, Any]]:
    path = Path(output_dir) / "results.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Missing results file: {path}")
    rows = read_jsonl(path)
    return {str(row["task_id"]): row for row in rows if row.get("task_id") is not None}


def parse_result(value: str) -> tuple[str, str, str]:
    parts = value.split(":", 2)
    if len(parts) != 3 or not all(parts):
        raise ValueError(f"--result must be NAME:DATASET:OUTPUT_DIR; got {value!r}")
    return parts[0], parts[1], parts[2]


def parse_dataset_result(value: str) -> tuple[str, str, str]:
    parts = value.split(":", 2)
    if len(parts) != 3 or not all(parts):
        raise ValueError(f"--dataset-result must be DATASET:BASE_DIR:DONOR_DIR; got {value!r}")
    return parts[0], parts[1], parts[2]


def parse_dataset_map(values: list[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"--map-dataset must be FROM=TO; got {value!r}")
        src, dst = value.split("=", 1)
        if not src or not dst:
            raise ValueError(f"--map-dataset must be FROM=TO; got {value!r}")
        mapping[src] = dst
    return mapping


def require_names(result_names: set[str], names: list[str], field: str) -> None:
    missing = sorted(set(names) - result_names)
    if missing:
        raise ValueError(f"{field} names are not present in --result: {missing}")


def passed(outcomes: dict[str, dict[str, Any]], name: str) -> bool | None:
    row = outcomes.get(name)
    if row is None:
        return None
    return bool(row.get("passed"))


def statuses(outcomes: dict[str, dict[str, Any]], names: list[str]) -> dict[str, Any]:
    return {
        name: {
            "passed": bool(outcomes[name].get("passed")),
            "status": outcomes[name].get("status"),
        }
        for name in names
        if name in outcomes
    }


def build_labels(
    *,
    results: list[tuple[str, str, str]],
    dataset_map: dict[str, str],
    references: list[str],
    lows: list[str],
    highs: list[str],
    mode: str,
    label_name: str,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    by_key: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    result_names = {name for name, _, _ in results}
    require_names(result_names, references, "--reference")
    require_names(result_names, lows, "--low")
    require_names(result_names, highs, "--high")
    if not references:
        raise ValueError("At least one --reference is required")
    if not lows:
        raise ValueError("At least one --low is required")
    if mode == "recoverable_degradation" and not highs:
        raise ValueError("--mode recoverable_degradation requires at least one --high")

    for name, dataset, output_dir in results:
        normalized_dataset = dataset_map.get(dataset, dataset)
        for task_id, row in read_results(output_dir).items():
            by_key.setdefault((normalized_dataset, task_id), {})[name] = row

    rows: list[dict[str, Any]] = []
    skipped: Counter[str] = Counter()
    all_required = references + lows + highs
    for (dataset, task_id), outcomes in sorted(by_key.items()):
        missing = [name for name in all_required if name not in outcomes]
        if missing:
            skipped["missing_required"] += 1
            continue
        if not all(passed(outcomes, name) for name in references):
            skipped["reference_failed"] += 1
            continue

        low_passes = [passed(outcomes, name) for name in lows]
        high_passes = [passed(outcomes, name) for name in highs]
        if any(item is None for item in low_passes + high_passes):
            skipped["missing_required"] += 1
            continue

        if mode == "recoverable_degradation":
            is_positive = any(item is False for item in low_passes) and all(high_passes)
        else:
            is_positive = any(item is False for item in low_passes)
        is_negative = all(low_passes)

        if not is_positive and not is_negative:
            skipped["ambiguous"] += 1
            continue

        rows.append(
            {
                "dataset": dataset,
                "task_id": task_id,
                "label": int(is_positive),
                "label_name": label_name or mode,
                "mode": mode,
                "reference": statuses(outcomes, references),
                "low": statuses(outcomes, lows),
                "high": statuses(outcomes, highs),
            }
        )
    return rows, skipped


def legacy_results(args: argparse.Namespace) -> tuple[list[tuple[str, str, str]], list[str], list[str], list[str]]:
    if not args.dataset_result:
        return [], [], [], []
    results: list[tuple[str, str, str]] = []
    for spec in args.dataset_result:
        dataset, base_dir, donor_dir = parse_dataset_result(spec)
        results.append(("low", dataset, base_dir))
        results.append(("high", dataset, donor_dir))
    return results, ["high"], ["low"], ["high"]


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists; pass --overwrite: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    if args.result:
        results = [parse_result(value) for value in args.result]
        references = args.reference
        lows = args.low
        highs = args.high
    else:
        results, references, lows, highs = legacy_results(args)
        if not results:
            raise ValueError("Pass --result or legacy --dataset-result inputs")

    labels, skipped = build_labels(
        results=results,
        dataset_map=parse_dataset_map(args.map_dataset),
        references=references,
        lows=lows,
        highs=highs,
        mode=args.mode,
        label_name=args.label_name,
    )

    with output.open("w", encoding="utf-8") as f:
        for row in labels:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    positives = sum(row["label"] for row in labels)
    negatives = len(labels) - positives
    print(
        f"Wrote labels: {output} rows={len(labels)} positives={positives} "
        f"negatives={negatives} skipped={dict(skipped)}"
    )


if __name__ == "__main__":
    main()
