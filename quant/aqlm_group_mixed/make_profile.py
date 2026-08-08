from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create an eval profile for mixed-aqlm-group plans."
    )
    parser.add_argument("--base-dir", required=True, help="AQLM base HF checkpoint.")
    parser.add_argument("--donor-dir", required=True, help="AQLM donor HF checkpoint.")
    parser.add_argument("--tokenizer-dir", default="", help="Tokenizer path. Defaults to base-dir.")
    parser.add_argument("--profile-name", required=True)
    parser.add_argument("--run-prefix", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--plan", action="append", required=True, help="Plan JSON. Can be repeated.")
    return parser.parse_args()


def plan_label(path: Path) -> str:
    try:
        with path.open("r", encoding="utf-8") as f:
            plan = json.load(f)
        strategy = plan.get("strategy")
        scope = plan.get("selection_scope")
        selected = plan.get("selected_num_groups")
        group_size = plan.get("group_size")
        if strategy and selected and group_size:
            if scope and scope != "global":
                strategy = f"{scope}-{strategy}"
            return f"{strategy}-g{group_size}-n{selected}"
    except Exception:
        pass
    return path.stem.replace("_", "-")


def main() -> None:
    args = parse_args()
    tokenizer = args.tokenizer_dir or args.base_dir
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "#!/usr/bin/env bash",
        "",
        f'PROFILE_NAME="{args.profile_name}"',
        "",
        "# Format:",
        "#   run_name|model|dtype|quantization",
        "RUN_SPECS=(",
    ]
    for plan_text in args.plan:
        plan = Path(plan_text)
        label = plan_label(plan)
        model = (
            "mixed-aqlm-group:"
            f"base={args.base_dir};"
            f"donor={args.donor_dir};"
            f"plan={plan};"
            f"tokenizer={tokenizer}"
        )
        lines.append(f'  "{args.run_prefix}-{label}|{model}|auto|none"')
    lines.append(")")
    lines.append("")
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote mixed-aqlm-group profile: {output}")


if __name__ == "__main__":
    main()
