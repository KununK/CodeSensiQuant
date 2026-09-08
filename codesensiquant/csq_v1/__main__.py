from __future__ import annotations

import runpy
import sys


COMMANDS = {
    "quantize": "codesensiquant.csq_v1.quantize",
    "convert-to-hf": "codesensiquant.csq_v1.convert_to_hf",
    "collect-drift": "codesensiquant.csq_v1.collect_drift",
}


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        commands = ", ".join(COMMANDS)
        raise SystemExit(f"Usage: python -m codesensiquant.csq_v1 <command> ...\nCommands: {commands}")
    command = sys.argv.pop(1)
    runpy.run_module(COMMANDS[command], run_name="__main__")


if __name__ == "__main__":
    main()
