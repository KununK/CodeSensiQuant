from __future__ import annotations

import importlib
import sys
from pathlib import Path


def evaluation_helpers():
    # The existing evaluators also support execution as standalone scripts.
    utils = str(Path(__file__).resolve().parents[2] / "eval" / "utils")
    if utils not in sys.path:
        sys.path.insert(0, utils)
    return importlib.import_module("eval.utils.run_mbpp")
