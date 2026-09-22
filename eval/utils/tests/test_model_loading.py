from __future__ import annotations

import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_loading import _is_local_csq_checkpoint, _resolve_model_path  # noqa: E402


class ModelPathResolutionTest(unittest.TestCase):
    def test_long_virtual_spec_is_not_required_to_be_a_valid_filename(self) -> None:
        spec = "mixed-aqlm:" + "x" * 4096

        self.assertEqual(_resolve_model_path(spec), spec)
        self.assertFalse(_is_local_csq_checkpoint(spec))


if __name__ == "__main__":
    unittest.main()
