from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyse.ranking_analysis.legacy_int2_to_int4.compare_methods_with_code import (  # noqa: E402
    build_comparison,
    write_outputs,
)


class ProxyComparisonTest(unittest.TestCase):
    def test_build_and_write_comparison(self) -> None:
        layers = list(range(4))
        proxy = {
            "schema": "codesensiquant.proxy_sensitivity.v1",
            "calibration": {"num_samples_used": 2},
            "layers": [
                {
                    "layer": layer,
                    "activation_upgrade_gain_per_million_parameters": float(4 - layer),
                    "fisher_upgrade_gain_per_million_parameters": float(layer + 1),
                }
                for layer in layers
            ],
        }
        hessian = {
            "schema": "codesensiquant.hessian_sensitivity.v1",
            "layers": [
                {"layer": layer, "relative_hessian_upgrade_gain": float(4 - layer)}
                for layer in layers
            ],
        }
        code_report = """# report
## Restore: All Layers
| Rank | Layer | BPW | Weighted Total | Delta vs base | a | b | c | d | HumanEval | x | HumanEval+ | y |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0 | 3.6 | 12.50(41/328) | +4.00 | 0 | 0 | 0 | 0 | 13.0 | 0 | 12.0 | 0 |
| 2 | 1 | 3.6 | 11.50(40/328) | +3.00 | 0 | 0 | 0 | 0 | 12.0 | 0 | 11.0 | 0 |
| 3 | 2 | 3.6 | 10.50(39/328) | +2.00 | 0 | 0 | 0 | 0 | 11.0 | 0 | 10.0 | 0 |
| 4 | 3 | 3.6 | 9.50(38/328) | +1.00 | 0 | 0 | 0 | 0 | 10.0 | 0 | 9.0 | 0 |
## Degrade: All Layers
"""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            proxy_path = root / "proxy.json"
            hessian_path = root / "hessian.json"
            code_path = root / "code.md"
            ppl_path = root / "ppl.csv"
            proxy_path.write_text(json.dumps(proxy), encoding="utf-8")
            hessian_path.write_text(json.dumps(hessian), encoding="utf-8")
            code_path.write_text(code_report, encoding="utf-8")
            with ppl_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=["layer", "ppl_rank", "ppl", "delta_ppl_vs_int2"],
                )
                writer.writeheader()
                for layer in layers:
                    writer.writerow(
                        {
                            "layer": layer,
                            "ppl_rank": layer + 1,
                            "ppl": 10.0 + layer,
                            "delta_ppl_vs_int2": float(4 - layer),
                        }
                    )
            args = argparse.Namespace(
                proxy_scores=proxy_path,
                hessian_scores=hessian_path,
                ppl_scores=ppl_path,
                code_report=code_path,
            )
            rows, summary = build_comparison(args)
            write_outputs(root, rows, summary)
            self.assertEqual(len(rows), 4)
            self.assertAlmostEqual(summary["metrics"]["activation"]["spearman_vs_code"], 1.0)
            self.assertAlmostEqual(summary["metrics"]["fisher"]["spearman_vs_code"], -1.0)
            self.assertAlmostEqual(summary["metrics"]["ppl"]["spearman_vs_code"], 1.0)
            self.assertAlmostEqual(summary["metrics"]["task_aware"]["spearman_vs_code"], 1.0)
            self.assertTrue(
                (root / "quantization_sensitivity_method_comparison.md").is_file()
            )


if __name__ == "__main__":
    unittest.main()
