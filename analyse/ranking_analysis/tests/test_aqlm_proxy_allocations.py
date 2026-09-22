from __future__ import annotations

import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyse.ranking_analysis.build_aqlm_proxy_allocations import (  # noqa: E402
    load_ppl_scores,
    select_modules,
)


class AqlmProxyAllocationTest(unittest.TestCase):
    def test_select_modules_uses_score_over_sqrt_cost(self) -> None:
        scores = {(0, "a"): 4.0, (0, "b"): 3.0, (0, "c"): 1.0}
        deltas = {(0, "a"): 16, (0, "b"): 4, (0, "c"): 1}
        selected, rows = select_modules(
            scores,
            deltas,
            budget_bytes=5,
            base_total=100,
            params=800,
        )
        self.assertEqual(selected, {(0, "b"), (0, "c")})
        self.assertEqual([row["module"] for row in rows], ["b", "c"])

    def test_ppl_scores_are_broadcast_to_all_modules(self) -> None:
        import json
        import tempfile

        payload = {
            "layer_ranking": [
                {"layer": 0, "sensitivity_nll": 2.0},
                {"layer": 1, "sensitivity_nll": 1.0},
            ]
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ranking.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            scores = load_ppl_scores(path)
        self.assertEqual(len(scores), 14)
        self.assertEqual(scores[(0, "self_attn.q_proj")], 2.0)
        self.assertEqual(scores[(1, "mlp.down_proj")], 1.0)

    def test_legacy_ppl_csv_uses_restore_nll_gain(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ranking.csv"
            path.write_text(
                "layer,delta_ppl_vs_int2,delta_nll_vs_int2\n0,9.0,0.25\n1,8.0,0.10\n",
                encoding="utf-8",
            )
            scores = load_ppl_scores(path)
        self.assertEqual(len(scores), 14)
        self.assertEqual(scores[(0, "self_attn.q_proj")], 0.25)
        self.assertEqual(scores[(1, "mlp.down_proj")], 0.10)


if __name__ == "__main__":
    unittest.main()
