from __future__ import annotations

import copy
import unittest

import torch

from analyse.selector_llama_adapter.ranker_v2 import (
    build_priority_rows,
    pairwise_metrics,
    ranker_matrix,
    score_matrix,
    train_pairwise_ranker,
)
from analyse.selector_llama_adapter.tests.test_adapter import make_rows


class RankerV2Test(unittest.TestCase):
    def test_priority_levels_follow_nested_targets(self) -> None:
        rows = make_rows()
        for row in rows:
            if row["target_bpw"] == 3.2:
                row["selected"] = row["layer"] >= 3
            else:
                row["selected"] = row["layer"] >= 2
        priority_rows, relevance, targets = build_priority_rows(rows)
        self.assertEqual(targets, [3.2, 3.48])
        by_layer = {}
        for row, level in zip(priority_rows, relevance.tolist(), strict=True):
            by_layer.setdefault(row["layer"], set()).add(level)
        self.assertEqual(by_layer[0], {0.0})
        self.assertEqual(by_layer[1], {0.0})
        self.assertEqual(by_layer[2], {1.0})
        self.assertEqual(by_layer[3], {2.0})

    def test_pairwise_ranker_learns_priority_without_sigmoid(self) -> None:
        rows = make_rows()
        for row in rows:
            row["selected"] = row["layer"] >= (3 if row["target_bpw"] == 3.2 else 2)
        priority_rows, relevance, _ = build_priority_rows(rows)
        x, names = ranker_matrix(
            priority_rows,
            selector_base_bpw=2.5853,
            selector_donor_bpw=3.6699,
        )
        state, scores, _ = train_pairwise_ranker(
            x,
            relevance,
            epochs=300,
            lr=0.03,
            weight_decay=1e-3,
            layer_position_penalty=0.0,
            feature_names=names,
            seed=0,
        )
        self.assertGreater(pairwise_metrics(scores, relevance)["pairwise_accuracy"], 0.95)
        self.assertTrue(torch.allclose(scores, score_matrix(x, state)))
        self.assertGreater(float(scores.max()), 1.0)

    def test_target_placeholder_labels_do_not_affect_ranker_features(self) -> None:
        rows = make_rows()
        changed = copy.deepcopy(rows)
        for row in changed:
            row["selected"] = not row["selected"]
            row["expected_wt"] = 99.0
        x1, names1 = ranker_matrix(
            rows,
            selector_base_bpw=2.5853,
            selector_donor_bpw=3.6699,
        )
        x2, names2 = ranker_matrix(
            changed,
            selector_base_bpw=2.5853,
            selector_donor_bpw=3.6699,
        )
        self.assertEqual(names1, names2)
        self.assertTrue(torch.equal(x1, x2))
        self.assertNotIn("budget_fraction", names1)


if __name__ == "__main__":
    unittest.main()
