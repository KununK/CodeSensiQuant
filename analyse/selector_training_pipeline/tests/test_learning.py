from __future__ import annotations

import copy
import json
import math
import tempfile
import unittest
from pathlib import Path

import torch

from analyse.selector_training_pipeline.core import Catalog
from analyse.selector_training_pipeline.export import allocate_model, target_label
from analyse.selector_training_pipeline.learning import (
    ALLOCATOR, VARIANTS, allocation_audit, fit, groups, matrix, model_logits, predict_rows,
    rank_loss, train_variants,
)
from analyse.sensitivity_selector.select_aqlm_mixed import ALL_LINEAR


def fixture():
    cat = Catalog("base", "donor", 8000, 1000,
                  {(layer, module): (i + 1) * 10 for layer in range(2) for i, module in enumerate(ALL_LINEAR)},
                  {0: 3, 1: 3})
    rows = []
    for budget in (1.15, 1.30):
        chosen = cat.allocate(list(cat.costs), budget)
        for i, (key, cost) in enumerate(cat.costs.items()):
            rows.append({"target_bpw": budget, "layer": key[0], "module": key[1], "selected": key in chosen,
                         "features": {"target_bpw": budget, "module_delta_bytes": cost,
                                      "module_delta_bpw": cost * 8 / cat.params, "module_param_count": 100,
                                      "calib_input_rms": float(i), "layer_norm_pos": float(key[0])}})
    return cat, rows, ["calib_input_rms", "target_bpw", "module_delta_bpw", "layer_norm_pos"]


class LearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_exact_historical_targets_are_not_renamed_as_rounded_budgets(self):
        for target in (3.517932168774193, 3.9588159578640894):
            self.assertEqual(target_label(target, 2, True), repr(target))
            self.assertEqual(float(target_label(target, 2, True)), target)
        self.assertEqual(target_label(3.1, 2, True), "3.10")
        self.assertEqual(target_label(3.75, 2, True), "3.75")
        self.assertEqual(target_label(4.0, 2, True), "4.00")
        self.assertEqual(target_label(3.517932168774193, 4), "3.5179")

    def test_scores_deterministic_for_ties_and_permuted_input(self):
        cat, _, _ = fixture()
        scores = dict.fromkeys(cat.costs, 0.5)
        self.assertEqual(cat.allocate_scores(scores, 1.15),
                         cat.allocate_scores(dict(reversed(list(scores.items()))), 1.15))
        expected = sorted(scores, key=lambda key: (-0.5 / math.sqrt(cat.costs[key]), -0.5, key))
        self.assertEqual(cat.allocate_scores(scores, 1.15), cat.allocate(expected, 1.15))
        for value in (float("nan"), -0.1, 1.1):
            with self.assertRaises(ValueError):
                cat.allocate_scores({**scores, next(iter(scores)): value}, 1.15)
        with self.assertRaises(ValueError):
            cat.allocate_scores({}, 1.15)
        with self.assertRaises(ValueError):
            cat.allocate_scores(scores, float("inf"))

    def test_score_allocator_counts_norm_bytes_at_final_module(self):
        cat = Catalog("base", "donor", 8000, 1000,
                      {(0, module): 10 for module in ALL_LINEAR}, {0: 5})
        self.assertEqual(len(cat.allocate_scores(dict.fromkeys(cat.costs, 0.5), 1.070)), 6)
        self.assertEqual(len(cat.allocate_scores(dict.fromkeys(cat.costs, 0.5), 1.075)), 7)

    def test_budget_boundary_uses_same_rule_as_search(self):
        cat = Catalog("base", "donor", 8000, 1000,
                      {(0, module): 10 for module in ALL_LINEAR}, {0: 0})
        target = math.nextafter(1.070, 0)
        self.assertEqual(len(cat.allocate_scores(dict.fromkeys(cat.costs, 1.0), target)), 7)
        with self.assertRaises(ValueError):
            cat.allocate_scores(dict.fromkeys(cat.costs, 1.0), 0.5)

    def test_pairwise_loss_uses_cost_and_has_correct_gradient(self):
        y = torch.tensor([1., 0.])
        costs = torch.tensor([16., 1.])
        logits = torch.logit(torch.tensor([.8, .6])).requires_grad_()
        targets = [(3., [0, 1])]
        loss = rank_loss(logits, y, costs, targets)
        unweighted = rank_loss(logits, y, torch.ones(2), targets)
        self.assertGreater(loss.item(), unweighted.item())
        loss.backward()
        self.assertLess(logits.grad[0].item(), 0)
        self.assertGreater(logits.grad[1].item(), 0)
        torch.testing.assert_close(loss, rank_loss(logits.detach(), y, costs * 12345, targets))
        extreme = torch.tensor([-1000., 1000.], requires_grad=True)
        stable = rank_loss(extreme, y, costs, targets)
        self.assertTrue(torch.isfinite(stable))
        stable.backward()
        self.assertTrue(torch.isfinite(extreme.grad).all())

    def test_missing_cost_labels_and_duplicate_rows_rejected(self):
        cat, rows, names = fixture()
        with self.assertRaises(ValueError):
            groups(rows[1:], cat)
        with self.assertRaises(ValueError):
            groups(rows + [rows[0]], cat)
        bad = copy.deepcopy(rows)
        bad[0]["features"]["module_delta_bytes"] = 1
        with self.assertRaises(ValueError):
            groups(bad, cat)
        bad[0]["selected"] = "false"
        with self.assertRaises(ValueError):
            groups(bad, cat)
        bad = copy.deepcopy(rows)
        del bad[0]["features"]["calib_input_rms"]
        with self.assertRaises(ValueError):
            matrix(bad, names)

    def test_both_new_models_roundtrip_and_export_same_bitmap_as_audit(self):
        cat, rows, names = fixture()
        for variant in VARIANTS[1:]:
            kwargs = dict(variant=variant, epochs=50, lr=.05, weight_decay=.001, seed=0)
            model = fit(rows, names, cat, **kwargs)
            self.assertEqual(model, fit(rows, names, cat, **kwargs))
            restored = json.loads(json.dumps(model, allow_nan=False))
            self.assertEqual(predict_rows(rows, model), predict_rows(rows, restored))
            scores = [score for score, _ in predict_rows(rows, restored)]
            audit = allocation_audit(rows, scores, cat)
            for item in audit:
                exported = allocate_model(rows, restored, cat, item["target_bpw"])
                self.assertEqual(exported["signature"], item["signature"])
                self.assertEqual(len(exported["selected_modules"]), item["selected_modules"])
                self.assertLessEqual(exported["bpw"], item["target_bpw"] + 1e-9)
                self.assertEqual(exported["bpw"], item["bpw"])
                # Inference never consults membership or task-performance fields.
                unlabeled = copy.deepcopy(rows)
                for row in unlabeled:
                    row.pop("selected")
                self.assertEqual(exported, allocate_model(unlabeled, restored, cat, item["target_bpw"]))

    def test_frozen_logistic_scorer_is_identical_and_baseline_is_not_mutated(self):
        from analyse.learnable_selector.select_aqlm_learnable import score_rows

        cat, rows, names = fixture()
        baseline = {"kind": "learnable_selector_logreg_v1", "feature_names": names,
                    "state": {"mean": [0.] * len(names), "std": [1.] * len(names),
                              "weight": [.2, .3, -.01, .1], "bias": .01}}
        self.assertEqual(score_rows(rows, baseline), predict_rows(rows, baseline))
        frozen = copy.deepcopy(baseline)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            result = train_variants(rows, cat, baseline, output, epochs=5, lr=.05, weight_decay=.001, seed=0)
            self.assertEqual(result["allocator"], ALLOCATOR)
            self.assertEqual(list(result["variants"]), list(VARIANTS))
            self.assertEqual(baseline, frozen)
            self.assertEqual(json.loads((output / "logreg_bce/selector.json").read_text()), frozen)
            self.assertTrue((output / "report.md").is_file())
            for item in result["variants"].values():
                self.assertEqual(len(item["leave_one_budget"]), 2)


if __name__ == "__main__":
    unittest.main()
