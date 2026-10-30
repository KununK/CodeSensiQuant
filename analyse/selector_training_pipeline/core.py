from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

from analyse.sensitivity_selector.select_aqlm_baselines import selected_keys_to_replacements
from analyse.sensitivity_selector.select_aqlm_mixed import ALL_LINEAR, Candidate, build_model_spec
from analyse.task_feedback_selector.io import digest

Key = tuple[int, str]


@dataclass
class Catalog:
    base_dir: str
    donor_dir: str
    params: int
    base_bytes: int
    costs: dict[Key, int]
    block_extra: dict[int, int]

    @classmethod
    def from_checkpoints(cls, base_dir: str, donor_dir: str) -> "Catalog":
        from analyse.sensitivity_selector.select_aqlm_mixed import (
            infer_params, local_weight_bytes, safetensors_layer_bytes, safetensors_layer_module_bytes,
        )

        low, high = (safetensors_layer_module_bytes(path) for path in (base_dir, donor_dir))
        low_layers, high_layers = (safetensors_layer_bytes(path) for path in (base_dir, donor_dir))
        if not low or set(low) != set(high) or set(low_layers) != set(high_layers):
            raise ValueError("Base/donor module or layer coverage differs")
        expected = {(layer, module) for layer in low_layers for module in ALL_LINEAR}
        if set(low) != expected or set(low_layers) != set(range(len(low_layers))):
            raise ValueError("Checkpoints must cover every supported layer/module")
        costs = {key: high[key] - low[key] for key in sorted(low)}
        if any(value <= 0 for value in costs.values()):
            raise ValueError("Every module must have a positive upgrade cost")
        extra = {layer: high_layers[layer] - low_layers[layer]
                 - sum(costs[(layer, module)] for module in ALL_LINEAR) for layer in low_layers}
        return cls(base_dir, donor_dir, infer_params(base_dir), local_weight_bytes(base_dir), costs, extra)

    @property
    def depth(self) -> int:
        return len(self.block_extra)

    def weight_bytes(self, selected: set[Key]) -> int:
        if not selected.issubset(self.costs):
            raise ValueError("Unknown selected module")
        total = self.base_bytes + sum(self.costs[key] for key in selected)
        for layer, extra in self.block_extra.items():
            if all((layer, module) in selected for module in ALL_LINEAR):
                total += extra
        return total

    def budgets(self, fractions: list[float]) -> list[dict[str, float]]:
        if (not fractions or len(set(fractions)) != len(fractions)
                or any(not math.isfinite(f) or not 0 < f < 1 for f in fractions)):
            raise ValueError("Training budget fractions must be distinct and between 0 and 1")
        low = self.base_bytes * 8 / self.params
        high = self.weight_bytes(set(self.costs)) * 8 / self.params
        if high <= low:
            raise ValueError("Donor must have a larger full-layer storage cost than base")
        return [{"fraction": f, "target_bpw": low + f * (high - low)} for f in sorted(fractions)]

    def allocate(self, order: list[Key], target_bpw: float) -> set[Key]:
        if len(order) != len(self.costs) or set(order) != set(self.costs):
            raise ValueError("Allocation order must contain every module exactly once")
        if not math.isfinite(target_bpw) or self.params <= 0:
            raise ValueError("Budget must be finite and parameter count positive")
        limit = math.floor(target_bpw * self.params / 8 + 1e-6)
        if limit < self.base_bytes:
            raise ValueError("Budget is smaller than base")
        selected: set[Key] = set()
        for key in order:
            proposed = selected | {key}
            if self.weight_bytes(proposed) <= limit:
                selected = proposed
        return selected

    def allocate_scores(self, scores: dict[Key, float], target_bpw: float) -> set[Key]:
        if set(scores) != set(self.costs):
            raise ValueError("Scores must cover every module exactly once")
        if any(not math.isfinite(score) or not 0 <= score <= 1 for score in scores.values()):
            raise ValueError("Module scores must be finite probabilities")
        if any(cost <= 0 for cost in self.costs.values()):
            raise ValueError("Module upgrade costs must be positive")
        order = sorted(scores, key=lambda key: (
            -scores[key] / math.sqrt(self.costs[key]), -scores[key], key))
        return self.allocate(order, target_bpw)

    def item(self, selected: set[Key]) -> dict[str, Any]:
        replacements = selected_keys_to_replacements(selected)
        candidate = Candidate("task-feedback", "task-feedback-oracle", "Measured combination", 0.0,
                              replacements)
        return {
            "signature": digest(sorted(selected)),
            "bpw": self.weight_bytes(selected) * 8 / self.params,
            "checkpoint_bytes_estimate": self.weight_bytes(selected),
            "selected_modules": [{"layer": layer, "module": module} for layer, module in sorted(selected)],
            "replacements": [{"layers": list(r.layers), "modules": list(r.modules)} for r in replacements],
            "model": build_model_spec(candidate, self.base_dir, self.donor_dir, self.base_dir),
        }


def score_key(item: dict[str, Any]) -> tuple[float, float, float]:
    feedback = item["feedback"]
    # Same task-count-weighted objective as the Qwen 4data results.
    worst = min(value["pass_at_1"] for value in feedback["datasets"].values())
    return float(feedback["passed"]), float(worst), -float(item["bpw"])


def layer_feedback(baseline: dict[str, Any], interventions: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for layer, feedback in sorted(interventions.items()):
        datasets = {}
        for name, base in baseline["datasets"].items():
            candidate = feedback["datasets"][name]
            if set(base["outcomes"]) != set(candidate["outcomes"]):
                raise ValueError(f"Task sets differ for layer {layer}, dataset {name}")
            lost = [key for key in base["outcomes"] if base["outcomes"][key] and not candidate["outcomes"][key]]
            gained = [key for key in base["outcomes"] if not base["outcomes"][key] and candidate["outcomes"][key]]
            datasets[name] = {"passed": candidate["passed"], "pass_at_1": candidate["pass_at_1"],
                              "lost_ids": lost, "gained_ids": gained,
                              "net_damage": len(lost) - len(gained)}
        rows.append({"layer": layer, "damage": baseline["passed"] - feedback["passed"],
                     "datasets": datasets})
    return sorted(rows, key=lambda row: (-row["damage"], row["layer"]))


def propose(
    catalog: Catalog, ranking: list[dict[str, Any]], calibration: dict[Key, dict[str, float]],
    history: list[dict[str, Any]], *, target_bpw: float, trial: int, seed: int,
) -> dict[str, Any]:
    ordered_layers = [row["layer"] for row in ranking]
    if set(ordered_layers) != set(catalog.block_extra):
        raise ValueError("Layer feedback does not cover the model")
    layer_rank = {layer: index for index, layer in enumerate(ordered_layers)}
    damage = {row["layer"]: row["damage"] for row in ranking}
    keys = sorted(catalog.costs)
    drift_order = sorted(keys, key=lambda key: (-calibration[key]["calib_delta_rel_mse"], key))
    drift_rank = {key: index for index, key in enumerate(drift_order)}
    default = sorted(keys, key=lambda key: (layer_rank[key[0]], ALL_LINEAR.index(key[1])))
    if trial == 0:
        order, family = default, "layer-feedback"
    elif trial == 1:
        layers = sorted(ordered_layers, key=lambda layer: (
            -damage[layer] / sum(catalog.costs[(layer, module)] for module in ALL_LINEAR), layer))
        order, family = [(layer, module) for layer in layers for module in ALL_LINEAR], "layer-damage-per-byte"
    elif trial == 2:
        order = sorted(keys, key=lambda key: (layer_rank[key[0]] / catalog.depth
                                              + 0.25 * drift_rank[key] / len(keys), key))
        family = "layer-feedback-plus-drift"
    elif trial in (3, 4, 5):
        groups = {
            3: {"mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"},
            4: {module for module in ALL_LINEAR if module.startswith("self_attn.")},
            5: {"mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "self_attn.v_proj"},
        }
        order = sorted(keys, key=lambda key: (key[1] not in groups[trial], layer_rank[key[0]], key))
        family = f"module-group-{trial}"
    elif trial in (6, 7):
        center = ordered_layers[min(trial - 6, len(ordered_layers) - 1)]
        order = sorted(keys, key=lambda key: (abs(key[0] - center), layer_rank[key[0]], key))
        family = "feedback-centered-window"
    else:
        if not history:
            raise ValueError("Local search requires measured candidates")
        parent = max(history, key=score_key)
        selected = {(item["layer"], item["module"]) for item in parent["selected_modules"]}
        rng = random.Random(f"oracle:{seed}:{target_bpw:.12f}:{trial}")
        incoming, outgoing = sorted(set(keys) - selected), sorted(selected)
        rng.shuffle(incoming)
        rng.shuffle(outgoing)
        if trial % 2 == 0:
            remove_layers = {key[0] for key in outgoing[:1]}
            add_layers = {key[0] for key in incoming[:1]}
            keep = selected - {key for key in selected if key[0] in remove_layers}
            add = {key for key in keys if key[0] in add_layers} - keep
        else:
            count = max(1, min(len(outgoing), len(incoming), catalog.depth // 4))
            keep, add = selected - set(outgoing[:count]), set(incoming[:count])
        remainder = [key for key in default if key not in keep | add]
        rng.shuffle(remainder)
        order = sorted(keep) + sorted(add) + remainder
        family = "measured-best-local-search"
    selected = catalog.allocate(order, target_bpw)
    return {**catalog.item(selected), "target_bpw": target_bpw, "trial": trial,
            "name": f"trial-{trial:03d}", "family": family}
