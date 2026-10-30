from __future__ import annotations

import math
import random
from typing import Any

from analyse.task_feedback_selector.io import digest


MODEL_KIND = "task_feedback_module_ranker_v1"
ROLES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
FEATURE_NAMES = (
    "adapter_priority_rank", "causal_priority_rank", "delta_rel_mse_rank",
    "delta_cosine_distance_rank", "layer_norm_pos", "module_cost_rank",
    *(f"module_role={role}" for role in ROLES),
)


def key(row: dict[str, Any]) -> tuple[int, str]:
    return int(row["layer"]), str(row["module"])


def ranks(values: list[float]) -> list[float]:
    from analyse.causal_calibration_selector.core import percentile_ranks

    return percentile_ranks(values)


def build_features(
    rows: list[dict[str, Any]], adapter_scores: list[float], causal_scores: list[float],
) -> list[list[float]]:
    if not rows or len(rows) != len(adapter_scores) or len(rows) != len(causal_scores):
        raise ValueError("Module rows and scores must have equal non-zero lengths")
    if len({key(row) for row in rows}) != len(rows):
        raise ValueError("Duplicate module rows")
    costs = [float(row["features"]["module_delta_bytes"]) for row in rows]
    if not all(math.isfinite(value) and value > 0 for value in costs):
        raise ValueError("Module cost must be positive and finite")
    columns = [
        ranks([score / math.sqrt(cost) for score, cost in zip(adapter_scores, costs)]),
        ranks([score / cost for score, cost in zip(causal_scores, costs)]),
        ranks([float(row["features"]["calib_delta_rel_mse"]) for row in rows]),
        ranks([1 - float(row["features"]["calib_delta_cosine"]) for row in rows]),
        [float(row["features"]["layer_norm_pos"]) for row in rows],
        ranks(costs),
    ]
    matrix = []
    for index, row in enumerate(rows):
        role = row["module"].rsplit(".", 1)[-1]
        if role not in ROLES:
            raise ValueError(f"Unsupported module role: {role}")
        matrix.append([column[index] for column in columns]
                      + [float(role == candidate) for candidate in ROLES])
    if not all(math.isfinite(value) for row in matrix for value in row):
        raise ValueError("Non-finite module feature")
    return matrix


def priorities(matrix: list[list[float]], weights: list[float]) -> list[float]:
    if len(weights) != len(FEATURE_NAMES) or not all(math.isfinite(w) for w in weights):
        raise ValueError("Invalid ranker weights")
    return [math.fsum(a * b for a, b in zip(row, weights, strict=True)) for row in matrix]


def allocate(
    rows: list[dict[str, Any]], matrix: list[list[float]], weights: list[float],
    *, base_bytes: int, params: int, target_bpw: float,
) -> dict[str, Any]:
    if params <= 0 or base_bytes < 0 or not math.isfinite(target_bpw):
        raise ValueError("Invalid allocation budget")
    budget = int(target_bpw * params / 8) - base_bytes
    costs = [int(row["features"]["module_delta_bytes"]) for row in rows]
    if budget < 0 or budget > sum(costs):
        raise ValueError("Target BPW must be within the base-to-donor interval")
    if len(matrix) != len(rows):
        raise ValueError("Feature matrix and row count differ")
    scores = priorities(matrix, weights)
    # Cost is already a learnable feature and is not divided into scores again.
    order = sorted(range(len(rows)), key=lambda i: (-scores[i], costs[i], key(rows[i])))
    used, selected = 0, []
    for index in order:
        cost = costs[index]
        if cost <= 0 or used + cost > budget:
            continue
        used += cost
        row = rows[index]
        selected.append({"layer": key(row)[0], "module": key(row)[1],
                         "delta_bytes": cost, "score": scores[index]})
    signature = digest(sorted((item["layer"], item["module"]) for item in selected))
    return {"selected_modules": selected, "signature": signature,
            "checkpoint_bytes": base_bytes + used,
            "bpw": (base_bytes + used) * 8 / params, "target_bpw": target_bpw}


def seed_weights() -> list[list[float]]:
    result = []
    for index in (0, 1, 2, 3):
        weight = [0.0] * len(FEATURE_NAMES)
        weight[index] = 1.0
        result.append(weight)
    mixed = [0.0] * len(FEATURE_NAMES)
    mixed[0] = mixed[1] = 0.5
    result.append(mixed)
    return result


def feedback_key(feedback: dict[str, Any]) -> tuple[float, float]:
    return float(feedback["passed"]), float(feedback["test_pass_fraction"])


def best_trials(trials: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    evaluated = [trial for trial in trials if "train" in trial]
    ordered = sorted(evaluated, key=lambda trial: (*feedback_key(trial["train"]), -trial["index"]),
                     reverse=True)
    seen, result = set(), []
    for trial in ordered:
        if trial["allocation"]["signature"] in seen:
            continue
        seen.add(trial["allocation"]["signature"])
        result.append(trial)
        if len(result) == count:
            break
    return result


def propose_weights(index: int, trials: list[dict[str, Any]], seed: int) -> list[float]:
    seeds = seed_weights()
    if index < len(seeds):
        return seeds[index]
    rng = random.Random(f"task-feedback:{seed}:{index}")
    parent = best_trials(trials, 1)[0]["weights"]
    weight = list(parent)
    if index % 4 == 0:
        return [max(-2.0, min(2.0, value + rng.gauss(0, 0.4))) for value in parent]
    coordinate = (index - len(seeds)) % len(FEATURE_NAMES)
    weight[coordinate] = max(-2.0, min(2.0, weight[coordinate] + rng.choice((-1, 1))
                                       * rng.choice((0.25, 0.5, 1.0))))
    return weight
