from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import torch

from analyse.selector_llama_adapter.features import build_matrix


MODEL_KIND = "selector_llama_adapter_ranker_v2"


def module_key(row: dict[str, Any]) -> tuple[int, str]:
    return int(row["layer"]), str(row["module"])


def build_priority_rows(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], torch.Tensor, list[float]]:
    targets = sorted({float(row["target_bpw"]) for row in rows})
    by_target: dict[float, dict[tuple[int, str], dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        by_target[float(row["target_bpw"])][module_key(row)] = row

    expected_keys = set(by_target[targets[0]])
    for target in targets:
        if set(by_target[target]) != expected_keys:
            raise ValueError(f"Module set differs at target {target}")

    reference_rows = [by_target[targets[-1]][key] for key in sorted(expected_keys)]
    relevance = []
    previous_selected: set[tuple[int, str]] = set()
    for target in targets:
        selected = {key for key, row in by_target[target].items() if bool(row["selected"])}
        if not previous_selected.issubset(selected):
            lost = sorted(previous_selected - selected)
            raise ValueError(f"Training labels are not nested at target {target}: {lost[:5]}")
        previous_selected = selected

    for row in reference_rows:
        key = module_key(row)
        first_selected = next(
            (index for index, target in enumerate(targets) if by_target[target][key]["selected"]),
            None,
        )
        relevance.append(0.0 if first_selected is None else float(len(targets) - first_selected))
    return reference_rows, torch.tensor(relevance, dtype=torch.float32), targets


def ranker_matrix(
    rows: list[dict[str, Any]],
    *,
    selector_base_bpw: float,
    selector_donor_bpw: float,
    names: list[str] | None = None,
) -> tuple[torch.Tensor, list[str]]:
    matrix, resolved_names = build_matrix(
        rows,
        selector_base_bpw=selector_base_bpw,
        selector_donor_bpw=selector_donor_bpw,
        names=names,
    )
    if names is None:
        keep = [index for index, name in enumerate(resolved_names) if name != "budget_fraction"]
        matrix = matrix[:, keep]
        resolved_names = [resolved_names[index] for index in keep]
    return matrix, resolved_names


def pair_indices(relevance: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    positive, negative = torch.where(relevance[:, None] > relevance[None, :])
    if len(positive) == 0:
        raise ValueError("No ordered relevance pairs")
    weight = torch.sqrt(relevance[positive] - relevance[negative])
    return positive, negative, weight


def pairwise_metrics(scores: torch.Tensor, relevance: torch.Tensor) -> dict[str, float | int]:
    positive, negative, weight = pair_indices(relevance)
    differences = scores[positive] - scores[negative]
    weighted_accuracy = (
        ((differences > 0).float() + 0.5 * (differences == 0).float()) * weight
    ).sum() / weight.sum()
    accuracy = (differences > 0).float().mean()

    def average_rank(values: torch.Tensor) -> torch.Tensor:
        order = torch.argsort(values)
        sorted_values = values[order]
        ranks = torch.empty_like(values, dtype=torch.float32)
        start = 0
        while start < len(values):
            end = start + 1
            while end < len(values) and sorted_values[end] == sorted_values[start]:
                end += 1
            ranks[order[start:end]] = (start + end - 1) / 2.0
            start = end
        return ranks

    score_rank = average_rank(scores)
    relevance_rank = average_rank(relevance)
    if len(scores) > 1:
        spearman = float(torch.corrcoef(torch.stack((score_rank, relevance_rank)))[0, 1])
    else:
        spearman = 0.0
    return {
        "pair_count": int(len(positive)),
        "pairwise_accuracy": float(accuracy),
        "weighted_pairwise_accuracy": float(weighted_accuracy),
        "rank_correlation": spearman,
    }


def train_pairwise_ranker(
    x: torch.Tensor,
    relevance: torch.Tensor,
    *,
    epochs: int,
    lr: float,
    weight_decay: float,
    layer_position_penalty: float,
    feature_names: list[str],
    seed: int,
) -> tuple[dict[str, Any], torch.Tensor, float]:
    torch.manual_seed(seed)
    mean = x.mean(dim=0)
    std = x.std(dim=0).clamp(min=1e-6)
    normalized = (x - mean) / std
    model = torch.nn.Linear(x.shape[1], 1, bias=False)
    positive, negative, pair_weight = pair_indices(relevance)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    layer_index = feature_names.index("layer_norm_pos") if "layer_norm_pos" in feature_names else None
    final_loss = 0.0
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        scores = model(normalized).squeeze(-1)
        difference = scores[positive] - scores[negative]
        rank_loss = (torch.nn.functional.softplus(-difference) * pair_weight).sum()
        rank_loss = rank_loss / pair_weight.sum()
        regularization = weight_decay * model.weight.square().mean()
        if layer_index is not None:
            regularization = regularization + (
                layer_position_penalty * model.weight[0, layer_index].square()
            )
        loss = rank_loss + regularization
        loss.backward()
        optimizer.step()
        final_loss = float(loss.detach())
    with torch.no_grad():
        scores = model(normalized).squeeze(-1)
    state = {
        "weight": model.weight.detach().squeeze(0).tolist(),
        "mean": mean.tolist(),
        "std": std.tolist(),
    }
    return state, scores, final_loss


def score_matrix(x: torch.Tensor, state: dict[str, Any]) -> torch.Tensor:
    weight = torch.tensor(state["weight"], dtype=torch.float32)
    mean = torch.tensor(state["mean"], dtype=torch.float32)
    std = torch.tensor(state["std"], dtype=torch.float32)
    return ((x - mean) / std) @ weight


def allocate_by_rank(
    rows: list[dict[str, Any]],
    scores: list[float],
    *,
    budget_bytes: int,
) -> tuple[set[tuple[int, str]], list[dict[str, Any]]]:
    ordered = sorted(
        zip(scores, rows, strict=True),
        key=lambda item: (item[0], -float(item[1]["features"].get("module_delta_bytes", 0))),
        reverse=True,
    )
    selected: set[tuple[int, str]] = set()
    selected_rows: list[dict[str, Any]] = []
    used = 0
    for score, row in ordered:
        delta = int(row["features"].get("module_delta_bytes", 0))
        if delta <= 0 or used + delta > budget_bytes:
            continue
        key = module_key(row)
        selected.add(key)
        used += delta
        selected_rows.append(
            {
                "layer": key[0],
                "module": key[1],
                "rank_score": float(score),
                "delta_bytes": delta,
                "used_bytes": used,
            }
        )
    return selected, selected_rows


def replay_qwen_targets(
    rows: list[dict[str, Any]],
    score_by_key: dict[tuple[int, str], float],
) -> list[dict[str, Any]]:
    result = []
    for target in sorted({float(row["target_bpw"]) for row in rows}):
        target_rows = [row for row in rows if float(row["target_bpw"]) == target]
        base_bpw = float(target_rows[0]["features"]["base_bpw"])
        budget_bpw = max(target - base_bpw, 0.0)
        ordered = sorted(
            target_rows,
            key=lambda row: (
                score_by_key[module_key(row)],
                -float(row["features"].get("module_delta_bpw", 0.0)),
            ),
            reverse=True,
        )
        used_bpw = 0.0
        predicted: set[tuple[int, str]] = set()
        for row in ordered:
            cost = float(row["features"].get("module_delta_bpw", 0.0))
            if cost <= 0 or used_bpw + cost > budget_bpw + 1e-12:
                continue
            predicted.add(module_key(row))
            used_bpw += cost
        expected = {module_key(row) for row in target_rows if bool(row["selected"])}
        intersection = len(predicted & expected)
        union = len(predicted | expected)
        result.append(
            {
                "target_bpw": target,
                "expected_modules": len(expected),
                "predicted_modules": len(predicted),
                "jaccard": intersection / union if union else 1.0,
                "precision": intersection / len(predicted) if predicted else 0.0,
                "recall": intersection / len(expected) if expected else 0.0,
                "used_budget_bpw": used_bpw,
            }
        )
    return result


def finite_scores(scores: torch.Tensor) -> None:
    if not bool(torch.isfinite(scores).all()):
        raise ValueError("Ranker produced non-finite scores")
    if len(scores) > 1 and math.isclose(float(scores.std()), 0.0, abs_tol=1e-12):
        raise ValueError("Ranker produced constant scores")
