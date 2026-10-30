from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from analyse.learnable_selector.train_learnable_selector import feature_dict, metrics
from analyse.selector_training_pipeline.core import Catalog, Key
from analyse.task_feedback_selector.io import digest, write_json

KIND = "allocator_aligned_selector_v1"
ALLOCATOR = "hybrid_score_sqrt_cost_v1"
VARIANTS = ("logreg_bce", "logreg_rank", "mlp_rank")
FIXED_SETTINGS = {"rank_weight": 1.0, "rank_margin": 0.1, "rank_temperature": 0.2,
                  "hidden_size": 32, "mlp_lr": 0.01, "check_every": 25}


def catalog_digest(catalog: Catalog) -> str:
    return digest(catalog.__dict__ | {"costs": [
        [layer, module, cost] for (layer, module), cost in sorted(catalog.costs.items())]})


def row_key(row: dict[str, Any]) -> Key:
    return int(row["layer"]), str(row["module"])


def matrix(rows: list[dict[str, Any]], names: list[str]) -> torch.Tensor:
    features = [feature_dict(row) for row in rows]
    if not rows or len(names) != len(set(names)) or not names:
        raise ValueError("Expected rows and distinct feature names")
    if any(not set(names).issubset(item) for item in features):
        raise ValueError("Missing required selector features")
    value = torch.tensor([[item[name] for name in names] for item in features], dtype=torch.float32)
    if not torch.isfinite(value).all():
        raise ValueError("Non-finite float32 selector input")
    return value


def network(width: int, hidden: int) -> torch.nn.Sequential:
    return (torch.nn.Sequential(torch.nn.Linear(width, hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, 1))
            if hidden else torch.nn.Sequential(torch.nn.Linear(width, 1)))


def model_logits(x: torch.Tensor, data: dict[str, Any]) -> torch.Tensor:
    state = data["state"]
    x = (x - torch.tensor(state["mean"])) / torch.tensor(state["std"])
    if data.get("kind") == "learnable_selector_logreg_v1":
        # Match the legacy scorer's per-row dot product for frozen baseline replay.
        weight, bias = torch.tensor(state["weight"]), torch.tensor(state["bias"])
        return torch.stack([row @ weight + bias for row in x])
    if data.get("kind") != KIND:
        raise ValueError(f"Unsupported selector kind: {data.get('kind')}")
    layers = state["layers"]
    hidden = int(data["architecture"]["hidden_size"])
    if len(layers) != (2 if hidden else 1):
        raise ValueError("Selector architecture/state mismatch")
    for index, layer in enumerate(layers):
        x = F.linear(x, torch.tensor(layer["weight"]), torch.tensor(layer["bias"]))
        if index + 1 < len(layers):
            x = torch.tanh(x)
    return x.squeeze(-1)


def predict_rows(rows: list[dict[str, Any]], data: dict[str, Any]) -> list[tuple[float, dict[str, Any]]]:
    if data.get("kind") == "learnable_selector_logreg_v1":
        from analyse.learnable_selector.select_aqlm_learnable import score_rows

        matrix(rows, data["feature_names"])
        return score_rows(rows, data)
    with torch.no_grad():
        scores = model_logits(matrix(rows, data["feature_names"]), data).sigmoid()
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite selector prediction")
    return list(zip(scores.tolist(), rows))


def groups(rows: list[dict[str, Any]], catalog: Catalog) -> list[tuple[float, list[int]]]:
    by_target: dict[float, list[int]] = {}
    for i, row in enumerate(rows):
        by_target.setdefault(float(row["target_bpw"]), []).append(i)
        if float(row["features"]["module_delta_bytes"]) != catalog.costs.get(row_key(row)):
            raise ValueError("Training row module cost does not match checkpoint")
        if type(row["selected"]) is not bool:
            raise ValueError("Expected boolean membership labels")
    for target, indices in by_target.items():
        keys = [row_key(rows[i]) for i in indices]
        if len(keys) != len(set(keys)) or set(keys) != set(catalog.costs):
            raise ValueError(f"Incomplete/duplicate modules at budget {target}")
        wanted = {row_key(rows[i]) for i in indices if rows[i]["selected"]}
        if catalog.weight_bytes(wanted) > math.floor(target * catalog.params / 8 + 1e-6):
            raise ValueError("Oracle membership exceeds its budget")
    return sorted(by_target.items())


def allocation_audit(rows: list[dict[str, Any]], scores: list[float], catalog: Catalog) -> list[dict[str, Any]]:
    if len(scores) != len(rows):
        raise ValueError("Score count differs from row count")
    result = []
    for target, indices in groups(rows, catalog):
        predictions = {row_key(rows[i]): scores[i] for i in indices}
        selected = catalog.allocate_scores(predictions, target)
        wanted = {row_key(rows[i]) for i in indices if rows[i]["selected"]}
        missing, extra = wanted - selected, selected - wanted
        encode = lambda keys: [{"layer": layer, "module": module} for layer, module in sorted(keys)]
        result.append({"target_bpw": target, "bpw": catalog.weight_bytes(selected) * 8 / catalog.params,
                       "oracle_modules": len(wanted), "selected_modules": len(selected),
                       "common_modules": len(wanted & selected), "false_negative": len(missing),
                       "false_positive": len(extra), "exact_match": selected == wanted,
                       "missing": encode(missing), "extra": encode(extra),
                       "signature": digest(sorted(selected))})
    return result


def rank_loss(logits: torch.Tensor, labels: torch.Tensor, costs: torch.Tensor,
              target_groups: list[tuple[float, list[int]]]) -> torch.Tensor:
    # log priority preserves exactly the p/sqrt(cost) order, without probability underflow.
    log_priority = F.logsigmoid(logits) - 0.5 * torch.log(costs / costs.median())
    terms = []
    for _, indices in target_groups:
        idx = torch.tensor(indices, dtype=torch.long)
        pos = log_priority[idx][labels[idx] == 1]
        neg = log_priority[idx][labels[idx] == 0]
        if pos.numel() and neg.numel():
            differences = pos[:, None] - neg[None, :]
            terms.append(F.softplus((FIXED_SETTINGS["rank_margin"] - differences)
                                    / FIXED_SETTINGS["rank_temperature"]).mean())
    return torch.stack(terms).mean() if terms else logits.sum() * 0


def fit(rows: list[dict[str, Any]], names: list[str], catalog: Catalog, *, variant: str,
        epochs: int, lr: float, weight_decay: float, seed: int) -> dict[str, Any]:
    if variant not in VARIANTS[1:]:
        raise ValueError("Fit only the two ranking variants; use the frozen BCE baseline")
    if epochs <= 0 or not math.isfinite(lr) or lr <= 0 or not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("Invalid training settings")
    torch.manual_seed(seed)
    x = matrix(rows, names)
    mean, std = x.mean(0), x.std(0, unbiased=False).clamp_min(1e-6)
    x = (x - mean) / std
    y = torch.tensor([float(row["selected"]) for row in rows])
    if not 0 < y.sum() < len(y):
        raise ValueError("Training requires positive and negative labels")
    target_groups = groups(rows, catalog)
    costs = torch.tensor([catalog.costs[row_key(row)] for row in rows], dtype=torch.float32)
    hidden = FIXED_SETTINGS["hidden_size"] if variant == "mlp_rank" else 0
    model = network(len(names), hidden)
    learning_rate = FIXED_SETTINGS["mlp_lr"] if hidden else lr
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    pos_weight = (len(y) - y.sum()) / y.sum()

    def losses():
        logits = model(x).squeeze(-1)
        bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)
        ranking = rank_loss(logits, y, costs, target_groups)
        return bce + FIXED_SETTINGS["rank_weight"] * ranking, bce, ranking, logits

    best_key, best = None, None
    for epoch in range(epochs + 1):
        if epoch % FIXED_SETTINGS["check_every"] == 0 or epoch == epochs:
            with torch.no_grad():
                loss, bce, ranking, logits = losses()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite selector loss")
                audit = allocation_audit(rows, logits.sigmoid().tolist(), catalog)
                mismatch = sum(item["false_negative"] + item["false_positive"] for item in audit)
                key = (mismatch, float(loss))
                if best_key is None or key < best_key:
                    best_key = key
                    best = {"weights": copy.deepcopy(model.state_dict()), "epoch": epoch,
                            "loss": float(loss), "bce": float(bce), "rank_loss": float(ranking)}
        if epoch == epochs:
            break
        optimizer.zero_grad(set_to_none=True)
        loss, _, _, _ = losses()
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite selector loss")
        loss.backward()
        optimizer.step()
    model.load_state_dict(best.pop("weights"))
    layers = [{"weight": layer.weight.detach().tolist(), "bias": layer.bias.detach().tolist()}
              for layer in model if isinstance(layer, torch.nn.Linear)]
    result = {"kind": KIND, "variant": variant, "feature_names": names,
              "architecture": {"hidden_size": hidden, "activation": "tanh" if hidden else "none"},
              "state": {"mean": mean.tolist(), "std": std.tolist(), "layers": layers},
              "allocator": ALLOCATOR,
              "training": {**FIXED_SETTINGS, "epochs": epochs, "lr": learning_rate,
                           "weight_decay": weight_decay, "seed": seed,
                           "checkpoint_selection": "training_bitmap_symmetric_difference_then_loss", **best}}
    with torch.no_grad():
        restored = model_logits(matrix(rows, names), result)
        expected = model((matrix(rows, names) - mean) / std).squeeze(-1)
        torch.testing.assert_close(restored, expected, rtol=0, atol=0)
    return result


def write_report(path: Path, comparison: dict[str, Any]) -> None:
    lines = ["# Allocator-Aligned Selector Comparison", "",
             "Three fixed candidates; frozen BCE baseline, linear BCE+ranking, and 32-unit tanh MLP BCE+ranking.",
             "Ranking compares log(sigmoid(logit)/sqrt(cost)) within each budget.",
             "Checkpoint selection uses training bitmap mismatch, then training loss; not downstream pass@1.",
             "All configured task feedback is development/training data. No new task evaluation is run here.",
             "Leave-one-budget results hold out a budget, not a model, task, or independent dataset.", "",
             "| Variant | Target BPW | Actual BPW | Target / Predicted modules | FN | FP | Exact |",
             "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for variant, item in comparison["variants"].items():
        for row in item["allocation_audit"]:
            lines.append(f"| {variant} | {row['target_bpw']:.9f} | {row['bpw']:.6f} | "
                         f"{row['oracle_modules']} / {row['selected_modules']} | {row['false_negative']} | "
                         f"{row['false_positive']} | {row['exact_match']} |")
    lines += ["", "| Variant | Held-out BPW | FN | FP | AUC |", "| --- | ---: | ---: | ---: | ---: |"]
    for variant, item in comparison["variants"].items():
        for row in item["leave_one_budget"]:
            lines.append(f"| {variant} | {row['target_bpw']:.9f} | {row['false_negative']} | "
                         f"{row['false_positive']} | {row['classification']['auc']} |")
    lines += ["", "No candidate is promoted automatically. Export distinct profiles and evaluate final allocations.",
              "Exact reproduction of a measured combination permits reuse of that combination's feedback;",
              "different bitmaps need actual evaluation. Good label imitation is not a task-performance guarantee."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def train_variants(rows: list[dict[str, Any]], catalog: Catalog, baseline: dict[str, Any], output: Path,
                   *, epochs: int, lr: float, weight_decay: float, seed: int) -> dict[str, Any]:
    names = baseline["feature_names"]
    target_groups = groups(rows, catalog)
    if len(target_groups) < 2:
        raise ValueError("Need at least two budgets for leave-one-budget diagnostics")
    comparison: dict[str, Any] = {"kind": "allocator_aligned_comparison_v1", "allocator": ALLOCATOR,
                                  "settings": FIXED_SETTINGS, "training_rows_sha256": digest(rows),
                                  "catalog_sha256": catalog_digest(catalog),
                                  "variants": {}}
    kwargs = dict(epochs=epochs, lr=lr, weight_decay=weight_decay, seed=seed)
    from analyse.learnable_selector.train_learnable_selector import train_model
    from argparse import Namespace

    for variant in VARIANTS:
        print(f"CPU training/auditing {variant}", flush=True)
        model = copy.deepcopy(baseline) if variant == "logreg_bce" else fit(
            rows, names, catalog, variant=variant, **kwargs)
        scores = [score for score, _ in predict_rows(rows, model)]
        labels = torch.tensor([float(row["selected"]) for row in rows])
        audit = allocation_audit(rows, scores, catalog)
        held_out = []
        for target, _ in target_groups:
            train = [row for row in rows if row["target_bpw"] != target]
            test = [row for row in rows if row["target_bpw"] == target]
            if variant == "logreg_bce":
                torch.manual_seed(seed)
                state, _ = train_model(matrix(train, names), torch.tensor([float(row["selected"]) for row in train]),
                                       Namespace(epochs=epochs, lr=lr, weight_decay=weight_decay))
                fold = {"kind": "learnable_selector_logreg_v1", "feature_names": names, "state": state}
            else:
                fold = fit(train, names, catalog, variant=variant, **kwargs)
            fold_scores = [score for score, _ in predict_rows(test, fold)]
            held_out.append({**allocation_audit(test, fold_scores, catalog)[0],
                             "classification": metrics(torch.tensor(fold_scores),
                                                       torch.tensor([float(row["selected"]) for row in test]))})
        model_path = output / variant / "selector.json"
        write_json(model_path, model)
        item = {"model_path": str(model_path.resolve()), "model_sha256": digest(model),
                "train_metrics": metrics(torch.tensor(scores), labels), "allocation_audit": audit,
                "leave_one_budget": held_out}
        write_json(output / variant / "audit.json", item)
        comparison["variants"][variant] = item
    write_json(output / "comparison.json", comparison)
    write_report(output / "report.md", comparison)
    return comparison
