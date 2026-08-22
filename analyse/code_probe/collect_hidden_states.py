from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from tqdm import tqdm
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_UTILS = REPO_ROOT / "eval" / "utils"
for path in (REPO_ROOT, EVAL_UTILS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from model_loading import load_model_and_tokenizer_from_config
import run_humaneval
import run_humanevalplus
import run_mbpp
import run_mbppplus


DTYPES = {
    "auto": "auto",
    "fp16": torch.float16,
    "float16": torch.float16,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp32": torch.float32,
    "float32": torch.float32,
}


def build_quantization_config(_cfg: dict[str, Any]) -> Any:
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect pooled per-layer hidden states for code-sensitive probe training."
    )
    parser.add_argument("--model", required=True, help="HF model path or CodeSensiQuant model spec.")
    parser.add_argument("--output", required=True, help="Output .pt file.")
    parser.add_argument(
        "--dataset",
        action="append",
        choices=("humaneval", "humanevalplus", "mbpp", "mbppplus"),
        required=True,
        help="Dataset prompt source. Repeat to collect multiple sources.",
    )
    parser.add_argument("--max-samples", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--dtype", default="auto", choices=sorted(DTYPES))
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--pool", choices=("last", "mean"), default="last")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--legacy-simple-prompt",
        action="store_true",
        help="Use the original simplified prompt builders instead of eval/utils prompt builders.",
    )
    return parser.parse_args()


def normalize_text_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(item) for item in value]


def humaneval_prompts(max_samples: int) -> list[dict[str, str]]:
    dataset = load_dataset("openai/openai_humaneval", split="test")
    rows: list[dict[str, str]] = []
    for row in dataset:
        rows.append(
            {
                "dataset": "humaneval",
                "task_id": str(row["task_id"]),
                "prompt": str(row["prompt"]),
            }
        )
        if len(rows) >= max_samples:
            break
    return rows


def humanevalplus_prompts(max_samples: int) -> list[dict[str, str]]:
    dataset = load_dataset("evalplus/humanevalplus", split="test")
    rows: list[dict[str, str]] = []
    for row in dataset:
        rows.append(
            {
                "dataset": "humanevalplus",
                "task_id": str(row["task_id"]),
                "prompt": str(row["prompt"]),
            }
        )
        if len(rows) >= max_samples:
            break
    return rows


def mbpp_prompt(row: dict[str, Any]) -> str:
    tests = "\n".join(normalize_text_list(row.get("test_list")))
    prompt = str(row.get("prompt") or row.get("text") or "").strip()
    return (
        "You are an expert Python programmer. "
        "Complete the following task in Python.\n\n"
        f"{prompt}\n\n"
        "Your code should pass these tests:\n\n"
        f"{tests}\n\n"
        "[BEGIN]\n"
    )


def mbpp_prompts(max_samples: int) -> list[dict[str, str]]:
    dataset = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    rows: list[dict[str, str]] = []
    for row in dataset:
        rows.append(
            {
                "dataset": "mbpp",
                "task_id": str(row["task_id"]),
                "prompt": mbpp_prompt(dict(row)),
            }
        )
        if len(rows) >= max_samples:
            break
    return rows


def read_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def eval_prompt_rows(dataset_name: str, max_samples: int, tokenizer: Any) -> list[dict[str, str]]:
    if dataset_name == "humaneval":
        cfg = read_yaml(EVAL_UTILS / "humaneval.yaml")
        dataset = load_dataset(cfg["dataset"]["path"], split=cfg["dataset"]["split"])
        rows: list[dict[str, str]] = []
        for row in dataset:
            task = dict(row)
            rows.append(
                {
                    "dataset": "humaneval",
                    "task_id": str(task["task_id"]),
                    "prompt": run_humaneval.build_prompt(task, cfg),
                }
            )
            if len(rows) >= max_samples:
                break
        return rows

    if dataset_name == "humanevalplus":
        cfg = read_yaml(EVAL_UTILS / "humanevalplus.yaml")
        dataset = load_dataset(cfg["dataset"]["path"], split=cfg["dataset"]["split"])
        rows = []
        for row in dataset:
            task = dict(row)
            rows.append(
                {
                    "dataset": "humanevalplus",
                    "task_id": str(task["task_id"]),
                    "prompt": run_humanevalplus.build_prompt(task, cfg),
                }
            )
            if len(rows) >= max_samples:
                break
        return rows

    if dataset_name == "mbpp":
        cfg = read_yaml(EVAL_UTILS / "mbpp.yaml")
        kwargs: dict[str, Any] = {}
        if cfg["dataset"].get("name") is not None:
            kwargs["name"] = cfg["dataset"]["name"]
        dataset = load_dataset(cfg["dataset"]["path"], split=cfg["dataset"]["split"], **kwargs)
        few_shots = run_mbpp.load_few_shot_examples(cfg)
        rows = []
        for row in dataset:
            task = run_mbpp.mbpp_task(dict(row), cfg)
            rows.append(
                {
                    "dataset": "mbpp",
                    "task_id": str(task["task_id"]),
                    "prompt": run_mbpp.build_prompt(task, tokenizer, cfg, few_shots),
                }
            )
            if len(rows) >= max_samples:
                break
        return rows

    if dataset_name == "mbppplus":
        cfg = read_yaml(EVAL_UTILS / "mbppplus.yaml")
        dataset = load_dataset(cfg["dataset"]["path"], split=cfg["dataset"]["split"])
        few_shots = run_mbppplus.load_few_shot_examples(cfg)
        rows = []
        for row in dataset:
            task = run_mbppplus.mbpp_task(dict(row), cfg)
            rows.append(
                {
                    "dataset": "mbppplus",
                    "task_id": str(task["task_id"]),
                    "prompt": run_mbppplus.build_prompt(task, tokenizer, cfg, few_shots),
                }
            )
            if len(rows) >= max_samples:
                break
        return rows

    raise ValueError(f"Unsupported dataset: {dataset_name}")


def load_prompt_rows(
    datasets: list[str],
    max_samples: int,
    tokenizer: Any,
    *,
    legacy_simple_prompt: bool,
) -> list[dict[str, str]]:
    per_dataset = max(1, max_samples // len(datasets))
    rows: list[dict[str, str]] = []
    for dataset_name in datasets:
        if not legacy_simple_prompt:
            rows.extend(eval_prompt_rows(dataset_name, per_dataset, tokenizer))
            continue
        if dataset_name == "humaneval":
            rows.extend(humaneval_prompts(per_dataset))
        elif dataset_name == "humanevalplus":
            rows.extend(humanevalplus_prompts(per_dataset))
        elif dataset_name == "mbpp":
            rows.extend(mbpp_prompts(per_dataset))
        else:
            raise ValueError(f"Unsupported dataset: {dataset_name}")
    return rows[:max_samples]


def model_input_device(model: Any) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def pool_hidden_state(hidden: torch.Tensor, attention_mask: torch.Tensor, pool: str) -> torch.Tensor:
    if pool == "last":
        lengths = attention_mask.sum(dim=1).clamp(min=1)
        batch_indices = torch.arange(hidden.shape[0], device=hidden.device)
        return hidden[batch_indices, lengths - 1]
    mask = attention_mask.to(hidden.device).unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)


@torch.no_grad()
def collect_hidden_states(args: argparse.Namespace) -> dict[str, Any]:
    cfg = {
        "model": {
            "name_or_path": args.model,
            "dtype": args.dtype,
            "device_map": args.device_map,
            "trust_remote_code": args.trust_remote_code,
        },
        "quantization": {"type": "none"},
    }
    model, tokenizer = load_model_and_tokenizer_from_config(cfg, DTYPES, build_quantization_config)
    model.eval()
    rows = load_prompt_rows(
        args.dataset,
        args.max_samples,
        tokenizer,
        legacy_simple_prompt=args.legacy_simple_prompt,
    )
    device = model_input_device(model)

    pooled_rows: list[torch.Tensor] = []
    metadata: list[dict[str, Any]] = []
    for row in tqdm(rows, desc="Collecting hidden states"):
        inputs = tokenizer(
            row["prompt"],
            return_tensors="pt",
            truncation=True,
            max_length=args.max_length,
        )
        inputs = {key: value.to(device) for key, value in inputs.items()}
        outputs = model(**inputs, output_hidden_states=True, use_cache=False)
        layer_vectors = [
            pool_hidden_state(hidden, inputs["attention_mask"], args.pool).squeeze(0).detach().cpu()
            for hidden in outputs.hidden_states[1:]
        ]
        pooled_rows.append(torch.stack(layer_vectors).to(torch.float16))
        metadata.append(
            {
                "dataset": row["dataset"],
                "task_id": row["task_id"],
                "prompt_chars": len(row["prompt"]),
                "tokens": int(inputs["attention_mask"].sum().item()),
            }
        )

    return {
        "activations": torch.stack(pooled_rows),
        "metadata": metadata,
        "model": args.model,
        "datasets": args.dataset,
        "pool": args.pool,
        "max_length": args.max_length,
    }


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    data = collect_hidden_states(args)
    torch.save(data, output)
    print(
        f"Wrote hidden states: {output} "
        f"shape={tuple(data['activations'].shape)} samples={len(data['metadata'])}"
    )


if __name__ == "__main__":
    main()
