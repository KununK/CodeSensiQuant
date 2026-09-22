from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import torch
import yaml
from datasets import load_dataset
from tqdm import tqdm

from model_loading import load_model_and_tokenizer_from_config


QUANTIZATION_TYPES = {"none", "bnb_int8", "bnb_nf4"}
DTYPES = {
    "auto": "auto",
    "fp32": torch.float32,
    "float32": torch.float32,
    "fp16": torch.float16,
    "float16": torch.float16,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
}
MARKED_ANSWER_RE = re.compile(r"####\s*([-+]?\s*\$?\s*[0-9][0-9,]*(?:\.[0-9]+)?)")
BOXED_ANSWER_RE = re.compile(r"\\boxed\{\s*([-+]?\s*\$?\s*[0-9][0-9,]*(?:\.[0-9]+)?)\s*\}")
NUMBER_RE = re.compile(r"[-+]?\s*\$?\s*[0-9][0-9,]*(?:\.[0-9]+)?")
CALCULATION_ANNOTATION_RE = re.compile(r"<<.*?>>")
RESUME_PROTOCOL_SECTIONS = ("dataset", "model", "quantization", "generation", "prompt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a Hugging Face model on GSM8K.")
    parser.add_argument("--config", default="eval/utils/gsm8k.yaml")
    parser.add_argument("--model", default=None)
    parser.add_argument("--dtype", default=None, choices=sorted(DTYPES))
    parser.add_argument("--quantization", default=None, choices=sorted(QUANTIZATION_TYPES))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--no-resume", action="store_true", help="Disable resume and clear output_dir first."
    )
    return parser.parse_args()


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Config must be a YAML mapping: {path}")
    return config


def apply_overrides(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    if args.model is not None:
        config["model"]["name_or_path"] = args.model
    if args.dtype is not None:
        config["model"]["dtype"] = args.dtype
    if args.quantization is not None:
        config.setdefault("quantization", {})["type"] = args.quantization
    if args.limit is not None:
        config["run"]["limit"] = args.limit
    if args.output_dir is not None:
        config["run"]["output_dir"] = args.output_dir
        config["run"]["name"] = Path(args.output_dir).name
    if args.no_resume:
        config["run"]["resume"] = False
    return config


def validate_config(config: dict[str, Any]) -> None:
    for section in ("run", "dataset", "model", "quantization", "generation", "prompt"):
        if section not in config:
            raise ValueError(f"Missing required config section: {section}")
    dtype = config["model"].get("dtype", "auto")
    if dtype not in DTYPES:
        raise ValueError(f"Unsupported dtype {dtype!r}; choose from {sorted(DTYPES)}")
    quantization = config["quantization"].get("type", "none")
    if quantization not in QUANTIZATION_TYPES:
        raise ValueError(
            f"Unsupported quantization.type {quantization!r}; choose from {sorted(QUANTIZATION_TYPES)}"
        )


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_output_paths(config: dict[str, Any]) -> dict[str, Path]:
    output_dir = Path(config["run"]["output_dir"])
    if not config["run"].get("resume", True) and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    return {
        "output": output_dir,
        "generations": output_dir / "generations.jsonl",
        "results": output_dir / "results.jsonl",
        "summary": output_dir / "summary.json",
        "config": output_dir / "config.resolved.yaml",
    }


def validate_resume_protocol(config: dict[str, Any]) -> None:
    if not config["run"].get("resume", True):
        return
    resolved_config_path = Path(config["run"]["output_dir"]) / "config.resolved.yaml"
    if not resolved_config_path.is_file():
        return
    previous = load_config(resolved_config_path)
    changed_sections = [
        section
        for section in RESUME_PROTOCOL_SECTIONS
        if previous.get(section) != config.get(section)
    ]
    if changed_sections:
        changed = ", ".join(changed_sections)
        raise ValueError(
            f"Cannot resume {config['run']['output_dir']}: evaluation protocol changed "
            f"in {changed}. Rerun with --no-resume (or FORCE_RERUN=1)."
        )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
    return rows


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def build_quantization_config(config: dict[str, Any]) -> Any | None:
    quantization = config.get("quantization", {})
    quantization_type = quantization.get("type", "none")
    if quantization_type == "none":
        return None

    from transformers import BitsAndBytesConfig

    if quantization_type == "bnb_int8":
        return BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_threshold=float(quantization.get("llm_int8_threshold", 6.0)),
        )
    if quantization_type == "bnb_nf4":
        compute_dtype_name = quantization.get("bnb_4bit_compute_dtype", "bf16")
        compute_dtype = DTYPES.get(compute_dtype_name)
        if compute_dtype is None or compute_dtype == "auto":
            raise ValueError("quantization.bnb_4bit_compute_dtype must be a floating dtype")
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=bool(
                quantization.get("bnb_4bit_use_double_quant", True)
            ),
            bnb_4bit_quant_type=quantization.get("bnb_4bit_quant_type", "nf4"),
        )
    raise ValueError(f"Unsupported quantization.type: {quantization_type}")


def input_device(model: Any) -> torch.device:
    embeddings = model.get_input_embeddings()
    if embeddings is not None and hasattr(embeddings, "weight"):
        return embeddings.weight.device
    return next(model.parameters()).device


def clean_reasoning(text: str) -> str:
    return CALCULATION_ANNOTATION_RE.sub("", text).strip()


def build_prompt(
    task: dict[str, Any], tokenizer: Any, config: dict[str, Any], few_shots: list[dict[str, Any]]
) -> str:
    prompt_config = config["prompt"]
    instruction = str(
        prompt_config.get(
            "instruction",
            "Solve the problem step by step. On the last line, write #### followed by only "
            "the final numeric answer.",
        )
    ).strip()
    question_template = str(prompt_config.get("question_template", "{question}"))

    if prompt_config.get("use_chat_template", True):
        if not hasattr(tokenizer, "apply_chat_template") or tokenizer.chat_template is None:
            raise ValueError("GSM8K chat evaluation requires a tokenizer chat template")
        messages: list[dict[str, str]] = []
        system = str(prompt_config.get("system", "")).strip()
        if system:
            messages.append({"role": "system", "content": system})
        for example in few_shots:
            messages.append(
                {
                    "role": "user",
                    "content": question_template.format(question=example["question"]).strip(),
                }
            )
            messages.append({"role": "assistant", "content": clean_reasoning(example["answer"])})
        messages.append(
            {
                "role": "user",
                "content": (
                    question_template.format(question=task["question"]).strip()
                    + "\n\n"
                    + instruction
                ),
            }
        )
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    blocks = []
    for example in few_shots:
        blocks.append(
            "Question: "
            + question_template.format(question=example["question"]).strip()
            + "\nAnswer: "
            + clean_reasoning(example["answer"])
        )
    blocks.append(
        "Question: "
        + question_template.format(question=task["question"]).strip()
        + "\n"
        + instruction
        + "\nAnswer:"
    )
    return "\n\n".join(blocks)


def generate_completion(model: Any, tokenizer: Any, prompt: str, config: dict[str, Any]) -> str:
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {key: value.to(input_device(model)) for key, value in inputs.items()}
    generation = config["generation"]
    do_sample = bool(generation.get("do_sample", False))
    kwargs: dict[str, Any] = {
        "max_new_tokens": int(generation.get("max_new_tokens", 512)),
        "do_sample": do_sample,
        "repetition_penalty": float(generation.get("repetition_penalty", 1.0)),
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        kwargs["temperature"] = float(generation.get("temperature", 0.2))
        kwargs["top_p"] = float(generation.get("top_p", 0.95))
    with torch.inference_mode():
        output_ids = model.generate(**inputs, **kwargs)
    generated_ids = output_ids[0, inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(generated_ids, skip_special_tokens=True)


def normalize_numeric_answer(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = re.sub(r"[,$\s]", "", value).rstrip(".")
    try:
        number = Decimal(cleaned)
    except InvalidOperation:
        return None
    if not number.is_finite() or abs(number.adjusted()) > 100:
        return None
    if number == number.to_integral_value():
        return "0" if number.is_zero() else format(number, "f")
    try:
        return format(number.normalize(), "f")
    except InvalidOperation:
        return None


def extract_answer(text: str, *, reference: bool = False) -> tuple[str | None, str]:
    marked = MARKED_ANSWER_RE.findall(text)
    if marked:
        return normalize_numeric_answer(marked[-1]), "marker"
    if not reference:
        boxed = BOXED_ANSWER_RE.findall(text)
        if boxed:
            return normalize_numeric_answer(boxed[-1]), "boxed"
    numbers = NUMBER_RE.findall(text)
    if numbers:
        return normalize_numeric_answer(numbers[-1]), "last_number"
    return None, "missing"


def select_examples(dataset: Any, limit: int | None, seed: int) -> Any:
    if "_sample_id" not in dataset.column_names:
        dataset = dataset.add_column("_sample_id", list(range(len(dataset))))
    if limit is None or int(limit) >= len(dataset):
        return dataset
    return dataset.shuffle(seed=seed).select(range(int(limit)))


def summarize(
    rows: list[dict[str, Any]], config: dict[str, Any], dataset_size: int
) -> dict[str, Any]:
    evaluated = len(rows)
    correct = sum(bool(row.get("correct")) for row in rows)
    missing = sum(row.get("prediction") is None for row in rows)
    generation_times = [float(row["generation_seconds"]) for row in rows]
    return {
        "schema": "codesensiquant.gsm8k.v1",
        "run_name": config["run"].get("name"),
        "model": config["model"]["name_or_path"],
        "dtype": config["model"].get("dtype", "auto"),
        "quantization": config["quantization"].get("type", "none"),
        "dataset": {
            "path": config["dataset"]["path"],
            "name": config["dataset"].get("name"),
            "split": config["dataset"].get("split", "test"),
            "subset_seed": int(config["dataset"].get("subset_seed", 0)),
        },
        "prompt_protocol": "gsm8k_few_shot_cot_chat",
        "num_few_shot": int(config["prompt"].get("num_few_shot", 0)),
        "dataset_size": dataset_size,
        "evaluated": evaluated,
        "correct": correct,
        "accuracy": correct / evaluated if evaluated else 0.0,
        "missing_predictions": missing,
        "avg_generation_seconds": (
            sum(generation_times) / len(generation_times) if generation_times else 0.0
        ),
    }


def write_summary(
    path: Path, rows: list[dict[str, Any]], config: dict[str, Any], dataset_size: int
) -> None:
    path.write_text(
        json.dumps(summarize(rows, config, dataset_size), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    config = apply_overrides(load_config(args.config), args)
    validate_config(config)
    seed_everything(int(config["run"].get("seed", 0)))
    validate_resume_protocol(config)
    paths = prepare_output_paths(config)
    paths["config"].write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    dataset_config = config["dataset"]
    dataset_kwargs = {"path": dataset_config["path"], "split": dataset_config.get("split", "test")}
    if dataset_config.get("name"):
        dataset_kwargs["name"] = dataset_config["name"]
    dataset = load_dataset(**dataset_kwargs)
    for required in ("question", "answer"):
        if required not in dataset.column_names:
            raise ValueError(f"GSM8K dataset is missing required column: {required}")
    dataset = select_examples(
        dataset, config["run"].get("limit"), int(dataset_config.get("subset_seed", 0))
    )

    few_shot_kwargs = {
        "path": dataset_config["path"],
        "split": dataset_config.get("few_shot_split", "train"),
    }
    if dataset_config.get("name"):
        few_shot_kwargs["name"] = dataset_config["name"]
    few_shot_dataset = load_dataset(**few_shot_kwargs)
    num_few_shot = int(config["prompt"].get("num_few_shot", 0))
    few_shots = list(
        few_shot_dataset.shuffle(seed=int(config["prompt"].get("few_shot_seed", 0))).select(
            range(min(num_few_shot, len(few_shot_dataset)))
        )
    )

    valid_task_ids = {f"gsm8k/{int(task['_sample_id'])}" for task in dataset}
    existing_rows = (
        [row for row in read_jsonl(paths["results"]) if row.get("task_id") in valid_task_ids]
        if config["run"].get("resume", True)
        else []
    )
    completed = {row["task_id"] for row in existing_rows}
    all_rows = list(existing_rows)

    model, tokenizer = load_model_and_tokenizer_from_config(
        config, DTYPES, build_quantization_config
    )
    for task in tqdm(dataset, desc="GSM8K"):
        task_id = f"gsm8k/{int(task['_sample_id'])}"
        if task_id in completed:
            continue
        prompt = build_prompt(task, tokenizer, config, few_shots)
        started = time.perf_counter()
        completion = generate_completion(model, tokenizer, prompt, config)
        generation_seconds = time.perf_counter() - started
        prediction, extraction = extract_answer(completion)
        reference, _ = extract_answer(task["answer"], reference=True)
        if reference is None:
            raise ValueError(f"Could not extract reference answer for {task_id}")
        result = {
            "task_id": task_id,
            "sample_id": int(task["_sample_id"]),
            "prediction": prediction,
            "reference": reference,
            "correct": prediction == reference,
            "extraction": extraction,
            "generation_seconds": generation_seconds,
        }
        append_jsonl(
            paths["generations"],
            {**result, "question": task["question"], "prompt": prompt, "completion": completion},
        )
        append_jsonl(paths["results"], result)
        all_rows.append(result)
        completed.add(task_id)
        current = summarize(all_rows, config, len(dataset))
        write_summary(paths["summary"], all_rows, config, len(dataset))
        tqdm.write(
            f"{task_id}: prediction={prediction!r} reference={reference!r} | "
            f"accuracy={current['accuracy']:.4f} ({current['correct']}/{current['evaluated']})"
        )

    write_summary(paths["summary"], all_rows, config, len(dataset))
    print(paths["summary"].read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
