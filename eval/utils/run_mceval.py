from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList


QUANTIZATION_TYPES = {"none", "bnb_int8", "bnb_nf4"}
GENERIC_LEADING_CODE_FENCE_RE = re.compile(r"^\s*```[A-Za-z0-9_+#.-]*[ \t]*\r?\n?", re.IGNORECASE)
GENERIC_TRAILING_CODE_FENCE_RE = re.compile(r"\r?\n?```\s*$")

DTYPES = {
    "auto": "auto",
    "fp32": torch.float32,
    "float32": torch.float32,
    "fp16": torch.float16,
    "float16": torch.float16,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
}


class StopOnSubstrings(StoppingCriteria):
    def __init__(self, tokenizer: Any, prompt_length: int, stop_strings: list[str]) -> None:
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length
        self.stop_strings = [stop for stop in stop_strings if stop]

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
        if not self.stop_strings:
            return False
        generated_ids = input_ids[0, self.prompt_length :]
        generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=False)
        return any(stop in generated_text for stop in self.stop_strings)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate candidates for the McEval benchmark.")
    parser.add_argument("--config", default="eval/utils/mceval.yaml")
    parser.add_argument("--model", default=None)
    parser.add_argument("--dtype", default=None, choices=sorted(DTYPES))
    parser.add_argument("--quantization", default=None, choices=sorted(QUANTIZATION_TYPES))
    parser.add_argument("--subset", default=None, choices=("generation", "completion", "explanation"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Disable resume and clear output_dir before running.",
    )
    return parser.parse_args()


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config must be a YAML mapping: {path}")
    return cfg


def apply_overrides(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    if args.model is not None:
        cfg["model"]["name_or_path"] = args.model
    if args.dtype is not None:
        cfg["model"]["dtype"] = args.dtype
    if args.quantization is not None:
        cfg.setdefault("quantization", {})["type"] = args.quantization
    if args.subset is not None:
        cfg["dataset"]["name"] = args.subset
    if args.limit is not None:
        cfg["run"]["limit"] = args.limit
    if args.output_dir is not None:
        cfg["run"]["output_dir"] = args.output_dir
        cfg["run"]["name"] = Path(args.output_dir).name
    if args.no_resume:
        cfg["run"]["resume"] = False
    return cfg


def validate_config(cfg: dict[str, Any]) -> None:
    for key in ("run", "dataset", "model", "quantization", "generation", "prompt", "postprocess"):
        if key not in cfg:
            raise ValueError(f"Missing required config section: {key}")

    dtype = cfg["model"].get("dtype", "auto")
    if dtype not in DTYPES:
        raise ValueError(f"Unsupported dtype {dtype!r}; choose from {sorted(DTYPES)}")

    quantization_type = cfg["quantization"].get("type", "none")
    if quantization_type not in QUANTIZATION_TYPES:
        raise ValueError(
            f"Unsupported quantization.type {quantization_type!r}; "
            f"choose from {sorted(QUANTIZATION_TYPES)}"
        )

    subset = cfg["dataset"].get("name", "generation")
    if subset not in {"generation", "completion", "explanation"}:
        raise ValueError("dataset.name must be one of generation/completion/explanation.")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_output_paths(cfg: dict[str, Any]) -> dict[str, Path]:
    output_dir = Path(cfg["run"]["output_dir"])
    if not cfg["run"].get("resume", True) and output_dir.exists():
        shutil.rmtree(output_dir)

    paths = {
        "output": output_dir,
        "candidates": output_dir / "candidates",
        "official_inputs": output_dir / "official_inputs",
        "generations": output_dir / "generations.jsonl",
        "summary": output_dir / "summary.json",
        "config": output_dir / "config.resolved.yaml",
    }
    for key in ("output", "candidates", "official_inputs"):
        paths[key].mkdir(parents=True, exist_ok=True)
    return paths


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
    return rows


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def load_existing_rows(path: Path, valid_task_ids: set[str]) -> list[dict[str, Any]]:
    return [row for row in read_jsonl(path) if row.get("task_id") in valid_task_ids]


def load_mceval_dataset(cfg: dict[str, Any]) -> Any:
    dataset_cfg = cfg["dataset"]
    return load_dataset(
        dataset_cfg["path"],
        dataset_cfg.get("name", "generation"),
        split=dataset_cfg.get("split", "test"),
    )


def validate_dataset(dataset: Any, cfg: dict[str, Any]) -> None:
    required = {"task_id", cfg["prompt"].get("source_column", "instruction")}
    missing = required.difference(dataset.column_names)
    if missing:
        raise ValueError(f"McEval dataset is missing required columns: {sorted(missing)}")


def build_quantization_config(cfg: dict[str, Any]) -> Any | None:
    quant_cfg = cfg.get("quantization", {})
    quantization_type = quant_cfg.get("type", "none")
    if quantization_type == "none":
        return None

    from transformers import BitsAndBytesConfig

    if quantization_type == "bnb_int8":
        return BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_threshold=float(quant_cfg.get("llm_int8_threshold", 6.0)),
        )

    if quantization_type == "bnb_nf4":
        compute_dtype_name = quant_cfg.get("bnb_4bit_compute_dtype", "bf16")
        if compute_dtype_name not in DTYPES or DTYPES[compute_dtype_name] == "auto":
            raise ValueError(
                "quantization.bnb_4bit_compute_dtype must be one of "
                "bf16/bfloat16/fp16/float16/fp32/float32"
            )
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=DTYPES[compute_dtype_name],
            bnb_4bit_use_double_quant=bool(quant_cfg.get("bnb_4bit_use_double_quant", True)),
            bnb_4bit_quant_type=quant_cfg.get("bnb_4bit_quant_type", "nf4"),
        )

    raise ValueError(f"Unsupported quantization.type: {quantization_type}")


def load_model_and_tokenizer(cfg: dict[str, Any]) -> tuple[Any, Any]:
    model_cfg = cfg["model"]
    model_name = model_cfg["name_or_path"]

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=model_cfg.get("trust_remote_code", False),
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict[str, Any] = {
        "dtype": DTYPES[model_cfg.get("dtype", "auto")],
        "device_map": model_cfg.get("device_map", "auto"),
        "trust_remote_code": model_cfg.get("trust_remote_code", False),
        "low_cpu_mem_usage": True,
    }
    quantization_config = build_quantization_config(cfg)
    if quantization_config is not None:
        model_kwargs["quantization_config"] = quantization_config

    with torch.no_grad():
        model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    model.requires_grad_(False)
    model.eval()
    return model, tokenizer


def input_device(model: Any) -> torch.device:
    embeddings = model.get_input_embeddings()
    if embeddings is not None and hasattr(embeddings, "weight"):
        return embeddings.weight.device
    return next(model.parameters()).device


def language_from_task_id(task_id: str) -> str:
    return task_id.split("/", 1)[0]


def safe_task_name(task_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", task_id)


def build_prompt(task: dict[str, Any], tokenizer: Any, cfg: dict[str, Any]) -> str:
    prompt_cfg = cfg["prompt"]
    source_column = prompt_cfg.get("source_column", "instruction")
    content = prompt_cfg.get("template", "{instruction}").format(
        task_id=task.get("task_id", ""),
        prompt=task.get("prompt", ""),
        instruction=task.get(source_column, ""),
        canonical_solution=task.get("canonical_solution", ""),
        mask_code=task.get("mask_code", ""),
        prefix_code=task.get("prefix_code", ""),
        suffix_code=task.get("suffix_code", ""),
        signature=task.get("signature", ""),
        docstring=task.get("docstring", ""),
    )
    if not prompt_cfg.get("use_chat_template", False):
        return content

    messages = []
    system_prompt = prompt_cfg.get("system")
    if system_prompt:
        messages.append({"role": "system", "content": str(system_prompt)})
    messages.append({"role": "user", "content": content})
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def generate_completion(model: Any, tokenizer: Any, prompt: str, cfg: dict[str, Any]) -> str:
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {key: value.to(input_device(model)) for key, value in inputs.items()}

    gen_cfg = cfg["generation"]
    do_sample = bool(gen_cfg.get("do_sample", False))
    generate_kwargs: dict[str, Any] = {
        "max_new_tokens": int(gen_cfg.get("max_new_tokens", 1024)),
        "do_sample": do_sample,
        "repetition_penalty": float(gen_cfg.get("repetition_penalty", 1.0)),
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        generate_kwargs["temperature"] = float(gen_cfg.get("temperature", 0.2))
        generate_kwargs["top_p"] = float(gen_cfg.get("top_p", 0.95))

    stop_strings = [str(item) for item in gen_cfg.get("stop_strings", []) if str(item)]
    if stop_strings:
        generate_kwargs["stopping_criteria"] = StoppingCriteriaList(
            [StopOnSubstrings(tokenizer, inputs["input_ids"].shape[-1], stop_strings)]
        )

    with torch.inference_mode():
        output_ids = model.generate(**inputs, **generate_kwargs)

    new_tokens = output_ids[0, inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def clean_generation(raw_text: str, cfg: dict[str, Any]) -> str:
    text = raw_text
    post_cfg = cfg["postprocess"]

    for marker in post_cfg.get("stop_markers", []):
        index = text.find(marker)
        if index != -1:
            text = text[:index]

    if post_cfg.get("strip_leading_code_fence", True):
        text = GENERIC_LEADING_CODE_FENCE_RE.sub("", text)
    if post_cfg.get("strip_trailing_code_fence", True):
        text = GENERIC_TRAILING_CODE_FENCE_RE.sub("", text)

    return text.strip()


def format_official_generation(task: dict[str, Any], generation: str) -> str:
    language = language_from_task_id(str(task["task_id"]))
    text = generation.strip()
    if language == "AWK" and "```" not in text:
        # McEval's AWK extractor assumes either a fenced bash block or a
        # natural-language preface followed by a blank line. Pure AWK commands
        # are valid model outputs, so wrap them without changing the command.
        return f"```bash\n{text}\n```"
    return generation


def official_row(task: dict[str, Any], generation: str) -> dict[str, Any]:
    row = dict(task)
    language = language_from_task_id(str(task["task_id"]))
    if language == "Erlang" and not row.get("module"):
        match = re.search(r"-module\(\s*([^)]+?)\s*\)\.", str(row.get("prompt", "")))
        row["module"] = match.group(1).strip().strip("'\"") if match else str(row.get("entry_point", "candidate"))
    row["raw_generation"] = [format_official_generation(task, generation)]
    return row


def write_candidate(paths: dict[str, Path], task_id: str, generation: str) -> Path:
    language = language_from_task_id(task_id)
    candidate_path = paths["candidates"] / language / f"{safe_task_name(task_id)}.txt"
    candidate_path.parent.mkdir(parents=True, exist_ok=True)
    candidate_path.write_text(generation + "\n", encoding="utf-8")
    return candidate_path


def write_official_input(paths: dict[str, Path], task: dict[str, Any], generation: str) -> Path:
    language = language_from_task_id(str(task["task_id"]))
    path = paths["official_inputs"] / f"{language}.jsonl"
    append_jsonl(path, official_row(task, generation))
    return path


def summarize(rows: list[dict[str, Any]], cfg: dict[str, Any], dataset_size: int) -> dict[str, Any]:
    language_counts: dict[str, int] = {}
    for row in rows:
        language = str(row.get("language", "unknown"))
        language_counts[language] = language_counts.get(language, 0) + 1

    generation_times = [row["generation_seconds"] for row in rows if row.get("generation_seconds") is not None]
    return {
        "run_name": cfg["run"].get("name"),
        "model": cfg["model"]["name_or_path"],
        "dtype": cfg["model"].get("dtype", "auto"),
        "quantization": cfg["quantization"].get("type", "none"),
        "dataset": cfg["dataset"]["path"],
        "subset": cfg["dataset"].get("name", "generation"),
        "split": cfg["dataset"].get("split", "test"),
        "dataset_size": dataset_size,
        "generated": len(rows),
        "language_counts": language_counts,
        "avg_generation_seconds": sum(generation_times) / len(generation_times) if generation_times else 0.0,
        "official_input_dir": str(Path(cfg["run"]["output_dir"]) / "official_inputs"),
    }


def write_summary(path: Path, rows: list[dict[str, Any]], cfg: dict[str, Any], dataset_size: int) -> None:
    path.write_text(
        json.dumps(summarize(rows, cfg, dataset_size), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    cfg = apply_overrides(load_config(args.config), args)
    validate_config(cfg)
    seed_everything(int(cfg["run"].get("seed", 0)))

    paths = prepare_output_paths(cfg)
    paths["config"].write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    dataset = load_mceval_dataset(cfg)
    validate_dataset(dataset, cfg)
    limit = cfg["run"].get("limit")
    if limit is not None:
        dataset = dataset.select(range(min(int(limit), len(dataset))))

    valid_task_ids = set(str(task_id) for task_id in dataset["task_id"])
    existing_rows = (
        load_existing_rows(paths["generations"], valid_task_ids)
        if cfg["run"].get("resume", True)
        else []
    )
    completed_task_ids = {row["task_id"] for row in existing_rows if row.get("task_id")}
    all_rows = list(existing_rows)

    if cfg["run"].get("resume", True) and len(completed_task_ids) >= len(valid_task_ids):
        write_summary(paths["summary"], all_rows, cfg, len(dataset))
        print(paths["summary"].read_text(encoding="utf-8"))
        return

    model, tokenizer = load_model_and_tokenizer(cfg)

    for task in tqdm(dataset, desc=f"McEval/{cfg['dataset'].get('name', 'generation')}"):
        task = dict(task)
        task_id = str(task["task_id"])
        if task_id in completed_task_ids:
            continue

        prompt = build_prompt(task, tokenizer, cfg)
        started = time.perf_counter()
        raw_generation = generate_completion(model, tokenizer, prompt, cfg)
        generation_seconds = time.perf_counter() - started
        cleaned = clean_generation(raw_generation, cfg)

        candidate_path = write_candidate(paths, task_id, cleaned)
        official_input_path = write_official_input(paths, task, raw_generation)

        row = {
            "task_id": task_id,
            "language": language_from_task_id(task_id),
            "prompt": prompt,
            "raw_generation": raw_generation,
            "clean_generation": cleaned,
            "candidate_path": str(candidate_path),
            "official_input_path": str(official_input_path),
            "generation_seconds": generation_seconds,
        }
        append_jsonl(paths["generations"], row)
        all_rows.append(row)
        completed_task_ids.add(task_id)

        write_summary(paths["summary"], all_rows, cfg, len(dataset))
        tqdm.write(f"{task_id}: generated ({len(all_rows)}/{len(dataset)})")

    write_summary(paths["summary"], all_rows, cfg, len(dataset))
    print(paths["summary"].read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
