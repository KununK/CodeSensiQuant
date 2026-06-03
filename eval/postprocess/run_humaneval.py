from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList


REQUIRED_COLUMNS = {"task_id", "prompt", "test", "entry_point"}
CODE_FENCE_RE = re.compile(r"```(?:python|py)?[ \t]*\r?\n?(.*?)```", re.IGNORECASE | re.DOTALL)
LEADING_CODE_FENCE_RE = re.compile(r"^\s*```(?:python|py)?[ \t]*\r?\n?", re.IGNORECASE)

DTYPES = {
    "auto": "auto",
    "fp32": torch.float32,
    "float32": torch.float32,
    "fp16": torch.float16,
    "float16": torch.float16,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
}

QUANTIZATION_TYPES = {"none", "bnb_int8", "bnb_nf4"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a Hugging Face model on HumanEval.")
    parser.add_argument("--config", default="eval/postprocess/humaneval.yaml")
    parser.add_argument("--model", default=None)
    parser.add_argument("--dtype", default=None, choices=sorted(DTYPES))
    parser.add_argument("--quantization", default=None, choices=sorted(QUANTIZATION_TYPES))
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
    if args.limit is not None:
        cfg["run"]["limit"] = args.limit
    if args.output_dir is not None:
        cfg["run"]["output_dir"] = args.output_dir
        cfg["run"]["name"] = Path(args.output_dir).name
    if args.no_resume:
        cfg["run"]["resume"] = False
    return cfg


def validate_config(cfg: dict[str, Any]) -> None:
    for key in (
        "run",
        "dataset",
        "model",
        "quantization",
        "generation",
        "prompt",
        "postprocess",
        "execution",
    ):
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


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_output_paths(cfg: dict[str, Any]) -> dict[str, Path]:
    output_dir = Path(cfg["run"]["output_dir"])
    resume = cfg["run"].get("resume", True)

    if not resume and output_dir.exists():
        shutil.rmtree(output_dir)

    results_path = output_dir / "results.jsonl"
    candidates_dir = output_dir / "candidates"
    candidates_dir.mkdir(parents=True, exist_ok=True)

    return {
        "output": output_dir,
        "candidates": candidates_dir,
        "generations": output_dir / "generations.jsonl",
        "results": results_path,
        "summary": output_dir / "summary.json",
        "config": output_dir / "config.resolved.yaml",
    }


def load_existing_rows(path: Path, valid_task_ids: set[str]) -> list[dict[str, Any]]:
    rows = read_jsonl(path)
    return [row for row in rows if row.get("task_id") in valid_task_ids]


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


def validate_dataset(dataset: Any) -> None:
    missing = REQUIRED_COLUMNS.difference(dataset.column_names)
    if missing:
        raise ValueError(f"HumanEval dataset is missing required columns: {sorted(missing)}")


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
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            **model_kwargs,
        )
    model.requires_grad_(False)
    model.eval()
    return model, tokenizer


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


def input_device(model: Any) -> torch.device:
    embeddings = model.get_input_embeddings()
    if embeddings is not None and hasattr(embeddings, "weight"):
        return embeddings.weight.device
    return next(model.parameters()).device


def build_prompt(tokenizer: Any, task_prompt: str, cfg: dict[str, Any]) -> str:
    prompt_cfg = cfg["prompt"]
    try:
        user_text = prompt_cfg["user_template"].format(
            prompt=task_prompt,
            prompt_strip=task_prompt.strip(),
        )
    except KeyError as exc:
        raise KeyError(f"prompt.user_template references unknown key: {exc}") from exc

    if prompt_cfg.get("use_chat_template", True):
        messages = [
            {"role": "system", "content": prompt_cfg["system"]},
            {"role": "user", "content": user_text},
        ]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return rendered + prompt_cfg.get("assistant_prefix", "")

    return user_text + prompt_cfg.get("assistant_prefix", "")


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


def generate_completion(model: Any, tokenizer: Any, prompt: str, cfg: dict[str, Any]) -> str:
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {key: value.to(input_device(model)) for key, value in inputs.items()}

    gen_cfg = cfg["generation"]
    do_sample = bool(gen_cfg.get("do_sample", False))
    generate_kwargs: dict[str, Any] = {
        "max_new_tokens": int(gen_cfg.get("max_new_tokens", 4096)),
        "do_sample": do_sample,
        "repetition_penalty": float(gen_cfg.get("repetition_penalty", 1.0)),
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        generate_kwargs["temperature"] = float(gen_cfg.get("temperature", 0.2))
        generate_kwargs["top_p"] = float(gen_cfg.get("top_p", 0.95))

    stop_strings = gen_cfg.get("stop_strings", [])
    if stop_strings:
        generate_kwargs["stopping_criteria"] = StoppingCriteriaList(
            [StopOnSubstrings(tokenizer, inputs["input_ids"].shape[-1], list(stop_strings))]
        )

    with torch.inference_mode():
        output_ids = model.generate(**inputs, **generate_kwargs)

    new_tokens = output_ids[0, inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def clean_completion(raw_text: str, task: dict[str, Any], cfg: dict[str, Any]) -> str:
    text = raw_text.strip("\n")
    post_cfg = cfg["postprocess"]

    if post_cfg.get("strip_markdown_fence", True):
        match = CODE_FENCE_RE.search(text)
        if match:
            text = match.group(1)
        else:
            text = LEADING_CODE_FENCE_RE.sub("", text)

    for marker in post_cfg.get("stop_markers", []):
        index = text.find(marker)
        if index != -1:
            text = text[:index]

    if post_cfg.get("handle_full_function", True):
        entry_point = re.escape(task["entry_point"])
        full_function_re = re.compile(rf"(^|\n)\s*def\s+{entry_point}\s*\(")
        if full_function_re.search(text):
            return text.rstrip() + "\n"

    if post_cfg.get("handle_repeated_prompt", True):
        prompt = task["prompt"].strip()
        if text.strip().startswith(prompt):
            text = text.strip()[len(prompt) :]

    return text.rstrip() + "\n"


def task_body_indent(task: dict[str, Any]) -> str:
    prompt = task["prompt"]
    non_empty_lines = [line for line in prompt.splitlines() if line.strip()]
    if not non_empty_lines:
        return "    "

    last_line = non_empty_lines[-1]
    leading_space_count = len(last_line) - len(last_line.lstrip(" "))
    if leading_space_count > 0:
        return " " * leading_space_count
    return "    "


def min_code_indent(text: str) -> int:
    indents: list[int] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        expanded = line.expandtabs(4)
        indents.append(len(expanded) - len(expanded.lstrip(" ")))
    return min(indents) if indents else 0


def dedent_to_min_indent(text: str) -> str:
    min_indent = min_code_indent(text)
    if min_indent <= 0:
        return text

    dedented_lines: list[str] = []
    for line in text.splitlines():
        if line.strip():
            dedented_lines.append(line.expandtabs(4)[min_indent:])
        else:
            dedented_lines.append(line)
    return "\n".join(dedented_lines).rstrip() + "\n"


def starts_like_function_body(text: str) -> bool:
    first_code_line = ""
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        first_code_line = stripped
        break

    if not first_code_line:
        return False

    body_prefixes = (
        "return",
        "for ",
        "while ",
        "if ",
        "elif ",
        "else:",
        "try:",
        "except ",
        "finally:",
        "with ",
        "assert ",
        "raise ",
        "import ",
        "from ",
        "def ",
        "class ",
        "@",
        "pass",
        "break",
        "continue",
    )
    if first_code_line.startswith(body_prefixes):
        return True

    if re.match(r"[A-Za-z_][A-Za-z0-9_]*\s*=", first_code_line):
        return True

    return False


def indent_completion_if_needed(task: dict[str, Any], completion: str) -> str:
    if not starts_like_function_body(completion):
        return completion

    indent = task_body_indent(task)
    completion = dedent_to_min_indent(completion)
    indented_lines: list[str] = []
    for line in completion.splitlines():
        if line.strip():
            indented_lines.append(indent + line)
        else:
            indented_lines.append(line)
    return "\n".join(indented_lines).rstrip() + "\n"


def build_candidate_source(task: dict[str, Any], completion: str, cfg: dict[str, Any]) -> str:
    cleaned = clean_completion(completion, task, cfg)

    if cfg["postprocess"].get("handle_full_function", True):
        entry_point = re.escape(task["entry_point"])
        full_function_re = re.compile(rf"(^|\n)\s*def\s+{entry_point}\s*\(")
        if full_function_re.search(cleaned):
            original_prompt = task["prompt"]
            prompt_def = full_function_re.search(original_prompt)
            prompt_prelude = original_prompt[: prompt_def.start()] if prompt_def else ""
            if prompt_prelude.strip() and prompt_prelude.strip() not in cleaned:
                return prompt_prelude.rstrip() + "\n\n" + cleaned
            return cleaned

    if cfg["postprocess"].get("indent_completion", True):
        cleaned = indent_completion_if_needed(task, cleaned)
    return task["prompt"].rstrip() + "\n" + cleaned


def compile_status(source: str) -> tuple[bool, str]:
    try:
        compile(source, "<candidate>", "exec")
    except SyntaxError as exc:
        return False, f"{type(exc).__name__}: {exc}"
    return True, ""


def build_check_program(task: dict[str, Any], source: str) -> str:
    return (
        source.rstrip()
        + "\n\n"
        + task["test"].rstrip()
        + "\n\n"
        + f"check({task['entry_point']})\n"
    )


def run_tests(task: dict[str, Any], source: str, cfg: dict[str, Any]) -> dict[str, Any]:
    execution_cfg = cfg["execution"]
    timeout_seconds = float(execution_cfg.get("timeout_seconds", 10))
    stdout_chars = int(execution_cfg.get("stdout_chars", 4000))
    stderr_chars = int(execution_cfg.get("stderr_chars", 4000))

    with tempfile.TemporaryDirectory(prefix="codesensiquant_humaneval_") as tmpdir:
        program_path = Path(tmpdir) / "candidate_check.py"
        program_path.write_text(build_check_program(task, source), encoding="utf-8")

        started = time.perf_counter()
        try:
            completed = subprocess.run(
                [sys.executable, "-I", str(program_path)],
                cwd=tmpdir,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            return {
                "passed": False,
                "compile_passed": True,
                "status": "timeout",
                "returncode": None,
                "stdout": (exc.stdout or "")[-stdout_chars:],
                "stderr": (exc.stderr or "")[-stderr_chars:],
                "test_seconds": timeout_seconds,
            }

    test_seconds = time.perf_counter() - started
    stderr = completed.stderr or ""

    status = "pass"
    compile_passed = True
    if completed.returncode != 0:
        status = "runtime_error"
        if "SyntaxError" in stderr or "IndentationError" in stderr:
            status = "syntax_error"
            compile_passed = False
        elif "AssertionError" in stderr:
            status = "assertion_error"

    return {
        "passed": completed.returncode == 0,
        "compile_passed": compile_passed,
        "status": status,
        "returncode": completed.returncode,
        "stdout": (completed.stdout or "")[-stdout_chars:],
        "stderr": stderr[-stderr_chars:],
        "test_seconds": test_seconds,
    }


def safe_task_name(task_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", task_id)


def summarize(rows: list[dict[str, Any]], cfg: dict[str, Any], dataset_size: int) -> dict[str, Any]:
    total = len(rows)
    passed = sum(1 for row in rows if row.get("passed"))
    compile_passed = sum(1 for row in rows if row.get("compile_passed"))

    status_counts: dict[str, int] = {}
    for row in rows:
        status = row.get("status", "unknown")
        status_counts[status] = status_counts.get(status, 0) + 1

    generation_times = [row["generation_seconds"] for row in rows if row.get("generation_seconds") is not None]
    test_times = [row["test_seconds"] for row in rows if row.get("test_seconds") is not None]

    return {
        "run_name": cfg["run"].get("name"),
        "model": cfg["model"]["name_or_path"],
        "dtype": cfg["model"].get("dtype", "auto"),
        "quantization": cfg["quantization"].get("type", "none"),
        "dataset": cfg["dataset"]["path"],
        "split": cfg["dataset"].get("split", "test"),
        "dataset_size": dataset_size,
        "evaluated": total,
        "passed": passed,
        "pass_at_1": passed / total if total else 0.0,
        "compile_success_rate": compile_passed / total if total else 0.0,
        "avg_generation_seconds": sum(generation_times) / len(generation_times) if generation_times else 0.0,
        "avg_test_seconds": sum(test_times) / len(test_times) if test_times else 0.0,
        "status_counts": status_counts,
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

    dataset = load_dataset(cfg["dataset"]["path"], split=cfg["dataset"].get("split", "test"))
    validate_dataset(dataset)

    limit = cfg["run"].get("limit")
    if limit is not None:
        dataset = dataset.select(range(min(int(limit), len(dataset))))

    valid_task_ids = set(dataset["task_id"])
    existing_rows = (
        load_existing_rows(paths["results"], valid_task_ids)
        if cfg["run"].get("resume", True)
        else []
    )
    completed_task_ids = {row["task_id"] for row in existing_rows if row.get("task_id")}
    all_rows = list(existing_rows)

    model, tokenizer = load_model_and_tokenizer(cfg)

    for task in tqdm(dataset, desc="HumanEval"):
        task_id = task["task_id"]
        if task_id in completed_task_ids:
            continue

        prompt = build_prompt(tokenizer, task["prompt"], cfg)

        started = time.perf_counter()
        completion = generate_completion(model, tokenizer, prompt, cfg)
        generation_seconds = time.perf_counter() - started

        clean_completion_text = clean_completion(completion, task, cfg)
        source = build_candidate_source(task, completion, cfg)
        source_compile_passed, source_compile_error = compile_status(source)
        candidate_path = paths["candidates"] / f"{safe_task_name(task_id)}.py"
        candidate_path.write_text(source, encoding="utf-8")

        test_result = run_tests(task, source, cfg)

        generation_row = {
            "task_id": task_id,
            "entry_point": task["entry_point"],
            "prompt": task["prompt"],
            "raw_completion": completion,
            "clean_completion": clean_completion_text,
            "source_compile_passed": source_compile_passed,
            "source_compile_error": source_compile_error,
            "candidate_path": str(candidate_path),
            "generation_seconds": generation_seconds,
        }
        append_jsonl(paths["generations"], generation_row)

        result_row = {
            "task_id": task_id,
            "entry_point": task["entry_point"],
            "passed": test_result["passed"],
            "compile_passed": test_result["compile_passed"],
            "source_compile_passed": source_compile_passed,
            "source_compile_error": source_compile_error,
            "status": test_result["status"],
            "returncode": test_result["returncode"],
            "candidate_path": str(candidate_path),
            "generation_seconds": generation_seconds,
            "test_seconds": test_result["test_seconds"],
            "stdout": test_result["stdout"],
            "stderr": test_result["stderr"],
        }
        append_jsonl(paths["results"], result_row)
        all_rows.append(result_row)
        completed_task_ids.add(task_id)

        summary = summarize(all_rows, cfg, len(dataset))
        write_summary(paths["summary"], all_rows, cfg, len(dataset))
        tqdm.write(
            f"{task_id}: {result_row['status']} | "
            f"pass@1={summary['pass_at_1']:.3f} ({summary['passed']}/{summary['evaluated']})"
        )

    write_summary(paths["summary"], all_rows, cfg, len(dataset))
    print(paths["summary"].read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
