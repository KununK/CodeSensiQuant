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
from pathlib import Path
from typing import Any

import torch
import yaml
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList


QUANTIZATION_TYPES = {"none", "bnb_int8", "bnb_nf4"}
PROMPT_PROTOCOLS = {"google_official", "template"}
PROMPT_TEST_POLICIES = {"none", "one", "all"}
CODE_FENCE_RE = re.compile(r"```(?:python|py)?[ \t]*\r?\n?(.*?)```", re.IGNORECASE | re.DOTALL)
LEADING_CODE_FENCE_RE = re.compile(r"^\s*```(?:python|py)?[ \t]*\r?\n?", re.IGNORECASE)
TRAILING_CODE_FENCE_RE = re.compile(r"\r?\n?```\s*$")
WRAPPER_CALL_NAMES = {
    "abs",
    "all",
    "any",
    "bool",
    "dict",
    "float",
    "int",
    "len",
    "list",
    "max",
    "min",
    "round",
    "set",
    "sorted",
    "str",
    "sum",
    "tuple",
}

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
    parser = argparse.ArgumentParser(description="Evaluate a Hugging Face model on MBPP+.")
    parser.add_argument("--config", default="eval/utils/mbppplus.yaml")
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

    prompt_cfg = cfg["prompt"]
    protocol = prompt_cfg.get("protocol", "google_official")
    if protocol not in PROMPT_PROTOCOLS:
        raise ValueError(f"Unsupported prompt.protocol {protocol!r}; choose from {sorted(PROMPT_PROTOCOLS)}")

    test_policy = prompt_cfg.get("test_policy", "all")
    if test_policy not in PROMPT_TEST_POLICIES:
        raise ValueError(
            f"Unsupported prompt.test_policy {test_policy!r}; choose from {sorted(PROMPT_TEST_POLICIES)}"
        )


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_output_paths(cfg: dict[str, Any]) -> dict[str, Path]:
    output_dir = Path(cfg["run"]["output_dir"])
    if not cfg["run"].get("resume", True) and output_dir.exists():
        shutil.rmtree(output_dir)

    candidates_dir = output_dir / "candidates"
    candidates_dir.mkdir(parents=True, exist_ok=True)
    return {
        "output": output_dir,
        "candidates": candidates_dir,
        "generations": output_dir / "generations.jsonl",
        "results": output_dir / "results.jsonl",
        "summary": output_dir / "summary.json",
        "config": output_dir / "config.resolved.yaml",
    }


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


def load_mbpp_dataset(cfg: dict[str, Any]) -> Any:
    dataset_cfg = cfg["dataset"]
    kwargs: dict[str, Any] = {}
    if dataset_cfg.get("name") is not None:
        kwargs["name"] = dataset_cfg["name"]
    return load_dataset(
        dataset_cfg["path"],
        split=dataset_cfg.get("split", "test"),
        **kwargs,
    )


def first_existing_column(row: dict[str, Any], columns: list[str]) -> str:
    for column in columns:
        value = row.get(column)
        if value is not None:
            return str(value)
    raise ValueError(f"None of the configured columns exist in row: {columns}")


def normalize_string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    return [str(value)]


def infer_function_name(test_list: list[str]) -> str:
    for test in test_list:
        matches = re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", test)
        for name in matches:
            if name not in WRAPPER_CALL_NAMES:
                return name
        if matches:
            return matches[0]

    for test in test_list:
        match = re.search(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", test)
        if match:
            return match.group(1)

    return ""


def mbpp_task(row: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    dataset_cfg = cfg["dataset"]
    prompt_text = first_existing_column(row, list(dataset_cfg.get("prompt_columns", ["prompt", "text"])))
    test_list = normalize_string_list(row.get(dataset_cfg.get("test_list_column", "test_list")))
    challenge_tests = normalize_string_list(row.get(dataset_cfg.get("challenge_test_list_column", "challenge_test_list")))
    test_setup = "\n".join(normalize_string_list(row.get(dataset_cfg.get("test_setup_column", "test_setup_code"))))
    test_imports = "\n".join(normalize_string_list(row.get(dataset_cfg.get("test_imports_column", "test_imports"))))
    task_id_column = dataset_cfg.get("task_id_column", "task_id")
    solution = row.get(dataset_cfg.get("code_column", "code"))
    plus_test = row.get(dataset_cfg.get("test_column", "test"))
    function_name = infer_function_name(test_list)
    return {
        "task_id": str(row.get(task_id_column)),
        "prompt": prompt_text,
        "function_name": function_name,
        "solution": str(solution) if solution is not None else "",
        "test_list": test_list,
        "challenge_test_list": challenge_tests,
        "plus_test": str(plus_test) if plus_test is not None else "",
        "test_setup": test_setup,
        "test_imports": test_imports,
        "raw_row": row,
    }


def validate_dataset(dataset: Any, cfg: dict[str, Any]) -> None:
    dataset_cfg = cfg["dataset"]
    columns = set(dataset.column_names)
    prompt_columns = set(dataset_cfg.get("prompt_columns", ["prompt", "text"]))
    if not prompt_columns.intersection(columns):
        raise ValueError(f"MBPP+ dataset is missing prompt columns: {sorted(prompt_columns)}")
    for column in (dataset_cfg.get("task_id_column", "task_id"), dataset_cfg.get("test_list_column", "test_list")):
        if column not in columns:
            raise ValueError(f"MBPP+ dataset is missing required column: {column}")
    if cfg["execution"].get("use_plus_test", True):
        test_column = dataset_cfg.get("test_column", "test")
        if test_column not in columns:
            raise ValueError(f"MBPP+ dataset is missing configured plus test column: {test_column}")


def load_few_shot_examples(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    few_shot_cfg = cfg["prompt"].get("few_shot", {})
    if not few_shot_cfg.get("enabled", False):
        return []

    dataset_cfg = cfg["dataset"]
    kwargs: dict[str, Any] = {}
    if dataset_cfg.get("name") is not None:
        kwargs["name"] = dataset_cfg["name"]

    split = few_shot_cfg.get("split", "prompt")
    dataset = load_dataset(dataset_cfg["path"], split=split, **kwargs)
    validate_dataset(dataset, cfg)
    examples = [mbpp_task(dict(row), cfg) for row in dataset]

    task_ids = [str(task_id) for task_id in few_shot_cfg.get("task_ids", [])]
    if task_ids:
        by_task_id = {example["task_id"]: example for example in examples}
        missing = [task_id for task_id in task_ids if task_id not in by_task_id]
        if missing:
            raise ValueError(f"Few-shot task_ids not found in MBPP+ {split!r} split: {missing}")
        examples = [by_task_id[task_id] for task_id in task_ids]

    max_examples = few_shot_cfg.get("max_examples")
    if max_examples is not None:
        examples = examples[: int(max_examples)]

    for example in examples:
        if not example["solution"].strip():
            raise ValueError(
                f"Few-shot example task_id={example['task_id']} has no solution; "
                f"check dataset.code_column"
            )
        if not example["test_list"]:
            raise ValueError(f"Few-shot example task_id={example['task_id']} has empty test_list")

    return examples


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


def prompt_tests(task: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    prompt_cfg = cfg["prompt"]
    policy = prompt_cfg.get("test_policy", "all")
    tests = list(task["test_list"])
    if policy == "none":
        return []
    if policy == "one":
        return tests[:1]
    if policy == "all":
        return tests
    raise ValueError(f"Unsupported prompt.test_policy: {policy}")


def format_google_official_block(
    task: dict[str, Any],
    cfg: dict[str, Any],
    *,
    include_solution: bool,
) -> str:
    prompt_cfg = cfg["prompt"]
    tests = "\n".join(prompt_tests(task, cfg))
    begin_marker = prompt_cfg.get("begin_marker", "[BEGIN]")
    done_marker = prompt_cfg.get("done_marker", "[DONE]")
    block = (
        "You are an expert Python programmer, and here is your task: "
        f"{task['prompt'].strip()} Your code should pass these tests:\n\n"
        f"{tests}\n"
        f"{begin_marker}\n"
    )
    if include_solution:
        block += task["solution"].strip() + "\n" + done_marker + "\n"
    return block


def render_user_prompt(task: dict[str, Any], cfg: dict[str, Any], few_shots: list[dict[str, Any]]) -> str:
    prompt_cfg = cfg["prompt"]
    protocol = prompt_cfg.get("protocol", "google_official")

    if protocol == "google_official":
        blocks = [
            format_google_official_block(example, cfg, include_solution=True).rstrip()
            for example in few_shots
        ]
        blocks.append(format_google_official_block(task, cfg, include_solution=False).rstrip())
        return "\n\n".join(blocks) + "\n"

    if protocol == "template":
        tests = "\n".join(prompt_tests(task, cfg))
        return (
            prompt_cfg["template"]
            .format(prompt=task["prompt"], function_name=task["function_name"], tests=tests)
            .rstrip()
            + "\n"
        )

    raise ValueError(f"Unsupported prompt.protocol: {protocol}")


def build_prompt(
    task: dict[str, Any],
    tokenizer: Any,
    cfg: dict[str, Any],
    few_shots: list[dict[str, Any]],
) -> str:
    prompt_cfg = cfg["prompt"]
    user_prompt = render_user_prompt(task, cfg, few_shots)
    if not prompt_cfg.get("use_chat_template", False):
        return user_prompt

    if not hasattr(tokenizer, "apply_chat_template") or tokenizer.chat_template is None:
        raise ValueError(
            "prompt.use_chat_template=true, but this tokenizer does not provide a chat template. "
            "Set prompt.use_chat_template=false for base/completion models."
        )

    system_prompt = str(prompt_cfg.get("system", "")).strip()
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt.rstrip()})
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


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

    stop_strings = list(gen_cfg.get("stop_strings", []))
    if stop_strings:
        generate_kwargs["stopping_criteria"] = StoppingCriteriaList(
            [StopOnSubstrings(tokenizer, inputs["input_ids"].shape[-1], stop_strings)]
        )

    with torch.inference_mode():
        output_ids = model.generate(**inputs, **generate_kwargs)

    new_tokens = output_ids[0, inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def clean_completion(raw_text: str, cfg: dict[str, Any]) -> str:
    text = raw_text
    post_cfg = cfg["postprocess"]

    if post_cfg.get("extract_between_markers", True):
        begin_marker = post_cfg.get("begin_marker", "[BEGIN]")
        done_marker = post_cfg.get("done_marker", "[DONE]")
        if begin_marker and begin_marker in text:
            text = text.split(begin_marker, 1)[1]
        if done_marker and done_marker in text:
            text = text.split(done_marker, 1)[0]

    if post_cfg.get("extract_code_fence", True):
        match = CODE_FENCE_RE.search(text)
        if match:
            text = match.group(1)

    for marker in post_cfg.get("stop_markers", []):
        index = text.find(marker)
        if index != -1:
            text = text[:index]

    if post_cfg.get("strip_leading_code_fence", True):
        text = LEADING_CODE_FENCE_RE.sub("", text)
    if post_cfg.get("strip_trailing_code_fence", True):
        text = TRAILING_CODE_FENCE_RE.sub("", text)

    return text.strip() + "\n"


def build_candidate_source(task: dict[str, Any], completion: str, cfg: dict[str, Any]) -> str:
    return clean_completion(completion, cfg)


def compile_status(source: str) -> tuple[bool, str]:
    try:
        compile(source, "<candidate>", "exec")
    except SyntaxError as exc:
        return False, f"{type(exc).__name__}: {exc}"
    return True, ""


def subprocess_output_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def build_check_program(task: dict[str, Any], source: str, cfg: dict[str, Any]) -> str:
    if cfg["execution"].get("use_plus_test", True) and task["plus_test"].strip():
        return source.rstrip() + "\n\n" + task["plus_test"].rstrip() + "\n"

    tests = list(task["test_list"])
    if cfg["execution"].get("include_challenge_tests", False):
        tests.extend(task["challenge_test_list"])

    setup_blocks = [task["test_imports"], task["test_setup"]]
    return (
        "\n".join(block for block in setup_blocks if block.strip()).rstrip()
        + "\n\n"
        + source.rstrip()
        + "\n\n"
        + "\n".join(tests).rstrip()
        + "\n"
    )


def run_tests(task: dict[str, Any], source: str, cfg: dict[str, Any]) -> dict[str, Any]:
    execution_cfg = cfg["execution"]
    timeout_seconds = float(execution_cfg.get("timeout_seconds", 10))
    stdout_chars = int(execution_cfg.get("stdout_chars", 4000))
    stderr_chars = int(execution_cfg.get("stderr_chars", 4000))

    with tempfile.TemporaryDirectory(prefix="codesensiquant_mbppplus_") as tmpdir:
        program_path = Path(tmpdir) / "candidate_check.py"
        program_path.write_text(build_check_program(task, source, cfg), encoding="utf-8")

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
            stdout = subprocess_output_text(exc.stdout)
            stderr = subprocess_output_text(exc.stderr)
            return {
                "passed": False,
                "compile_passed": True,
                "status": "timeout",
                "returncode": None,
                "stdout": stdout[-stdout_chars:],
                "stderr": stderr[-stderr_chars:],
                "test_seconds": timeout_seconds,
            }

    stdout = subprocess_output_text(completed.stdout)
    stderr = subprocess_output_text(completed.stderr)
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
        "stdout": stdout[-stdout_chars:],
        "stderr": stderr[-stderr_chars:],
        "test_seconds": time.perf_counter() - started,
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
        "dataset_config": cfg["dataset"].get("name"),
        "split": cfg["dataset"].get("split", "test"),
        "prompt_protocol": cfg["prompt"].get("protocol", "google_official"),
        "use_chat_template": bool(cfg["prompt"].get("use_chat_template", False)),
        "prompt_test_policy": cfg["prompt"].get("test_policy", "all"),
        "include_tests_in_prompt": cfg["prompt"].get("test_policy", "all") != "none",
        "test_execution": "plus_test" if cfg["execution"].get("use_plus_test", True) else "test_list",
        "plus_test_column": cfg["dataset"].get("test_column", "test"),
        "few_shot_enabled": bool(cfg["prompt"].get("few_shot", {}).get("enabled", False)),
        "few_shot_task_ids": cfg["prompt"].get("few_shot", {}).get("task_ids", []),
        "function_name_source": "test_list",
        "include_challenge_tests": bool(cfg["execution"].get("include_challenge_tests", False)),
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

    dataset = load_mbpp_dataset(cfg)
    validate_dataset(dataset, cfg)
    limit = cfg["run"].get("limit")
    if limit is not None:
        dataset = dataset.select(range(min(int(limit), len(dataset))))

    tasks = [mbpp_task(dict(row), cfg) for row in dataset]
    valid_task_ids = {task["task_id"] for task in tasks}
    existing_rows = (
        load_existing_rows(paths["results"], valid_task_ids)
        if cfg["run"].get("resume", True)
        else []
    )
    completed_task_ids = {row["task_id"] for row in existing_rows if row.get("task_id")}
    all_rows = list(existing_rows)

    few_shots = load_few_shot_examples(cfg)
    model, tokenizer = load_model_and_tokenizer(cfg)

    for task in tqdm(tasks, desc="MBPP+"):
        task_id = task["task_id"]
        if task_id in completed_task_ids:
            continue

        prompt = build_prompt(task, tokenizer, cfg, few_shots)
        started = time.perf_counter()
        completion = generate_completion(model, tokenizer, prompt, cfg)
        generation_seconds = time.perf_counter() - started

        clean_completion_text = clean_completion(completion, cfg)
        source = build_candidate_source(task, completion, cfg)
        source_compile_passed, source_compile_error = compile_status(source)
        candidate_path = paths["candidates"] / f"{safe_task_name(task_id)}.py"
        candidate_path.write_text(source, encoding="utf-8")
        test_result = run_tests(task, source, cfg)

        generation_row = {
            "task_id": task_id,
            "function_name": task["function_name"],
            "prompt": task["prompt"],
            "model_prompt": prompt,
            "prompt_tests": prompt_tests(task, cfg),
            "few_shot_task_ids": [example["task_id"] for example in few_shots],
            "tests": task["test_list"],
            "plus_test_chars": len(task["plus_test"]),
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
            "function_name": task["function_name"],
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

        summary = summarize(all_rows, cfg, len(tasks))
        write_summary(paths["summary"], all_rows, cfg, len(tasks))
        tqdm.write(
            f"{task_id}: {result_row['status']} | "
            f"pass@1={summary['pass_at_1']:.3f} ({summary['passed']}/{summary['evaluated']})"
        )

    write_summary(paths["summary"], all_rows, cfg, len(tasks))
    print(paths["summary"].read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
