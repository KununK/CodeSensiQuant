from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList


REQUIRED_COLUMNS = {
    "task_id",
    "complete_prompt",
    "instruct_prompt",
    "canonical_solution",
    "code_prompt",
    "test",
    "entry_point",
}
BCB_SPLITS = {"complete", "instruct"}
QUANTIZATION_TYPES = {"none", "bnb_int8", "bnb_nf4"}
CODE_FENCE_RE = re.compile(r"```(?:python|py)?[ \t]*\r?\n?(.*?)```", re.IGNORECASE | re.DOTALL)
LEADING_CODE_FENCE_RE = re.compile(r"^\s*```(?:python|py)?[ \t]*\r?\n?", re.IGNORECASE)
TRAILING_CODE_FENCE_RE = re.compile(r"\r?\n?```\s*$")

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
    parser = argparse.ArgumentParser(description="Evaluate a Hugging Face model on BigCodeBench.")
    parser.add_argument("--config", default="eval/utils/bigcodebench.yaml")
    parser.add_argument("--model", default=None)
    parser.add_argument("--dtype", default=None, choices=sorted(DTYPES))
    parser.add_argument("--quantization", default=None, choices=sorted(QUANTIZATION_TYPES))
    parser.add_argument("--bcb-split", default=None, choices=sorted(BCB_SPLITS))
    parser.add_argument("--dataset-split", default=None)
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
    if args.bcb_split is not None:
        cfg["prompt"]["bcb_split"] = args.bcb_split
    if args.dataset_split is not None:
        cfg["dataset"]["split"] = args.dataset_split
    if args.limit is not None:
        cfg["run"]["limit"] = args.limit
    if args.output_dir is not None:
        cfg["run"]["output_dir"] = args.output_dir
        cfg["run"]["name"] = Path(args.output_dir).name
    if args.no_resume:
        cfg["run"]["resume"] = False
    return cfg


def validate_config(cfg: dict[str, Any]) -> None:
    for key in ("run", "dataset", "model", "quantization", "generation", "prompt", "postprocess", "execution"):
        if key not in cfg:
            raise ValueError(f"Missing required config section: {key}")

    dtype = cfg["model"].get("dtype", "auto")
    if dtype not in DTYPES:
        raise ValueError(f"Unsupported dtype {dtype!r}; choose from {sorted(DTYPES)}")

    quantization_type = cfg["quantization"].get("type", "none")
    if quantization_type not in QUANTIZATION_TYPES:
        raise ValueError(
            f"Unsupported quantization.type {quantization_type!r}; choose from {sorted(QUANTIZATION_TYPES)}"
        )

    bcb_split = cfg["prompt"].get("bcb_split", "instruct")
    if bcb_split not in BCB_SPLITS:
        raise ValueError(f"Unsupported prompt.bcb_split {bcb_split!r}; choose from {sorted(BCB_SPLITS)}")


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
        "samples": output_dir / "samples.jsonl",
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


def load_bigcodebench_dataset(cfg: dict[str, Any]) -> Any:
    dataset_cfg = cfg["dataset"]
    return load_dataset(
        dataset_cfg["path"],
        split=dataset_cfg.get("split", "v0.1.4"),
    )


def validate_dataset(dataset: Any) -> None:
    missing = REQUIRED_COLUMNS.difference(dataset.column_names)
    if missing:
        raise ValueError(f"BigCodeBench dataset is missing required columns: {sorted(missing)}")


def bigcodebench_task(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "task_id": str(row["task_id"]),
        "complete_prompt": str(row["complete_prompt"]),
        "instruct_prompt": str(row["instruct_prompt"]),
        "canonical_solution": str(row["canonical_solution"]),
        "code_prompt": str(row["code_prompt"]),
        "test": str(row["test"]),
        "entry_point": str(row["entry_point"]),
        "libs": str(row.get("libs", "")),
        "raw_row": row,
    }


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


def render_user_prompt(task: dict[str, Any], cfg: dict[str, Any]) -> str:
    bcb_split = cfg["prompt"].get("bcb_split", "instruct")
    if bcb_split == "complete":
        return task["complete_prompt"]
    if bcb_split == "instruct":
        return task["instruct_prompt"]
    raise ValueError(f"Unsupported prompt.bcb_split: {bcb_split}")


def build_prompt(task: dict[str, Any], tokenizer: Any, cfg: dict[str, Any]) -> str:
    prompt_cfg = cfg["prompt"]
    user_prompt = render_user_prompt(task, cfg)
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
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def generate_completion(model: Any, tokenizer: Any, prompt: str, cfg: dict[str, Any]) -> str:
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {key: value.to(input_device(model)) for key, value in inputs.items()}

    gen_cfg = cfg["generation"]
    do_sample = bool(gen_cfg.get("do_sample", False))
    generate_kwargs: dict[str, Any] = {
        "max_new_tokens": int(gen_cfg.get("max_new_tokens", 1280)),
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

    if post_cfg.get("extract_code_fence", True):
        match = CODE_FENCE_RE.search(text)
        if match:
            text = match.group(1)

    if post_cfg.get("strip_leading_code_fence", True):
        text = LEADING_CODE_FENCE_RE.sub("", text)
    if post_cfg.get("strip_trailing_code_fence", True):
        text = TRAILING_CODE_FENCE_RE.sub("", text)

    return text.strip()


def has_entrypoint_def(code: str, entry_point: str) -> bool:
    return re.search(rf"(^|\n)def\s+{re.escape(entry_point)}\s*\(", code) is not None


def indent_body(text: str) -> str:
    if not text.strip():
        return "    pass\n"
    return textwrap.indent(text.rstrip(), "    ") + "\n"


def build_candidate_source(task: dict[str, Any], raw_generation: str, cfg: dict[str, Any]) -> str:
    bcb_split = cfg["prompt"].get("bcb_split", "instruct")
    cleaned = clean_generation(raw_generation, cfg)
    entry_point = task["entry_point"]

    if bcb_split == "complete":
        if has_entrypoint_def(cleaned, entry_point):
            return cleaned.rstrip() + "\n"
        return task["complete_prompt"].rstrip() + "\n" + cleaned.rstrip() + "\n"

    if bcb_split == "instruct":
        code_prompt = task["code_prompt"].rstrip()
        if has_entrypoint_def(cleaned, entry_point):
            return code_prompt + "\n    pass\n\n" + cleaned.rstrip() + "\n"
        return code_prompt + "\n" + indent_body(cleaned)

    raise ValueError(f"Unsupported prompt.bcb_split: {bcb_split}")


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


def build_check_program(task: dict[str, Any], source: str) -> str:
    return (
        "import unittest\n\n"
        + source.rstrip()
        + "\n\n"
        + task["test"].rstrip()
        + "\n\n"
        + "if __name__ == '__main__':\n"
        + "    unittest.main()\n"
    )


def run_tests(task: dict[str, Any], source: str, cfg: dict[str, Any]) -> dict[str, Any]:
    execution_cfg = cfg["execution"]
    if not execution_cfg.get("enabled", True):
        return {
            "passed": False,
            "compile_passed": True,
            "status": "not_run",
            "returncode": None,
            "stdout": "",
            "stderr": "",
            "test_seconds": None,
        }

    timeout_seconds = float(execution_cfg.get("timeout_seconds", 30))
    stdout_chars = int(execution_cfg.get("stdout_chars", 4000))
    stderr_chars = int(execution_cfg.get("stderr_chars", 4000))

    with tempfile.TemporaryDirectory(prefix="codesensiquant_bigcodebench_") as tmpdir:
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
        elif "ModuleNotFoundError" in stderr or "ImportError" in stderr:
            status = "missing_dependency"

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
        "dataset_split": cfg["dataset"].get("split", "v0.1.4"),
        "bcb_split": cfg["prompt"].get("bcb_split", "instruct"),
        "use_chat_template": bool(cfg["prompt"].get("use_chat_template", False)),
        "local_execution_enabled": bool(cfg["execution"].get("enabled", True)),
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

    dataset = load_bigcodebench_dataset(cfg)
    validate_dataset(dataset)
    limit = cfg["run"].get("limit")
    if limit is not None:
        dataset = dataset.select(range(min(int(limit), len(dataset))))

    tasks = [bigcodebench_task(dict(row)) for row in dataset]
    valid_task_ids = {task["task_id"] for task in tasks}
    existing_rows = (
        load_existing_rows(paths["results"], valid_task_ids)
        if cfg["run"].get("resume", True)
        else []
    )
    completed_task_ids = {row["task_id"] for row in existing_rows if row.get("task_id")}
    all_rows = list(existing_rows)

    if cfg["run"].get("resume", True) and len(completed_task_ids) >= len(valid_task_ids):
        write_summary(paths["summary"], all_rows, cfg, len(tasks))
        print(paths["summary"].read_text(encoding="utf-8"))
        return

    model, tokenizer = load_model_and_tokenizer(cfg)

    for task in tqdm(tasks, desc=f"BigCodeBench/{cfg['prompt'].get('bcb_split', 'instruct')}"):
        task_id = task["task_id"]
        if task_id in completed_task_ids:
            continue

        prompt = build_prompt(task, tokenizer, cfg)
        started = time.perf_counter()
        raw_generation = generate_completion(model, tokenizer, prompt, cfg)
        generation_seconds = time.perf_counter() - started

        clean_generation_text = clean_generation(raw_generation, cfg)
        source = build_candidate_source(task, raw_generation, cfg)
        source_compile_passed, source_compile_error = compile_status(source)
        candidate_path = paths["candidates"] / f"{safe_task_name(task_id)}.py"
        candidate_path.write_text(source, encoding="utf-8")
        test_result = run_tests(task, source, cfg)

        generation_row = {
            "task_id": task_id,
            "entry_point": task["entry_point"],
            "libs": task["libs"],
            "bcb_split": cfg["prompt"].get("bcb_split", "instruct"),
            "model_prompt": prompt,
            "raw_generation": raw_generation,
            "clean_generation": clean_generation_text,
            "source_compile_passed": source_compile_passed,
            "source_compile_error": source_compile_error,
            "candidate_path": str(candidate_path),
            "generation_seconds": generation_seconds,
        }
        append_jsonl(paths["generations"], generation_row)
        append_jsonl(paths["samples"], {"task_id": task_id, "solution": source})

        result_row = {
            "task_id": task_id,
            "entry_point": task["entry_point"],
            "libs": task["libs"],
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
