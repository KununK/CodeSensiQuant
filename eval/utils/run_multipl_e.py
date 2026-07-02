from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import subprocess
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
    parser = argparse.ArgumentParser(description="Evaluate a Hugging Face model on MultiPL-E.")
    parser.add_argument("--config", default="eval/utils/multipl_e.yaml")
    parser.add_argument("--model", default=None)
    parser.add_argument("--dtype", default=None, choices=sorted(DTYPES))
    parser.add_argument("--quantization", default=None, choices=sorted(QUANTIZATION_TYPES))
    parser.add_argument("--dataset-name", default=None, help="MultiPL-E config name, e.g. humaneval-cpp.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Disable resume and clear output_dir before running.",
    )
    parser.add_argument(
        "--skip-execution",
        action="store_true",
        help="Generate candidates only. Useful for languages that need the official MultiPL-E container.",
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
    if args.dataset_name is not None:
        cfg["dataset"]["name"] = args.dataset_name
    if args.limit is not None:
        cfg["run"]["limit"] = args.limit
    if args.output_dir is not None:
        cfg["run"]["output_dir"] = args.output_dir
        cfg["run"]["name"] = Path(args.output_dir).name
    if args.no_resume:
        cfg["run"]["resume"] = False
    if args.skip_execution:
        cfg.setdefault("execution", {})["enabled"] = False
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

    if not cfg["dataset"].get("name"):
        raise ValueError("dataset.name is required for MultiPL-E, e.g. humaneval-cpp.")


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


def load_multipl_e_dataset(cfg: dict[str, Any]) -> Any:
    dataset_cfg = cfg["dataset"]
    kwargs: dict[str, Any] = {}
    if dataset_cfg.get("revision") is not None:
        kwargs["revision"] = dataset_cfg["revision"]
    return load_dataset(
        dataset_cfg["path"],
        dataset_cfg["name"],
        split=dataset_cfg.get("split", "test"),
        **kwargs,
    )


def validate_dataset(dataset: Any, cfg: dict[str, Any]) -> None:
    dataset_cfg = cfg["dataset"]
    required = {
        dataset_cfg.get("task_id_column", "name"),
        dataset_cfg.get("language_column", "language"),
        dataset_cfg.get("prompt_column", "prompt"),
        dataset_cfg.get("tests_column", "tests"),
    }
    if cfg["generation"].get("use_dataset_stop_tokens", True):
        required.add(dataset_cfg.get("stop_tokens_column", "stop_tokens"))

    missing = required.difference(dataset.column_names)
    if missing:
        raise ValueError(f"MultiPL-E dataset is missing required columns: {sorted(missing)}")


def normalize_string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, list):
        return [str(item) for item in value if str(item)]
    return [str(value)]


def unique_ordered(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            result.append(value)
    return result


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


def task_id(task: dict[str, Any], cfg: dict[str, Any]) -> str:
    return str(task[cfg["dataset"].get("task_id_column", "name")])


def task_language(task: dict[str, Any], cfg: dict[str, Any]) -> str:
    return str(task[cfg["dataset"].get("language_column", "language")])


def task_prompt(task: dict[str, Any], cfg: dict[str, Any]) -> str:
    return str(task[cfg["dataset"].get("prompt_column", "prompt")])


def task_tests(task: dict[str, Any], cfg: dict[str, Any]) -> str:
    return str(task[cfg["dataset"].get("tests_column", "tests")])


def task_stop_tokens(task: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    if not cfg["generation"].get("use_dataset_stop_tokens", True):
        return []
    column = cfg["dataset"].get("stop_tokens_column", "stop_tokens")
    return normalize_string_list(task.get(column))


def build_prompt(task: dict[str, Any], tokenizer: Any, cfg: dict[str, Any]) -> str:
    prompt_cfg = cfg["prompt"]
    content = prompt_cfg.get("template", "{prompt}").format(
        prompt=task_prompt(task, cfg),
        language=task_language(task, cfg),
        task_id=task_id(task, cfg),
    )
    if not prompt_cfg.get("use_chat_template", False):
        return content

    messages = []
    system_prompt = prompt_cfg.get("system")
    if system_prompt:
        messages.append({"role": "system", "content": str(system_prompt)})
    messages.append({"role": "user", "content": content})
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def generation_stop_strings(task: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    return unique_ordered(
        normalize_string_list(cfg["generation"].get("stop_strings", [])) + task_stop_tokens(task, cfg)
    )


def generate_completion(
    model: Any,
    tokenizer: Any,
    prompt: str,
    stop_strings: list[str],
    cfg: dict[str, Any],
) -> str:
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

    if stop_strings:
        generate_kwargs["stopping_criteria"] = StoppingCriteriaList(
            [StopOnSubstrings(tokenizer, inputs["input_ids"].shape[-1], stop_strings)]
        )

    with torch.inference_mode():
        output_ids = model.generate(**inputs, **generate_kwargs)

    new_tokens = output_ids[0, inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def truncate_at_stop_markers(text: str, stop_markers: list[str]) -> str:
    positions = [text.find(marker) for marker in stop_markers if marker and text.find(marker) != -1]
    if not positions:
        return text
    return text[: min(positions)]


def clean_completion(raw_text: str, stop_markers: list[str], cfg: dict[str, Any]) -> str:
    text = truncate_at_stop_markers(raw_text, stop_markers)
    post_cfg = cfg["postprocess"]

    if post_cfg.get("strip_leading_code_fence", True):
        text = GENERIC_LEADING_CODE_FENCE_RE.sub("", text)
    if post_cfg.get("strip_trailing_code_fence", True):
        text = GENERIC_TRAILING_CODE_FENCE_RE.sub("", text)

    return text.rstrip() + "\n"


def build_candidate_program(task: dict[str, Any], completion: str, cfg: dict[str, Any]) -> str:
    stop_markers = unique_ordered(
        normalize_string_list(cfg["postprocess"].get("stop_markers", [])) + task_stop_tokens(task, cfg)
    )
    return task_prompt(task, cfg) + clean_completion(completion, stop_markers, cfg) + task_tests(task, cfg)


def safe_task_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def language_extension(language: str, cfg: dict[str, Any]) -> str:
    extensions = cfg["execution"].get("language_extensions", {})
    return str(extensions.get(language, language))


def format_command(command: list[str], context: dict[str, str]) -> list[str]:
    return [str(part).format(**context) for part in command]


def run_command(
    command: list[str],
    cwd: Path,
    timeout_seconds: float,
    stdout_chars: int,
    stderr_chars: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            command,
            cwd=cwd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_seconds,
            check=False,
        )
    except FileNotFoundError as exc:
        return {
            "returncode": None,
            "stdout": "",
            "stderr": str(exc)[-stderr_chars:],
            "seconds": time.perf_counter() - started,
            "timeout": False,
            "tool_missing": True,
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "returncode": None,
            "stdout": (exc.stdout or "")[-stdout_chars:],
            "stderr": (exc.stderr or "")[-stderr_chars:],
            "seconds": timeout_seconds,
            "timeout": True,
            "tool_missing": False,
        }

    return {
        "returncode": completed.returncode,
        "stdout": (completed.stdout or "")[-stdout_chars:],
        "stderr": (completed.stderr or "")[-stderr_chars:],
        "seconds": time.perf_counter() - started,
        "timeout": False,
        "tool_missing": False,
    }


def classify_failure(stderr: str, stdout: str, default: str) -> str:
    text = f"{stderr}\n{stdout}".lower()
    if "assert" in text or "assertion" in text:
        return "assertion_error"
    if "syntax" in text or "parse error" in text:
        return "syntax_error"
    return default


def run_tests(task: dict[str, Any], program: str, cfg: dict[str, Any]) -> dict[str, Any]:
    execution_cfg = cfg["execution"]
    if not execution_cfg.get("enabled", True):
        return {
            "passed": False,
            "compile_passed": None,
            "status": "not_executed",
            "returncode": None,
            "stdout": "",
            "stderr": "",
            "test_seconds": 0.0,
        }

    language = task_language(task, cfg)
    command_cfg = execution_cfg.get("local_commands", {}).get(language)
    if not command_cfg:
        return {
            "passed": False,
            "compile_passed": None,
            "status": "unsupported_language",
            "returncode": None,
            "stdout": "",
            "stderr": f"No local execution command configured for language={language!r}.",
            "test_seconds": 0.0,
        }

    timeout_seconds = float(execution_cfg.get("timeout_seconds", 10))
    stdout_chars = int(execution_cfg.get("stdout_chars", 4000))
    stderr_chars = int(execution_cfg.get("stderr_chars", 4000))
    extension = language_extension(language, cfg)

    with tempfile.TemporaryDirectory(prefix="codesensiquant_multipl_e_") as tmpdir_text:
        tmpdir = Path(tmpdir_text)
        source_path = tmpdir / f"candidate.{extension}"
        binary_path = tmpdir / "candidate.out"
        source_path.write_text(program, encoding="utf-8")
        context = {
            "source": str(source_path),
            "binary": str(binary_path),
            "workdir": str(tmpdir),
        }

        compile_command = command_cfg.get("compile")
        total_seconds = 0.0
        if compile_command:
            compile_result = run_command(
                format_command(compile_command, context),
                tmpdir,
                timeout_seconds,
                stdout_chars,
                stderr_chars,
            )
            total_seconds += float(compile_result["seconds"])
            if compile_result["tool_missing"]:
                return {
                    "passed": False,
                    "compile_passed": False,
                    "status": "tool_missing",
                    "returncode": None,
                    "stdout": compile_result["stdout"],
                    "stderr": compile_result["stderr"],
                    "test_seconds": total_seconds,
                }
            if compile_result["timeout"]:
                return {
                    "passed": False,
                    "compile_passed": False,
                    "status": "compile_timeout",
                    "returncode": None,
                    "stdout": compile_result["stdout"],
                    "stderr": compile_result["stderr"],
                    "test_seconds": total_seconds,
                }
            if compile_result["returncode"] != 0:
                return {
                    "passed": False,
                    "compile_passed": False,
                    "status": classify_failure(
                        compile_result["stderr"], compile_result["stdout"], "compile_error"
                    ),
                    "returncode": compile_result["returncode"],
                    "stdout": compile_result["stdout"],
                    "stderr": compile_result["stderr"],
                    "test_seconds": total_seconds,
                }

        run_command_cfg = command_cfg.get("run")
        if not run_command_cfg:
            raise ValueError(f"execution.local_commands.{language}.run is required.")

        run_result = run_command(
            format_command(run_command_cfg, context),
            tmpdir,
            timeout_seconds,
            stdout_chars,
            stderr_chars,
        )
        total_seconds += float(run_result["seconds"])
        if run_result["tool_missing"]:
            status = "tool_missing"
        elif run_result["timeout"]:
            status = "timeout"
        elif run_result["returncode"] == 0:
            status = "pass"
        else:
            status = classify_failure(run_result["stderr"], run_result["stdout"], "runtime_error")

    return {
        "passed": status == "pass",
        "compile_passed": bool(compile_command),
        "status": status,
        "returncode": run_result["returncode"],
        "stdout": run_result["stdout"],
        "stderr": run_result["stderr"],
        "test_seconds": total_seconds,
    }


def summarize(rows: list[dict[str, Any]], cfg: dict[str, Any], dataset_size: int) -> dict[str, Any]:
    total = len(rows)
    passed = sum(1 for row in rows if row.get("passed"))
    compile_values = [row.get("compile_passed") for row in rows if row.get("compile_passed") is not None]
    compile_passed = sum(1 for value in compile_values if value)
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
        "dataset_name": cfg["dataset"].get("name"),
        "split": cfg["dataset"].get("split", "test"),
        "prompt_protocol": "multipl_e_prompt_completion",
        "use_chat_template": bool(cfg["prompt"].get("use_chat_template", False)),
        "execution_enabled": bool(cfg["execution"].get("enabled", True)),
        "dataset_size": dataset_size,
        "evaluated": total,
        "passed": passed,
        "pass_at_1": passed / total if total else 0.0,
        "compile_success_rate": compile_passed / len(compile_values) if compile_values else None,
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

    dataset = load_multipl_e_dataset(cfg)
    validate_dataset(dataset, cfg)
    limit = cfg["run"].get("limit")
    if limit is not None:
        dataset = dataset.select(range(min(int(limit), len(dataset))))

    valid_task_ids = {task_id(row, cfg) for row in dataset}
    existing_rows = (
        load_existing_rows(paths["results"], valid_task_ids)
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

    for task in tqdm(dataset, desc=f"MultiPL-E/{cfg['dataset'].get('name')}"):
        current_task_id = task_id(task, cfg)
        if current_task_id in completed_task_ids:
            continue

        prompt = build_prompt(task, tokenizer, cfg)
        stop_strings = generation_stop_strings(task, cfg)
        started = time.perf_counter()
        completion = generate_completion(model, tokenizer, prompt, stop_strings, cfg)
        generation_seconds = time.perf_counter() - started

        stop_markers = unique_ordered(
            normalize_string_list(cfg["postprocess"].get("stop_markers", [])) + task_stop_tokens(task, cfg)
        )
        clean_completion_text = clean_completion(completion, stop_markers, cfg)
        program = build_candidate_program(task, completion, cfg)

        extension = language_extension(task_language(task, cfg), cfg)
        candidate_path = paths["candidates"] / f"{safe_task_name(current_task_id)}.{extension}"
        candidate_path.write_text(program, encoding="utf-8")

        test_result = run_tests(task, program, cfg)

        generation_row = {
            "task_id": current_task_id,
            "language": task_language(task, cfg),
            "prompt": task_prompt(task, cfg),
            "raw_completion": completion,
            "clean_completion": clean_completion_text,
            "stop_strings": stop_strings,
            "candidate_path": str(candidate_path),
            "generation_seconds": generation_seconds,
        }
        append_jsonl(paths["generations"], generation_row)

        result_row = {
            "task_id": current_task_id,
            "language": task_language(task, cfg),
            "passed": test_result["passed"],
            "compile_passed": test_result["compile_passed"],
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
        completed_task_ids.add(current_task_id)

        summary = summarize(all_rows, cfg, len(dataset))
        write_summary(paths["summary"], all_rows, cfg, len(dataset))
        tqdm.write(
            f"{current_task_id}: {result_row['status']} | "
            f"pass@1={summary['pass_at_1']:.3f} ({summary['passed']}/{summary['evaluated']})"
        )

    write_summary(paths["summary"], all_rows, cfg, len(dataset))
    print(paths["summary"].read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
