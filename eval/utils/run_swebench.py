from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

import torch
import unidiff
import yaml
from datasets import DatasetDict, load_dataset, load_from_disk
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList


REQUIRED_COLUMNS = {"instance_id", "repo", "base_commit", "problem_statement"}
QUANTIZATION_TYPES = {"none", "bnb_int8", "bnb_nf4"}
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DTYPES = {
    "auto": "auto",
    "fp32": torch.float32,
    "float32": torch.float32,
    "fp16": torch.float16,
    "float16": torch.float16,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
}

TAG_RE = re.compile(r"<([\w-]+)>(.*?)</\1>", re.DOTALL)
FENCE_RE = re.compile(r"```(\w+)?[ \t]*\n(.*?)```", re.DOTALL)
OPEN_FENCE_RE = re.compile(r"^\s*```(\w+)?[ \t]*\n(.*)", re.DOTALL)
PATCH_PATTERN = re.compile(
    r"(?:diff[\w_. /\-]+\n)?---\s+a/(?:.*?)\n\+\+\+\s+b/(?:.*?)(?=diff |--- a/|\Z)",
    re.DOTALL,
)
PATCH_FILE_PATTERN = re.compile(
    r"---\s+(?:a/(?:.+)|/dev/null)\n\+\+\+\s+(?:b/(?:.+)|/dev/null)"
)
PATCH_HUNK_PATTERN = re.compile(
    r"@@\s+-(\d+),(\d+)\s+\+(\d+),(\d+)\s+@@(.+?)(?=diff |--- a/|@@ -|\Z)",
    re.DOTALL,
)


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
    parser = argparse.ArgumentParser(description="Generate SWE-bench patch predictions with a HF model.")
    parser.add_argument("--config", default="eval/utils/swebench_verified.yaml")
    parser.add_argument("--model", default=None)
    parser.add_argument("--dtype", default=None, choices=sorted(DTYPES))
    parser.add_argument("--quantization", default=None, choices=sorted(QUANTIZATION_TYPES))
    parser.add_argument("--dataset-name", default=None)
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
    if args.dataset_name is not None:
        cfg["dataset"]["path"] = args.dataset_name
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
    for key in ("run", "dataset", "model", "quantization", "generation", "prompt", "postprocess"):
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

    context_source = cfg.get("context", {}).get("source", "prebuilt_text")
    if context_source not in {"oracle", "prebuilt_text"}:
        raise ValueError(
            "Unsupported context.source "
            f"{context_source!r}; choose from ['oracle', 'prebuilt_text']"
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
    prompts_dir = output_dir / "prompts"
    candidates_dir.mkdir(parents=True, exist_ok=True)
    prompts_dir.mkdir(parents=True, exist_ok=True)
    return {
        "output": output_dir,
        "candidates": candidates_dir,
        "prompts": prompts_dir,
        "generations": output_dir / "generations.jsonl",
        "results": output_dir / "results.jsonl",
        "predictions": output_dir / "predictions.jsonl",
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


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_existing_rows(path: Path, valid_instance_ids: set[str]) -> list[dict[str, Any]]:
    return [row for row in read_jsonl(path) if row.get("instance_id") in valid_instance_ids]


def load_swebench_dataset(cfg: dict[str, Any]) -> Any:
    dataset_cfg = cfg["dataset"]
    dataset_path = str(dataset_cfg["path"])
    split = dataset_cfg.get("split", "test")
    local_dataset_path = Path(dataset_path)
    if not local_dataset_path.exists() and not local_dataset_path.is_absolute():
        rooted_path = PROJECT_ROOT / local_dataset_path
        if rooted_path.exists():
            local_dataset_path = rooted_path

    if dataset_cfg.get("load_from_disk", False) or local_dataset_path.exists():
        dataset = load_from_disk(str(local_dataset_path))
        if isinstance(dataset, DatasetDict):
            if split not in dataset:
                raise ValueError(
                    f"Local SWE-bench dataset {dataset_path} has splits {list(dataset)}, "
                    f"but requested split={split!r}"
                )
            return dataset[split]
        return dataset

    return load_dataset(dataset_path, split=split)


def validate_dataset(dataset: Any, cfg: dict[str, Any]) -> None:
    missing = REQUIRED_COLUMNS.difference(dataset.column_names)
    if missing:
        raise ValueError(f"SWE-bench dataset is missing required columns: {sorted(missing)}")
    if "patch" not in dataset.column_names:
        raise ValueError("Oracle-context SWE-bench evaluation requires the dataset column: patch")
    if cfg.get("context", {}).get("source", "prebuilt_text") == "prebuilt_text" and "text" not in dataset.column_names:
        raise ValueError("context.source=prebuilt_text requires the dataset column: text")


def swebench_task(row: dict[str, Any]) -> dict[str, Any]:
    language = (
        row.get("language")
        or row.get("programming_language")
        or row.get("lang")
        or row.get("repo_language")
        or ""
    )
    return {
        "instance_id": str(row["instance_id"]),
        "repo": str(row["repo"]),
        "base_commit": str(row["base_commit"]),
        "problem_statement": str(row["problem_statement"]),
        "hints_text": str(row.get("hints_text") or ""),
        "version": str(row.get("version") or ""),
        "created_at": str(row.get("created_at") or ""),
        "language": str(language),
        "gold_patch": str(row.get("patch") or ""),
        "prebuilt_text": str(row.get("text") or ""),
        "raw_row": row,
    }


def add_line_numbers(content: str) -> str:
    return "\n".join(f"{line_number} {line}" for line_number, line in enumerate(content.splitlines(), start=1))


def oracle_file_paths(gold_patch: str) -> list[str]:
    paths: list[str] = []
    seen: set[str] = set()
    if not gold_patch.strip():
        return paths

    for patched_file in unidiff.PatchSet(gold_patch):
        candidates = []
        source_file = patched_file.source_file
        target_file = patched_file.target_file
        if source_file and source_file != "/dev/null":
            candidates.append(source_file.split("a/", 1)[-1])
        if target_file and target_file != "/dev/null":
            candidates.append(target_file.split("b/", 1)[-1])

        for candidate in candidates:
            candidate = candidate.strip()
            if candidate and candidate not in seen:
                seen.add(candidate)
                paths.append(candidate)
                break
    return paths


def git_env() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("GIT_TERMINAL_PROMPT", "0")
    return env


def run_git_capture(args: list[str], cwd: str | Path) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=git_env(),
    )


def clone_urls(repo: str) -> list[str]:
    repo_name = repo.replace("/", "__")
    mirror_public_url = f"https://github.com/swe-bench-repos/{repo_name}.git"
    upstream_public_url = f"https://github.com/{repo}.git"
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    urls: list[str] = []
    if token:
        quoted_token = quote(token, safe="")
        urls.extend(
            [
                f"https://x-access-token:{quoted_token}@github.com/swe-bench-repos/{repo_name}.git",
                f"https://x-access-token:{quoted_token}@github.com/{repo}.git",
            ]
        )
    urls.extend([mirror_public_url, upstream_public_url])
    return list(dict.fromkeys(urls))


def redact_secret(text: str) -> str:
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if token:
        text = text.replace(token, "***")
        text = text.replace(quote(token, safe=""), "***")
    return text


def record_git_error(exc: subprocess.CalledProcessError) -> str:
    stderr = redact_secret((exc.stderr or "").strip())
    stdout = redact_secret((exc.stdout or "").strip())
    details = "\n".join(part for part in [stdout, stderr] if part).strip()
    return details or f"git exited with code {exc.returncode}"


def ensure_git_commit(repo_dir: Path, commit: str) -> None:
    exists = run_git_capture(["cat-file", "-e", f"{commit}^{{commit}}"], cwd=repo_dir)
    if exists.returncode == 0:
        return

    errors: list[str] = []
    fetch_commands = [
        ["fetch", "--filter=blob:none", "origin", commit],
        ["fetch", "origin", commit],
    ]
    for fetch_args in fetch_commands:
        try:
            subprocess.run(
                ["git", *fetch_args],
                cwd=str(repo_dir),
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=git_env(),
            )
        except subprocess.CalledProcessError as exc:
            errors.append(record_git_error(exc))
            continue

        exists = run_git_capture(["cat-file", "-e", f"{commit}^{{commit}}"], cwd=repo_dir)
        if exists.returncode == 0:
            return

    detail_text = "\n\n".join(errors)
    raise RuntimeError(f"Failed to fetch base commit {commit} in {repo_dir}.\n{detail_text}")


def ensure_repo_checkout(task: dict[str, Any], repo_cache_dir: Path) -> Path:
    repo_dir = repo_cache_dir / task["repo"].replace("/", "__")
    if not (repo_dir / ".git").exists():
        if repo_dir.exists():
            shutil.rmtree(repo_dir)

        last_error: subprocess.CalledProcessError | None = None
        error_messages: list[str] = []
        for url in clone_urls(task["repo"]):
            try:
                subprocess.run(
                    ["git", "clone", "--filter=blob:none", "--no-checkout", "--", url, str(repo_dir)],
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    env=git_env(),
                )
                break
            except subprocess.CalledProcessError as exc:
                last_error = exc
                error_messages.append(record_git_error(exc))
                if repo_dir.exists() and not (repo_dir / ".git").exists():
                    shutil.rmtree(repo_dir)
        else:
            detail_text = "\n\n".join(error_messages)
            raise RuntimeError(
                f"Failed to clone SWE-bench repo {task['repo']} into {repo_dir}. "
                "Check network access to github.com or set a valid GITHUB_TOKEN.\n"
                f"git clone error:\n{detail_text}"
            ) from last_error

    ensure_git_commit(repo_dir, task["base_commit"])
    return repo_dir


def decode_git_blob(data: bytes) -> str:
    if b"\0" in data[:4096]:
        return "[BINARY DATA FILE]"
    for encoding in ("utf-8", "utf-8-sig"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    try:
        return data.decode("latin-1")
    except UnicodeDecodeError:
        return "[BINARY DATA FILE]"


def read_repo_file(repo_root: str | Path, base_commit: str, relative_path: str) -> str:
    result = run_git_capture(["show", f"{base_commit}:{relative_path}"], cwd=repo_root)
    if result.returncode != 0:
        return "[FILE NOT FOUND AT BASE COMMIT]"
    return decode_git_blob(result.stdout)


def readme_files(repo_root: str | Path, base_commit: str) -> list[str]:
    result = run_git_capture(["ls-tree", "-z", "--name-only", base_commit], cwd=repo_root)
    if result.returncode != 0:
        return []
    names = result.stdout.decode("utf-8", errors="replace").split("\0")
    return sorted(
        name
        for name in names
        if name and "/" not in name and name.lower().startswith("readme")
    )


def render_code_context(files: list[tuple[str, str]], cfg: dict[str, Any]) -> str:
    context_cfg = cfg.get("context", {})
    add_lines = bool(context_cfg.get("add_line_numbers", True))
    max_file_chars = int(context_cfg.get("max_file_chars", 20000))
    max_total_chars = int(context_cfg.get("max_total_chars", 60000))

    rendered_parts: list[str] = []
    total_chars = 0
    for filename, content in files:
        if add_lines and content not in {"[FILE NOT FOUND AT BASE COMMIT]", "[BINARY DATA FILE]"}:
            content = add_line_numbers(content)
        if len(content) > max_file_chars:
            content = content[:max_file_chars].rstrip() + "\n[TRUNCATED]"

        part = f"[start of {filename}]\n{content.rstrip()}\n[end of {filename}]"
        if rendered_parts and total_chars + len(part) > max_total_chars:
            rendered_parts.append("[TRUNCATED: context budget reached]")
            break
        rendered_parts.append(part)
        total_chars += len(part)

    return "\n\n".join(rendered_parts).strip()


def build_oracle_context(task: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    context_cfg = cfg.get("context", {})
    repo_cache_dir = Path(context_cfg.get("repo_cache_dir", "eval/cache/swebench_repos"))
    repo_cache_dir.mkdir(parents=True, exist_ok=True)

    include_readme = bool(context_cfg.get("include_readme", True))
    verbose = bool(context_cfg.get("verbose_checkout", False))
    oracle_paths = oracle_file_paths(task["gold_patch"])
    files: list[tuple[str, str]] = []

    repo_root = ensure_repo_checkout(task, repo_cache_dir)
    if verbose:
        print(f"Using SWE-bench repo cache: {repo_root}")

    for relative_path in oracle_paths:
        files.append((relative_path, read_repo_file(repo_root, task["base_commit"], relative_path)))

    if include_readme:
        for readme_path in readme_files(repo_root, task["base_commit"]):
            files.append((readme_path, read_repo_file(repo_root, task["base_commit"], readme_path)))

    return {
        "context_source": "oracle",
        "context_files": oracle_paths,
        "code_context": render_code_context(files, cfg),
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
    context_source = cfg.get("context", {}).get("source", "prebuilt_text")
    if context_source == "prebuilt_text":
        task["context_source"] = "prebuilt_text"
        task["context_files"] = []
        task["code_context"] = ""
        prompt_text = task["prebuilt_text"].strip()
        if not prompt_text:
            raise ValueError(f"Empty prebuilt SWE-bench prompt text for {task['instance_id']}")
        return prompt_text

    prompt_cfg = cfg["prompt"]
    template = str(prompt_cfg["template"])

    hints_block = ""
    if prompt_cfg.get("include_hints", False) and task["hints_text"].strip():
        hints_block = "\nHints:\n" + task["hints_text"].strip() + "\n"

    language_block = ""
    if prompt_cfg.get("include_language", True) and task["language"].strip():
        language_block = f"\nPrimary language: {task['language'].strip()}\n"

    context = build_oracle_context(task, cfg)
    code_context = context["code_context"] or "[NO ORACLE CONTEXT FILES FOUND]"
    task["context_source"] = context["context_source"]
    task["context_files"] = context["context_files"]
    task["code_context"] = code_context

    return template.format(
        instance_id=task["instance_id"],
        repo=task["repo"],
        base_commit=task["base_commit"],
        version=task["version"],
        created_at=task["created_at"],
        language=task["language"],
        language_block=language_block,
        problem_statement=task["problem_statement"].strip(),
        hints_block=hints_block,
        context_source=context["context_source"],
        context_files="\n".join(f"- {path}" for path in context["context_files"]),
        code_context=code_context,
    )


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
    prompt_cfg = cfg["prompt"]
    tokenize_kwargs: dict[str, Any] = {"return_tensors": "pt"}
    max_input_tokens = prompt_cfg.get("max_input_tokens")
    if max_input_tokens is not None:
        tokenize_kwargs["truncation"] = True
        tokenize_kwargs["max_length"] = int(max_input_tokens)

    inputs = tokenizer(prompt, **tokenize_kwargs)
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

    stop_strings = [str(item) for item in gen_cfg.get("stop_strings", []) if str(item)]
    if stop_strings:
        generate_kwargs["stopping_criteria"] = StoppingCriteriaList(
            [StopOnSubstrings(tokenizer, inputs["input_ids"].shape[-1], stop_strings)]
        )

    with torch.inference_mode():
        output_ids = model.generate(**inputs, **generate_kwargs)

    new_tokens = output_ids[0, inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def strip_stop_markers(text: str, cfg: dict[str, Any]) -> str:
    for marker in cfg["postprocess"].get("stop_markers", []):
        marker = str(marker)
        index = text.find(marker)
        if index != -1:
            text = text[:index]
    return text


def extract_diff_region(text: str) -> str:
    diff_matches = []
    other_matches = []
    for code, match in TAG_RE.findall(text):
        code = (code or "").lower()
        if code in {"diff", "patch"}:
            diff_matches.append(match)
        else:
            other_matches.append(match)
    for code, match in FENCE_RE.findall(text):
        code = (code or "").lower()
        if code in {"diff", "patch"}:
            diff_matches.append(match)
        else:
            other_matches.append(match)
    if diff_matches:
        return diff_matches[0]
    if other_matches:
        return other_matches[0]
    return text.split("</s>")[0]


def strip_markdown_fence(text: str) -> str:
    match = OPEN_FENCE_RE.match(text)
    if not match:
        return text

    language = (match.group(1) or "").lower()
    body = match.group(2)
    if language and language not in {"diff", "patch"}:
        return text

    # Accept an unlabeled fence only when the body already looks like a patch.
    if not language and not (
        body.lstrip().startswith("diff --git")
        or body.lstrip().startswith("--- ")
        or PATCH_FILE_PATTERN.search(body)
    ):
        return text

    lines = body.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    if lines and lines[-1].strip() == "```":
        lines.pop()
    return "\n".join(lines)


def patch_looks_like_unified_diff(text: str) -> bool:
    return bool(PATCH_FILE_PATTERN.search(text) and "@@ -" in text)


def get_first_idx(charlist: list[str | None]) -> int:
    first_min = charlist.index("-") if "-" in charlist else len(charlist)
    first_plus = charlist.index("+") if "+" in charlist else len(charlist)
    return min(first_min, first_plus)


def get_last_idx(charlist: list[str | None]) -> int:
    char_idx = get_first_idx(list(reversed(charlist)))
    return len(charlist) - char_idx + 1


def strip_content(hunk: str) -> tuple[str, int]:
    first_chars = [None if not line else line[0] for line in hunk.split("\n")]
    first_idx = get_first_idx(first_chars)
    last_idx = get_last_idx(first_chars)
    new_lines = [line.rstrip() for line in hunk.split("\n")[first_idx:last_idx]]
    new_lines = [line if line.strip() else " " for line in new_lines]
    return "\n" + "\n".join(new_lines) + "\n", first_idx - 1


def get_hunk_stats(
    pre_start: int,
    pre_len: int,
    post_start: int,
    post_len: int,
    hunk: str,
    total_delta: int,
) -> tuple[int, int, int, int, int]:
    stats = {"context": 0, "added": 0, "subtracted": 0}
    hunk = hunk.split("\n", 1)[-1].strip("\n")
    for line in hunk.split("\n"):
        if line.startswith("-"):
            stats["subtracted"] += 1
        elif line.startswith("+"):
            stats["added"] += 1
        else:
            stats["context"] += 1
    context = stats["context"]
    added = stats["added"]
    subtracted = stats["subtracted"]
    pre_len = context + subtracted
    post_start = pre_start + total_delta
    post_len = context + added
    total_delta = total_delta + (post_len - pre_len)
    return pre_start, pre_len, post_start, post_len, total_delta


def extract_minimal_patch(model_patch: str) -> str:
    model_patch = model_patch.lstrip("\n")
    new_patch = ""
    for patch in PATCH_PATTERN.findall(model_patch):
        file_headers = PATCH_FILE_PATTERN.findall(patch)
        if not file_headers:
            continue
        total_delta = 0
        new_patch += file_headers[0] + "\n"
        for hunk in PATCH_HUNK_PATTERN.findall(patch):
            pre_start, pre_len, post_start, post_len, content = hunk
            pre_start = int(pre_start)
            pre_len = int(pre_len)
            post_start = int(post_start)
            post_len = int(post_len)
            content, adjust_pre_start = strip_content(content)
            pre_start += adjust_pre_start
            pre_start, pre_len, post_start, post_len, total_delta = get_hunk_stats(
                pre_start,
                pre_len,
                post_start,
                post_len,
                content,
                total_delta,
            )
            new_patch += f"@@ -{pre_start},{pre_len} +{post_start},{post_len} @@{content}"
    return new_patch


def clean_model_patch(raw_text: str, cfg: dict[str, Any]) -> str:
    text = strip_stop_markers(raw_text, cfg)
    text = extract_diff_region(text).strip()
    if cfg["postprocess"].get("strip_markdown_fence", True):
        text = strip_markdown_fence(text).strip()
    if cfg["postprocess"].get("extract_minimal_patch", True):
        minimal = extract_minimal_patch(text)
        if minimal.strip():
            text = minimal.strip()

    if cfg["postprocess"].get("require_unified_diff", True) and not patch_looks_like_unified_diff(text):
        return ""

    return text.rstrip() + "\n" if text.strip() else ""


def safe_instance_name(instance_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", instance_id)


def prediction_model_name(cfg: dict[str, Any]) -> str:
    mode = cfg["run"].get("prediction_model_name", "run_name")
    if mode == "model":
        return cfg["model"]["name_or_path"]
    if mode == "run_name":
        return str(cfg["run"].get("name") or cfg["model"]["name_or_path"])
    return str(mode)


def prediction_row(task: dict[str, Any], model_patch: str, cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "instance_id": task["instance_id"],
        "model_name_or_path": prediction_model_name(cfg),
        "model_patch": model_patch,
    }


def summarize(rows: list[dict[str, Any]], cfg: dict[str, Any], dataset_size: int) -> dict[str, Any]:
    total = len(rows)
    non_empty_patch = sum(1 for row in rows if row.get("model_patch"))
    status_counts: dict[str, int] = {}
    for row in rows:
        status = row.get("status", "unknown")
        status_counts[status] = status_counts.get(status, 0) + 1

    generation_times = [row["generation_seconds"] for row in rows if row.get("generation_seconds") is not None]
    return {
        "run_name": cfg["run"].get("name"),
        "model": cfg["model"]["name_or_path"],
        "dtype": cfg["model"].get("dtype", "auto"),
        "quantization": cfg["quantization"].get("type", "none"),
        "dataset": cfg["dataset"]["path"],
        "split": cfg["dataset"].get("split", "test"),
        "prompt_protocol": cfg["prompt"].get("protocol", "swebench_patch_generation"),
        "use_chat_template": bool(cfg["prompt"].get("use_chat_template", False)),
        "context_source": cfg.get("context", {}).get("source", "oracle"),
        "dataset_size": dataset_size,
        "generated": total,
        "non_empty_patch": non_empty_patch,
        "empty_patch": total - non_empty_patch,
        "non_empty_patch_rate": non_empty_patch / total if total else 0.0,
        "avg_generation_seconds": sum(generation_times) / len(generation_times) if generation_times else 0.0,
        "official_predictions_path": str(Path(cfg["run"]["output_dir"]) / "predictions.jsonl"),
        "status_counts": status_counts,
    }


def write_summary(path: Path, rows: list[dict[str, Any]], cfg: dict[str, Any], dataset_size: int) -> None:
    path.write_text(
        json.dumps(summarize(rows, cfg, dataset_size), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def rewrite_predictions(path: Path, rows: list[dict[str, Any]], cfg: dict[str, Any]) -> None:
    predictions = [
        {
            "instance_id": row["instance_id"],
            "model_name_or_path": prediction_model_name(cfg),
            "model_patch": row.get("model_patch", ""),
        }
        for row in rows
    ]
    write_jsonl(path, predictions)


def main() -> None:
    args = parse_args()
    cfg = apply_overrides(load_config(args.config), args)
    validate_config(cfg)
    seed_everything(int(cfg["run"].get("seed", 0)))

    paths = prepare_output_paths(cfg)
    paths["config"].write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    dataset = load_swebench_dataset(cfg)
    validate_dataset(dataset, cfg)
    limit = cfg["run"].get("limit")
    if limit is not None:
        dataset = dataset.select(range(min(int(limit), len(dataset))))

    tasks = [swebench_task(dict(row)) for row in dataset]
    valid_instance_ids = {task["instance_id"] for task in tasks}
    existing_rows = (
        load_existing_rows(paths["results"], valid_instance_ids)
        if cfg["run"].get("resume", True)
        else []
    )
    completed_instance_ids = {row["instance_id"] for row in existing_rows if row.get("instance_id")}
    all_rows = list(existing_rows)

    model, tokenizer = load_model_and_tokenizer(cfg)

    for task in tqdm(tasks, desc=f"SWE-bench/{Path(cfg['dataset']['path']).name}"):
        instance_id = task["instance_id"]
        if instance_id in completed_instance_ids:
            continue

        prompt = build_prompt(task, tokenizer, cfg)
        started = time.perf_counter()
        raw_generation = generate_completion(model, tokenizer, prompt, cfg)
        generation_seconds = time.perf_counter() - started

        model_patch = clean_model_patch(raw_generation, cfg)
        status = "patch" if model_patch else "empty_patch"
        safe_name = safe_instance_name(instance_id)
        candidate_path = paths["candidates"] / f"{safe_name}.patch"
        prompt_path = paths["prompts"] / f"{safe_name}.txt"
        candidate_path.write_text(model_patch, encoding="utf-8")
        prompt_path.write_text(prompt, encoding="utf-8")

        generation_row = {
            "instance_id": instance_id,
            "repo": task["repo"],
            "base_commit": task["base_commit"],
            "language": task["language"],
            "context_source": task.get("context_source"),
            "context_files": task.get("context_files", []),
            "model_prompt": prompt,
            "raw_generation": raw_generation,
            "model_patch": model_patch,
            "candidate_path": str(candidate_path),
            "prompt_path": str(prompt_path),
            "generation_seconds": generation_seconds,
        }
        append_jsonl(paths["generations"], generation_row)

        result_row = {
            "instance_id": instance_id,
            "repo": task["repo"],
            "base_commit": task["base_commit"],
            "language": task["language"],
            "context_source": task.get("context_source"),
            "context_files": task.get("context_files", []),
            "status": status,
            "model_patch": model_patch,
            "candidate_path": str(candidate_path),
            "prompt_path": str(prompt_path),
            "generation_seconds": generation_seconds,
        }
        append_jsonl(paths["results"], result_row)
        append_jsonl(paths["predictions"], prediction_row(task, model_patch, cfg))
        all_rows.append(result_row)
        completed_instance_ids.add(instance_id)

        summary = summarize(all_rows, cfg, len(tasks))
        write_summary(paths["summary"], all_rows, cfg, len(tasks))
        tqdm.write(
            f"{instance_id}: {status} | "
            f"non_empty={summary['non_empty_patch']}/{summary['generated']}"
        )

    rewrite_predictions(paths["predictions"], all_rows, cfg)
    write_summary(paths["summary"], all_rows, cfg, len(tasks))
    print(paths["summary"].read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
