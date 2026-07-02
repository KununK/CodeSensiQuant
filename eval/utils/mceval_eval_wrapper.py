import json
import os
import re
import runpy
import shutil
import sys
import builtins
from pathlib import Path


_ORIGINAL_COPYTREE = shutil.copytree
_ORIGINAL_OPEN = builtins.open

RUNTIME_COMMANDS = {
    "C#": ("dotnet",),
    "CoffeeScript": ("coffee",),
    "F#": ("dotnet",),
    "Go": ("go",),
    "Groovy": ("groovy",),
    "Haskell": ("ghc",),
    "Julia": ("julia",),
    "Kotlin": ("kotlinc",),
    "Swift": ("swift",),
    "TypeScript": ("node", "tsc"),
    "Visual Basic": ("dotnet",),
}


def _open_utf8_by_default(file, mode="r", buffering=-1, encoding=None, errors=None, newline=None, closefd=True, opener=None):
    if encoding is None and "b" not in mode:
        encoding = "utf-8"
    return _ORIGINAL_OPEN(file, mode, buffering, encoding, errors, newline, closefd, opener)


def _patch_safe_subprocess() -> None:
    import safe_subprocess

    original_run = safe_subprocess.run

    def run_with_missing_runtime_as_failure(*args, **kwargs):
        if args and isinstance(args[0], list) and args[0][:2] == ["dotnet", "run"] and "--no-restore" not in args[0]:
            args = (args[0][:2] + ["--no-restore"] + args[0][2:], *args[1:])
        try:
            return original_run(*args, **kwargs)
        except FileNotFoundError as exc:
            return safe_subprocess.Result(
                timeout=False,
                exit_code=127,
                stdout="",
                stderr="Missing executable: {}".format(exc),
            )

    safe_subprocess.run = run_with_missing_runtime_as_failure


def _infer_erlang_module(item):
    prompt = item.get("prompt", "")
    match = re.search(r"-module\(\s*([^)]+?)\s*\)\.", prompt)
    if match:
        return match.group(1).strip().strip("'\"")
    return item.get("entry_point") or "candidate"


def _patch_save2file() -> None:
    import save2file

    original_save2file_with_tempdir = save2file.save2file_with_tempdir

    def save2file_with_erlang_module(content, language_type, item, temp_dir):
        if language_type == "Erlang" and "module" not in item:
            item = dict(item)
            item["module"] = _infer_erlang_module(item)
        return original_save2file_with_tempdir(content, language_type, item, temp_dir)

    save2file.save2file_with_tempdir = save2file_with_erlang_module


def _arg_value(args, name):
    try:
        return args[args.index(name) + 1]
    except (ValueError, IndexError):
        return None


def _set_arg_value(args, name, value):
    try:
        args[args.index(name) + 1] = value
    except (ValueError, IndexError):
        args.extend([name, value])


def _split_langs(value):
    return {part for part in re.split(r"[\s,]+", value or "") if part}


def _missing_runtime_languages():
    missing = set()
    for language, commands in RUNTIME_COMMANDS.items():
        if any(shutil.which(command) is None for command in commands):
            missing.add(language)
    return missing


def _filter_missing_runtime_inputs(args, tmp_dir):
    if os.environ.get("MCEVAL_SKIP_MISSING_RUNTIME_LANGS", "1") == "0":
        return args

    result_path = _arg_value(args, "--result_path")
    if not result_path:
        return args

    source_dir = Path(result_path)
    if not source_dir.is_dir():
        return args

    skip_languages = _missing_runtime_languages()
    skip_languages.update(_split_langs(os.environ.get("MCEVAL_SKIP_LANGS", "")))
    present_skipped = sorted(path.stem for path in source_dir.glob("*.jsonl") if path.stem in skip_languages)
    if not present_skipped:
        return args

    filtered_dir = Path(tmp_dir) / "official_inputs_filtered"
    shutil.rmtree(str(filtered_dir), ignore_errors=True)
    filtered_dir.mkdir(parents=True, exist_ok=True)
    for path in source_dir.glob("*.jsonl"):
        if path.stem not in skip_languages:
            shutil.copy2(str(path), str(filtered_dir / path.name))

    save_path = _arg_value(args, "--save_path")
    if save_path:
        Path(save_path).mkdir(parents=True, exist_ok=True)
        skipped_path = Path(save_path) / "skipped_languages.json"
        skipped_path.write_text(
            json.dumps(
                {
                    "reason": "missing_runtime",
                    "skipped_languages": present_skipped,
                    "source_result_path": str(source_dir),
                    "filtered_result_path": str(filtered_dir),
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    print("Skipping McEval languages due to missing runtimes: {}".format(", ".join(present_skipped)))
    _set_arg_value(args, "--result_path", str(filtered_dir))
    return args


def _copytree_with_dirs_exist_ok(src, dst, *args, **kwargs):
    dirs_exist_ok = kwargs.pop("dirs_exist_ok", False)
    if not dirs_exist_ok:
        return _ORIGINAL_COPYTREE(src, dst, *args, **kwargs)

    if not os.path.isdir(dst):
        return _ORIGINAL_COPYTREE(src, dst, *args, **kwargs)

    for name in os.listdir(src):
        src_path = os.path.join(src, name)
        dst_path = os.path.join(dst, name)
        if os.path.isdir(src_path):
            _copytree_with_dirs_exist_ok(src_path, dst_path, *args, dirs_exist_ok=True, **kwargs)
        else:
            parent = os.path.dirname(dst_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            shutil.copy2(src_path, dst_path)
    return dst


def main():
    shutil.copytree = _copytree_with_dirs_exist_ok
    builtins.open = _open_utf8_by_default
    cwd = os.getcwd()
    if cwd not in sys.path:
        sys.path.insert(0, cwd)
    _patch_safe_subprocess()
    _patch_save2file()
    tmp_dir = os.path.join(cwd, "tmp")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir, exist_ok=True)
    eval_args = _filter_missing_runtime_inputs(sys.argv[1:], tmp_dir)
    sys.argv = ["eval_all.py"] + eval_args
    runpy.run_path("eval_all.py", run_name="__main__")


if __name__ == "__main__":
    main()
