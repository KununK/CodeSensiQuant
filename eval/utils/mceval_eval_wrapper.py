import os
import runpy
import shutil
import sys


_ORIGINAL_COPYTREE = shutil.copytree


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
    cwd = os.getcwd()
    if cwd not in sys.path:
        sys.path.insert(0, cwd)
    tmp_dir = os.path.join(cwd, "tmp")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir, exist_ok=True)
    sys.argv = ["eval_all.py"] + sys.argv[1:]
    runpy.run_path("eval_all.py", run_name="__main__")


if __name__ == "__main__":
    main()
