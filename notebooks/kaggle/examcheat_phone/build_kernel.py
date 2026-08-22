"""Emit phone_kernel.py: one self-contained script, because Kaggle uploads a single code file.

Same mechanism as notebooks/kaggle/examcheat_track/build_kernel.py (deliberately a sibling copy,
not an import -- that directory is owned by another work stream and must not be edited): read
pipeline/phones.py + runner.py, drop their local `from pipeline ...` imports and
`if __name__ == "__main__"` blocks, hoist the union of the remaining top-level imports, and
concatenate the bodies verbatim so the kernel log stays diff-able against the repo.

Run:  .venv/Scripts/python.exe notebooks/kaggle/examcheat_phone/build_kernel.py
"""
import ast
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
MODULES = ("phones",)
SOURCES = [REPO / "pipeline" / f"{m}.py" for m in MODULES] + [HERE / "runner.py"]
OUT = HERE / "phone_kernel.py"

HEADER = """# GENERATED -- edit runner.py and rerun build_kernel.py; do not hand-edit.
# Sources: pipeline/phones.py + runner.py, imports hoisted to the top.
# Kaggle uploads one code file per script kernel, so the pipeline package cannot be imported.
"""
# This must sit above every hoisted import, since some of them pull torch in transitively.
GUARD = """import os

# Kaggle hands out a T4 (sm_75) or a P100 (sm_60) nondeterministically and its preinstalled torch
# is built sm_70+, so on a P100 every CUDA launch dies with cudaErrorNoKernelImageForDevice while
# torch.cuda.is_available() still returns True. Two runs already died this way.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
"""

LOCAL = {"pipeline", *MODULES}


def _is_local(n: ast.stmt) -> bool:
    if isinstance(n, ast.ImportFrom):
        return bool(n.level) or (n.module or "").split(".")[0] in LOCAL
    return any(a.name.split(".")[0] in LOCAL for a in n.names)


def collect(path: Path) -> tuple[list[str], list[str], str]:
    """-> (__future__ imports, other imports, body with those imports and __main__ stripped)."""
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))
    drop: set[int] = set()
    future: list[str] = []
    imports: list[str] = []
    for n in tree.body:
        span = range(n.lineno, (n.end_lineno or n.lineno) + 1)
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            drop.update(span)
            if _is_local(n):
                continue
            mod = getattr(n, "module", None) or ""
            (future if mod == "__future__" else imports).append(ast.unparse(n))
        elif isinstance(n, ast.If) and \
                ast.unparse(n.test).replace("'", '"') == '__name__ == "__main__"':
            drop.update(span)
    body = "\n".join(l for i, l in enumerate(src.splitlines(), 1) if i not in drop)
    return future, imports, body.strip("\n")


def main() -> None:
    missing = [str(p) for p in SOURCES if not p.exists()]
    if missing:
        sys.exit("missing source file(s):\n  " + "\n  ".join(missing))

    futures: list[str] = []
    imports: list[str] = []
    parts: list[str] = []
    for p in SOURCES:
        fu, im, body = collect(p)
        for s in fu:
            if s not in futures:
                futures.append(s)
        for s in im:
            if s not in imports:
                imports.append(s)
        parts.append(f"# {'=' * 94}\n# ---- {p.relative_to(REPO).as_posix()} ----\n"
                     f"# {'=' * 94}\n{body}")

    plain = sorted(s for s in imports if s.startswith("import "))
    froms = sorted(s for s in imports if s.startswith("from "))
    text = "\n".join([HEADER, *futures, "", GUARD, *plain, *froms, "", *parts,
                      '\n\nif __name__ == "__main__":\n    main()\n'])

    tree = ast.parse(text, str(OUT))                        # never emit a file that cannot parse
    left = [ast.unparse(n) for n in ast.walk(tree)
            if isinstance(n, (ast.Import, ast.ImportFrom)) and _is_local(n)]
    if left:
        sys.exit("local imports survived stripping:\n  " + "\n  ".join(left))
    if not any(isinstance(n, ast.FunctionDef) and n.name == "main" for n in tree.body):
        sys.exit("generated kernel has no top-level main() -- nothing would run")
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT} -- {len(text.splitlines())} lines from {len(SOURCES)} sources, "
          f"{len(imports)} hoisted imports")


if __name__ == "__main__":
    main()
