"""Emit tier2_kernel.py: one self-contained script, because Kaggle uploads a single code file.

Same mechanism as notebooks/kaggle/examcheat_windows/build_kernel.py (deliberately: one pattern,
one set of bugs). Reads pipeline/{stabilize,track,seats,windows}.py + runner.py, drops their local
`from pipeline ...` imports and `if __name__ == "__main__"` blocks, hoists the union of their
remaining top-level imports, and concatenates the bodies verbatim (comments included) so the Kaggle
log and the repo stay diff-able against each other.

Run:  .venv/Scripts/python.exe notebooks/kaggle/examcheat_tier2/build_kernel.py
"""
import ast
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
MODULES = ("stabilize", "track", "seats", "windows")     # flat namespace: order is cosmetic
SOURCES = [REPO / "pipeline" / f"{m}.py" for m in MODULES] + [HERE / "runner.py"]
OUT = HERE / "tier2_kernel.py"

HEADER = """# GENERATED -- edit runner.py and rerun build_kernel.py; do not hand-edit.
# Sources: pipeline/{stabilize,track,seats,windows}.py + runner.py, imports hoisted to the top.
# Kaggle uploads one code file per script kernel, so the pipeline package cannot be imported.
"""
# This must sit above every hoisted import, since some of them pull torch in transitively.
GUARD = """import os

# Kaggle hands out a T4 (sm_75) or a P100 (sm_60) nondeterministically and its preinstalled torch
# is built sm_70+, so on a P100 every CUDA launch dies with cudaErrorNoKernelImageForDevice while
# torch.cuda.is_available() still returns True. Two runs already died this way.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
"""


LOCAL = {"pipeline", *MODULES}                           # names that only exist inside this repo


def _is_local(n: ast.stmt) -> bool:
    """A local-package import, in any of the three spellings the modules actually use:
    `from pipeline.x import y`, `from .x import y`, `from x import y` / `import x`."""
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
                continue                                  # inlined below, so not an import here
            mod = getattr(n, "module", None) or ""
            (future if mod == "__future__" else imports).append(ast.unparse(n))
        elif isinstance(n, ast.Try):
            # track.py wraps its `from .stabilize import Stabilizer` in try/except so the file
            # runs standalone. Blanking just the import line would leave an empty `try:`, so the
            # whole guard goes -- safe only when the block contains nothing but imports.
            inner = [k for k in ast.walk(n) if isinstance(k, ast.stmt) and k is not n]
            if inner and all(isinstance(k, (ast.Import, ast.ImportFrom, ast.Pass)) for k in inner) \
                    and any(_is_local(k) for k in inner):
                drop.update(span)
        elif isinstance(n, ast.If) and \
                ast.unparse(n.test).replace("'", '"') == '__name__ == "__main__"':
            drop.update(span)
    body = "\n".join(l for i, l in enumerate(src.splitlines(), 1) if i not in drop)
    return future, imports, body.strip("\n")


def _defines(n: ast.stmt) -> list[tuple[str, str]]:
    """(name, comparable-source) for every top-level binding a statement creates. Annotations are
    excluded from the comparison: `_centroid(xyxy) -> tuple` and `_centroid(xyxy)` are the same
    function, and typing drift between two copies is not a correctness problem."""
    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return [(n.name, ast.unparse(ast.arguments(**{**n.args.__dict__}))
                 + "\n" + "\n".join(ast.unparse(s) for s in n.body))]
    if isinstance(n, ast.ClassDef):
        return [(n.name, "\n".join(ast.unparse(s) for s in n.body))]
    if isinstance(n, ast.Assign):
        return [(t.id, ast.unparse(n.value)) for t in n.targets if isinstance(t, ast.Name)]
    return []


def main() -> None:
    missing = [str(p) for p in SOURCES if not p.exists()]
    if missing:
        sys.exit("cannot build tier2_kernel.py -- missing source file(s):\n  "
                 + "\n  ".join(missing))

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
        rel = p.relative_to(REPO).as_posix()
        parts.append(f"# {'='*94}\n# ---- {rel} ----\n# {'='*94}\n{body}")

    plain = sorted(s for s in imports if s.startswith("import "))
    froms = sorted(s for s in imports if s.startswith("from "))
    text = "\n".join([HEADER, *futures, "", GUARD, *plain, *froms, "", *parts,
                      '\n\nif __name__ == "__main__":\n    main()\n'])

    tree = ast.parse(text, str(OUT))                       # never emit a file that cannot parse
    left = [ast.unparse(n) for n in ast.walk(tree)
            if isinstance(n, (ast.Import, ast.ImportFrom)) and _is_local(n)]
    if left:
        # A local import surviving anywhere (e.g. inside a function) would ImportError only
        # once the kernel is minutes into a run on Kaggle. Fail here instead.
        sys.exit("local imports survived stripping -- extend collect():\n  " + "\n  ".join(left))
    if not any(isinstance(n, ast.FunctionDef) and n.name == "main" for n in tree.body):
        sys.exit("generated kernel has no top-level main() -- nothing would run")
    # The concatenation is ONE flat namespace, so any name defined by two sources silently resolves
    # to whichever came last. Two modules really do both define `_centroid` (identical bodies, only
    # the return annotation differs), so collisions are tolerated when the definitions agree and are
    # fatal when they do not -- that is a bug that would otherwise surface as wrong numbers, never
    # as an error. `dup` is printed so the tolerated ones stay visible.
    seen: dict[str, str] = {}
    dup: list[str] = []
    for n in tree.body:
        for name, code in _defines(n):
            if name in seen:
                if seen[name] != code:
                    sys.exit(f"'{name}' is defined twice with DIFFERENT bodies in the flat kernel "
                             f"namespace -- the later one silently wins")
                dup.append(name)
            seen[name] = code
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT} -- {len(text.splitlines())} lines from {len(SOURCES)} sources, "
          f"{len(imports)} hoisted imports; identical duplicate definitions tolerated: "
          f"{sorted(set(dup)) or 'none'}")


if __name__ == "__main__":
    main()
