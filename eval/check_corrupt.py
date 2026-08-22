"""Throwaway checker: prove every phase-keyed CORRUPT skip-list behaves identically.

Method per file: AST-parse, pull out EVERY module-level `CORRUPT = ...` assignment and every
`def is_corrupt`, unparse them and exec that pair in a fresh namespace holding only `Path`. That
keeps this independent of the heavy Kaggle-only imports (cv2/torch/ultralytics) at module top, so
no target file has to be importable.

Two classes of failure are checked, because the second is the dangerous one:
  1. WRONG ANSWER   -- any of the 6 cases below disagreeing with the measured ground truth.
  2. DEAD TEST      -- a leftover `x in CORRUPT` / `x not in CORRUPT` membership test. After the set
                       is rekeyed to "V5/DSC_0163.MOV" such a test can never match, which converts a
                       false-positive skip into a silent no-op. Also flags >1 CORRUPT binding, which
                       in these flat single-file kernels means the later one SHADOWS the earlier.
"""
import ast
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# (path, expected number of module-level CORRUPT bindings)
TARGETS = [
    "notebooks/kaggle/examcheat_pose/pose.py",
    "notebooks/kaggle/examcheat_headpose/headpose.py",
    "notebooks/kaggle/examcheat_detect/detect.py",
    "notebooks/kaggle/examcheat_gpu/gpu_probe.py",
    "notebooks/kaggle/examcheat_phone/phone_kernel.py",
    "notebooks/kaggle/examcheat_duration/duration_kernel.py",
    "notebooks/kaggle/examcheat_track/track_kernel.py",
    "notebooks/kaggle/examcheat_windows/windows_kernel.py",
    # reference implementations + the sources the generated kernels are built from
    "pipeline/track.py",
    "notebooks/kaggle/examcheat_tier2/tier2_kernel.py",
    "notebooks/kaggle/examcheat_phone/runner.py",
    "notebooks/kaggle/examcheat_track/runner.py",
    "notebooks/kaggle/examcheat_windows/runner.py",
]

# Measured ground truth. V3/DSC_0163.MOV decodes 342/342 frames at 59.9401 fps (26.3 MB);
# V5/DSC_0163.MOV is the only dead file (isOpened() False, fps 0, 0 frames, 42.5 MB).
CASES = [
    ("V5/DSC_0163.MOV", True),                                     # plain relative
    ("/kaggle/input/owner/slug/V5/V5/DSC_0163.MOV", True),          # nested Kaggle mount
    ("/data/examcheat/V5/DSC_0163.MOV", True),                      # flat Modal volume
    ("V3/DSC_0163.MOV", False),                                     # HEALTHY -- the whole bug
    ("/kaggle/input/owner/slug/V3/V3/DSC_0163.MOV", False),         # HEALTHY, nested
    ("V5/DSC_0032.MOV", False),                                     # unrelated file in a dead phase
]


def extract(src: str, path: str):
    """-> (source of the CORRUPT assignments + is_corrupt defs, n_corrupt_bindings, dead_tests)."""
    tree = ast.parse(src, filename=path)
    chunks, n_corrupt, n_func = [], 0, 0
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "CORRUPT" for t in n.targets):
            chunks.append(ast.unparse(n))
            n_corrupt += 1
        elif isinstance(n, ast.FunctionDef) and n.name == "is_corrupt":
            chunks.append(ast.unparse(n))
            n_func += 1
    # any membership test against CORRUPT, anywhere in the file, at any nesting depth
    dead = [ast.unparse(k) for k in ast.walk(tree)
            if isinstance(k, ast.Compare)
            and any(isinstance(o, (ast.In, ast.NotIn)) for o in k.ops)
            and any(isinstance(c, ast.Name) and c.id == "CORRUPT" for c in k.comparators)]
    return "\n".join(chunks), n_corrupt, n_func, dead


def main() -> int:
    bad = 0
    print(f"{'file':<52} {'sets':>4} {'fn':>3}  {'6 cases':<14} dead-tests")
    print("-" * 100)
    for rel in TARGETS:
        p = REPO / rel
        src = p.read_text(encoding="utf-8")
        code, n_corrupt, n_func, dead = extract(src, rel)

        if n_corrupt == 0 and n_func == 0:
            # legitimate for the track/windows runners: they import is_corrupt from pipeline.track
            imports = "from pipeline.track import" in src and "is_corrupt" in src
            verdict = "n/a (imports pipeline.track.is_corrupt)" if imports else "NO DEFINITION"
            bad += 0 if imports else 1
            print(f"{rel:<52} {n_corrupt:>4} {n_func:>3}  {verdict}")
            continue

        ns: dict = {"Path": Path}
        try:
            exec(compile(code, f"<extract:{rel}>", "exec"), ns)
        except Exception as e:                                             # noqa: BLE001
            print(f"{rel:<52} {n_corrupt:>4} {n_func:>3}  EXEC FAILED: {type(e).__name__}: {e}")
            bad += 1
            continue

        fn = ns.get("is_corrupt")
        marks, fails = [], []
        for arg, want in CASES:
            try:
                got = fn(arg)
            except Exception as e:                                         # noqa: BLE001
                got = f"{type(e).__name__}"
            ok = got is want
            marks.append("." if ok else "X")
            if not ok:
                fails.append(f"{arg} -> {got}, want {want}")

        flags = []
        if n_corrupt != 1:
            flags.append(f"{n_corrupt} CORRUPT bindings (later SHADOWS earlier)")
        if dead:
            flags.append("membership test(s): " + "; ".join(dead))
        if fails or flags:
            bad += 1
        print(f"{rel:<52} {n_corrupt:>4} {n_func:>3}  {''.join(marks):<14} "
              f"{'; '.join(flags) if flags else 'none'}")
        for f in fails:
            print(f"{'':<52} {'':>4} {'':>3}  FAIL {f}")

    print("-" * 100)
    print("6 cases, in order: V5 rel / V5 nested / V5 modal -> True ; "
          "V3 rel / V3 nested / V5 DSC_0032 -> False   ('.' = pass, 'X' = fail)")
    print(f"\n{'ALL GOOD' if bad == 0 else f'{bad} FILE(S) BAD'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
