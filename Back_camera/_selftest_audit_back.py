"""Self-test for audit_back.py. Synthetic fixture, no real data. Throwaway -- not for the repo.

Builds a fake repo tree whose properties are KNOWN in advance, runs `audit`, and checks that
each pre-committed rule fires exactly when it should. Also builds a fake Dataset_labelled.zip
to check the count-mismatch ABORT.
"""
from __future__ import annotations
import json, os, shutil, subprocess, sys, tempfile, zipfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
SRC_AUDIT = Path(os.environ.get("HDOCS", r"C:\Users\Nupur Desai\AppData\Local\Temp\hdocs")) / "audit.py"
W, H = 1920, 1080
rng = np.random.default_rng(7)


def _img(base: np.ndarray, jitter: float) -> Image.Image:
    a = np.clip(base + rng.normal(0, jitter, base.shape), 0, 255).astype(np.uint8)
    return Image.fromarray(a).resize((W, H), Image.NEAREST)


def _label(p: Path, classes: list[int]) -> None:
    """4 boxes down the frame; height grows with cy -> rectilinear-like depth cue."""
    lines = []
    for k, cy in enumerate((0.15, 0.40, 0.65, 0.90)):
        h = 0.04 + 0.22 * cy          # far rows small, near rows large
        w = h * 0.85
        lines.append(f"{classes[k]} {0.2 + 0.2*k:.4f} {cy:.4f} {w:.4f} {h:.4f}")
    p.write_text("\n".join(lines) + "\n")


def build(root: Path) -> dict:
    (root / "data").mkdir(parents=True)
    shutil.copy(SRC_AUDIT, root / "data" / "audit.py")
    shutil.copy(HERE / "audit_back.py", root / "data" / "audit_back.py")

    base0 = rng.integers(0, 255, (24, 32)).astype(np.float64)
    base1 = rng.integers(0, 255, (24, 32)).astype(np.float64)

    # scene0: ids 1000,1001,1002 consecutive (run=3), then spaced. scene1: spaced only.
    ids0 = [1000, 1001, 1002] + [1100 + 100 * i for i in range(17)]
    ids1 = [5000 + 137 * i for i in range(20)]
    plan = []                                     # (id, scene, split, jitter)
    for j, i in enumerate(ids0):
        split = "train" if j < 14 else ("valid" if j < 17 else "test")
        plan.append((i, 0, split, 2.0))           # tiny jitter -> twins at cos>=0.95
    for j, i in enumerate(ids1):
        split = "train" if j < 14 else ("valid" if j < 17 else "test")
        plan.append((i, 1, split, 2.0))

    for fid, sc, split, jit in plan:
        d = root / "raw" / "back" / split
        (d / "images").mkdir(parents=True, exist_ok=True)
        (d / "labels").mkdir(parents=True, exist_ok=True)
        stem = f"{fid}_jpg.rf.{fid:08x}"
        _img(base0 if sc == 0 else base1, jit).save(d / "images" / (stem + ".jpg"), quality=95)
        # class 5 dominant -> imbalance verdict must fire
        _label(d / "labels" / (stem + ".txt"), [5, 5, 5, 0 if fid % 3 else 2])

    # front subset sharing 4 frame ids -> pairing verdict must fire
    fd = root / "raw" / "front" / "train"
    (fd / "images").mkdir(parents=True, exist_ok=True)
    for fid in ids0[:4]:
        _img(base0, 30.0).save(fd / "images" / f"{fid}_jpg.rf.{fid:08x}.jpg", quality=95)

    (root / "raw" / "back" / "data.yaml").write_text(
        "nc: 6\nnames: ['BackwardMove', 'ForwardMove', 'LeftSideMove', 'RightSideMove', "
        "'Stand', 'correct posture']\n")
    return dict(n=len(plan), ids0=ids0, ids1=ids1)


def build_zip(root: Path, n_total: int, n_front: int) -> None:
    """Fake Dataset_labelled.zip + splits/foldA front list -> tests the ABORT rule."""
    z = root / "Dataset_labelled.zip"
    base = rng.integers(0, 255, (24, 32)).astype(np.float64)
    names = []
    with zipfile.ZipFile(z, "w") as zf:
        for i in range(n_total):
            stem = f"{9000+i}_jpg.rf.{i:08x}"
            names.append(stem + ".jpg")
            buf = root / "_t.jpg"
            _img(base, 20.0).save(buf, quality=60)
            zf.write(buf, f"train/images/{stem}.jpg")
            zf.writestr(f"train/labels/{stem}.txt", "5 0.5 0.5 0.1 0.2\n")
        zf.writestr("data.yaml", "nc: 6\nnames: ['a','b','c','d','e','f']\n")
    (root / "_t.jpg").unlink(missing_ok=True)
    d = root / "splits" / "foldA"
    d.mkdir(parents=True, exist_ok=True)
    (d / "train.txt").write_text("\n".join(f"raw/x/{n}" for n in names[:n_front]) + "\n")


def run(root: Path, *args) -> tuple[int, str]:
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    r = subprocess.run([sys.executable, str(root / "data" / "audit_back.py"), *args],
                       capture_output=True, text=True, env=env, cwd=str(root))
    return r.returncode, r.stdout + r.stderr


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="ab_"))
    fails = []

    def check(label: str, cond: bool, extra: str = "") -> None:
        print(f"  {'PASS' if cond else 'FAIL'}  {label}{(' -- ' + extra) if extra else ''}")
        if not cond:
            fails.append(label)

    try:
        root = tmp / "repo"
        meta = build(root)
        print(f"fixture: {meta['n']} back images at {W}x{H}, 2 scenes, in {root}")

        print("\n[audit]")
        rc, out = run(root, "audit")
        print("\n".join("      " + l for l in out.strip().split("\n")))
        rep = json.loads((root / "reports" / "audit_back.json").read_text())
        v = " | ".join(rep["verdicts"])

        check("audit exits 0", rc == 0, f"rc={rc}")
        check("counts all images", rep["n_images"] == meta["n"])
        check("COUNT verdict fires (fixture is 40, not 1900)", "COUNT:" in v)
        check("finds exactly 2 scenes", rep["n_scenes"] == 2, f"got {rep['n_scenes']}")
        check("negative control: RESOLUTION does not fire on uniform 1920x1080",
              "RESOLUTION:" not in v)
        check("negative control: SCENES does not fire with 2 scenes", "SCENES:" not in v)
        check("box count = 4/frame", rep["n_boxes"] == 4 * meta["n"])
        check("all 4 depth bands populated", len(rep["depth_bands"]) == 4)
        check("depth bands are monotone (far rows smaller)",
              [b["median_box_px"][1] for b in rep["depth_bands"]]
              == sorted(b["median_box_px"][1] for b in rep["depth_bands"])),
        check("lens hint: row explains height better than radius",
              rep["lens_hint"]["r2_box_height_vs_row"] > rep["lens_hint"]["r2_box_height_vs_radius"],
              f"row={rep['lens_hint']['r2_box_height_vs_row']} "
              f"rad={rep['lens_hint']['r2_box_height_vs_radius']}")
        check("LABELS imbalance verdict fires (75% one class)", "LABELS:" in v,
              f"top share {rep['top_class_share_pct']}%")
        check("SPLIT leakage verdict fires (twins across splits)", "SPLIT:" in v)
        check("VAL near-dup verdict fires", "VAL:" in v)
        check("longest consecutive run = 3", rep["temporal"]["longest_consecutive_run"] == 3,
              f"got {rep['temporal']['longest_consecutive_run']}")
        check("negative control: TEMPORAL does not fire at run=3", "TEMPORAL:" not in v)
        check("PAIRING verdict fires and finds 4 shared ids",
              "PAIRING:" in v and rep["front_back_pairing"]["n_shared_ids"] == 4,
              f"shared={rep['front_back_pairing']['n_shared_ids']}")
        check("class names read from data.yaml",
              "correct posture" in rep["class_counts"])

        print("\n[sheets]")
        rc, out = run(root, "sheets")
        sh = sorted(p.name for p in (root / "samples" / "contact_sheets_back").iterdir())
        print("\n".join("      " + l for l in out.strip().split("\n")))
        check("sheets exits 0", rc == 0, f"rc={rc}")
        check("one grid per scene", sum("_n" in s and "native" not in s for s in sh) == 2)
        check("native frames emitted", sum("native" in s for s in sh) >= 2)
        nat = next(p for p in (root / "samples" / "contact_sheets_back").iterdir()
                   if "native" in p.name)
        check("native frame is full resolution", Image.open(nat).size == (W, H),
              str(Image.open(nat).size))

        print("\n[extract -- count-mismatch ABORT]")
        r2 = tmp / "repo2"
        (r2 / "data").mkdir(parents=True)
        shutil.copy(SRC_AUDIT, r2 / "data" / "audit.py")
        shutil.copy(HERE / "audit_back.py", r2 / "data" / "audit_back.py")
        build_zip(r2, n_total=30, n_front=10)     # -> 20 back, not 1900
        rc, out = run(r2, "extract")
        print("\n".join("      " + l for l in out.strip().split("\n")))
        check("extract ABORTS on count mismatch", rc != 0 and "ABORT" in out, f"rc={rc}")
        check("front-complement mode selected", "front-complement" in out)
        got = len(list((r2 / "raw" / "back" / "train" / "images").iterdir()))
        check("selected the complement (30-10=20)", got == 20, f"got {got}")

        rc, out = run(r2, "extract", "--allow-count-mismatch")
        check("override proceeds with a warning", rc == 0 and "WARNING" in out, f"rc={rc}")

        print("\n[extract -- missing zip]")
        r3 = tmp / "repo3"
        (r3 / "data").mkdir(parents=True)
        shutil.copy(SRC_AUDIT, r3 / "data" / "audit.py")
        shutil.copy(HERE / "audit_back.py", r3 / "data" / "audit_back.py")
        rc, out = run(r3, "extract")
        check("missing zip -> clear error naming Roboflow", rc != 0 and "Roboflow" in out)

        print("\n[audit -- empty tree]")
        rc, out = run(r3, "audit")
        check("empty tree -> clear error, no traceback",
              rc != 0 and "run" in out and "Traceback" not in out)

        print("\n" + "=" * 60)
        print(f"SELFTEST: {'ALL PASS' if not fails else str(len(fails)) + ' FAILED'}")
        for f in fails:
            print("  FAILED: " + f)
        sys.exit(1 if fails else 0)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
