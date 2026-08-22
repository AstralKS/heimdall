"""Scene-disjoint splitter for the front-facing CCTV set.

The shipped Roboflow split is 100.0% leaked (see reports/audit_front.json), so every
number ever reported on it measured memorisation. This rebuilds the split so that no
evaluation frame has a near-duplicate twin in its training set.

The data contains only TWO scenes (569 + 531 frames), so a 3-way scene-disjoint split
is arithmetically impossible. What is possible, and what this builds:

  fold A : train = scene0 (rectilinear classroom)  ->  test = scene1 (fisheye hall)
  fold B : train = scene1 (fisheye hall)           ->  test = scene0 (rectilinear)

  test : the other scene entirely -> genuinely scene-disjoint AND a viewpoint shift.
         Measured cross-scene max cosine is 0.5061, far below the 0.90 scene threshold,
         so this is clean by a wide margin, not marginally. Report BOTH folds -- one
         alone would hide which direction of transfer fails.
  val  : a LEAKED same-scene block, kept only to watch training curves. A duplicate-free
         same-scene val does not exist in this data (measured: median frame has 444 twins
         at cos>=0.95 in scene0, 527 of 530 in scene1). Never report it; never early-stop
         or pick checkpoints on it. Train a fixed epoch schedule.

Usage:
    python data/scene_split.py build     # write splits/fold{A,B}/*.txt + data.yaml
    python data/scene_split.py verify    # cross-split max-cosine proof + class balance
"""
from __future__ import annotations
import argparse, collections, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import THUMB, SCENE_T, DUP_T, _signatures, _union_find, _frame_id  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FRONT_DIR = ROOT / "raw" / "front"
SPLITS = ROOT / "splits"
REPORTS = ROOT / "reports"

VAL_FRAC = 0.15
NAMES = ["BackwardMove", "ForwardMove", "LeftSideMove", "RightSideMove", "Stand",
         "correct posture"]


def _scenes(S: np.ndarray, n: int) -> list[list[int]]:
    ii, jj = np.where(np.triu(S >= SCENE_T, 1))
    cl = _union_find(n, zip(ii.tolist(), jj.tolist())).values()
    return sorted(cl, key=len, reverse=True)


def _carve_val(S: np.ndarray, train_idx: list[int], paths: list[str]):
    """Carve a LEAKED same-scene monitor block off the end of the training scene.

    A duplicate-free same-scene val is impossible here, and that is measured, not assumed:
    within scene0 the median frame has 444 twins at cos>=0.95 (of 568 possible); within
    scene1, 527 of 530. Holding out whole duplicate-groups therefore swallows the entire
    scene (union-find merges it into one blob).

    So we take the LAST VAL_FRAC of frames by frame id -- a contiguous temporal block, the
    most-separated slice available -- and label it for what it is: a monitor for watching
    loss/mAP curves and catching divergence, NEVER a reportable metric, and NEVER a
    checkpoint-selection signal (it would select the most memorised checkpoint). Train on a
    fixed epoch schedule instead. The honest metric is the held-out SCENE (`test`).
    """
    ordered = sorted(train_idx, key=lambda i: _frame_id(Path(paths[i]).stem) or 0)
    n_val = max(1, int(round(VAL_FRAC * len(ordered))))
    val, tr = ordered[-n_val:], ordered[:-n_val]
    return sorted(val), sorted(tr)


def _class_counts(idx: list[int], paths: list[str]) -> dict[str, int]:
    c: collections.Counter = collections.Counter()
    for i in idx:
        p = Path(paths[i])
        lp = p.parent.parent / "labels" / (p.stem + ".txt")
        if not lp.exists():
            continue
        for line in lp.read_text().split("\n"):
            line = line.strip()
            if line:
                c[NAMES[int(line.split()[0])]] += 1
    return dict(c.most_common())


SPLIT_FILES = {"train": "train.txt",
               "val": "val_leaked_monitor.txt",   # name carries the warning into every log line
               "test": "test_scene_disjoint.txt"}


def _write_fold(tag: str, tr: list[int], va: list[int], te: list[int], paths: list[str]):
    d = SPLITS / f"fold{tag}"
    d.mkdir(parents=True, exist_ok=True)
    for name, idx in (("train", tr), ("val", va), ("test", te)):
        (d / SPLIT_FILES[name]).write_text(
            "\n".join(str(Path(paths[i]).as_posix()) for i in idx) + "\n")
    (d / "data.yaml").write_text(
        f"# scene-disjoint fold {tag} -- built by data/scene_split.py\n"
        f"# test = the OTHER SCENE entirely: the only honest metric here.\n"
        f"# val  = LEAKED same-scene block (a duplicate-free same-scene val does not exist\n"
        f"#        in this data -- median frame has 444/527 twins at cos>=0.95). Use it to\n"
        f"#        watch curves ONLY. Do NOT report it. Do NOT early-stop or select\n"
        f"#        checkpoints on it -- that picks the most memorised weights. Fixed epochs.\n"
        f"path: {ROOT.as_posix()}\n"
        f"train: splits/fold{tag}/{SPLIT_FILES['train']}\n"
        f"val: splits/fold{tag}/{SPLIT_FILES['val']}\n"
        f"test: splits/fold{tag}/{SPLIT_FILES['test']}\n"
        f"nc: {len(NAMES)}\n"
        f"names: {NAMES}\n")
    return d


def build() -> None:
    paths, _, V = _signatures()
    n = len(paths)
    if n == 0:
        sys.exit("no images -- run `python data/audit.py extract` first")
    S = (V @ V.T) / (THUMB * THUMB)
    np.fill_diagonal(S, -1.0)
    scenes = _scenes(S, n)
    if len(scenes) < 2:
        sys.exit(f"expected >=2 scenes, found {len(scenes)}")
    print(f"{n} images, {len(scenes)} scenes: {[len(s) for s in scenes]}")

    rep = {"n_images": n, "n_scenes": len(scenes),
           "scene_sizes": [len(s) for s in scenes], "val_frac": VAL_FRAC, "folds": {}}

    for tag, (a, b) in (("A", (0, 1)), ("B", (1, 0))):
        va, tr = _carve_val(S, scenes[a], paths)
        te = sorted(scenes[b])
        d = _write_fold(tag, tr, va, te, paths)
        rep["folds"][tag] = {
            "train_scene": a, "test_scene": b,
            "n_train": len(tr), "n_val_leaked_monitor": len(va), "n_test": len(te),
            "dir": d.as_posix(),
            "class_counts": {"train": _class_counts(tr, paths),
                             "val_leaked_monitor": _class_counts(va, paths),
                             "test": _class_counts(te, paths)},
        }
        print(f"  fold{tag}: train={len(tr)} val*={len(va)} (both scene{a}) "
              f"test={len(te)} (scene{b})  -> {d.as_posix()}")
    print("  * val is a LEAKED same-scene monitor, not a metric -- see data.yaml header")

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "scene_split.json").write_text(json.dumps(rep, indent=2))
    print(f"wrote {(REPORTS/'scene_split.json').as_posix()}")


def verify() -> None:
    """Prove the split: max cosine from every eval frame to its nearest train frame.

    Only the scene-disjoint `test` is asserted. The `val` block is measured and reported
    as contaminated on purpose -- it exists to watch curves, not to be believed.
    """
    paths, _, V = _signatures()
    S = (V @ V.T) / (THUMB * THUMB)
    np.fill_diagonal(S, -1.0)
    by_path = {Path(p).as_posix(): i for i, p in enumerate(paths)}

    out = {"dup_threshold": DUP_T, "scene_threshold": SCENE_T, "folds": {}}
    ok = True
    for tag in ("A", "B"):
        d = SPLITS / f"fold{tag}"
        if not d.exists():
            sys.exit(f"{d} missing -- run `build` first")
        sets = {name: [by_path[l.strip()]
                       for l in (d / f).read_text().split("\n") if l.strip()]
                for name, f in SPLIT_FILES.items()}
        print(f"\nfold{tag}  " + "  ".join(f"{k}={len(v)}" for k, v in sets.items()))
        res = {}
        for other, gate in (("test", True), ("val", False)):
            best = S[np.ix_(sets[other], sets["train"])].max(1)
            lim = SCENE_T if other == "test" else DUP_T
            passed = bool(best.max() < lim)
            res[other] = dict(max_cos=round(float(best.max()), 4),
                              median_max_cos=round(float(np.median(best)), 4),
                              pct_at_or_above_limit=round(float((best >= lim).mean() * 100), 2),
                              limit=lim, gated=gate, passed=passed)
            if gate:
                ok &= passed
                verdict = "PASS" if passed else "FAIL"
            else:
                verdict = "(not gated -- leaked monitor by design)"
            print(f"  {other:5s} vs train: max-cos={best.max():.4f} "
                  f"median={np.median(best):.4f}  limit={lim}  {verdict}")
        out["folds"][tag] = res

    out["verdict"] = ("PASS -- no scene-disjoint test frame has a near-duplicate in its "
                      "train set" if ok else "FAIL -- test leakage detected")
    (REPORTS / "scene_split_verify.json").write_text(json.dumps(out, indent=2))
    print(f"\nVERDICT: {out['verdict']}")
    print(f"wrote {(REPORTS/'scene_split_verify.json').as_posix()}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["build", "verify"])
    {"build": build, "verify": verify}[ap.parse_args().cmd]()
