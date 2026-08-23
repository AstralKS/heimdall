"""Dataset audit for the REAR-facing CCTV exam subset -- Stream 1 Phase 0.

Target path in the repo: data/audit_back.py  (sibling of data/audit.py, which it imports)

Stream 2 audited the 1100 FRONT-facing images and set the 1900 back-facing ones aside.
Once the rear camera was locked to rear-wall oblique + visible light + rectilinear, that
discarded subset became Stream 1's only in-viewpoint data. Nothing about it is measured.
This measures it, and answers the questions in STREAM1_PHASE0_DATASETS.md section 7.1:

  1. COUNT + RESOLUTION  -- is it really 1900, and are they native 1920x1080?
  2. SCENES              -- how many distinct source videos (cos >= 0.90)?
  3. LENS COMPOSITION    -- rectilinear or fisheye per scene? A DECISION INPUT, not a
                            statistic: deployment is rectilinear, so a heavily distorted
                            subset puts undistortion of the training data on the critical
                            path. THIS SCRIPT DOES NOT ANSWER IT and must not be read as
                            doing so -- the numbers below are HINTS ONLY. Revision 1
                            settled it BY EYE on native-resolution frames and got it
                            WRONG ("all four rooms are fisheye"; they are wide-angle
                            barrel, +6.8 to +8.4% full-width bow vs a near-rectilinear
                            control's +0.71%). A 320px contact-sheet cell provably cannot
                            settle it -- that is Stream 2 Phase 0.5d's lesson -- but the
                            correction goes further: neither can an unaided eye at native
                            resolution. Use `lens_check.py`, which imposes a known
                            distortion on a real background and refuses to report scene
                            numbers unless it recovers it.
  4. GEOMETRY BY DEPTH   -- box sizes stratified by image row. A pooled median across a
                            hall whose far rows are 4x smaller than its near rows is not a
                            capability estimate.
  5. LABELS              -- per-class distribution and imbalance.
  6. LEAKAGE             -- is the shipped split leaked? (front subset: 100%, max-cos 0.9971)
  7. NEAR-DUP DENSITY    -- is a duplicate-free same-scene val even possible? (front: no)
  8. TEMPORAL            -- any consecutive frames? Stream 1's job is MOVEMENT, so this is
                            the question that decides whether stills are enough.
  9. FRONT<->BACK PAIRING-- do front and back frame ids pair? If yes: free seat-grid
                            correspondence ground truth, AND a fused-evaluation
                            independence caveat. Both matter; neither is assumed.

Method is deliberately identical to data/audit.py -- dHash-style 16x16 z-normalised
signature, cosine similarity, union-find clustering -- so the back numbers are directly
comparable to the published front numbers.

Pre-committed rules, stated before the first run (they fire automatically as VERDICT lines):
  - image count != 1900                  -> ABORT. The export changed; do not proceed on a
                                            mismatched set.
  - shipped split leaked > 20%           -> shipped split UNUSABLE, rebuild scene-disjoint.
  - fewer than 2 scenes                  -> cross-scene folds are impossible. Say so; do NOT
                                            substitute a same-scene split.
  - median twins at cos>=0.95 > 25% of a -> a duplicate-free same-scene val does not exist;
    scene                                   the val block must be named val_leaked_monitor.
  - longest consecutive run < 3 frames   -> no motion modelling is possible from this data.

Usage (on the build machine, inside the repo venv -- this needs numpy + Pillow):
    PYTHONUTF8=1 ./.venv/Scripts/python.exe data/audit_back.py extract
    PYTHONUTF8=1 ./.venv/Scripts/python.exe data/audit_back.py audit
    PYTHONUTF8=1 ./.venv/Scripts/python.exe data/audit_back.py sheets

`extract` needs Dataset_labelled.zip (Roboflow megh-desai/cctv-fraud-detection-1yo3b, the
full 3000-image export). It selects the back-facing subset two ways and prefers whichever
is available:
    (a) BACK CAMERA.zip present -> use its filenames directly.
    (b) otherwise               -> complement of splits/foldA/*.txt, which enumerate all
                                   1100 front filenames (484+85+531). No zip needed.
"""
from __future__ import annotations
import argparse, ast, collections, json, os, re, sys, zipfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import THUMB, SCENE_T, DUP_T, _jpgs, _split_of, _union_find, _frame_id  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TOTAL_ZIP = BACK_ZIP = FRONT_DIR = BACK_DIR = SPLITS = REPORTS = SHEETS = Path()


def _rebind(root: Path) -> None:
    """Point every path at `root`. Lets the audit run outside a repo checkout (--root)."""
    global ROOT, TOTAL_ZIP, BACK_ZIP, FRONT_DIR, BACK_DIR, SPLITS, REPORTS, SHEETS
    ROOT = root.resolve()
    TOTAL_ZIP = ROOT / "Dataset_labelled.zip"
    BACK_ZIP = ROOT / "BACK CAMERA.zip"
    FRONT_DIR = ROOT / "raw" / "front"
    BACK_DIR = ROOT / "raw" / "back"
    SPLITS = ROOT / "splits"
    REPORTS = ROOT / "reports"
    SHEETS = ROOT / "samples" / "contact_sheets_back"


_rebind(ROOT)

EXPECT_N = 1900         # 3000 total - 1100 front. Pre-committed: a mismatch aborts.
N_DEPTH_BANDS = 4       # image-row bands, band 0 = top of frame = furthest rows
FALLBACK_NAMES = ["BackwardMove", "ForwardMove", "LeftSideMove", "RightSideMove",
                  "Stand", "correct posture"]   # matches data/scene_split.py


# ---------------------------------------------------------------- class names
def _class_names() -> list[str]:
    """Read names from the export's data.yaml if present; else the known order.

    Avoids a pyyaml dependency -- the Roboflow line is `names: ['a', 'b', ...]`.
    """
    for y in (BACK_DIR / "data.yaml", FRONT_DIR / "data.yaml"):
        if y.exists():
            m = re.search(r"^names:\s*(\[.*\])\s*$", y.read_text(), re.M)
            if m:
                try:
                    got = [str(x) for x in ast.literal_eval(m.group(1))]
                    if got:
                        return got
                except (ValueError, SyntaxError):
                    pass
    return FALLBACK_NAMES


# ---------------------------------------------------------------- extract
def _back_selector() -> tuple[set[str], str]:
    """Return (filenames_to_keep_or_exclude, mode). mode is 'back-zip' or 'front-complement'."""
    if BACK_ZIP.exists():
        with zipfile.ZipFile(BACK_ZIP) as zb:
            return {os.path.basename(n) for n in _jpgs(zb)}, "back-zip"

    front: set[str] = set()
    d = SPLITS / "foldA"
    if not d.exists():
        sys.exit(f"need either '{BACK_ZIP.name}' or {d} -- have neither.\n"
                 "  splits/foldA/*.txt list all 1100 front filenames; the back subset is\n"
                 "  their complement in the 3000-image Roboflow export.")
    for f in sorted(d.glob("*.txt")):
        for line in f.read_text().split("\n"):
            line = line.strip()
            if line:
                front.add(os.path.basename(line))
    if not front:
        sys.exit(f"{d}/*.txt contained no filenames")
    print(f"  front filename list: {len(front)} names from {d.as_posix()}/*.txt")
    return front, "front-complement"


def extract(allow_mismatch: bool = False) -> None:
    """Write the back-facing subset to raw/back/<split>/{images,labels}."""
    if not TOTAL_ZIP.exists():
        sys.exit(f"missing {TOTAL_ZIP.name}. Restore it from Roboflow\n"
                 "  megh-desai/cctv-fraud-detection-1yo3b (full 3000-image export;\n"
                 "  pick a bbox format that preserves original filenames).\n"
                 "  NOTE: ignore its train/valid/test layout -- it is 100% leaked.")
    sel, mode = _back_selector()
    keep = (lambda base: base in sel) if mode == "back-zip" else (lambda base: base not in sel)
    print(f"  selection mode: {mode}")

    n_img = n_lbl = 0
    with zipfile.ZipFile(TOTAL_ZIP) as zt:
        names = zt.namelist()
        lbl_by_stem = {Path(n).stem: n for n in names if n.lower().endswith(".txt")}
        for n in _jpgs(zt):
            base = os.path.basename(n)
            if not keep(base):
                continue
            d = BACK_DIR / _split_of(n)
            (d / "images").mkdir(parents=True, exist_ok=True)
            (d / "labels").mkdir(parents=True, exist_ok=True)
            (d / "images" / base).write_bytes(zt.read(n))
            n_img += 1
            lp = lbl_by_stem.get(Path(n).stem)
            if lp:
                (d / "labels" / (Path(n).stem + ".txt")).write_bytes(zt.read(lp))
                n_lbl += 1
        for y in (p for p in names if p.endswith("data.yaml")):
            (BACK_DIR / "data.yaml").write_bytes(zt.read(y))

    print(f"extracted {n_img} back-facing images, {n_lbl} labels -> {BACK_DIR}")
    if n_img != EXPECT_N:
        msg = (f"COUNT MISMATCH: expected {EXPECT_N} back-facing images, got {n_img}.\n"
               "  The Roboflow export version has changed, or the selection list is stale.\n"
               "  Pre-committed rule: do not proceed on a mismatched set.")
        if not allow_mismatch:
            sys.exit("ABORT -- " + msg)
        print("WARNING (--allow-count-mismatch) -- " + msg)
    if n_lbl < n_img:
        print(f"NOTE: {n_img - n_lbl} images have no label file.")


# ---------------------------------------------------------------- loading
def _collect(root: Path) -> tuple[list[Path], list[str]]:
    paths, splits = [], []
    for split in ("train", "valid", "test"):
        d = root / split / "images"
        if not d.exists():
            continue
        for p in sorted(d.iterdir()):
            if p.suffix.lower() in (".jpg", ".jpeg"):
                paths.append(p)
                splits.append(split)
    return paths, splits


def _sigs(paths: list[Path]) -> np.ndarray:
    """Same signature as data/audit.py, so the numbers are directly comparable."""
    V = np.zeros((len(paths), THUMB * THUMB), np.float32)
    for i, p in enumerate(paths):
        im = Image.open(p).convert("L").resize((THUMB, THUMB), Image.BILINEAR)
        V[i] = np.asarray(im, np.float32).ravel()
    V -= V.mean(1, keepdims=True)
    V /= V.std(1, keepdims=True) + 1e-6
    return V


def _boxes(img: Path) -> list[tuple[int, float, float, float, float]]:
    """YOLO rows: cls cx cy w h, all normalised."""
    lp = img.parent.parent / "labels" / (img.stem + ".txt")
    out = []
    if lp.exists():
        for line in lp.read_text().split("\n"):
            t = line.split()
            if len(t) >= 5:
                try:
                    out.append((int(t[0]), *(float(x) for x in t[1:5])))
                except ValueError:
                    continue
    return out


def _r2(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or x.std() < 1e-9 or y.std() < 1e-9:
        return float("nan")
    return round(float(np.corrcoef(x, y)[0, 1] ** 2), 3)


# ---------------------------------------------------------------- audit
def audit() -> None:
    names = _class_names()
    paths, splits = _collect(BACK_DIR)
    n = len(paths)
    if n == 0:
        sys.exit("no images found -- run `python data/audit_back.py extract` first")
    verdicts: list[str] = []
    print(f"images: {n}   shipped split counts: {dict(collections.Counter(splits))}")
    if n != EXPECT_N:
        verdicts.append(f"COUNT: {n} != expected {EXPECT_N} -- set is not the known back subset")

    # --- 1. resolution ---------------------------------------------
    res = collections.Counter(Image.open(p).size for p in paths)
    print("\n[1] RESOLUTION")
    for (w, h), c in res.most_common(5):
        print(f"    {w}x{h}: {c}")
    if len(res) > 1:
        verdicts.append(f"RESOLUTION: {len(res)} distinct sizes -- not a uniform native set")
    if (1920, 1080) not in res:
        verdicts.append("RESOLUTION: no 1920x1080 frames -- the front subset's measured "
                        "geometry (115x137 median box) is NOT a valid prior here")

    # --- 2. scenes -------------------------------------------------
    V = _sigs(paths)
    S = (V @ V.T) / (THUMB * THUMB)
    np.fill_diagonal(S, -1.0)
    ii, jj = np.where(np.triu(S >= SCENE_T, 1))
    scenes = sorted(_union_find(n, zip(ii.tolist(), jj.tolist())).values(),
                    key=len, reverse=True)
    print(f"\n[2] DISTINCT SCENES @cos>={SCENE_T}: {len(scenes)}")
    scene_of = {}
    for k, cl in enumerate(scenes):
        for i in cl:
            scene_of[i] = k
    for k, cl in enumerate(scenes[:8]):
        fids = sorted(f for f in (_frame_id(paths[i].stem) for i in cl) if f)
        rng = f"ids {fids[0]}..{fids[-1]}" if fids else "n/a"
        print(f"    scene {k}: {len(cl):5d} frames  {rng:26s} "
              f"splits={dict(collections.Counter(splits[i] for i in cl))}")
    if len(scenes) < 2:
        verdicts.append(f"SCENES: only {len(scenes)} -- cross-scene folds are IMPOSSIBLE. "
                        "Do not substitute a same-scene split; report the limitation.")

    # --- 3. geometry, stratified by depth --------------------------
    rows = []   # (scene, cls, cx, cy, w_px, h_px)
    per_frame = []
    for i, p in enumerate(paths):
        iw, ih = Image.open(p).size
        bs = _boxes(p)
        per_frame.append(len(bs))
        for c, cx, cy, bw, bh in bs:
            rows.append((scene_of.get(i, -1), c, cx, cy, bw * iw, bh * ih))
    if not rows:
        sys.exit("no labels parsed -- cannot report geometry or classes")
    A = np.array([(r[2], r[3], r[4], r[5]) for r in rows], np.float64)
    cx, cy, bw, bh = A[:, 0], A[:, 1], A[:, 2], A[:, 3]
    pf = np.array(per_frame)
    print(f"\n[3] GEOMETRY  boxes={len(rows)}  students/frame mean={pf.mean():.1f} "
          f"median={int(np.median(pf))} max={pf.max()}")
    print(f"    box px  median={int(np.median(bw))}x{int(np.median(bh))}  "
          f"p05={int(np.percentile(bw,5))}x{int(np.percentile(bh,5))}  "
          f"p95={int(np.percentile(bw,95))}x{int(np.percentile(bh,95))}")
    print("    (front subset for comparison: median 115x137, p05 46x62, p95 230x290)")

    print(f"\n    by depth band (image row; band 0 = top of frame = FURTHEST rows):")
    bands = []
    edges = np.linspace(0.0, 1.0, N_DEPTH_BANDS + 1)
    for b in range(N_DEPTH_BANDS):
        hi = cy <= 1.0 if b == N_DEPTH_BANDS - 1 else cy < edges[b + 1]
        m = (cy >= edges[b]) & hi
        if not m.any():
            continue
        med = (int(np.median(bw[m])), int(np.median(bh[m])))
        p05h = int(np.percentile(bh[m], 5))
        top = collections.Counter(names[r[1]] if r[1] < len(names) else str(r[1])
                                 for r, keep in zip(rows, m) if keep).most_common(2)
        bands.append(dict(band=b, cy_range=[round(edges[b], 2), round(edges[b + 1], 2)],
                          n_boxes=int(m.sum()), median_box_px=list(med), p05_height_px=p05h,
                          top_classes=dict(top)))
        print(f"      band {b} cy {edges[b]:.2f}-{edges[b+1]:.2f}: n={int(m.sum()):5d}  "
              f"median={med[0]}x{med[1]}  p05_h={p05h:3d}  top={dict(top)}")
    print("    Any Stream 1 metric MUST be reported per band. A pooled number across a hall")
    print("    whose far rows are several times smaller is not a capability estimate.")

    # --- 4. lens hint (HINT ONLY -- settle with lens_check.py, not by eye) ----
    radius = np.sqrt((cx - 0.5) ** 2 + (cy - 0.5) ** 2)
    r2_row, r2_rad = _r2(cy, bh), _r2(radius, bh)
    print(f"\n[4] LENS HINT (not a determination)")
    print(f"    box height explained by image row   r2={r2_row}")
    print(f"    box height explained by radius      r2={r2_rad}")
    print("    A rectilinear oblique view should be dominated by ROW (depth). Radius")
    print("    explaining comparably or more is a hint of radial compression.")
    print("    DO NOT SETTLE THIS BY EYE -- that was tried and it was wrong. Seated grids")
    print("    confound depth with image row, so this hint cannot settle it either. Run")
    print("    `lens_check.py`: it measures full-width bow against a synthetic ground truth.")

    # --- 5. labels -------------------------------------------------
    cls = collections.Counter(names[r[1]] if r[1] < len(names) else str(r[1]) for r in rows)
    print(f"\n[5] LABELS")
    tot = sum(cls.values())
    for k, v in cls.most_common():
        print(f"    {k:16s} {v:6d}  {100*v/tot:5.1f}%")
    top_share = 100 * cls.most_common(1)[0][1] / tot
    print(f"    (front subset: 'correct posture' was 65% of 7192 boxes)")
    if top_share > 50:
        verdicts.append(f"LABELS: severe imbalance -- '{cls.most_common(1)[0][0]}' is "
                        f"{top_share:.0f}% of boxes. Report per-class, never pooled accuracy.")

    # --- 6. leakage of the shipped split ---------------------------
    tr = np.array([i for i, s in enumerate(splits) if s == "train"])
    leak = {}
    print(f"\n[6] LEAKAGE of the shipped split (@cos>={DUP_T})")
    for split in ("valid", "test"):
        idx = np.array([i for i, s in enumerate(splits) if s == split])
        if len(idx) == 0 or len(tr) == 0:
            continue
        best = S[np.ix_(idx, tr)].max(1)
        pct = float((best >= DUP_T).mean() * 100)
        leak[split] = dict(n=int(len(idx)), leaked_pct=round(pct, 1),
                           median_max_cos=round(float(np.median(best)), 4),
                           max_cos=round(float(best.max()), 4))
        print(f"    {split:5s} n={len(idx):4d}  leaked={pct:5.1f}%  "
              f"median max-cos={np.median(best):.4f}  max={best.max():.4f}")
    if any(v["leaked_pct"] > 20 for v in leak.values()):
        verdicts.append("SPLIT: shipped split UNUSABLE (leaked) -- rebuild scene-disjoint, "
                        "as data/scene_split.py does for the front subset.")

    # --- 7. near-duplicate density (can a same-scene val exist?) ---
    print(f"\n[7] NEAR-DUP DENSITY within each scene (@cos>={DUP_T})")
    dens = []
    for k, cl in enumerate(scenes[:4]):
        if len(cl) < 3:
            continue
        sub = S[np.ix_(cl, cl)]
        twins = (sub >= DUP_T).sum(1)
        med = int(np.median(twins))
        frac = med / max(1, len(cl) - 1)
        dens.append(dict(scene=k, n=len(cl), median_twins=med, frac_of_scene=round(frac, 3)))
        print(f"    scene {k}: median {med} twins of {len(cl)-1} possible ({100*frac:.1f}%)")
    print("    (front subset: 444 of 568 in scene0, 527 of 530 in scene1 -- i.e. impossible)")
    if any(d["frac_of_scene"] > 0.25 for d in dens):
        verdicts.append("VAL: a duplicate-free same-scene val does NOT exist. Carve a "
                        "contiguous block, name it val_leaked_monitor, never report it, "
                        "never early-stop on it -- train a fixed epoch schedule.")

    # --- 8. temporal ----------------------------------------------
    fids = sorted(f for f in (_frame_id(p.stem) for p in paths) if f)
    print(f"\n[8] TEMPORAL STRUCTURE")
    if len(fids) < 2:
        best_run, gaps = 0, np.array([0])
        print(f"    n with parsable id={len(fids)} -- filenames do not carry frame ids in the")
        print("    '<id>_jpg' form, so temporal structure cannot be recovered from names.")
    else:
        best_run = run = 1
        gaps = np.diff(fids)
        for g in gaps:
            run = run + 1 if g <= 1 else 1
            best_run = max(best_run, run)
        print(f"    n with parsable id={len(fids)}  median gap={int(np.median(gaps))}  "
              f"pct gap<=1={float((gaps<=1).mean()*100):.2f}%  longest run={best_run}")
    print("    (front subset: median gap 244, 0.27% adjacent, longest run 2)")
    if best_run < 3:
        verdicts.append("TEMPORAL: no usable consecutive frames -- MOTION CANNOT BE TRAINED "
                        "OR VALIDATED from this data, and movement is Stream 1's assigned "
                        "job. Real rear-view video is required.")

    # --- 9. front <-> back pairing --------------------------------
    print(f"\n[9] FRONT<->BACK PAIRING")
    pairing = None
    fpaths, _ = _collect(FRONT_DIR)
    f_ids = {f for f in (_frame_id(p.stem) for p in fpaths) if f}
    b_ids = set(fids)
    if not fpaths:
        print(f"    SKIPPED -- {FRONT_DIR} not extracted. Run data/audit.py extract to enable.")
    elif not f_ids or not b_ids:
        print("    SKIPPED -- one side has no parsable frame ids; nothing to pair on.")
    else:
        both = sorted(f_ids & b_ids)
        pairing = dict(n_front_ids=len(f_ids), n_back_ids=len(b_ids), n_shared_ids=len(both),
                       front_id_range=[min(f_ids), max(f_ids)],
                       back_id_range=[min(b_ids), max(b_ids)])
        print(f"    front ids {len(f_ids)} range {min(f_ids)}..{max(f_ids)}")
        print(f"    back  ids {len(b_ids)} range {min(b_ids)}..{max(b_ids)}")
        print(f"    shared ids: {len(both)}")
        if both:
            verdicts.append(f"PAIRING: {len(both)} frame ids appear in BOTH subsets. Two "
                            "consequences, both real: (a) candidate front/back correspondence "
                            "ground truth for the shared seat grid, in the deployment domain; "
                            "(b) a fused-system evaluation on this data is NOT independent. "
                            "Confirm by eye that a shared id is the same moment before "
                            "believing (a) -- ids may just be a shared counter.")
        else:
            verdicts.append("PAIRING: no shared frame ids -- no free front/back "
                            "correspondence, and no fused-eval independence problem.")

    # --- report ---------------------------------------------------
    REPORTS.mkdir(exist_ok=True)
    rep = dict(
        n_images=n, expected=EXPECT_N, shipped_split_counts=dict(collections.Counter(splits)),
        resolutions={f"{w}x{h}": c for (w, h), c in res.most_common()},
        scene_threshold=SCENE_T, n_scenes=len(scenes), scene_sizes=[len(s) for s in scenes],
        n_boxes=len(rows), students_per_frame=dict(
            mean=round(float(pf.mean()), 2), median=int(np.median(pf)), max=int(pf.max())),
        box_px=dict(median=[int(np.median(bw)), int(np.median(bh))],
                    p05=[int(np.percentile(bw, 5)), int(np.percentile(bh, 5))],
                    p95=[int(np.percentile(bw, 95)), int(np.percentile(bh, 95))]),
        depth_bands=bands,
        lens_hint=dict(r2_box_height_vs_row=r2_row, r2_box_height_vs_radius=r2_rad,
                       note="HINT ONLY -- settle by eye on native-resolution frames"),
        class_counts=dict(cls.most_common()), top_class_share_pct=round(top_share, 1),
        dup_threshold=DUP_T, shipped_split_leakage=leak, near_dup_density=dens,
        temporal=dict(n_ids=len(fids), median_gap=int(np.median(gaps)),
                      pct_gap_le_1=round(float((gaps <= 1).mean() * 100), 2),
                      longest_consecutive_run=int(best_run)),
        front_back_pairing=pairing,
        verdicts=verdicts,
    )
    out = REPORTS / "audit_back.json"
    out.write_text(json.dumps(rep, indent=2))
    print(f"\nwrote {out.as_posix()}")

    print("\n" + "=" * 72)
    if verdicts:
        print(f"VERDICTS ({len(verdicts)}) -- pre-committed rules that fired:")
        for v in verdicts:
            print(f"  - {v}")
    else:
        print("VERDICTS: none fired.")
    print("STILL OPEN: lens composition. Run `sheets` and judge it by eye -- it decides")
    print("whether undistortion of the training data is on Stream 1's critical path.")
    print("=" * 72)


# ---------------------------------------------------------------- sheets
def sheets(per: int = 40, cell: int = 176, native: int = 3) -> None:
    """Per scene: a thumbnail grid for coverage, plus NATIVE-resolution frames.

    The native frames are the point. Stream 2 Phase 0.5d established that a 320px
    contact-sheet cell cannot separate a front view from a rear one; the same limit
    applies to judging barrel distortion. Look at the full-resolution copies for
    bowed desk edges and wall/ceiling lines.
    """
    paths, _ = _collect(BACK_DIR)
    if not paths:
        sys.exit("no images -- run `python data/audit_back.py extract` first")
    V = _sigs(paths)
    S = (V @ V.T) / (THUMB * THUMB)
    np.fill_diagonal(S, -1.0)
    ii, jj = np.where(np.triu(S >= SCENE_T, 1))
    scenes = sorted(_union_find(len(paths), zip(ii.tolist(), jj.tolist())).values(),
                    key=len, reverse=True)
    SHEETS.mkdir(parents=True, exist_ok=True)
    cols = 8
    for k, cl in enumerate(scenes[:6]):
        pick = cl[:: max(1, len(cl) // per)][:per]
        r = (len(pick) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * cell, r * cell), "black")
        for m, i in enumerate(pick):
            im = Image.open(paths[i]).convert("RGB")
            im.thumbnail((cell, cell), Image.LANCZOS)
            sheet.paste(im, ((m % cols) * cell, (m // cols) * cell))
        f = SHEETS / f"back_scene{k}_n{len(cl)}.jpg"
        sheet.save(f, quality=88)
        print(f"  {f.name}  ({len(pick)} of {len(cl)} frames)")

        step = max(1, len(cl) // (native + 1))
        for j, i in enumerate(cl[step::step][:native]):
            g = SHEETS / f"back_scene{k}_native{j}_{paths[i].stem[:24]}.jpg"
            g.write_bytes(paths[i].read_bytes())
            print(f"  {g.name}  <- NATIVE resolution")
    print("\nDo NOT judge the lens from these: an eye on native frames called this corpus")
    print("fisheye and it is wide-angle barrel. Run `lens_check.py` for the lens.")
    print("Do confirm these are rear views: chair backs and backs of heads, never desk fronts.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["extract", "audit", "sheets"])
    ap.add_argument("--root", type=Path, default=None,
                    help="dataset root holding the zips (default: the script's parent repo)")
    ap.add_argument("--allow-count-mismatch", action="store_true",
                    help="override the pre-committed abort when the count is not 1900")
    a = ap.parse_args()
    if a.root:
        _rebind(a.root)
    print(f"root: {ROOT.as_posix()}")
    if a.cmd == "extract":
        extract(allow_mismatch=a.allow_count_mismatch)
    else:
        {"audit": audit, "sheets": sheets}[a.cmd]()
