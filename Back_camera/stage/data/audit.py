"""Dataset audit for front-facing CCTV exam data.

Answers three questions with numbers, not opinion:
  1. How many DISTINCT SCENES (source videos) does the data actually contain?
  2. Is the official train/val/test split LEAKED (near-duplicate frames across splits)?
  3. Is there recoverable TEMPORAL structure (consecutive frames) for motion modelling?

Method: dHash-style perceptual signature (16x16 grayscale, per-image z-normalised),
cosine similarity, union-find clustering. Contiguous frame-ID blocks == one video.

Usage:
    python data/audit.py extract   # unpack front-facing subset -> raw/front/
    python data/audit.py audit     # scene count + leakage + temporal report
    python data/audit.py sheets    # contact sheets for visual front/back check
"""
from __future__ import annotations
import io, json, os, re, sys, zipfile, argparse, collections
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TOTAL_ZIP = ROOT / "Dataset_labelled.zip"
BACK_ZIP = ROOT / "BACK CAMERA.zip"
FRONT_DIR = ROOT / "raw" / "front"
REPORTS = ROOT / "reports"
SHEETS = ROOT / "samples" / "contact_sheets"

THUMB = 16          # signature grid
DUP_T = 0.95        # >= this cosine => near-duplicate frame (leakage)
SCENE_T = 0.90      # >= this cosine => same scene/video


def _jpgs(zf: zipfile.ZipFile) -> list[str]:
    return [n for n in zf.namelist() if n.lower().endswith(".jpg")]


def _split_of(name: str) -> str:
    for p in name.split("/"):
        if p in ("train", "valid", "test"):
            return p
    return "?"


def _frame_id(stem: str) -> int | None:
    m = re.match(r"^(\d+)_jpg", stem)
    return int(m.group(1)) if m else None


# ---------------------------------------------------------------- extract
def extract() -> None:
    """Write the front-facing subset (total minus back-facing) to raw/front/."""
    with zipfile.ZipFile(BACK_ZIP) as zb:
        back = {os.path.basename(n) for n in _jpgs(zb)}

    n_img = n_lbl = 0
    with zipfile.ZipFile(TOTAL_ZIP) as zt:
        names = zt.namelist()
        lbl_by_stem = {
            Path(n).stem: n for n in names if n.lower().endswith(".txt")
        }
        for n in _jpgs(zt):
            base = os.path.basename(n)
            if base in back:
                continue                      # back-facing -> out of scope
            split = _split_of(n)
            d = FRONT_DIR / split
            (d / "images").mkdir(parents=True, exist_ok=True)
            (d / "labels").mkdir(parents=True, exist_ok=True)
            (d / "images" / base).write_bytes(zt.read(n))
            n_img += 1
            lp = lbl_by_stem.get(Path(n).stem)
            if lp:
                (d / "labels" / (Path(n).stem + ".txt")).write_bytes(zt.read(lp))
                n_lbl += 1
        for y in (p for p in names if p.endswith("data.yaml")):
            (FRONT_DIR / "data.yaml").write_bytes(zt.read(y))
    print(f"extracted {n_img} front images, {n_lbl} labels -> {FRONT_DIR}")


# ---------------------------------------------------------------- signatures
def _signatures() -> tuple[list[str], list[str], np.ndarray]:
    paths, splits = [], []
    for split in ("train", "valid", "test"):
        d = FRONT_DIR / split / "images"
        if not d.exists():
            continue
        for p in sorted(d.iterdir()):
            paths.append(str(p))
            splits.append(split)
    V = np.zeros((len(paths), THUMB * THUMB), np.float32)
    for i, p in enumerate(paths):
        im = Image.open(p).convert("L").resize((THUMB, THUMB), Image.BILINEAR)
        V[i] = np.asarray(im, np.float32).ravel()
    V -= V.mean(1, keepdims=True)
    V /= V.std(1, keepdims=True) + 1e-6
    return paths, splits, V


def _union_find(n: int, pairs) -> dict[int, list[int]]:
    par = list(range(n))
    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            par[rb] = ra
    out = collections.defaultdict(list)
    for i in range(n):
        out[find(i)].append(i)
    return out


# ---------------------------------------------------------------- audit
def audit() -> None:
    paths, splits, V = _signatures()
    n = len(paths)
    if n == 0:
        sys.exit("no images found - run `python data/audit.py extract` first")
    S = (V @ V.T) / (THUMB * THUMB)
    np.fill_diagonal(S, -1.0)
    print(f"images: {n}   split counts: {dict(collections.Counter(splits))}\n")

    # --- 1. scenes -------------------------------------------------
    ii, jj = np.where(np.triu(S >= SCENE_T, 1))
    clusters = _union_find(n, zip(ii.tolist(), jj.tolist()))
    clusters = sorted(clusters.values(), key=len, reverse=True)
    print(f"[1] DISTINCT SCENES @cos>={SCENE_T}: {len(clusters)}")
    for k, cl in enumerate(clusters[:8]):
        fids = sorted(f for f in (_frame_id(Path(paths[i]).stem) for i in cl) if f)
        rng = f"ids {fids[0]}..{fids[-1]}" if fids else "n/a"
        sp = collections.Counter(splits[i] for i in cl)
        print(f"    scene {k}: {len(cl):5d} frames  {rng:26s} splits={dict(sp)}")

    # --- 2. leakage ------------------------------------------------
    tr = np.array([i for i, s in enumerate(splits) if s == "train"])
    print(f"\n[2] LEAKAGE (val/test frame with a train twin @cos>={DUP_T})")
    leak_summary = {}
    for split in ("valid", "test"):
        idx = np.array([i for i, s in enumerate(splits) if s == split])
        if len(idx) == 0 or len(tr) == 0:
            continue
        best = S[np.ix_(idx, tr)].max(1)
        pct = float((best >= DUP_T).mean() * 100)
        leak_summary[split] = dict(
            n=len(idx), leaked_pct=round(pct, 1),
            median_max_cos=round(float(np.median(best)), 4),
            max_cos=round(float(best.max()), 4))
        print(f"    {split:5s} n={len(idx):4d}  leaked={pct:5.1f}%  "
              f"median max-cos={np.median(best):.4f}  max={best.max():.4f}")

    # --- 3. temporal ----------------------------------------------
    fids = sorted(f for f in (_frame_id(Path(p).stem) for p in paths) if f)
    gaps = np.diff(fids)
    run = best_run = 1
    for g in gaps:
        run = run + 1 if g <= 1 else 1
        best_run = max(best_run, run)
    print(f"\n[3] TEMPORAL STRUCTURE")
    print(f"    median frame-id gap={int(np.median(gaps))}  "
          f"pct gap<=1={float((gaps<=1).mean()*100):.2f}%  "
          f"longest consecutive run={best_run}")

    REPORTS.mkdir(exist_ok=True)
    rep = dict(n_images=n, split_counts=dict(collections.Counter(splits)),
               scene_threshold=SCENE_T, n_scenes=len(clusters),
               scene_sizes=[len(c) for c in clusters],
               dup_threshold=DUP_T, leakage=leak_summary,
               median_frame_gap=int(np.median(gaps)),
               pct_gap_le_1=round(float((gaps <= 1).mean() * 100), 2),
               longest_consecutive_run=int(best_run))
    (REPORTS / "audit_front.json").write_text(json.dumps(rep, indent=2))
    print(f"\nwrote {REPORTS/'audit_front.json'}")

    verdict = ("UNUSABLE for val/test as-shipped; needs scene-disjoint resplit"
               if any(v["leaked_pct"] > 20 for v in leak_summary.values())
               else "split looks clean")
    print(f"VERDICT: {verdict}")


# ---------------------------------------------------------------- sheets
def sheets(per: int = 40, cell: int = 176) -> None:
    """Contact sheets per scene, for visual front-facing confirmation."""
    paths, splits, V = _signatures()
    S = (V @ V.T) / (THUMB * THUMB); np.fill_diagonal(S, -1.0)
    ii, jj = np.where(np.triu(S >= SCENE_T, 1))
    clusters = sorted(_union_find(len(paths), zip(ii.tolist(), jj.tolist())).values(),
                      key=len, reverse=True)
    SHEETS.mkdir(parents=True, exist_ok=True)
    cols = 8
    for k, cl in enumerate(clusters[:6]):
        pick = cl[:: max(1, len(cl) // per)][:per]
        rows = (len(pick) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * cell, rows * cell), "black")
        for m, i in enumerate(pick):
            im = Image.open(paths[i]).convert("RGB")
            im.thumbnail((cell, cell), Image.LANCZOS)
            sheet.paste(im, ((m % cols) * cell, (m // cols) * cell))
        f = SHEETS / f"scene{k}_n{len(cl)}.jpg"
        sheet.save(f, quality=88)
        print(f"  {f.name}  ({len(pick)} of {len(cl)} frames)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["extract", "audit", "sheets"])
    a = ap.parse_args()
    {"extract": extract, "audit": audit, "sheets": sheets}[a.cmd]()
