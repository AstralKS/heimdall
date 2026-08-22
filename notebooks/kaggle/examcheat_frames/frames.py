"""Frame-grab pass on Kaggle: answer the questions metadata cannot.

The first kernel measured every file but wrote no contact sheets (its phase_of() read the
owner directory, so the sheet loop matched nothing). Metadata then left three questions open
that only pixels can settle -- this run answers exactly those and returns ~6 jpgs:

  A. MULTIVIEW  V3/V4/V5 share 107 filenames (DSC_0037.MOV exists in all three) but with
     different durations. Are they three CAMERA ANGLES on one exam hall ("MultiV"), or three
     unrelated sessions whose cameras happen to reuse Nikon numbering? This decides whether a
     phase-held-out split is honest or catastrophically leaky (same moment, different angle).
  B. V2_LABELLED  Six V2 files are 1920x1080 @59.94 and 62-116 s with BEHAVIOUR names
     (all_/copy/notes_/gesture_/mobile_/mobile-2_). If these are the real exam hall, they are
     the only long, labelled, correct-viewpoint footage in the dataset.
  C. VIEWPOINT  Per-phase overview of V3/V4/V5 and the 1280x720 DSC_0205-0208 group.

No probing, no signatures -- just seeks and writes. Should take a couple of minutes.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(0)
OUT = Path("/kaggle/working")
CELL = 380


def find_root() -> Path:
    root = Path("/kaggle/input")
    cands = [d for d in root.rglob("V3") if d.is_dir()]
    if not cands:
        sys.exit(f"no V3 dir under {root}: {[p.name for p in root.rglob('*') ][:20]}")
    base = cands[0].parent
    print(f"root = {base}", flush=True)
    return base


def tile(path: Path, frac: float, label: str) -> np.ndarray:
    """One frame at `frac` through the video, letterboxed into a CELL square, labelled."""
    pad = np.zeros((CELL, CELL, 3), np.uint8)
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * frac))
    ok, fr = cap.read()
    cap.release()
    if ok:
        s = CELL / max(fr.shape[:2])
        fr = cv2.resize(fr, (int(fr.shape[1] * s), int(fr.shape[0] * s)),
                        interpolation=cv2.INTER_AREA)
        pad[:fr.shape[0], :fr.shape[1]] = fr
    else:
        cv2.putText(pad, "UNREADABLE", (20, CELL // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 0, 255), 2)
    cv2.rectangle(pad, (0, 0), (CELL - 1, 22), (0, 0, 0), -1)
    cv2.putText(pad, label[:44], (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (0, 255, 255), 1, cv2.LINE_AA)
    return pad


def grid(rows: list[list[tuple]], out: str) -> None:
    """rows = [[(path, frac, label), ...], ...] -> one jpg."""
    imgs = [[tile(p, f, l) for p, f, l in r] for r in rows if r]
    if not imgs:
        print(f"  SKIP {out}: nothing to draw", flush=True)
        return
    w = max(len(r) for r in imgs)
    canvas = [np.hstack(r + [np.zeros((CELL, CELL, 3), np.uint8)] * (w - len(r)))
              for r in imgs]
    cv2.imwrite(str(OUT / out), np.vstack(canvas), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"  wrote {out}  ({len(imgs)}x{w})", flush=True)


def main() -> None:
    IN = find_root()
    d = {p: IN / p / p for p in ("V1", "V2", "V3", "V4", "V5")}
    for k, v in d.items():
        print(f"  {k}: {v.exists()}  {len(list(v.glob('*'))) if v.exists() else 0} files",
              flush=True)

    # --- A. same DSC number across V3/V4/V5: one row per phase, 5 numbers ------
    shared = sorted(set(p.name for p in d["V3"].glob("*.MOV"))
                    & set(p.name for p in d["V4"].glob("*.MOV"))
                    & set(p.name for p in d["V5"].glob("*.MOV")))
    picks = [shared[i] for i in (0, len(shared) // 4, len(shared) // 2,
                                3 * len(shared) // 4, len(shared) - 1)] if shared else []
    print(f"[A] {len(shared)} shared names, showing {picks}", flush=True)
    grid([[(d[ph] / nm, 0.5, f"{ph}/{nm}") for nm in picks] for ph in ("V3", "V4", "V5")],
         "A_multiview_same_name.jpg")

    # --- B. the six behaviour-named 1080p V2 files, 4 frames each --------------
    beh = [p for p in sorted(d["V2"].glob("*"))
           if any(t in p.name.lower() for t in
                  ("all_", "copy", "notes_", "gesture_", "mobile_", "mobile-2_"))]
    print(f"[B] behaviour-named V2 files: {[p.name for p in beh]}", flush=True)
    grid([[(p, f, f"{p.name} @{int(f*100)}%") for f in (0.15, 0.38, 0.62, 0.85)]
          for p in beh], "B_v2_labelled_realhall.jpg")

    # --- C. per-phase overview + the 1280x720 DSC_0205-0208 group -------------
    rows = []
    for ph in ("V3", "V4", "V5"):
        vids = sorted(d[ph].glob("*.MOV"))
        sel = vids[:: max(1, len(vids) // 5)][:5]
        rows.append([(p, 0.5, f"{ph}/{p.name}") for p in sel])
    grid(rows, "C_phase_overview.jpg")

    g720 = [d["V2"] / f"DSC_{n}.MOV" for n in ("0205", "0206", "0207", "0208")]
    grid([[(p, 0.5, f"V2/{p.name}") for p in g720 if p.exists()],
          [(d[ph] / "DSC_0205.MOV", 0.5, f"{ph}/DSC_0205.MOV")
           for ph in ("V3", "V5") if (d[ph] / "DSC_0205.MOV").exists()]],
         "D_720p_group.jpg")

    # --- E. V1 staged set + preprocessed crops, for the record -----------------
    v1 = sorted(d["V1"].glob("*"))
    crops = sorted((IN / "sample_of_our_preprocessed_data_224x224_cropped_clips"
                    / "224x224_cropped_videos").glob("*"))
    grid([[(p, 0.5, f"V1/{p.name}") for p in v1[:: max(1, len(v1) // 5)][:5]],
          [(p, 0.5, f"crop/{p.name}") for p in crops[:: max(1, len(crops) // 5)][:5]]],
         "E_v1_and_crops.jpg")
    print("done", flush=True)


if __name__ == "__main__":
    main()
