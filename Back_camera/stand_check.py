"""Put `Stand` boxes in front of a human eye, per room -- the only method that has ever worked
on this class.

Questions this answers:
  1. In one room, across its whole timeline, who does `Stand` actually mark?
  2. Is a given unlabelled person the same individual who IS `Stand`-labelled in other frames?

Why it exists. The audit's headline label finding (`Stand` = the invigilator, section 6 of
STREAM1_PHASE04_BACK_AUDIT.md) came from 30 hand-inspected crops, and no summary statistic in the
whole audit revealed it. Later, the money-shot figure asserted "Stand = INVIGILATOR" over every
`Stand` box it drew, and in CSE Lab-812 that assertion was FALSE: the box was on a person in the
side aisle with no lanyard and no exam scripts, while the room's recurring invigilator stood a few
metres away carrying papers and NO annotation at all. A reader spotted it in the rendered figure.
This script is what makes that class of check repeatable instead of a one-off.

PRE-COMMITTED RULES -- read before quoting anything this produces:
  * This is an INSPECTION tool, not a measurement. It cannot decide staff-vs-student; it crops
    pixels and a person decides. There is therefore no pass/fail gate and no selftest, because
    there is no number to validate. Do not build a threshold on top of it.
  * A verdict from `n` crops is a statement about those `n` crops. It is NOT a corpus rate.
    Report it as "k of n sampled", never as a percentage of the class.
  * Sampling is EVENLY SPACED over the room's frame-id order, so a verdict cannot come from one
    contiguous clip. It is not random; re-running gives the same crops on purpose.
  * Identity claims ("same person as frame X") rest on outfit plus position at 1-frame-per-8s
    sampling. That is good enough to say "the recurring invigilator" and not good enough for
    anything a person's name would attach to. Do not push it further.

Usage:
  py stand_check.py --room "CSE Lab-812"                 # contact sheet over the room timeline
  py stand_check.py --room "CSE Lab-812" --frames 435152,597356,425521
  py stand_check.py --all                                # one sheet per room
Outputs land in stage/reports/labels/.
"""

from __future__ import annotations

import argparse
import ast
import pathlib
import re
import sys

import cv2
import numpy as np

# Room <-> frame-id ranges. room_check.py is the authority and gates these; keep them in step.
# Corrected 2026-08-23 from OSD captions: `CSE Lab class-610` is a FIFTH room that the original
# four-room mapping omitted entirely, and Class Room-802 starts at 602495, not the documented
# 617119. Between them that recovered 58 frames -- 75 of them `Stand` boxes -- that every
# range-iterating script had been silently skipping.
ROOMS = {
    "CSE Lab class-610": (254,    5918),
    "R-603":             (6164,   24139),
    "CSE Lab-812":       (414605, 601388),
    "Class Room-802":    (602495, 799628),
    "CSE Lab-811":       (800394, 1034529),
}
STAND = "Stand"
CW, CH = 170, 340                    # crop cell size in the contact sheet
PAD = 26                             # context pixels around each box, native scale


def class_names(back_dir: pathlib.Path) -> list[str]:
    m = re.search(r"^names:\s*(\[.*\])\s*$", (back_dir / "data.yaml").read_text(), re.M)
    if not m:
        raise SystemExit(f"no names: row in {back_dir / 'data.yaml'}")
    return [str(x) for x in ast.literal_eval(m.group(1))]


def stand_boxes(back_dir: pathlib.Path, si: int,
                lo: int = 0, hi: int = 1 << 62) -> list[tuple[int, pathlib.Path, list[float]]]:
    """Every `Stand` box whose frame id falls in [lo, hi], sorted by frame id."""
    found = []
    for split in ("train", "valid", "test"):
        d = back_dir / split / "images"
        if not d.exists():
            continue
        for p in sorted(d.iterdir()):
            m = re.match(r"^(\d+)_jpg\.rf\.", p.name)
            if not m or not (lo <= int(m.group(1)) <= hi):
                continue
            lp = p.parent.parent / "labels" / (p.stem + ".txt")
            if not lp.exists():
                continue
            for line in lp.read_text().split("\n"):
                t = line.split()
                if len(t) >= 5 and int(t[0]) == si:
                    found.append((int(m.group(1)), p, [float(x) for x in t[1:5]]))
    found.sort(key=lambda z: z[0])
    return found


def crop(p: pathlib.Path, box: list[float]) -> tuple[np.ndarray, int, int]:
    img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"could not decode {p}")
    h, w = img.shape[:2]
    cx, cy, bw, bh = box
    x0, y0 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
    x1, y1 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
    c = img[max(0, y0 - PAD):min(h, y1 + PAD), max(0, x0 - PAD):min(w, x1 + PAD)]
    return c, x1 - x0, y1 - y0


def sheet(cells: list[tuple[str, np.ndarray]], out: pathlib.Path) -> None:
    if not cells:
        raise SystemExit("nothing to draw -- no Stand boxes matched")
    img = np.full((CH + 34, CW * len(cells), 3), 24, np.uint8)
    for j, (lbl, c) in enumerate(cells):
        if c.size == 0:                      # degenerate box -> mark the cell, do not crash
            cv2.putText(img, "EMPTY", (j * CW + 12, CH // 2), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (60, 60, 220), 2, cv2.LINE_AA)
        else:
            img[0:CH, j * CW:(j + 1) * CW] = cv2.resize(c, (CW, CH), interpolation=cv2.INTER_CUBIC)
        cv2.putText(img, lbl, (j * CW + 4, CH + 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.44, (235, 235, 240), 1, cv2.LINE_AA)
        cv2.line(img, ((j + 1) * CW - 1, 0), ((j + 1) * CW - 1, CH), (90, 90, 96), 1)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", img)[1].tofile(str(out))
    print(f"  wrote {out}  ({img.shape[1]}x{img.shape[0]}, {len(cells)} crops)")


def do_room(back_dir: pathlib.Path, rep_dir: pathlib.Path, si: int, room: str, k: int) -> None:
    lo, hi = ROOMS[room]
    found = stand_boxes(back_dir, si, lo, hi)
    slug = room.replace(" ", "_").replace("/", "-")
    print(f"{room}: {len(found)} Stand boxes across {len({f[1] for f in found})} frames")
    if not found:
        print("  (none -- nothing to inspect)")
        return
    # evenly spaced over the timeline, deduped, so no verdict rests on one contiguous clip
    idx = ([round(i * (len(found) - 1) / (k - 1)) for i in range(k)]
           if len(found) >= k else list(range(len(found))))
    cells = []
    for i in dict.fromkeys(idx):
        fid, p, box = found[i]
        c, bw, bh = crop(p, box)
        cells.append((f"{fid} {bw}x{bh}", c))
    sheet(cells, rep_dir / f"stand_{slug}.png")


def do_frames(back_dir: pathlib.Path, rep_dir: pathlib.Path, si: int, fids: list[int]) -> None:
    """Side-by-side of named frames' Stand boxes -- for 'is this the same person' questions."""
    all_ = {f[0]: f for f in stand_boxes(back_dir, si)}
    cells = []
    for fid in fids:
        if fid not in all_:
            print(f"  frame {fid}: no Stand box -- skipped")
            continue
        _, p, box = all_[fid]
        c, bw, bh = crop(p, box)
        cells.append((f"{fid} {bw}x{bh}", c))
    if cells:
        sheet(cells, rep_dir / ("stand_compare_" + "_".join(str(f) for f in fids) + ".png"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".", help="holds stage/raw and stage/reports")
    ap.add_argument("--room", default=None, choices=sorted(ROOMS))
    ap.add_argument("--all", action="store_true", help="one contact sheet per room")
    ap.add_argument("--frames", default=None, help="comma-separated frame ids to compare")
    ap.add_argument("-k", type=int, default=12, help="crops per room sheet (default 12)")
    a = ap.parse_args()

    root = pathlib.Path(a.root).resolve()
    back_dir = root / "stage" / "raw" / "back"
    if not back_dir.exists():
        raise SystemExit(f"missing {back_dir} -- run audit_back.py extract first")
    rep_dir = root / "stage" / "reports" / "labels"

    names = class_names(back_dir)
    if STAND not in names:
        raise SystemExit(f"no {STAND!r} class in {names}")
    si = names.index(STAND)

    if not (a.room or a.all or a.frames):
        ap.error("give --room, --all or --frames")
    for room in (sorted(ROOMS) if a.all else ([a.room] if a.room else [])):
        do_room(back_dir, rep_dir, si, room, a.k)
    if a.frames:
        do_frames(back_dir, rep_dir, si, [int(x) for x in a.frames.split(",") if x.strip()])

    print("\nThese are crops for a human to judge. This script asserts nothing about who is "
          "staff.\nQuote any verdict as 'k of n sampled', never as a class percentage.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
