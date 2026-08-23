"""Compose the Stream 1 back-camera money shot -- one image, real pixels, no fabricated numbers.

Reads only artifacts already on disk:
  * stage/raw/back/<split>/{images,labels}   -- the 1900 audited rear-oblique frames + GT labels
  * stage/reports/lens_check.json            -- the measured full-width bow per room

and draws one representative NATIVE-resolution frame per room with its ground-truth boxes.

Why this figure exists. Three separate things about the back camera are true, hard to believe
from prose alone, and all visible in the same pixels:

  1. The camera is an ordinary wide-angle CCTV lens -- NOT a fisheye. Barrel distortion is
     visible along the wall/ceiling lines; an image circle is not, because there isn't one.
  2. The `Stand` class labels the INVIGILATOR, not a student standing up. 30/30 sampled crops
     were staff. Here it is in single frames: the `Stand` box is the person at the front with
     the scripts, walking the aisle -- drawn in its own colour so it cannot be missed.
  3. Depth spans a ~2.2x scale range front-to-back, which is why every Stream 1 metric has to
     be reported per depth band rather than pooled.

These are GROUND-TRUTH labels, not detections. Stream 1 has no trained detector -- modelling has
not started -- so there is no mAP, precision or recall to report, and this figure claims none.
What it does show is that the labels sit on students, which is the thing the arc overlays in
lens_check.py were mistaken for.

Room identity comes from the burned-in-OSD frame-id ranges documented in
STREAM1_PHASE04_BACK_AUDIT.md section 3, now gated by room_check.py.

That mapping used to be justified by "it reproduces the dHash scene clusterer's sizes to the frame
(704/551/532/55)". That agreement was real but CIRCULAR: both the ranges and the clusterer left the
same 58 frames unaccounted for, so they agreed on 1,842 of 1,900 and nothing flagged the remainder.
Reading the OSD captions on those 58 found a fifth room and a wrong endpoint (see ROOMS below).
The mapping is trusted here because room_check.py now proves every frame lands in exactly one room
and the counts sum to 1,900 -- not because two methods that share a blind spot agree.

Usage:  py back_figure.py [--root .] [--out stage/reports/back_moneyshot.png]
"""

from __future__ import annotations

import argparse
import ast
import json
import pathlib
import re
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# The four rooms this figure draws PANELS for, with the frame-id ranges read off the burned-in OSD
# captions (audit section 3) and the lens_check.py scene each corresponds to.
#
# NOT the full room list. The corpus holds FIVE rooms: a fifth, `CSE Lab class-610` (16 frames,
# ids 254..5918), was missing from every mapping until 2026-08-23. It gets no panel here because
# no bow was ever measured for it -- a panel would have to show a blank measurement. It is stated
# in the footer instead. room_check.py is the authority for the mapping and gates it; that gate is
# what found this, and it also corrected Class Room-802's lower bound from 617119 to 602495 (42
# frames, 70 of them `Stand` boxes, that this file used to skip).
ROOMS = [
    ("CSE Lab-811",    (800394, 1034529), "back_s0"),
    ("Class Room-802", (602495, 799628),  "back_s1"),
    ("CSE Lab-812",    (414605, 601388),  "back_s2"),
    ("R-603",          (6164,   24139),   "back_s3"),
]

W = 1920
PANEL_W, PANEL_H = 960, 540          # 1920x1080 halved -- 2x2 grid fills exactly 1920x1080
TITLE_H = 132
FOOT_H = 342
_CANVAS_H = 0                        # set in main(); say() uses it as the vertical bound

BG = (17, 17, 20)
FG = (238, 238, 240)
DIM = (150, 150, 158)
GRID = (58, 58, 66)

# Ground-truth box colours, BGR (drawn with cv2 at native resolution).
C_STAND = (60, 120, 255)             # orange-red -- the invigilator, called out on purpose
C_POSTURE = (130, 220, 130)          # green  -- 'correct posture'
C_MOVE = (235, 200, 90)              # cyan   -- the four movement classes
STAND = "Stand"
POSTURE = "correct posture"

FALLBACK_NAMES = ["BackwardMove", "ForwardMove", "LeftSideMove", "RightSideMove",
                  "Stand", "correct posture"]

# Hand-placed markers, and the only hand-authored coordinates in this file. Both were verified by
# eye on a native-resolution crop and then tested against the label file: of the frame's 27 boxes,
# ZERO overlap either rectangle by even one pixel. They mark people carrying NO annotation at all,
# in the same frame whose one `Stand` box is on somebody else entirely.
#
# The first is the room's RECURRING INVIGILATOR, identified by outfit and position, not by guess:
# the same woman in a pale-blue hijab and blue kameez carries a `Stand` box in Lab-812 frames
# 435152 and 597356 (podium, exam scripts in hand, lanyard visible in 597356). In this frame she
# is standing at the front with papers and is UNLABELLED -- so `Stand` here misses the very
# person the class is supposed to be picking out.
#
# The second is described, not interpreted: a full-body figure standing in the aisle leaning over
# a seated student's desk. That posture is invigilator-like, but this person recurs nowhere else
# in the room's `Stand` boxes, so the figure states what is visible and stops there.
#
# One frame, checked by eye -- not a corpus-level rate, and must not be quoted as one.
UNLABELLED = {
    "CSE Lab-812": [((1130, 250, 1270, 560), "standing over a student's desk, UNLABELLED"),
                    ((1080, 195, 1160, 290), "INVIGILATOR (Stand in 435152/597356), UNLABELLED")],
}
C_MISS = (255, 255, 255)
C_WRONG = (48, 48, 210)                      # deep red -- a label that is demonstrably wrong


def font(size: int, bold: bool = False):
    for name in (("arialbd.ttf", "seguisb.ttf") if bold else ("arial.ttf", "segoeui.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def class_names(back_dir: pathlib.Path) -> list[str]:
    """Read names from the export's data.yaml. Same parser as audit_back.py, no pyyaml dep."""
    y = back_dir / "data.yaml"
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


def frame_id(name: str) -> int | None:
    m = re.match(r"^(\d+)_jpg\.rf\.", name)
    return int(m.group(1)) if m else None


def room_of(fid: int | None) -> str | None:
    if fid is None:
        return None
    for room, (lo, hi), _ in ROOMS:
        if lo <= fid <= hi:
            return room
    return None


def boxes_of(img: pathlib.Path) -> list[tuple[int, float, float, float, float]]:
    """YOLO rows: cls cx cy w h, all normalised. Same reader as audit_back.py."""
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


def pick(back_dir: pathlib.Path, names: list[str]) -> dict[str, tuple[pathlib.Path, list]]:
    """One frame per room: the most-populated frame that also contains a `Stand` box.

    Most-populated so the depth range is visible in a single panel; `Stand` required so the
    invigilator finding is visible too. Falls back to most-populated if a room has no `Stand`.
    """
    si = names.index(STAND) if STAND in names else -1
    best: dict[str, tuple[int, int, pathlib.Path, list]] = {}
    for split in ("train", "valid", "test"):
        d = back_dir / split / "images"
        if not d.exists():
            continue
        for p in sorted(d.iterdir()):
            if p.suffix.lower() not in (".jpg", ".jpeg"):
                continue
            room = room_of(frame_id(p.name))
            if room is None:
                continue
            bx = boxes_of(p)
            key = (1 if any(b[0] == si for b in bx) else 0, len(bx))
            if room not in best or key > best[room][:2]:
                best[room] = (key[0], key[1], p, bx)
    return {r: (v[2], v[3]) for r, v in best.items()}


# Per-box verdict on the `Stand` box in each chosen frame, from eye inspection of a 4x crop of
# that exact box (stage/reports contact sheets, regenerable). The tag used to read
# "Stand = INVIGILATOR" on every box, which asserted a per-box claim the figure could not back --
# and in Lab-812 it was FALSE. The class-level claim (30/30 sampled crops were staff) belongs in
# the footer, attributed to its sample; what goes on a box is only what was checked on that box.
STAND_VERDICT = {
    "CSE Lab-811":    ("staff: lanyard/ID", True),
    "Class Room-802": ("staff: lanyard + scripts", True),
    "R-603":          ("staff: at front table", True),
    # The one that was wrong. This box is a young person in a pale top walking the right-hand
    # side aisle: no lanyard, no scripts, not at the podium, and matching none of the 11 other
    # Lab-812 `Stand` subjects sampled across the room's timeline (all adult women in salwar
    # kameez, several with lanyards or exam scripts, mostly at the podium).
    "CSE Lab-812":    ("NOT staff: no lanyard, no scripts", False),
}


def draw_panel(path: pathlib.Path, bx: list, names: list[str], room: str) -> np.ndarray:
    """Draw GT boxes at NATIVE resolution, then downscale. Keeps thin boxes legible."""
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"could not decode {path}")
    h, w = img.shape[:2]
    note, is_staff = STAND_VERDICT.get(room, ("", True))
    for cls, cx, cy, bw, bh in bx:
        nm = names[cls] if 0 <= cls < len(names) else str(cls)
        col = C_STAND if nm == STAND else (C_POSTURE if nm == POSTURE else C_MOVE)
        x0, y0 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
        x1, y1 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w - 1, x1), min(h - 1, y1)
        cv2.rectangle(img, (x0, y0), (x1, y1), col, 5 if nm == STAND else 3)
        if nm == STAND:                      # tag it in the frame, at native scale
            txt = f"Stand -- {note}"
            bg = col if is_staff else C_WRONG
            (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.78, 2)
            tw, th = tw + 16, 42
            tx = min(max(0, x0), w - 1 - tw)  # clamp inside the frame -- it was clipping
            ty = max(th, y0)
            cv2.rectangle(img, (tx, ty - th), (tx + tw, ty), bg, -1)
            cv2.putText(img, txt, (tx + 8, ty - 13),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.78, (255, 255, 255) if not is_staff
                        else (12, 12, 14), 2, cv2.LINE_AA)
    for (mx0, my0, mx1, my1), lbl in UNLABELLED.get(room, []):
        for i in range(0, my1 - my0, 22):    # dashed, so it reads as "not a label"
            cv2.line(img, (mx0, my0 + i), (mx0, min(my1, my0 + i + 11)), C_MISS, 3)
            cv2.line(img, (mx1, my0 + i), (mx1, min(my1, my0 + i + 11)), C_MISS, 3)
        for i in range(0, mx1 - mx0, 22):
            cv2.line(img, (mx0 + i, my0), (min(mx1, mx0 + i + 11), my0), C_MISS, 3)
            cv2.line(img, (mx0 + i, my1), (min(mx1, mx0 + i + 11), my1), C_MISS, 3)
        (tw, _), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.78, 2)
        cv2.putText(img, lbl, (min(mx0, w - 8 - tw), min(h - 8, my1 + 32)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.78, C_MISS, 2, cv2.LINE_AA)
    # depth-band rules -- the 2.2x scale range is a row effect, so show the rows
    for f in (0.25, 0.50, 0.75):
        cv2.line(img, (0, int(h * f)), (w - 1, int(h * f)), (90, 90, 96), 1, cv2.LINE_AA)
    return cv2.resize(img, (PANEL_W, PANEL_H), interpolation=cv2.INTER_AREA)


def degenerate(back_dir: pathlib.Path, names: list[str], px: int = 8) -> dict[str, int]:
    """Count boxes thinner than `px` on either side. Unusable targets, computed at render time.

    Found while checking the Lab-812 `Stand` box by eye: the money-shot frame itself carries a
    RightSideMove box 1.3 x 0.1 px. These produce zero-area targets in training, so the figure
    reports the live count from the labels rather than a number typed in by hand.
    """
    out: dict[str, int] = {}
    for split in ("train", "valid", "test"):
        d = back_dir / split / "images"
        if not d.exists():
            continue
        for p in sorted(d.iterdir()):
            if p.suffix.lower() not in (".jpg", ".jpeg"):
                continue
            for cls, _, _, bw, bh in boxes_of(p):
                if bw * 1920 < px or bh * 1080 < px:
                    nm = names[cls] if 0 <= cls < len(names) else str(cls)
                    out[nm] = out.get(nm, 0) + 1
    return out


def say(d: ImageDraw.ImageDraw, xy: tuple[int, int], s: str, font, fill,
        right: int = W - 20) -> None:
    """Draw text, but ABORT if it would leave the canvas instead of clipping it silently.

    A clipped caption is a wrong figure that still exits 0 -- the exact failure this project
    refuses to accept elsewhere, so it fails loudly here too. Two footer lines were caught
    overrunning by this check after the footer text grew.
    """
    end = xy[0] + d.textlength(s, font=font)
    if end > right:
        raise SystemExit(f"text overruns canvas width by {end - right:.0f}px "
                         f"(x={xy[0]}, limit={right}): {s[:70]!r}...")
    if _CANVAS_H and xy[1] + font.size * 1.35 > _CANVAS_H:
        raise SystemExit(f"text falls off canvas bottom (y={xy[1]}, "
                         f"canvas={_CANVAS_H}): {s[:70]!r}... -- raise FOOT_H")
    d.text(xy, s, font=font, fill=fill)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".", help="holds stage/raw and stage/reports")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    root = pathlib.Path(a.root).resolve()
    back_dir = root / "stage" / "raw" / "back"
    if not back_dir.exists():
        raise SystemExit(f"missing {back_dir} -- run audit_back.py extract first")
    jf = root / "stage" / "reports" / "lens_check.json"
    bow = {}
    if jf.exists():
        bow = {r["scene"]: r for r in json.loads(jf.read_text(encoding="utf-8"))}
    out = pathlib.Path(a.out) if a.out else root / "stage" / "reports" / "back_moneyshot.png"

    names = class_names(back_dir)
    chosen = pick(back_dir, names)
    missing = [r for r, _, _ in ROOMS if r not in chosen]
    if missing:
        raise SystemExit(f"no frames found for {missing}")

    H = TITLE_H + PANEL_H * 2 + FOOT_H
    global _CANVAS_H
    _CANVAS_H = H
    fig = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(fig)
    f_hero, f_sub = font(48, True), font(23)
    f_room, f_val, f_small = font(28, True), font(24, True), font(19)
    f_foot = font(21)

    deg = degenerate(back_dir, names)
    deg_n = sum(deg.values())
    deg_top = ", ".join(f"{v} {k}" for k, v in sorted(deg.items(), key=lambda z: -z[1])[:3])

    say(d, (44, 26), "The back camera: a normal wide-angle CCTV view, and labels that are not "
                     "ready", font=f_hero, fill=FG)
    say(d, (44, 84), "four rooms, one native-resolution frame each, with the dataset's own "
                     "ground-truth boxes  ·  these are LABELS, not detections — Stream 1 has "
                     "no trained detector yet",
           font=f_sub, fill=DIM)
    d.line([(0, TITLE_H - 1), (W, TITLE_H - 1)], fill=GRID)

    for i, (room, _, scene) in enumerate(ROOMS):
        path, bx = chosen[room]
        px, py = (i % 2) * PANEL_W, TITLE_H + (i // 2) * PANEL_H
        fig.paste(Image.fromarray(cv2.cvtColor(draw_panel(path, bx, names, room),
                                               cv2.COLOR_BGR2RGB)), (px, py))
        # in-panel label bar, so no caption band is needed
        d.rectangle([px, py, px + PANEL_W, py + 40], fill=(10, 10, 12))
        d.text((px + 14, py + 8), room, font=f_room, fill=FG)
        n = len(bx)
        r = bow.get(scene)
        tag = f"{n} boxes"
        if r:
            tag += f"   ·   measured bow {r['bow_fullwidth_pct']:+.2f}%"
        d.text((px + PANEL_W - 16 - d.textlength(tag, font=f_val), py + 11), tag,
               font=f_val, fill=(255, 176, 60))

    fy = TITLE_H + PANEL_H * 2
    d.line([(0, fy), (W, fy)], fill=GRID)

    # legend swatches, BGR constants shown as RGB
    lx = 44
    d.rectangle([lx, fy + 20, lx + 26, fy + 42], fill=(C_STAND[2], C_STAND[1], C_STAND[0]))
    say(d, (lx + 38, fy + 20), "Stand  —  usually the INVIGILATOR, not a student standing up "
                               "(30/30 sampled crops were staff).  Never a suspicion signal.",
        font=f_foot, fill=FG)
    d.rectangle([lx, fy + 50, lx + 26, fy + 72], fill=(C_WRONG[2], C_WRONG[1], C_WRONG[0]))
    say(d, (lx + 38, fy + 50), "red tag  =  the claim FAILS on this box. Lab-812's `Stand` is a "
                               "person in the side aisle with no lanyard and no scripts, matching "
                               "none of the 11 other Lab-812 Stand subjects sampled.",
        font=f_foot, fill=FG)
    d.rectangle([lx, fy + 80, lx + 26, fy + 102], outline=FG, width=3)
    say(d, (lx + 38, fy + 80), "dashed white  =  a person with no box of any class at all — "
                               "including that room's recurring invigilator, who is `Stand` in "
                               "frames 435152 and 597356 and unlabelled here.",
        font=f_foot, fill=FG)
    say(d, (lx + 38, fy + 106),
        "So `Stand` both MISSES the invigilator and lands on someone else in the same frame — it is "
        "not even a reliable staff mask. Zero of that frame's 27 boxes overlap either marker. One "
        "frame, by eye; not a rate.",
        font=f_small, fill=DIM)
    d.rectangle([lx, fy + 132, lx + 26, fy + 154], fill=(C_POSTURE[2], C_POSTURE[1], C_POSTURE[0]))
    say(d, (lx + 38, fy + 132), "correct posture", font=f_foot, fill=FG)
    d.rectangle([lx + 250, fy + 132, lx + 276, fy + 154], fill=(C_MOVE[2], C_MOVE[1], C_MOVE[0]))
    say(d, (lx + 288, fy + 132), "the four movement classes  —  semantics of all five non-Stand "
                                 "classes still UNVERIFIED by eye. Modelling is blocked on that.",
        font=f_foot, fill=DIM)
    say(d, (lx + 38, fy + 158),
        f"Separately, {deg_n} boxes corpus-wide are under 8 px on a side ({deg_top}) — one is in "
        f"the Lab-812 frame above. Unusable targets; drop them before any training run.",
        font=f_small, fill=DIM)
    say(d, (lx + 38, fy + 184),
        "The room mapping was wrong too: a FIFTH room (CSE Lab class-610, 16 frames) appeared in no "
        "mapping, and Room-802 began 42 frames earlier than documented — 58 frames skipped.",
        font=f_small, fill=DIM)

    say(d, (44, fy + 220),
        "NORMAL RECTILINEAR CAMERA — NOT FISHEYE.  Barrel distortion is visible along the "
        "wall and ceiling lines; an image circle is not, in any of the five rooms.",
        font=f_foot, fill=FG)
    say(d, (44, fy + 246),
        "Measured full-width bow +5.5 to +9.1% in the four measured rooms, against a +0.88% "
        "near-rectilinear control — wide-angle barrel, correctable with Brown–Conrady "
        "cv2.undistort given a calibration, never cv2.fisheye.",
        font=f_small, fill=DIM)
    say(d, (44, fy + 272),
        "The codebase contains zero cv2.fisheye calls, zero polar/equirectangular transforms, "
        "and applies no undistortion — there is no validated k1/k2, so raw image geometry is "
        "preserved on purpose.",
        font=f_small, fill=DIM)
    say(d, (44, fy + 298),
        "Horizontal rules mark the four depth bands: box height runs 81×117 px at the top of "
        "frame to 178×221 px at the bottom, a 2.2× scale range — report every metric per band, "
        "never pooled.",
        font=f_small, fill=DIM)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.save(out, quality=95)
    print(f"wrote {out}  ({fig.size[0]}x{fig.size[1]})")
    for room, _, scene in ROOMS:
        p, bx = chosen[room]
        cls = sorted({names[b[0]] if 0 <= b[0] < len(names) else str(b[0]) for b in bx})
        print(f"  {room:16s} {len(bx):3d} boxes  {p.name}")
        print(f"                   classes: {', '.join(cls)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
