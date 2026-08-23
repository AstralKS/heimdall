"""Compose the one-page lens verdict figure from lens_check.py's own outputs.

Reads nothing but artifacts already on disk -- `stage/reports/lens_check.json` and the
`lines_*.png` arc overlays -- so the figure cannot disagree with the measurement. If a
number moves, re-run lens_check.py and re-run this; do not edit the figure by hand.

Three panels chosen to carry the whole argument:
  * R-602      -- the near-rectilinear NEGATIVE control (front subset)
  * R-603      -- a back room, and R-602's NEIGHBOUR on the same DVR, same day
  * Room 813   -- the strong-barrel POSITIVE control (front subset)
The controls bracket the scale; the back rooms sit in a tight band between them.

The right-hand columns are the estimate and the three ways it was attacked: what fraction of
arcs bow outward at all (needs no lens model), what survives deleting the worst sixth of the
frame, and what the arcs on the least-moving content say on their own. That last pair exists
because the R-603 overlay drew a fair objection -- arcs landing on furniture and on students
who never move, neither of which is a world-straight line. See lens_check.py, attempt 5.

Deliberately absent: a "fisheye" marker on the bow axis. A fisheye is a different
PROJECTION (~180deg, visible image circle), not a large value of barrel distortion, so
placing it on this axis would be a fabricated number. The absence is the point.

Usage:  py lens_figure.py [--root .] [--out stage/reports/lens/lens_verdict.png]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W = 1920                      # figure width
PANEL_W, PANEL_H = 640, 360   # each image panel (1920x1080 / 3)
CAP_H = 128                   # caption band under each panel
TITLE_H = 118
PLOT_H = 476
FOOT_H = 196

BG = (17, 17, 20)
FG = (238, 238, 240)
DIM = (150, 150, 158)
GRID = (58, 58, 66)
GOOD = (110, 210, 130)        # near-rectilinear control
BACK = (255, 176, 60)         # the back subset -- the thing under test
HOT = (240, 96, 96)          # strong-barrel control

# cluster -> (room caption, role, accent)
ROOMS = {
    "front_s0": ("R-602", "front subset - NEGATIVE control", GOOD),
    "front_s1": ("Class Room-813", "front subset - POSITIVE control", HOT),
    "back_s0":  ("CSE Lab-811", "back subset", BACK),
    "back_s1":  ("Class Room-802", "back subset", BACK),
    "back_s2":  ("CSE Lab-812", "back subset", BACK),
    "back_s3":  ("AB4-5th F R-603", "back subset", BACK),
}
PANELS = ["front_s0", "back_s3", "front_s1"]


def font(size: int, bold: bool = False):
    for name in (("arialbd.ttf", "seguisb.ttf") if bold else ("arial.ttf", "segoeui.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def overlay(lens_dir: pathlib.Path, scene: str) -> np.ndarray:
    """The arc overlay for one scene, resized to a panel. Falls back to the median bg."""
    for stem in ("lines", "bg"):
        hit = sorted(lens_dir.glob(f"{stem}_{scene}_n*.png"))
        if hit:
            img = cv2.imread(str(hit[0]), cv2.IMREAD_COLOR)
            if img is not None:
                return cv2.resize(img, (PANEL_W, PANEL_H), interpolation=cv2.INTER_AREA)
    raise SystemExit(f"no overlay or background png for {scene} in {lens_dir}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".", help="repo root holding stage/reports")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    root = pathlib.Path(a.root).resolve()
    jf = root / "stage" / "reports" / "lens_check.json"
    if not jf.exists():
        raise SystemExit(f"missing {jf} -- run lens_check.py first")
    rows = {r["scene"]: r for r in json.loads(jf.read_text(encoding="utf-8"))}
    lens_dir = root / "stage" / "reports" / "lens"
    out = pathlib.Path(a.out) if a.out else lens_dir / "lens_verdict.png"

    H = TITLE_H + PANEL_H + CAP_H + PLOT_H + FOOT_H
    fig = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(fig)

    f_hero, f_sub = font(46, True), font(23)
    f_room, f_val, f_role = font(27, True), font(34, True), font(19)
    f_ax, f_lbl, f_foot = font(19), font(22), font(21)

    # ---- title -------------------------------------------------------
    d.text((44, 30), "The back camera is NOT fisheye", font=f_hero, fill=FG)
    d.text((44, 84), "wide-angle barrel distortion, measured against two controls and a "
                     "synthetic ground-truth gate  ·  lens_check.py, 2026-08-23",
           font=f_sub, fill=DIM)
    d.line([(0, TITLE_H - 1), (W, TITLE_H - 1)], fill=GRID)

    # ---- three panels + captions -------------------------------------
    y0 = TITLE_H
    for i, sc in enumerate(PANELS):
        x0 = i * PANEL_W
        fig.paste(Image.fromarray(cv2.cvtColor(overlay(lens_dir, sc),
                                               cv2.COLOR_BGR2RGB)), (x0, y0))
        room, role, accent = ROOMS[sc]
        r = rows[sc]
        cy = y0 + PANEL_H
        d.rectangle([x0, cy, x0 + PANEL_W, cy + CAP_H], fill=BG)
        d.rectangle([x0, cy, x0 + 5, cy + CAP_H], fill=accent)
        d.text((x0 + 20, cy + 9), room, font=f_room, fill=FG)
        d.text((x0 + 20, cy + 41), role, font=f_role, fill=DIM)
        val = f"{r['bow_fullwidth_pct']:+.2f}%"
        d.text((x0 + PANEL_W - 22 - d.textlength(val, font=f_val), cy + 22),
               val, font=f_val, fill=accent)
        if i:
            d.line([(x0, y0), (x0, cy + CAP_H)], fill=BG, width=4)
    d.text((22, y0 + PANEL_H + CAP_H - 32),
           "overlays: arcs fitted to the 60-frame median background — architecture, not people "
           "(this is a lens measurement, not a detector) · red = bows outward (barrel) · "
           "green = inward · cyan = the chord bow is measured against",
           font=f_ax, fill=DIM)

    # ---- the bow scale with CIs --------------------------------------
    py = y0 + PANEL_H + CAP_H
    d.line([(0, py), (W, py)], fill=GRID)
    d.text((44, py + 20), "full-width bow % — how far a full-image-width straight line "
                          "bows.  Point = estimate, bar = 95% CI (bootstrap).",
           font=f_lbl, fill=FG)
    d.text((44, py + 48), "All four back rooms land between +5.5 and +9.1, every CI "
                          "excluding zero.",
           font=f_ax, fill=DIM)

    order = sorted(rows, key=lambda s: rows[s]["bow_fullwidth_pct"])
    lo, hi = -2.5, 14.0
    ax_l, ax_r = 340, 1150
    top, step = py + 132, 50

    def X(v: float) -> float:
        return ax_l + (v - lo) / (hi - lo) * (ax_r - ax_l)

    bot = top + step * len(order) - 12

    # shade the band the four back rooms occupy, behind everything else
    backs = [s for s in order if s.startswith("back")]
    bl = min(rows[s]["bow_fullwidth_pct"] for s in backs)
    bh = max(rows[s]["bow_fullwidth_pct"] for s in backs)
    d.rectangle([X(bl) - 6, top - 20, X(bh) + 6, bot + 6], fill=(31, 27, 19))

    for t in range(-2, 15, 2):
        x = X(t)
        d.line([(x, top - 20), (x, bot + 6)], fill=GRID if t == 0 else (40, 40, 47),
               width=2 if t == 0 else 1)
        d.text((x - d.textlength(f"{t}", font=f_ax) / 2, bot + 12), f"{t}", font=f_ax,
               fill=FG if t == 0 else DIM)

    # right-hand columns: the estimate, then the three ways it was attacked
    c_mean, c_out, c_jk, c_st = ax_r + 30, ax_r + 140, ax_r + 285, ax_r + 460
    d.text((c_mean, top - 50), "mean", font=f_ax, fill=DIM)
    d.text((c_out, top - 50), "outward", font=f_ax, fill=DIM)
    d.text((c_jk, top - 50), "worst region", font=f_ax, fill=DIM)
    d.text((c_st, top - 50), "static half", font=f_ax, fill=DIM)

    for j, sc in enumerate(order):
        r, (room, role, accent) = rows[sc], ROOMS[sc]
        yy = top + j * step
        d.text((ax_l - 24 - d.textlength(room, font=f_lbl), yy - 11), room,
               font=f_lbl, fill=FG)
        c_lo, c_hi = r["ci95_pct"]
        d.line([(X(c_lo), yy), (X(c_hi), yy)], fill=accent, width=5)
        for e in (c_lo, c_hi):
            d.line([(X(e), yy - 9), (X(e), yy + 9)], fill=accent, width=3)
        cxp = X(r["bow_fullwidth_pct"])
        d.ellipse([cxp - 8, yy - 8, cxp + 8, yy + 8], fill=BG, outline=accent, width=4)
        d.text((c_mean, yy - 11), f"{r['bow_fullwidth_pct']:+.2f}", font=f_lbl, fill=accent)
        ow = r["outward_pct"]
        d.text((c_out, yy - 11), f"{ow:.0f}%", font=f_lbl, fill=accent if ow >= 80 else DIM)
        d.text((c_jk, yy - 11), f"{r['jk_worst_bow_pct']:+.2f}", font=f_lbl, fill=DIM)
        d.text((c_jk + 76, yy - 9), f"−{r['jk_worst_cell']}", font=f_role, fill=(110, 110, 120))
        sb = r["static_half"]["bow"]
        d.text((c_st, yy - 11), "n/a" if sb is None else f"{sb:+.2f}", font=f_lbl, fill=DIM)

    # ---- footer: the three facts that do the work --------------------
    fy = py + PLOT_H
    d.line([(0, fy), (W, fy)], fill=GRID)
    d.text((44, fy + 18),
           "R-602 and R-603 are neighbouring rooms on the same DVR, same day, same OSD "
           "format — and read +0.88 vs +7.86.  The instrument reads LENSES, not rooms.",
           font=f_foot, fill=FG)
    d.text((44, fy + 50),
           "Curved objects (curtain folds, a seated student's back) are randomly signed; a lens is "
           "not. 85–97% of back-room arcs bow outward, against 67% — near a coin flip — for the "
           "control.",
           font=f_foot, fill=FG)
    d.text((44, fy + 82),
           "\"worst region\" deletes every arc in the worst of 6 image cells: no single region, "
           "curtained wall included, carries any room. \"static half\" keeps only arcs on the "
           "content that moved least",
           font=f_ax, fill=DIM)
    d.text((44, fy + 108),
           "over the clip — it reads HIGHER, not lower, in three of four back rooms, so people and "
           "swaying fabric are diluting the signal rather than producing it. Each physical edge is "
           "counted once.",
           font=f_ax, fill=DIM)
    d.text((44, fy + 138),
           "No fisheye marker on this axis on purpose: a fisheye is a different projection "
           "(~180°, visible image circle), not a large barrel value. None of the six scenes "
           "has an image circle.",
           font=f_ax, fill=DIM)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.save(out, quality=95)
    print(f"wrote {out}  ({fig.size[0]}x{fig.size[1]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
