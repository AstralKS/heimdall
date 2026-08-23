"""tools/readme_assets.py -- build the images the README embeds, from the real pipeline output.

    .venv/Scripts/python.exe tools/readme_assets.py

Writes into docs/assets/:

    behaviour_demo.gif    a slice of the annotated render, looping
    behaviour_frame.jpg   one full-resolution frame of the same render
    vlm_evidence.png      two tier-2 positives with the model's own words burned on

Everything here is *derived*, never drawn by hand. The inputs are `ui/media/demo/` (built by
`ui/prepare_demo.py`) and `reports/_verify/phone_yes/` (built by `tools/vlm_object_check.py`), and
both of those are gitignored -- 60 MB of render and 7 MB of crops that nobody needs in a clone. The
few hundred KB the README actually shows are committed instead, and this script is how they are
regenerated when the pipeline output changes.

WHY A GIF AND NOT THE MP4. GitHub will not autoplay a committed mp4 inline, and the full render is
38 MB. A palette-shared GIF of a fixed camera compresses to a fraction of that, because Pillow
encodes only the rectangle that changed between frames and on a tripod that is just the students.
The trade is 128 colours and no seek bar; for a README that is the right trade.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parent.parent
DEMO = REPO / "ui" / "media" / "demo"
CROPS = REPO / "reports" / "_verify" / "phone_yes"
OUT = REPO / "docs" / "assets"

# 67.4-76.4 s of the hero clip: the run builds from one active event to four, two of them HIGH, and
# the timeline strip at the bottom fills up as it goes. Picked because it is the densest stretch,
# not the most flattering one -- every verdict visible in it is in ui_manifest.json.
GIF_T0, GIF_T1 = 67.4, 76.4
GIF_W = 900
GIF_COLORS = 128
STILL_T = 74.8                     # four events active, ID 9 and ID 10 both HIGH

# One tier-2 positive that holds up and one that does not, same student, same clip. The pair is the
# point: `reason` is a claim to be checked against the crop it came from, not a finding.
EVIDENCE = [
    ("c03_mobile_ev0004_sid6.png",
     "ev0004  \"black object held in hand, not on desk or lap\"  conf 0.95",
     "Defensible. Head is down over the hands, torso turned away from the screen -- and this clip is "
     "the one the dataset labels as mobile usage."),
    ("c03_mobile_ev0005_sid6.png",
     "ev0005  \"orange phone clearly visible in hand\"  conf 0.95",
     "Wrong. That orange card sits in the same spot on the desk partition in all three frames while "
     "the student moves, so it is not in anyone's hand. Same student, same clip, same confidence."),
]


def _font(size: int, bold: bool = False):
    for name in (("segoeuib.ttf", "arialbd.ttf") if bold else ("segoeui.ttf", "arial.ttf")):
        try:
            return ImageFont.truetype(f"C:/Windows/Fonts/{name}", size)
        except OSError:
            continue
    return ImageFont.load_default()


def _read_span(video: Path, t0: float, t1: float, fps_hint: float) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video} -- run ui/prepare_demo.py first")
    fps = cap.get(cv2.CAP_PROP_FPS) or fps_hint
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t0 * fps))
    frames, want = [], int((t1 - t0) * fps)
    for _ in range(want):
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames


def build_gif(width: int = GIF_W, colors: int = GIF_COLORS) -> Path:
    src = DEMO / "annotated_h264.mp4"
    frames = _read_span(src, GIF_T0, GIF_T1, 5.0)
    if not frames:
        raise SystemExit(f"no frames in {GIF_T0}-{GIF_T1}s of {src}")
    h = int(round(frames[0].shape[0] * width / frames[0].shape[1]))
    pil = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).resize((width, h), Image.LANCZOS)
           for f in frames]

    # ONE palette for the whole sequence. Per-frame quantisation would give every frame its own
    # colour table, which defeats the inter-frame diff and roughly triples the file. The palette is
    # sampled from frames spread across the span so late-appearing overlay colours are represented.
    mosaic = Image.new("RGB", (width, h * len(pil[::6])))
    for i, im in enumerate(pil[::6]):
        mosaic.paste(im, (0, i * h))
    pal = mosaic.quantize(colors=colors, method=Image.MEDIANCUT)
    conv = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in pil]

    out = OUT / "behaviour_demo.gif"
    conv[0].save(out, save_all=True, append_images=conv[1:], duration=200, loop=0,
                 optimize=True, disposal=1)
    print(f"  behaviour_demo.gif   {len(conv)} frames  {width}x{h}  {colors} colours  "
          f"{out.stat().st_size / 1e6:.1f} MB")
    return out


def build_still() -> Path:
    frames = _read_span(DEMO / "annotated_h264.mp4", STILL_T, STILL_T + 0.4, 5.0)
    out = OUT / "behaviour_frame.jpg"
    cv2.imwrite(str(out), frames[0], [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"  behaviour_frame.jpg  t={STILL_T}s  {frames[0].shape[1]}x{frames[0].shape[0]}  "
          f"{out.stat().st_size / 1e3:.0f} KB")
    return out


def build_evidence(width: int = 1100) -> Path:
    """Stack the crop strips with the model's verdict and my assessment printed under each."""
    missing = [n for n, _, _ in EVIDENCE if not (CROPS / n).is_file()]
    if missing:
        print(f"  vlm_evidence.png     SKIPPED -- run tools/vlm_object_check.py first ({missing})")
        return OUT / "vlm_evidence.png"

    f_head, f_body = _font(19, bold=True), _font(16)
    pad, gap = 14, 10
    tiles = []
    for name, verdict, note in EVIDENCE:
        im = Image.open(CROPS / name).convert("RGB")
        iw = width - 2 * pad
        im = im.resize((iw, int(round(im.height * iw / im.width))), Image.LANCZOS)
        tiles.append((im, verdict, note))

    # Measure the wrapped note text before allocating the canvas, so nothing gets clipped.
    scratch = ImageDraw.Draw(Image.new("RGB", (10, 10)))

    def wrap(text: str, font, maxw: int) -> list[str]:
        lines, cur = [], ""
        for w in text.split():
            t = f"{cur} {w}".strip()
            if scratch.textlength(t, font=font) <= maxw:
                cur = t
            else:
                lines.append(cur)
                cur = w
        return lines + ([cur] if cur else [])

    blocks = [(im, verdict, wrap(note, f_body, width - 2 * pad)) for im, verdict, note in tiles]
    total = pad
    for im, _, lines in blocks:
        total += 30 + im.height + 6 + 22 * len(lines) + gap + 12
    canvas = Image.new("RGB", (width, total), (18, 18, 20))
    d = ImageDraw.Draw(canvas)

    y = pad
    for im, verdict, lines in blocks:
        d.text((pad, y), verdict, font=f_head, fill=(255, 196, 84))
        y += 30
        canvas.paste(im, (pad, y))
        y += im.height + 6
        for ln in lines:
            d.text((pad, y), ln, font=f_body, fill=(206, 208, 214))
            y += 22
        y += gap
        d.line([(pad, y), (width - pad, y)], fill=(52, 54, 60), width=1)
        y += 12

    out = OUT / "vlm_evidence.png"
    canvas.save(out, optimize=True)
    print(f"  vlm_evidence.png     {canvas.width}x{canvas.height}  "
          f"{out.stat().st_size / 1e3:.0f} KB")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gif-width", type=int, default=GIF_W)
    ap.add_argument("--gif-colors", type=int, default=GIF_COLORS)
    ap.add_argument("--only", choices=("gif", "still", "evidence"), default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    man = DEMO / "ui_manifest.json"
    if man.is_file():
        m = json.loads(man.read_text(encoding="utf-8"))
        print(f"source: {m['n_events']} events, {m['n_reviewed']} reviewed, "
              f"{m['covered_s']}s covered, tally {m['vlm_tally']}")
    print(f"writing to {OUT.relative_to(REPO)}/")

    if a.only in (None, "gif"):
        build_gif(a.gif_width, a.gif_colors)
    if a.only in (None, "still"):
        build_still()
    if a.only in (None, "evidence"):
        build_evidence()


if __name__ == "__main__":
    sys.exit(main())
