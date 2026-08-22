"""Probe video files: real properties + a visual contact sheet per video.

Used to verify a video dataset before trusting it -- resolution/fps/duration/codec come
from the decoder, not from the dataset description, and the contact sheet answers the
question no metadata can: is the CAMERA VIEWPOINT the one this project needs
(front-mounted overhead/oblique CCTV)?

Usage:
    python data/probe_video.py <dir-or-file> [...]  --out results/images/NAME.jpg
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

import cv2
import numpy as np

VID_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def _fourcc(cap) -> str:
    v = int(cap.get(cv2.CAP_PROP_FOURCC))
    return "".join(chr((v >> (8 * i)) & 0xFF) for i in range(4)).strip() or "?"


def probe(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"file": path.name, "error": "cv2 could not open"}
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # trust the decoder, not the header: count is often wrong, so verify readability
    ok_first, _ = cap.read()
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, nf - 2))
    ok_last, _ = cap.read()
    cap.release()
    return {"file": path.name, "path": path.as_posix(), "w": w, "h": h,
            "fps": round(fps, 3), "frames": nf,
            "duration_s": round(nf / fps, 2) if fps > 0 else None,
            "codec": _fourcc(cv2.VideoCapture(str(path))),
            "readable_first": bool(ok_first), "readable_last": bool(ok_last),
            "mb": round(path.stat().st_size / 2**20, 2)}


def strip(path: Path, n: int = 4, cell: int = 320) -> np.ndarray | None:
    """n frames sampled evenly across the video, side by side, labelled."""
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return None
    tiles = []
    for k in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * (k + 0.5) / n))
        ok, fr = cap.read()
        if not ok:
            continue
        s = cell / max(fr.shape[:2])
        fr = cv2.resize(fr, (int(fr.shape[1] * s), int(fr.shape[0] * s)),
                        interpolation=cv2.INTER_AREA)
        pad = np.zeros((cell, cell, 3), np.uint8)
        pad[:fr.shape[0], :fr.shape[1]] = fr
        tiles.append(pad)
    cap.release()
    if not tiles:
        return None
    row = np.hstack(tiles)
    cv2.putText(row, path.name, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (0, 255, 255), 2, cv2.LINE_AA)
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", default=None, help="contact-sheet jpg path")
    ap.add_argument("--json", default=None, help="probe report json path")
    ap.add_argument("--frames", type=int, default=4)
    a = ap.parse_args()

    vids: list[Path] = []
    for s in a.inputs:
        p = Path(s)
        vids += sorted(q for q in p.rglob("*") if q.suffix.lower() in VID_EXT) \
            if p.is_dir() else [p]

    rows, report = [], []
    for v in vids:
        info = probe(v)
        report.append(info)
        print(f"{info.get('mb', 0):8.2f} MB  {info['file']:20s} "
              f"{info.get('w')}x{info.get('h')} @{info.get('fps')}fps  "
              f"{info.get('frames')} fr  {info.get('duration_s')}s  "
              f"{info.get('codec')}  first={info.get('readable_first')} "
              f"last={info.get('readable_last')}")
        if a.out:
            r = strip(v, a.frames)
            if r is not None:
                rows.append(r)
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(report, indent=1))
        print(f"wrote {a.json}")
    if a.out and rows:
        wmax = max(r.shape[1] for r in rows)
        rows = [np.pad(r, ((0, 0), (0, wmax - r.shape[1]), (0, 0))) for r in rows]
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(a.out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"wrote {a.out}  ({len(rows)} videos)")


if __name__ == "__main__":
    main()
