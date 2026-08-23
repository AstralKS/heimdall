"""Gate: every back-camera frame must belong to a KNOWN room, and rooms come from the burned-in
OSD caption -- never from a guess about id ordering.

Run it after any change to a room<->frame-id mapping. Exit 1 means the mapping is incomplete.

Why it exists. `ROOMS` in back_figure.py / stand_check.py, and section 3 of
STREAM1_PHASE04_BACK_AUDIT.md, listed FOUR rooms with id ranges, corroborated by a dHash scene
clusterer reproducing 704/551/532/55 = 1,842 frames. The corpus has 1,900. Nothing failed, nothing
warned, and no script mentioned the other 58 -- code that iterates by range simply skipped them.
Reading their OSD captions found two separate faults:

  * 16 frames (ids 254..5918) are captioned "AB4 - 5th F - CSE Lab class-610" -- a FIFTH ROOM,
    a computer lab, present in no mapping and in none of the four ranges.
  * 42 frames (ids 602495..616610) are captioned "...Room 802" and carry Class Room-802's own
    whiteboard ("ROOM: 802 / Date 17-06-2..."), so Room-802 truly starts at 602495, not at the
    documented 617119 -- an endpoint that was ~14,600 ids too high.

That matters because the room-disjoint split is Stream 1's whole reason for preferring this subset
(4 rooms, not 2 scenes -- audit section 8). Folds built on the old mapping would silently drop 58
frames, and a fifth room would never get a fold at all.

METHOD, and its limits:
  * Room identity here is the OSD caption, read by eye off `--sheets` output. The caption is
    burned in by the DVR, so it is the most direct evidence available short of the source video.
  * This script does NOT read the caption itself -- there is no OCR here. It finds frames no
    range claims, groups them into runs, and renders their caption strips for a human. The
    mapping below records what a human read.
  * The Room-802 correction has TWO independent cues: the caption, and the room's own whiteboard
    handwriting matching reference frame 645586. The Lab-610 finding rests on the caption plus an
    obviously distinct scene (desktop PCs, brick pillar) unlike any of the four.
  * The ranges are extremes of OBSERVED ids, not recording boundaries. A future export could add
    a frame outside them; that is exactly the case this gate catches.

Usage:
  py room_check.py                 # gate: exit 1 if any frame is unassigned
  py room_check.py --sheets        # also write caption strips for unassigned runs, to read by eye
  py room_check.py --selftest      # negative control: the gate must fail on a truncated mapping
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

import cv2
import numpy as np

# Room <-> observed frame-id range, room names EXACTLY as burned into the OSD caption.
# Verified by eye 2026-08-23 on caption strips; artifacts under stage/reports/labels/.
# Every one of the 1,900 frames falls in exactly one of these, and the counts sum to 1,900.
ROOMS = [
    # (room, lo, hi, frames_expected)
    ("CSE Lab class-610",   254,    5918,     16),   # FIFTH ROOM -- missing from the old mapping
    ("R-603",               6164,   24139,    55),
    ("CSE Lab-812",         414605, 601388,   532),
    ("Class Room-802",      602495, 799628,   593),   # was 617119; +42 frames the old range missed
    ("CSE Lab-811",         800394, 1034529,  704),
]
TOTAL_EXPECTED = 1900


def frame_id(name: str) -> int | None:
    m = re.match(r"^(\d+)_jpg\.rf\.", name)
    return int(m.group(1)) if m else None


def all_frames(back_dir: pathlib.Path) -> list[tuple[int, pathlib.Path, str]]:
    out = []
    for split in ("train", "valid", "test"):
        d = back_dir / split / "images"
        if not d.exists():
            continue
        for p in sorted(d.iterdir()):
            if p.suffix.lower() not in (".jpg", ".jpeg"):
                continue
            fid = frame_id(p.name)
            if fid is None:
                raise SystemExit(f"unparsable frame name, cannot assign a room: {p.name}")
            out.append((fid, p, split))
    out.sort()
    return out


def assign(frames, rooms) -> tuple[dict[str, list], list]:
    hit: dict[str, list] = {r[0]: [] for r in rooms}
    miss = []
    for fid, p, split in frames:
        for room, lo, hi, _ in rooms:
            if lo <= fid <= hi:
                hit[room].append((fid, p, split))
                break
        else:
            miss.append((fid, p, split))
    return hit, miss


def runs(miss, gap: int = 5000) -> list[list]:
    if not miss:
        return []
    out = [[miss[0]]]
    for m in miss[1:]:
        if m[0] - out[-1][-1][0] > gap:
            out.append([])
        out[-1].append(m)
    return out


def caption_sheet(run: list, out: pathlib.Path, per: int = 20) -> None:
    """Bottom-left caption strip for each frame in a run, upscaled, for reading by eye."""
    out.parent.mkdir(parents=True, exist_ok=True)
    for part in range((len(run) + per - 1) // per):
        rows = []
        for fid, p, _ in run[part * per:(part + 1) * per]:
            img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            h = img.shape[0]
            band = cv2.resize(img[h - 44:h - 2, 25:720], (695 * 2, 42 * 2),
                              interpolation=cv2.INTER_CUBIC)
            lab = np.full((84, 180, 3), 18, np.uint8)
            cv2.putText(lab, str(fid), (6, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (60, 240, 60), 2)
            rows.append(np.hstack([lab, band]))
        if rows:
            f = out.with_name(f"{out.stem}{part}{out.suffix}")
            cv2.imencode(".png", np.vstack(rows))[1].tofile(str(f))
            print(f"    wrote {f}")


def check(back_dir: pathlib.Path, rooms, sheets: pathlib.Path | None, quiet: bool = False) -> int:
    frames = all_frames(back_dir)
    hit, miss = assign(frames, rooms)
    bad = 0
    if not quiet:
        print(f"{len(frames)} frames")
        for room, lo, hi, want in rooms:
            got = hit[room]
            ids = [f[0] for f in got]
            flag = "" if len(got) == want else f"   <-- EXPECTED {want}"
            span = f"{min(ids)}..{max(ids)}" if ids else "-"
            print(f"  {room:20s} n={len(got):4d}  ids {span:17s} (range {lo}..{hi}){flag}")
            if len(got) != want:
                bad += 1
        if len(frames) != TOTAL_EXPECTED:
            print(f"  total {len(frames)} != expected {TOTAL_EXPECTED}")
            bad += 1

    if miss:
        print(f"\nFAIL: {len(miss)} frames belong to NO room in the mapping.")
        for r in runs(miss):
            ids = [x[0] for x in r]
            print(f"  run of {len(ids):3d}: ids {min(ids)}..{max(ids)}")
            if sheets:
                caption_sheet(r, sheets / f"_unassigned_{min(ids)}.png")
        if not sheets:
            print("  re-run with --sheets, then read the room name off the OSD caption strips")
        return 1
    if bad:
        print("\nFAIL: per-room counts disagree with the mapping.")
        return 1
    if not quiet:
        print("\nOK: every frame belongs to exactly one known room, counts match.")
    return 0


def selftest(back_dir: pathlib.Path) -> int:
    """Negative control. A gate that cannot fail proves nothing, so make it fail on purpose."""
    print("selftest: gate must FAIL on a mapping missing the fifth room")
    truncated = [r for r in ROOMS if r[0] != "CSE Lab class-610"]
    if check(back_dir, truncated, None, quiet=True) != 1:
        print("  BROKEN: gate passed a mapping that omits 16 frames")
        return 1
    print("  ok, gate rejected it")

    print("selftest: gate must FAIL on the OLD Room-802 lower bound (617119)")
    old = [(r[0], 617119 if r[0] == "Class Room-802" else r[1], r[2], r[3]) for r in ROOMS]
    if check(back_dir, old, None, quiet=True) != 1:
        print("  BROKEN: gate passed the old off-by-14,600 endpoint")
        return 1
    print("  ok, gate rejected it")

    print("selftest: gate must PASS the corrected mapping")
    if check(back_dir, ROOMS, None, quiet=True) != 0:
        print("  BROKEN: corrected mapping does not pass")
        return 1
    print("  ok\nselftest PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--sheets", action="store_true",
                    help="render caption strips for unassigned runs")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    back_dir = pathlib.Path(a.root).resolve() / "stage" / "raw" / "back"
    if not back_dir.exists():
        raise SystemExit(f"missing {back_dir} -- run audit_back.py extract first")
    rep = pathlib.Path(a.root).resolve() / "stage" / "reports" / "labels"

    if a.selftest:
        return selftest(back_dir)
    return check(back_dir, ROOMS, rep if a.sheets else None)


if __name__ == "__main__":
    sys.exit(main())
