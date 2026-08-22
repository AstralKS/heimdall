"""Build phone-playable media for the webdemo, plus the catalog the UI reads.

WHY THIS STEP EXISTS AT ALL. Every overlay mp4 in reports/ was written by
cv2.VideoWriter with fourcc "mp4v" -- MPEG-4 Part 2. No iOS Safari and no mobile
Chrome will decode that; the <video> element just sits there black and fires an
error event, which is the single most likely way a phone demo dies on stage. So
this script re-encodes each source clip to H.264/avc1 (the only video codec every
phone browser is required to support), downscales 1920x1080 -> 960 wide so a
16 MB file becomes ~1 MB and starts instantly over WiFi, and moves the `moov`
atom to the front of the file so playback begins on the first range request
instead of after a seek-to-EOF round trip.

H.264 encoding works because OpenCV's bundled FFmpeg can emit avc1 once Cisco's
openh264 DLL is loadable; tools/openh264-2.5.0-win64.dll is vendored next to this
file for exactly that reason. This host runs an AMD64 Python under Windows-on-ARM
emulation, so the win64 (x86-64) DLL is the correct one -- an ARM64 build would
refuse to load.

NOTHING HERE WRITES TO reports/. Every output lands in webdemo/media/. The
*_ORIG report directories are the only backups of the rendered artifacts and are
opened read-only.

Run:  python webdemo/build_media.py
"""
from __future__ import annotations

import json
import os
import shutil
import struct
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MEDIA = HERE / "media"
THUMBS = MEDIA / "thumbs"
FULL = MEDIA / "full"
TOOLS = HERE / "tools"

# Make Cisco's openh264 discoverable before cv2 initialises its FFmpeg backend.
if TOOLS.is_dir():
    os.environ["PATH"] = str(TOOLS) + os.pathsep + os.environ.get("PATH", "")
    try:
        os.add_dll_directory(str(TOOLS))
    except (AttributeError, OSError):
        pass

import cv2  # noqa: E402  (must follow the DLL-path setup above)

VIDEO_MAX_W = 960          # 1080p sources land at 960x540: plenty on a phone
THUMB_W = 420              # gallery tiles
FULL_W = 1400              # tap-to-enlarge view
JPEG_Q = 80
THUMB_Q = 72


# --------------------------------------------------------------------------- #
# mp4 faststart: relocate `moov` ahead of `mdat`
# --------------------------------------------------------------------------- #
CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts", b"udta",
              b"mvex", b"moof", b"traf"}


def _atoms(buf: bytes, start: int = 0, end: int | None = None):
    """Yield (offset, header_len, total_size, kind) for atoms in buf[start:end]."""
    if end is None:
        end = len(buf)
    pos = start
    while pos + 8 <= end:
        size = struct.unpack(">I", buf[pos:pos + 4])[0]
        kind = buf[pos + 4:pos + 8]
        hdr = 8
        if size == 1:                                  # 64-bit largesize
            if pos + 16 > end:
                return
            size = struct.unpack(">Q", buf[pos + 8:pos + 16])[0]
            hdr = 16
        elif size == 0:                                # extends to EOF
            size = end - pos
        if size < hdr or pos + size > end:
            return
        yield pos, hdr, size, kind
        pos += size


def _shift_chunk_offsets(buf: bytearray, start: int, end: int, delta: int) -> int:
    """Recursively add `delta` to every stco/co64 chunk offset. Returns count."""
    patched = 0
    for pos, hdr, size, kind in _atoms(bytes(buf), start, end):
        body, body_end = pos + hdr, pos + size
        if kind in CONTAINERS:
            patched += _shift_chunk_offsets(buf, body, body_end, delta)
        elif kind == b"stco":
            n = struct.unpack(">I", buf[body + 4:body + 8])[0]
            base = body + 8
            for i in range(n):
                o = base + 4 * i
                if o + 4 > body_end:
                    break
                v = struct.unpack(">I", buf[o:o + 4])[0] + delta
                struct.pack_into(">I", buf, o, v & 0xFFFFFFFF)
                patched += 1
        elif kind == b"co64":
            n = struct.unpack(">I", buf[body + 4:body + 8])[0]
            base = body + 8
            for i in range(n):
                o = base + 8 * i
                if o + 8 > body_end:
                    break
                v = struct.unpack(">Q", buf[o:o + 8])[0] + delta
                struct.pack_into(">Q", buf, o, v)
                patched += 1
    return patched


def faststart(path: Path) -> str:
    """Move `moov` before `mdat` in-place. Returns a short status string.

    Verified by reopening the rewritten file and comparing frame count against
    the original; on any mismatch or parse surprise the original bytes are
    restored, because a demo with a slow first frame beats a broken file.
    """
    raw = path.read_bytes()
    top = list(_atoms(raw))
    if not top:
        return "unparsed"
    kinds = [k for _, _, _, k in top]
    if b"moov" not in kinds or b"mdat" not in kinds:
        return "no-moov/mdat"
    if kinds.index(b"moov") < kinds.index(b"mdat"):
        return "already"

    moov = next(a for a in top if a[3] == b"moov")
    moov_bytes = bytearray(raw[moov[0]:moov[0] + moov[2]])
    n = _shift_chunk_offsets(moov_bytes, 0, len(moov_bytes), moov[2])
    if n == 0:
        return "no-offsets"

    # Everything except moov, in original order; moov reinserted before mdat.
    out = bytearray()
    for pos, _hdr, size, kind in top:
        if kind == b"moov":
            continue
        if kind == b"mdat":
            out += moov_bytes
        out += raw[pos:pos + size]

    before = _frame_count(path)
    backup = raw
    path.write_bytes(bytes(out))
    after = _frame_count(path)
    if after != before or after <= 0:
        path.write_bytes(backup)
        return f"reverted({before}->{after})"
    return f"moved({n} offsets)"


def _frame_count(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, _ = cap.read()
        return n if ok else -1
    finally:
        cap.release()


# --------------------------------------------------------------------------- #
# transcode
# --------------------------------------------------------------------------- #
def transcode(src: Path, dst: Path, max_w: int = VIDEO_MAX_W) -> dict | None:
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        print(f"    !! cannot open {src}")
        return None
    sw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    sh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    if sw <= 0 or sh <= 0:
        cap.release()
        return None

    scale = min(1.0, max_w / sw)
    # H.264 wants even dimensions.
    w = int(round(sw * scale)) // 2 * 2
    h = int(round(sh * scale)) // 2 * 2

    vw = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"avc1"), fps, (w, h))
    if not vw.isOpened():
        cap.release()
        print("    !! avc1 writer refused to open (openh264 DLL missing?)")
        return None

    n = 0
    poster = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if (w, h) != (sw, sh):
            frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        vw.write(frame)
        if n == 0:
            poster = frame.copy()
        n += 1
    vw.release()
    cap.release()

    if n == 0 or not dst.exists() or dst.stat().st_size == 0:
        print("    !! produced no frames")
        return None

    poster_path = dst.with_suffix(".jpg")
    if poster is not None:
        cv2.imwrite(str(poster_path), poster,
                    [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_Q])

    fs = faststart(dst)
    return {
        "w": w, "h": h, "fps": round(float(fps), 2), "frames": n,
        "dur": round(n / float(fps), 1) if fps else 0.0,
        "bytes": dst.stat().st_size,
        "src_bytes": src.stat().st_size,
        "faststart": fs,
        "poster": f"media/{poster_path.name}" if poster is not None else None,
    }


def make_still(src: Path, out_thumb: Path, out_full: Path) -> dict | None:
    img = cv2.imread(str(src))
    if img is None:
        return None
    sh, sw = img.shape[:2]

    def _write(dst: Path, target_w: int, q: int):
        s = min(1.0, target_w / sw)
        d = img if s >= 1.0 else cv2.resize(
            img, (max(1, int(sw * s)), max(1, int(sh * s))),
            interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(dst), d, [int(cv2.IMWRITE_JPEG_QUALITY), q])

    _write(out_thumb, THUMB_W, THUMB_Q)
    _write(out_full, FULL_W, JPEG_Q)
    return {
        "thumb": f"media/thumbs/{out_thumb.name}",
        "full": f"media/full/{out_full.name}",
        "w": sw, "h": sh,
        "bytes": out_full.stat().st_size,
    }


# --------------------------------------------------------------------------- #
# catalog definition
# --------------------------------------------------------------------------- #
# (out_id, source video, sidecar *_demo.json or None, title, subtitle, blurb)
CLIP_SPECS = [
    ("scored_0098", "reports/demo35_scored_ORIG/V4_DSC_0098_overlay.mp4",
     "reports/demo35_scored_ORIG/V4_DSC_0098_demo.json",
     "Exam hall - scored",
     "V4 / DSC_0098 / front-overhead",
     "Full live slice: YOLO11n person detection, seat-anchored Student_IDs, and "
     "the fitted anomaly scorer colouring each student by window risk."),

    ("live_0098", "reports/demo35_ORIG/V4_DSC_0098_overlay.mp4",
     "reports/demo35_ORIG/V4_DSC_0098_demo.json",
     "Exam hall - live features",
     "V4 / DSC_0098 / measured glyphs",
     "Same footage without the trained scorer. Glyph bars under each label are "
     "measured features - height, speed, window coverage - never placeholders."),

    ("synth_crowd", "reports/demo35_ORIG/TEST_demo35_synth_overlay.mp4",
     "reports/demo35_ORIG/TEST_demo35_synth_demo.json",
     "Synthetic crowded hall",
     "20 s / dense seating",
     "Stress case with heavy occlusion, used to prove seat assignment survives "
     "crowding and identity does not swap between neighbours."),

    ("track_0071", "reports/k_track/ovl_V3_DSC_0071.mp4", None,
     "Multi-object tracking",
     "V3 / DSC_0071",
     "Tracker-only overlay: persistent track IDs across 10 s before any "
     "seat anchoring or scoring is applied."),

    ("live_0151", "reports/demo35/V4_DSC_0151_overlay.mp4",
     "reports/demo35/V4_DSC_0151_demo.json",
     "Probe clip - live render",
     "V4 / DSC_0151 / regenerated on demand",
     "Short probe clip. This is the artifact the Run pipeline button rebuilds, "
     "so it is the one that changes while you watch."),

    ("track_0151", "reports/k_track/ovl_V3_DSC_0151.mp4", None,
     "Tracker probe",
     "V3 / DSC_0151",
     "One-second tracker sanity clip."),

    ("orch_selftest", "reports/orch_selftest.mp4", None,
     "Orchestrator self-test",
     "synthetic / 20 s",
     "Deterministic synthetic scene the orchestrator renders to check the "
     "detect-track-identify-score wiring end to end."),
]

# (gallery id, title, subtitle, glob patterns, cap)
GALLERY_SPECS = [
    ("showcase", "Showcase overlays",
     "Full-resolution annotated frames",
     ["reports/overlay/*.png"], 8),

    ("scored", "Scored keyframes",
     "Per-student risk colouring and alert outlines",
     ["reports/demo35_scored_ORIG/V4_DSC_0098_f*.jpg"], 8),

    ("keyframes", "Live-slice keyframes",
     "Seat anchoring and measured feature glyphs",
     ["reports/demo35_ORIG/V4_DSC_0098_f*.jpg",
      "reports/demo35_ORIG/TEST_demo35_synth_f*.jpg",
      "reports/demo35/V4_DSC_0151_f*.jpg"], 14),

    ("phone", "Phone detection",
     "Handheld-device evidence crops",
     ["reports/k_phone/frame_V4_DSC_00*.jpg",
      "reports/k_phone/frame_V5_DSC_0*.jpg"], 12),

    ("pose", "Pose estimation",
     "YOLO11n-pose skeletons",
     ["reports/k_pose/pose_*.jpg"], 9),

    ("headpose", "Head pose / gaze",
     "Yaw-pitch estimates used for look-away features",
     ["reports/k_headpose/hp_*.jpg", "reports/k_headpose/heads_*.jpg"], 6),

    ("track_frames", "Tracking keyframes",
     "Track-ID persistence samples",
     ["reports/k_track/ovl_V3_DSC_0071_*.jpg",
      "reports/k_track/ovl_V3_DSC_0151_*.jpg"], 8),
]


def load_sidecar(rel: str | None) -> dict:
    if not rel:
        return {}
    p = ROOT / rel
    if not p.is_file():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def clip_facts(meta: dict) -> tuple[list[str], list[dict], dict]:
    """Turn a *_demo.json into display badges + a compact stat table."""
    run = meta.get("run") or {}
    feats = meta.get("features") or {}
    live = meta.get("live") or {}
    params = meta.get("params") or {}
    cats = meta.get("categories") or {}

    badges = []
    if meta.get("scored"):
        badges.append("SCORED")
    elif meta:
        badges.append("UNSCORED")
    if feats.get("n_sids"):
        badges.append(f"{feats['n_sids']} students")
    if run.get("n_dets"):
        badges.append(f"{run['n_dets']} detections")
    if feats.get("n_windows"):
        badges.append(f"{feats['n_windows']} windows")

    stats = []

    def add(label, value):
        if value not in (None, "", []):
            stats.append({"k": label, "v": str(value)})

    add("Source frames", run.get("n_frames"))
    add("Source fps", run.get("fps"))
    add("Person detections", run.get("n_dets"))
    add("Students (seat IDs)", feats.get("n_sids"))
    add("Feature rows", feats.get("n_rows"))
    if feats.get("observed_frac") is not None:
        add("Observed", f"{feats['observed_frac'] * 100:.1f}%")
    add("Scored windows", feats.get("n_windows"))
    add("Alert events", run.get("n_events"))
    if live.get("first_frame_with_student_id") is not None:
        add("First Student_ID", f"frame {live['first_frame_with_student_id']}")
    if live.get("first_frame_with_score") is not None:
        add("First score", f"frame {live['first_frame_with_score']}")
    add("Detector", params.get("weights"))
    add("Inference size", params.get("imgsz"))
    add("Window / hop", f"{params.get('win_s')}s / {params.get('hop_s')}s"
        if params.get("win_s") else None)
    add("Device", params.get("device"))

    return badges, stats, cats


def compact_events(meta: dict, limit: int = 60) -> list[dict]:
    out = []
    for e in (meta.get("events") or [])[:limit]:
        out.append({
            "t": round(float(e.get("t_s", 0)), 2),
            "sid": e.get("sid"),
            "fused": round(float(e.get("fused", 0)), 3),
            "cat": e.get("category", "unscored"),
            "conf": round(float(e.get("confidence", 0)), 3),
            "novel": bool(e.get("novel")),
        })
    return out


def main() -> int:
    t0 = time.time()
    if "--clean" in sys.argv and MEDIA.exists():
        shutil.rmtree(MEDIA)
    for d in (MEDIA, THUMBS, FULL):
        d.mkdir(parents=True, exist_ok=True)

    print("=" * 68)
    print("webdemo media build")
    print("=" * 68)

    clips = []
    print("\n[videos]  mp4v -> H.264/avc1, downscale, faststart")
    for cid, rel, sidecar, title, subtitle, blurb in CLIP_SPECS:
        src = ROOT / rel
        if not src.is_file():
            print(f"  skip {rel}  (missing)")
            continue
        dst = MEDIA / f"{cid}.mp4"
        if dst.exists() and dst.stat().st_size > 0 and "--force" not in sys.argv:
            cap = cv2.VideoCapture(str(dst))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            info = {"w": w, "h": h, "fps": round(fps, 2), "frames": n,
                    "dur": round(n / fps, 1) if fps else 0,
                    "bytes": dst.stat().st_size,
                    "src_bytes": src.stat().st_size,
                    "faststart": "cached",
                    "poster": f"media/{cid}.jpg" if (MEDIA / f"{cid}.jpg").exists() else None}
            print(f"  cached {cid:14} {w}x{h} {info['bytes']/1e6:5.2f} MB")
        else:
            print(f"  build  {cid:14} <- {rel}")
            info = transcode(src, dst)
            if not info:
                print(f"    !! FAILED, skipping {cid}")
                continue
            print(f"         {info['w']}x{info['h']} {info['frames']}f "
                  f"{info['src_bytes']/1e6:.1f} MB -> {info['bytes']/1e6:.2f} MB "
                  f"({info['src_bytes']/max(info['bytes'],1):.0f}x smaller), "
                  f"faststart={info['faststart']}")

        meta = load_sidecar(sidecar)
        badges, stats, cats = clip_facts(meta)
        clips.append({
            "id": cid,
            "title": title,
            "subtitle": subtitle,
            "blurb": blurb,
            "src": f"media/{cid}.mp4",
            "poster": info.get("poster"),
            "badges": badges,
            "stats": stats,
            "categories": cats,
            "events": compact_events(meta),
            "note": (meta.get("note") or "")[:400],
            "source_path": rel,
            "regenerable": cid == "live_0151",
            **{k: info[k] for k in ("w", "h", "fps", "frames", "dur", "bytes",
                                    "src_bytes")},
        })

    print("\n[stills]  thumbnails + enlarged copies")
    galleries = []
    for gid, title, subtitle, patterns, cap in GALLERY_SPECS:
        found: list[Path] = []
        for pat in patterns:
            found.extend(sorted(ROOT.glob(pat)))
        # de-dup while keeping order
        seen, uniq = set(), []
        for p in found:
            if p not in seen:
                seen.add(p)
                uniq.append(p)
        uniq = uniq[:cap]
        items = []
        for p in uniq:
            stem = f"{gid}__{p.stem}".replace(" ", "_")
            got = make_still(p, THUMBS / f"{stem}.jpg", FULL / f"{stem}.jpg")
            if got:
                got["label"] = p.stem
                got["source_path"] = str(p.relative_to(ROOT)).replace("\\", "/")
                items.append(got)
        if items:
            galleries.append({"id": gid, "title": title, "subtitle": subtitle,
                              "items": items})
            print(f"  {gid:14} {len(items):3} images")
        else:
            print(f"  {gid:14}   0 images (skipped)")

    manifest = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "clips": clips,
        "galleries": galleries,
        "totals": {
            "clips": len(clips),
            "images": sum(len(g["items"]) for g in galleries),
            "media_bytes": sum(f.stat().st_size for f in MEDIA.rglob("*")
                               if f.is_file()),
        },
    }
    (HERE / "manifest.json").write_text(
        json.dumps(manifest, indent=1), encoding="utf-8")

    print("\n" + "=" * 68)
    print(f"clips={len(clips)}  images={manifest['totals']['images']}  "
          f"media={manifest['totals']['media_bytes']/1e6:.1f} MB  "
          f"in {time.time()-t0:.1f}s")
    print("manifest ->", HERE / "manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
