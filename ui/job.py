"""ui/job.py -- run the whole stack on one clip and produce browser-ready artefacts.

Both UI pages are the same pipeline. The Demo page is this job pre-run on the hero clip with pass A
reused from cache; the Test page is this job run live on an upload. Sharing one function is
deliberate -- if the two pages ran different code, the demo would stop being evidence for what an
upload does, which is the only claim the demo is making.

    video -> analyze() [tier 1: pose -> signals -> rules -> events + annotated.mp4]
          -> review_events() [tier 2: VLM second opinion, streamed as each verdict lands]
          -> crop strips + H.264 transcode -> ui_manifest.json

THREE THINGS THE BROWSER FORCES, none of them optional:

1. H.264, NOT mp4v. `alert_overlay.render` writes `mp4v` (MPEG-4 Part 2) via cv2. No browser is
   required to play it and Safari flatly will not, so the annotated render is transcoded to
   H.264/avc1 here. Measured on this box: the vendored openh264 DLL fails to load, cv2's bundled
   FFmpeg falls back to another H.264 encoder anyway, and the result reports fourcc `h264` and
   decodes -- so this works, but it works by fallback. `transcode()` verifies the output rather than
   trusting it, because a silently-broken video is a black rectangle with no error message.

2. `moov` BEFORE `mdat`. cv2 writes the index at the END of the file, so a player must seek to EOF
   before it can start. On localhost that is survivable; it is still a visible stall on first play,
   and `faststart()` fixes it for the cost of one rewrite.

3. THE CROPS MUST SHIP WITH THE VERDICTS. This is not decoration. `tools/vlm_object_check.py`
   records that roughly half the VLM's stated reasons cite an object that cannot be confirmed at CCTV
   resolution -- including a confident "orange phone" that is a seat card. So every verdict is
   written out next to the exact 3-frame strip it was generated from, and the UI is built to never
   show one without the other. A verdict rendered as standalone text is an invented fact.

GPU ORDER. Pose and the VLM both fit on this 6 GB card at once (measured: 4.2 GB peak, 1.8 GB free,
docs/LATENCY.md section 4), but sustained concurrent load is untested, so the phases run strictly in
sequence: tier 1 finishes before tier 2 starts.
"""

from __future__ import annotations

import json
import shutil
import struct
import sys
import time
import traceback
from pathlib import Path
from typing import Callable

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import cv2                                                              # noqa: E402
import numpy as np                                                      # noqa: E402

from pipeline.signals import read_signals                               # noqa: E402
from pipeline.vlm_review import (DEFAULT_QUESTION, MIN_CROP_PX,         # noqa: E402
                                 PATTERN_QUESTION, VlmReviewer, crop_student,
                                 index_rows_by_sid, pick_frames, review_events)
from tools.analyze_clip import analyze                                  # noqa: E402

VIDEO_MAX_W = 1280           # a 1080p annotated render is ~20 MB; 1280 keeps it snappy and legible
CROP_STRIP_H = 200           # per-frame height in the 3-up evidence strip
VLM_LIMIT = 24               # cap events sent to the VLM: ~1 s each, so this bounds an upload's wait

Emit = Callable[[str, dict], None]


def question_for(pattern: str | None) -> str:
    """The exact question the VLM was asked about this pattern.

    It has to travel with the verdict. The question is DIFFERENT per pattern -- for
    GAZE_SHIFT_REPEATED "yes" means "looking at another person's monitor", for HAND_TO_HEAD it means
    "concealing something at the ear". A bare "yes" shown without its question is not just unhelpful,
    it is readable as whichever accusation the viewer already had in mind.
    """
    return PATTERN_QUESTION.get(pattern or "", DEFAULT_QUESTION)


def has_subject(ev: dict) -> bool:
    """Is there a single student this event can be cropped to?

    `TRACKING_LOSS` and friends carry `sid = -1`: they describe the room, not a person. Sending one
    to the VLM produces `answer: "no_frames"` -- a verdict-shaped object that no model ever saw, and
    which a UI would happily render as if the model had answered. Filtering here means the manifest
    can say "not applicable" instead of implying a reply.
    """
    try:
        return int(ev.get("sid")) >= 0
    except (TypeError, ValueError):
        return False


# --------------------------------------------------------------------------------------- mp4 atoms

def _atoms(raw: bytes):
    """Top-level mp4 boxes as (pos, header_len, size, kind). Enough for a faststart rewrite."""
    pos = 0
    while pos + 8 <= len(raw):
        size = struct.unpack(">I", raw[pos:pos + 4])[0]
        kind = raw[pos + 4:pos + 8]
        hdr = 8
        if size == 1:                                    # 64-bit extended size
            if pos + 16 > len(raw):
                return
            size = struct.unpack(">Q", raw[pos + 8:pos + 16])[0]
            hdr = 16
        elif size == 0:                                  # box runs to EOF
            size = len(raw) - pos
        if size < hdr or pos + size > len(raw):
            return
        yield pos, hdr, size, kind
        pos += size


def _shift_offsets(moov: bytearray, delta: int) -> int:
    """Add `delta` to every stco/co64 chunk offset inside `moov`. -> entries patched.

    Moving moov ahead of mdat pushes every media byte later by exactly len(moov), so the chunk
    offset tables must move with it or the file decodes to garbage.
    """
    n = 0
    for tag, width, unpack, pack in ((b"stco", 4, ">I", ">I"), (b"co64", 8, ">Q", ">Q")):
        at = 0
        while True:
            at = moov.find(tag, at)
            if at < 0:
                break
            # box layout from the type field: [tag:4][version+flags:4][entry_count:4][entries...]
            # so the count sits at at+8 and the entries start at at+12. Reading the count from at+4
            # yields version+flags, which is 0 -- the table then looks empty and the rewrite is
            # silently skipped.
            if at + 12 > len(moov):
                break
            count = struct.unpack(">I", moov[at + 8:at + 12])[0]
            base = at + 12
            end = base + count * width
            if count and end <= len(moov):
                for i in range(count):
                    o = base + i * width
                    v = struct.unpack(unpack, moov[o:o + width])[0]
                    moov[o:o + width] = struct.pack(pack, v + delta)
                    n += 1
            at += 4
    return n


def _frame_count(p: Path) -> int:
    cap = cv2.VideoCapture(str(p))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return n


def faststart(path: Path) -> str:
    """Move `moov` ahead of `mdat` in place. -> status string; never leaves a broken file.

    Verified by frame count before and after; on any mismatch the original bytes are restored,
    because a slow first frame beats an unplayable one.
    """
    raw = path.read_bytes()
    top = list(_atoms(raw))
    kinds = [k for _, _, _, k in top]
    if not top or b"moov" not in kinds or b"mdat" not in kinds:
        return "no-moov/mdat"
    if kinds.index(b"moov") < kinds.index(b"mdat"):
        return "already"

    moov = next(a for a in top if a[3] == b"moov")
    mb = bytearray(raw[moov[0]:moov[0] + moov[2]])
    if _shift_offsets(mb, moov[2]) == 0:
        return "no-offsets"

    out = bytearray()
    for pos, _hdr, size, kind in top:
        if kind == b"moov":
            continue
        if kind == b"mdat":
            out += mb
        out += raw[pos:pos + size]

    before = _frame_count(path)
    backup = raw
    path.write_bytes(bytes(out))
    if _frame_count(path) != before or before <= 0:
        path.write_bytes(backup)
        return "reverted"
    return "moved"


def transcode(src: Path, dst: Path, max_w: int = VIDEO_MAX_W) -> dict | None:
    """mp4v -> H.264/avc1, downscaled to `max_w`. -> info dict, or None if it could not be done.

    The output is REOPENED and checked: an avc1 writer that opens but produces an undecodable file
    is a real failure mode here (the openh264 DLL does not load on this box), and it would surface in
    the browser as a black player with no console error.
    """
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        return None
    sw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    sh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    w = min(max_w, sw)
    h = int(round(sh * w / sw)) // 2 * 2                 # even height: H.264 requires it
    w = w // 2 * 2

    vw = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"avc1"), fps, (w, h))
    if not vw.isOpened():
        cap.release()
        return None
    n = 0
    poster = None
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if (w, h) != (sw, sh):
            fr = cv2.resize(fr, (w, h), interpolation=cv2.INTER_AREA)
        if n == 0:
            poster = fr.copy()
        vw.write(fr)
        n += 1
    vw.release()
    cap.release()

    if n == 0 or not dst.exists() or dst.stat().st_size == 0:
        return None
    got = _frame_count(dst)
    if got <= 0:                                          # opened, wrote, produced garbage
        return None
    if poster is not None:
        cv2.imwrite(str(dst.with_suffix(".jpg")), poster,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    return {"w": w, "h": h, "fps": round(fps, 2), "frames": got,
            "mb": round(dst.stat().st_size / 1e6, 2), "faststart": faststart(dst)}


# ------------------------------------------------------------------------------------ crop strips

def write_crop_strips(events, rows, video: Path, out: Path, n_frames: int = 3) -> dict[str, str]:
    """One 3-up jpg per event: exactly the frames the VLM was shown. -> {event_id: filename}.

    Same `pick_frames` + `crop_student` the reviewer uses, so this is the evidence itself and not a
    lookalike re-crop. See point 3 of the module docstring for why the UI must have it.
    """
    out.mkdir(parents=True, exist_ok=True)
    by_sid = index_rows_by_sid(rows)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return {}
    made: dict[str, str] = {}
    for ev in events:
        try:
            sid_rows = by_sid.get(int(ev["sid"]), [])
        except (KeyError, TypeError, ValueError):
            continue                                     # room-level event with no single subject
        imgs = []
        for r in pick_frames(ev, sid_rows, n=n_frames):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(r.get("f", 0)))
            ok, fr = cap.read()
            if not ok:
                continue
            c, _ = crop_student(fr, r)
            if c.size and min(c.shape[:2]) >= MIN_CROP_PX:
                h = CROP_STRIP_H
                imgs.append(cv2.resize(c, (max(1, int(c.shape[1] * h / c.shape[0])), h)))
        if not imgs:
            continue
        name = f"{ev['id']}.jpg"
        cv2.imwrite(str(out / name), np.hstack(imgs), [int(cv2.IMWRITE_JPEG_QUALITY), 84])
        made[ev["id"]] = name
    cap.release()
    return made


# ------------------------------------------------------------------------------------------- job

def run_job(video: str | Path, out_dir: str | Path, emit: Emit | None = None, *,
            reuse: bool = False, reviewer: VlmReviewer | None = None,
            vlm_limit: int = VLM_LIMIT, imgsz: int = 960, sig_hz: float = 5.0,
            max_s: float | None = None) -> dict:
    """Tier 1 + tier 2 + browser artefacts for one clip. -> ui_manifest dict (also written to disk).

    `emit(kind, payload)` receives progress as it happens: "phase", "log", "verdict", "done",
    "error". The Test page forwards these straight to the browser over SSE.
    """
    video = Path(video)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def say(kind: str, **payload) -> None:
        if emit:
            emit(kind, payload)

    t_start = time.perf_counter()
    say("phase", phase="tier1", pct=5,
        msg=f"pass A: pose + tracking over {video.name}" if not reuse else "pass A: reusing cache")

    m = analyze(video, out, sig_hz=sig_hz, imgsz=imgsz, reuse=reuse,
                evidence=False,           # the UI shows crop strips + the annotated video, not 20 s cuts
                annotate=True, stills=0, progress=100)

    rows, meta = read_signals(str(out))
    events = json.loads(Path(m["events_json"]).read_text(encoding="utf-8"))["events"]
    say("phase", phase="tier1", pct=45,
        msg=f"tier 1 done: {len(events)} events over {meta.get('duration_s')}s, "
            f"{meta.get('n_seats')} seats")

    # `duration_s` comes from the container header, and on these clips the header LIES: the hero mkv
    # claims 2210 frames but only 1914 actually decode, so 88.4 s of declared runtime is 76.6 s of
    # real content. The annotated render is one frame per sampled row, so ITS length is the decoded
    # span, not the declared one. Both numbers are kept: `covered_s` is what was actually looked at,
    # and the UI lays its timeline out on that. Quietly trusting the header would put every event
    # marker 13% to the left of the frame it describes.
    covered_s = round(max((float(r.get("t") or 0) for r in rows), default=0.0), 2)
    declared_s = float(meta.get("duration_s") or 0)
    dur_note = None
    if declared_s - covered_s > 2.0:
        dur_note = (f"The file's header declares {declared_s:.1f}s but only {covered_s:.1f}s of it "
                    f"decodes, so that is what was analysed. The shortfall is in the source file, "
                    f"not the scan.")
        say("log", msg=dur_note)

    # A short clip is not a clean clip. warmup_s = min(20, 0.25 * duration), and the baseline needs
    # history before any rule may fire, so "0 events" on a 15 s upload means "no baseline yet". Saying
    # nothing here would let an empty result read as an all-clear, which is the one wrong reading.
    warn = None
    dur = covered_s or declared_s
    if dur < 40:
        warn = (f"clip is only {dur:.0f}s. Baselines are per-student and causal (warmup "
                f"{meta.get('warmup_s')}s), so few or no events here means 'not enough history', "
                f"not 'nothing happened'.")
        say("log", msg=warn)

    # ---- tier 2 -----------------------------------------------------------------------------
    verdicts: list[dict] = []
    subjectless = [e for e in events if not has_subject(e)]
    if subjectless:
        say("log", msg=f"{len(subjectless)} room-level event(s) "
                       f"({', '.join(sorted({str(e.get('pattern')) for e in subjectless}))}) "
                       f"have no single subject to crop, so tier 2 does not apply to them")
    ranked = sorted((e for e in events if has_subject(e)),
                    key=lambda e: -float(e.get("confidence") or 0))[:vlm_limit]
    if ranked:
        rev = reviewer or VlmReviewer()
        resident = rev.load_s is not None          # public marker; load() itself is idempotent
        say("phase", phase="tier2", pct=50,
            msg="tier 2: model already resident" if resident
                else "tier 2: loading Qwen3.5-2B (~17 s, once per server)")
        rev.load()
        if not resident:
            say("log", msg=f"model ready in {rev.load_s}s, {rev.vram_gb()} GB VRAM")

        def on_verdict(v: dict, done: int, total: int) -> None:
            say("verdict", done=done, total=total,
                verdict={**{k: v.get(k) for k in
                            ("id", "pattern", "sid", "answer", "confidence", "visible", "reason",
                             "severity", "tier1_confidence")},
                         "question": question_for(v.get("pattern"))},
                pct=50 + int(40 * done / max(1, total)))

        verdicts = review_events(ranked, rows, video, reviewer=rev, limit=vlm_limit,
                                 progress=False, on_verdict=on_verdict)
        say("log", msg=f"tier 2 done: {len(verdicts)} events reviewed")
    else:
        say("log", msg="no events to review")

    # ---- browser artefacts ------------------------------------------------------------------
    say("phase", phase="render", pct=92, msg="transcoding to H.264 and cutting evidence crops")
    vinfo = None
    if m.get("annotated"):
        vinfo = transcode(Path(m["annotated"]), out / "annotated_h264.mp4")
        if vinfo is None:
            say("log", msg="H.264 transcode failed; falling back to the mp4v render "
                           "(may not play in some browsers)")
    strips = write_crop_strips(ranked, rows, video, out / "crops")

    by_id = {v["id"]: v for v in verdicts}
    ranked_ids = {e["id"] for e in ranked}

    # `no_frames` is not an answer -- review_events emits it when no cached row in the window yields a
    # crop above MIN_CROP_PX, meaning the model was never called. Counting it as a verdict, or letting
    # the UI badge it, would put words in the model's mouth.
    def skip_reason(ev: dict, v: dict | None) -> str | None:
        if not has_subject(ev):
            return "room-level event — no single student to crop, so tier 2 does not apply"
        if ev["id"] not in ranked_ids:
            return f"outside the top {vlm_limit} events by tier-1 confidence, so it was not reviewed"
        if v is None:
            return "no verdict returned"
        if str(v.get("answer")) == "no_frames":
            return ("no crop in this window was large enough to read, so the model was not asked "
                    f"(needs {MIN_CROP_PX}px)")
        return None

    # How often tier 2 agreed with tier 1. This is the layer's actual output -- on the hero clip it
    # says "no" to 17 of 21 flags, and a UI that hides that is selling the detector rather than
    # reporting it. `unclear` is counted separately and watched on purpose: across 38 events in
    # tools/vlm_object_check.py the model never once used it, which is miscalibration, not clarity.
    tally = {"yes": 0, "no": 0, "unclear": 0, "other": 0}
    n_answered = 0
    for v in verdicts:
        a = str(v.get("answer") or "").lower()
        if a == "no_frames":
            continue
        tally[a if a in tally else "other"] += 1
        n_answered += 1

    ui_events = []
    for ev in sorted(events, key=lambda e: float(e.get("t0") or 0)):
        v = by_id.get(ev["id"])
        why = skip_reason(ev, v)
        ui_events.append({
            "id": ev["id"], "pattern": ev.get("pattern"), "sid": ev.get("sid"),
            "t0": ev.get("t0"), "t1": ev.get("t1"), "peak_t": ev.get("peak_t"),
            "severity": ev.get("severity"), "confidence": ev.get("confidence"),
            # tier 1's own sentence, with the MAD deviation in it -- the measured claim, as opposed
            # to the VLM's prose below, which is a claim about pixels.
            "text": ev.get("text"),
            "gaokao": ev.get("gaokao"),
            "co_firing": ev.get("co_firing"),
            "reviewed": v is not None and why is None,
            "skip_reason": why,
            "vlm": None if (v is None or why is not None) else {
                "question": question_for(ev.get("pattern")),
                "answer": v.get("answer"), "confidence": v.get("confidence"),
                "visible": v.get("visible"), "reason": v.get("reason"),
                "truncated": v.get("truncated", False)},
            "crop": strips.get(ev["id"]),
        })

    man = {
        "clip": video.name,
        "duration_s": meta.get("duration_s"),
        "covered_s": covered_s,
        "duration_note": dur_note,
        "fps": meta.get("fps"),
        "n_seats": meta.get("n_seats"),
        "warmup_s": meta.get("warmup_s"),
        "n_events": len(events),
        "n_reviewed": n_answered,
        "n_sent_to_vlm": len(ranked),
        "vlm_tally": tally,
        "vlm_limit": vlm_limit,
        "short_clip_warning": warn,
        "video": ("annotated_h264.mp4" if vinfo else
                  (Path(m["annotated"]).name if m.get("annotated") else None)),
        "video_info": vinfo,
        "poster": "annotated_h264.jpg" if vinfo else None,
        "events": ui_events,
        "timings_s": {**m.get("timings_s", {}), "total_s": round(time.perf_counter() - t_start, 1)},
        "vlm_model": (reviewer or VlmReviewer()).model_id,
    }
    (out / "ui_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    say("done", pct=100, manifest=man)
    return man


def run_job_safe(video, out_dir, emit=None, **kw) -> dict | None:
    """run_job, but a crash becomes an `error` event instead of killing the worker thread."""
    try:
        return run_job(video, out_dir, emit, **kw)
    except Exception as e:                                # noqa: BLE001 -- surfaced, not swallowed
        tb = traceback.format_exc(limit=6)
        print(tb, file=sys.stderr, flush=True)
        if emit:
            emit("error", {"msg": f"{type(e).__name__}: {e}", "trace": tb})
        return None
