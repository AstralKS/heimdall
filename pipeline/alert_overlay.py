"""pipeline/alert_overlay.py -- pass B, the deliverable: events.json burnt back onto the video.

This is the artefact a human actually looks at: WHICH student triggered WHICH pattern and WHEN.
Everything upstream of here is a number in a file; this is the only place those numbers become a
picture, so the picture must not say anything the numbers do not.

READS CACHED SIGNALS, NEVER RE-DETECTS. Every box drawn here comes from a row that pass A already
wrote (BEHAVIOUR_CONTRACT.md section 1), matched on (f, sid). That is the entire point of the
pass A / pass B split: rendering is a second-scale operation over a cached timeline, not a second
19-minute pose sweep. Consequently this module can draw a student ONLY on the frames pass A sampled
(stride 5 => 5 Hz on this corpus), and it does not interpolate between them -- see ABSENCE below.

THE ONLY LEGITIMATE CONSUMER OF THE AUDIT-ONLY FIELDS. `cx_px`, `cy_px`, `box_h_px` are marked
"audit only -- never a rule input" in the contract precisely because no threshold may read a raw
pixel value. Drawing is the exception the contract names, and it is the exception here: geometry on
screen comes from those three plus `aspect`, and nothing in this file feeds back into a rule.
They are RAW-frame coordinates (signals.py:328 builds them from `xyxy_raw`), so they are drawn on
the raw frame with no stabiliser offset. Seat centres are NOT drawn: `meta["seats"]` is in
STABILISED reference coords and pass A does not cache the per-frame offset, so a seat cross here
would be off by up to a measured 136 px (overlay.py's COORDINATES note). A student who is alerting
but unobserved this frame is named in the banner instead, which is the honest version of the same
information.

ABSENCE IS A FEATURE. A student with no row for this frame gets no box -- never a stale one. A
missing sample is the detector saying "nobody there", and a student bent double toward the floor is
exactly that. Likewise an event is drawn active only inside [t0, t1]; a 0.4 s POSTURE_SHIFT_ABRUPT
flashes for two frames and then stops, and the bottom strip is what keeps it findable afterwards.

STAFF ARE DOWNGRADED, NEVER HIDDEN. `role == "staff"` renders dimmed, thin-boxed and tagged STAFF
(patterns.STAFF_MULT already cut its confidence to 0.35x). An invigilator behaving oddly is still
worth showing a human -- suppressing them would be a policy decision this layer has no standing to
make.

ONE VISUAL LANGUAGE. Colours, the per-sid hash hue and the label placer are imported from
overlay.py rather than reinvented, so a box means the same thing in every artefact this repo emits.
The one thing added on top is severity: a student's box is their own `_sid_color` while quiet and
the rule-declared severity colour while an event of theirs is open, so "who is hot right now" is
readable without reading a word.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

try:                                     # so `python pipeline/alert_overlay.py` works too
    from .overlay import AA, FONT, YELLOW, _place, _sid_color
except ImportError:                      # pragma: no cover
    from overlay import AA, FONT, YELLOW, _place, _sid_color

# Severity palette, identical to events.mark_still so a still cut by events.py and a frame drawn
# here cannot disagree about what "high" looks like.
SEV_COLOR: dict[str, tuple[int, int, int]] = {"high": (0, 0, 255), "med": (0, 165, 255),
                                              "low": YELLOW}
SEV_RANK: dict[str, int] = {"low": 0, "med": 1, "high": 2}

STAFF_DIM = 0.45          # same factor pose_overlay.py uses to push back-row students back; a
                          # dimmed hue still reads as its own hue, which "grey it out" would not.
BANNER_LINES = 4          # active events listed in full; the rest are counted, never dropped
CHIPS_PER_STUDENT = 3     # chips beside a box; extras become "+N" rather than an unreadable stack
STRIP_BASE = 84           # bottom timeline height at 720p, scaled with the frame
CAPTION_BASE = 56         # still-slide caption band, only drawn by render_stills
TICK_STEPS = (5, 10, 15, 20, 30, 60, 120, 300, 600)

# Short chips. A box label has room for ~10 characters before it starts covering the neighbour it is
# describing, and "LEAN_INTO_NEIGHBOUR" is 19. The banner still prints the full pattern name, so
# nothing is only ever seen abbreviated.
SHORT: dict[str, str] = {
    "HAND_TO_HEAD": "HAND->HEAD",
    "HAND_CONCEALED": "HAND HID",
    "HANDS_OUT_OF_VIEW": "HANDS OUT",
    "HEAD_DOWN_SUSTAINED": "HEAD DOWN",
    "HEAD_TURN_SUSTAINED": "HEAD TURN",
    "HEAD_TURN_EXTREME": "TURN EXTR",
    "GAZE_SHIFT_REPEATED": "GAZE SHIFT",
    "TORSO_ROTATION": "TORSO ROT",
    "LEAN_INTO_NEIGHBOUR": "LEAN",
    "REACH_TO_NEIGHBOUR": "REACH",
    "PROXIMITY_PAIR": "PROXIMITY",
    "POSTURE_SHIFT_ABRUPT": "SHIFT",
    "STAND_UP": "STAND",
    "SEAT_VACATED": "SEAT EMPTY",
    "TRACKING_LOSS": "TRACK LOSS",
}


# ---------------------------------------------------------------- small helpers


def short_label(pattern: str) -> str:
    """Chip text for a pattern name. Unknown patterns degrade to a truncated name rather than to
    nothing, so a rule added later is still visible before this table is updated."""
    return SHORT.get(pattern) or pattern.replace("_", " ")[:10]


def _sev_color(sev: str) -> tuple[int, int, int]:
    return SEV_COLOR.get(str(sev), YELLOW)


def _dim(c: tuple[int, int, int], k: float = STAFF_DIM) -> tuple[int, int, int]:
    return (int(c[0] * k), int(c[1] * k), int(c[2] * k))


def _ink(c: tuple[int, int, int]) -> tuple[int, int, int]:
    """Black or white text, whichever survives on this fill. Rec.601 luma on BGR."""
    return (0, 0, 0) if (0.114 * c[0] + 0.587 * c[1] + 0.299 * c[2]) > 140 else (255, 255, 255)


def box_from_row(row: dict) -> tuple[int, int, int, int] | None:
    """(x1, y1, x2, y2) from the audit-only geometry fields, or None when the row cannot support a
    box. `aspect` defaults to the 0.6 events.mark_still uses; a null `box_h_px` means the detector
    gave no usable box and absence is then reported by drawing nothing."""
    cx, cy, bh = row.get("cx_px"), row.get("cy_px"), row.get("box_h_px")
    if cx is None or cy is None or not bh:
        return None
    bh = float(bh)
    bw = bh * float(row.get("aspect") or 0.6)
    return (int(round(float(cx) - bw / 2)), int(round(float(cy) - bh / 2)),
            int(round(float(cx) + bw / 2)), int(round(float(cy) + bh / 2)))


def index_rows(rows: Sequence[dict]) -> dict[int, list[dict]]:
    """frame index -> the rows observed on that frame. Rows with no `f` are unrenderable and are
    dropped here rather than silently drawn at frame 0."""
    by_f: dict[int, list[dict]] = {}
    for r in rows:
        f = int(r.get("f", -1))
        if f >= 0:
            by_f.setdefault(f, []).append(r)
    return by_f


def active_events(events: Sequence[dict], t: float) -> list[dict]:
    """Events open at time t, most confident first. Closed intervals: an event with t0 == t1 (a
    single sample) still renders on its own frame instead of vanishing."""
    hot = [e for e in events if float(e["t0"]) <= t <= float(e["t1"])]
    hot.sort(key=lambda e: (-float(e.get("confidence") or 0.0), str(e.get("id") or "")))
    return hot


def clip_duration(meta: dict, rows: Sequence[dict] = (), events: Sequence[dict] = ()) -> float:
    """Clip length for the strip's x-axis. meta first (it is the measured value); the observed data
    is only a fallback, and a fallback that shortens the axis would misplace every tick."""
    d = float(meta.get("duration_s") or 0.0)
    if d > 0:
        return d
    ts = [float(r["t"]) for r in rows] + [float(e["t1"]) for e in events]
    return max(ts) if ts else 1.0


def _leader(v: np.ndarray, lbl: tuple[int, int, int, int], box: tuple[int, int, int, int],
            col: tuple[int, int, int]) -> None:
    """Thin line from a displaced label back to its student. Drawn only when _place had to push the
    label clear of the box -- a leader from a label already touching its box is pure ink."""
    lx1, ly1, lx2, ly2 = lbl
    bx1, by1, bx2, by2 = box
    ax = int(min(max((bx1 + bx2) // 2, lx1 + 2), lx2 - 2))
    ay = ly2 if (by1 + by2) / 2 > ly2 else ly1
    tx = int(min(max(ax, bx1), bx2))
    ty = by1 if ay <= by1 else (by2 if ay >= by2 else ay)
    if abs(ay - ty) > 8:
        cv2.line(v, (ax, ay), (tx, ty), col, 1, AA)


# ---------------------------------------------------------------- strip timeline


def draw_strip(v: np.ndarray, events: Sequence[dict], t_s: float, duration: float,
               k: float = 1.0) -> int:
    """Whole-clip timeline along the bottom. -> the strip height in px.

    This is what makes a 280 s clip legible at a glance: one tick per event, positioned by [t0, t1],
    in a lane chosen by severity, with a playhead at t_s. Without it a reviewer scrubbing an 88 s
    render has no way to know whether the interesting second already went past.

    Ticks get a 3 px floor because POSTURE_SHIFT_ABRUPT holds 0.4 s -- on an 88 s axis that is a
    third of a pixel, i.e. invisible. The floor is a VISIBILITY minimum only; the banner and the
    event text carry the real duration.
    """
    H, W = v.shape[:2]
    sh = int(STRIP_BASE * k)
    y0 = H - sh
    cv2.rectangle(v, (0, y0), (W, H), (18, 18, 18), -1)
    cv2.line(v, (0, y0), (W, y0), (80, 80, 80), 1)

    xl, xr = int(62 * k), W - int(12 * k)
    span = max(1e-6, float(duration))

    def X(t: float) -> int:
        return int(xl + (xr - xl) * min(max(float(t) / span, 0.0), 1.0))

    lane_h = int(11 * k)
    lanes = {"high": y0 + int(20 * k), "med": y0 + int(34 * k), "low": y0 + int(48 * k)}
    fs = 0.38 * k
    cv2.putText(v, f"0-{duration:.0f}s  {len(events)} events", (int(6 * k), y0 + int(14 * k)),
                FONT, fs, (170, 170, 170), 1, AA)
    for name, ly in lanes.items():
        cv2.putText(v, name.upper(), (int(6 * k), ly + lane_h - 2), FONT, fs,
                    _dim(_sev_color(name), 0.85), 1, AA)
        cv2.rectangle(v, (xl, ly), (xr, ly + lane_h), (44, 44, 44), -1)

    for e in events:
        ly = lanes.get(str(e.get("severity")), lanes["low"])
        staff = e.get("role") == "staff"
        col = _sev_color(e.get("severity"))
        col = _dim(col) if staff else col
        a = X(e["t0"])
        b = max(a + 3, X(e["t1"]))
        cv2.rectangle(v, (a, ly), (min(b, xr), ly + lane_h), col, -1)
        if staff:                        # shape cue too, so the downgrade survives a greyscale print
            cv2.rectangle(v, (a, ly), (min(b, xr), ly + lane_h), (120, 120, 120), 1)
        pk = e.get("peak_t")
        if pk is not None:               # the single most deviant sample inside the event
            px = min(max(X(pk), a), min(b, xr) - 1)
            cv2.line(v, (px, ly), (px, ly + lane_h - 1), (255, 255, 255), 1)

    step = next((s for s in TICK_STEPS if span / s <= 10), TICK_STEPS[-1])
    ay = y0 + int(64 * k)
    tt = 0.0
    while tt <= span + 1e-6:
        x = X(tt)
        cv2.line(v, (x, ay - int(4 * k)), (x, ay), (110, 110, 110), 1)
        cv2.putText(v, f"{tt:.0f}", (x - int(8 * k), ay + int(12 * k)), FONT, fs * 0.95,
                    (140, 140, 140), 1, AA)
        tt += step

    ph = X(t_s)                          # playhead: the one element that moves
    cv2.line(v, (ph, y0 + int(16 * k)), (ph, ay), (255, 255, 255), max(1, int(2 * k)), AA)
    cv2.drawMarker(v, (ph, y0 + int(16 * k)), (255, 255, 255), cv2.MARKER_TRIANGLE_DOWN,
                   int(9 * k), 2)
    cv2.putText(v, f"t={t_s:.1f}s", (min(ph + int(5 * k), W - int(70 * k)), y0 + int(14 * k)),
                FONT, fs, (255, 255, 255), 1, AA)
    return sh


# ---------------------------------------------------------------- one frame


def draw_alert_frame(bgr: np.ndarray, rows_f: Sequence[dict], events: Sequence[dict],
                     meta: dict, t_s: float, tag: str = "", out: np.ndarray | None = None,
                     duration: float | None = None, strip: bool = True,
                     focus_sid: int | None = None, caption: Sequence[str] = ()) -> np.ndarray:
    """One fully annotated frame. `bgr` is never modified (overlay.py's contract).

    `rows_f`  the signal rows observed on THIS frame -- boxes come from them and nowhere else.
    `events`  the WHOLE event list, not just the active ones: the strip needs the clip's shape and
              recomputing "active" here is one linear pass over a list that is tens of items long.
    `out`     recycled scratch buffer; a fresh 720p frame costs more to allocate than to draw into.
    `focus_sid` marks one student with a chevron -- used by render_stills so a slide says which of
              several boxed students the caption is about.
    `caption` extra lines drawn in a band above the strip (still slides only).
    """
    v = out if (out is not None and out is not bgr and out.shape == bgr.shape
                and out.dtype == bgr.dtype) else np.empty_like(bgr)
    np.copyto(v, bgr)
    H, W = v.shape[:2]
    k = min(max(H / 720.0, 0.8), 1.4)                 # one scale for every text size and pad here
    dur = clip_duration(meta, rows_f, events) if duration is None else float(duration)

    hot = active_events(events, t_s)
    by_sid: dict[int, list[dict]] = {}
    for e in hot:
        if int(e.get("sid", -1)) >= 0:
            by_sid.setdefault(int(e["sid"]), []).append(e)
    seen = {int(r["sid"]) for r in rows_f}

    # Reserve the fixed furniture BEFORE placing any label. overlay.py found this the hard way: a
    # label placed legally inside the frame and then painted over by the header is in bounds and
    # unreadable, which is worth exactly as much as no label.
    n_lines = min(len(hot), BANNER_LINES)
    banner_h = int(30 * k) + n_lines * int(19 * k) + (int(15 * k) if len(hot) > n_lines else 0)
    taken: list[tuple] = [(0, 0, W, banner_h)]
    strip_h = int(STRIP_BASE * k) if strip else 0
    cap_h = (int(CAPTION_BASE * k) + int(18 * k) * (len(caption) - 1)) if caption else 0
    if strip_h:
        taken.append((0, H - strip_h, W, H))
    if cap_h:
        taken.append((0, H - strip_h - cap_h, W, H - strip_h))

    # ---- boxes first, labels second: a box drawn later would paint over an earlier student's label
    blocks: list[dict] = []
    focus_at: tuple[int, int] | None = None
    for r in sorted(rows_f, key=lambda q: float(q.get("cy_px") or 0.0)):
        box = box_from_row(r)
        if box is None:
            continue                      # no geometry -> no box. Never a guessed one.
        sid = int(r["sid"])
        evs = by_sid.get(sid, [])
        staff = any(e.get("role") == "staff" for e in evs)
        if evs:
            sev = max((str(e["severity"]) for e in evs), key=lambda s: SEV_RANK.get(s, 0))
            col = _sev_color(sev)
            head = f"ID {sid} {sev.upper()}"
        else:
            sev, col, head = "", _sid_color(sid), f"ID {sid}"
        if staff:
            col, head = _dim(col), f"STAFF {head}"
        x1, y1, x2, y2 = box
        cv2.rectangle(v, (x1, y1), (x2, y2), col, 1 if staff else (3 if sev == "high" else 2), AA)
        if evs and not staff:             # shape cue as well as colour, for a colourblind reviewer
            cv2.rectangle(v, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), col, 1, AA)
        if focus_sid is not None and sid == int(focus_sid):
            # Position reserved now, DRAWN LAST: labels are placed after this loop and one of them
            # would otherwise land on top of the marker pointing at its own student.
            m = int(12 * k)
            focus_at = ((x1 + x2) // 2, max(banner_h + m, y1 - m))
            taken.append((focus_at[0] - m, focus_at[1] - m, focus_at[0] + m, focus_at[1] + m))

        lines = [(head, col, 0.55 * k, 2)]
        for e in evs[:CHIPS_PER_STUDENT]:
            c = _sev_color(e["severity"])
            c = _dim(c) if e.get("role") == "staff" else c
            lines.append((f"{short_label(e['pattern'])} conf {float(e['confidence']):.2f}",
                          c, 0.42 * k, 1))
        if len(evs) > CHIPS_PER_STUDENT:
            lines.append((f"+{len(evs) - CHIPS_PER_STUDENT} more", col, 0.42 * k, 1))
        blocks.append({"box": box, "lines": lines, "col": col})

    for b in blocks:
        sizes = [cv2.getTextSize(t, FONT, fs, th) for t, _, fs, th in b["lines"]]
        bw = max(w for (w, _), _ in sizes) + int(8 * k)
        bh = sum(h + base + int(4 * k) for (_, h), base in sizes)
        lx, ly, rx, ry = _place(b["box"], bw, bh, v.shape, taken)
        taken.append((lx, ly, rx, ry))
        _leader(v, (lx, ly, rx, ry), b["box"], b["col"])
        y = ly
        for (txt, col, fs, th), ((tw, tht), base) in zip(b["lines"], sizes):
            row_h = tht + base + int(4 * k)
            cv2.rectangle(v, (lx, y), (lx + tw + int(8 * k), y + row_h), col, -1)
            cv2.putText(v, txt, (lx + int(4 * k), y + row_h - base - 1), FONT, fs, _ink(col), th, AA)
            y += row_h

    if focus_at is not None:              # after the labels, so nothing can occlude it
        cv2.drawMarker(v, focus_at, (0, 0, 0), cv2.MARKER_TRIANGLE_DOWN, int(24 * k), 4)
        cv2.drawMarker(v, focus_at, (255, 255, 255), cv2.MARKER_TRIANGLE_DOWN, int(22 * k), 2)

    # ---- banner: what is alerting RIGHT NOW, most confident first
    cv2.rectangle(v, (0, 0), (W, banner_h), (0, 0, 0), -1)
    hdr = (f"{tag}  t={t_s:6.2f}s  observed={len(rows_f)}  ACTIVE {len(hot)}"
           + (f" / {len(events)}" if events else ""))
    cv2.putText(v, hdr, (int(8 * k), int(22 * k)), FONT, 0.6 * k,
                SEV_COLOR["high"] if hot else YELLOW, 2, AA)
    y = int(30 * k)
    for e in hot[:BANNER_LINES]:
        sid = int(e.get("sid", -1))
        staff = e.get("role") == "staff"
        col = _dim(_sev_color(e["severity"]), 0.7) if staff else _sev_color(e["severity"])
        who = f"s{sid}" if sid >= 0 else "clip"
        miss = "" if (sid < 0 or sid in seen) else " [not observed this frame]"
        line = (f"{e.get('id') or '----'}  {who:>4}  {e['pattern']:<21} {str(e['severity']):<4} "
                f"conf {float(e['confidence']):.2f}  {e.get('text', '')}"
                + ("  [STAFF - downgraded]" if staff else "") + miss)
        cv2.putText(v, line[:170], (int(8 * k), y + int(14 * k)), FONT, 0.46 * k, col, 1, AA)
        y += int(19 * k)
    if len(hot) > BANNER_LINES:           # counted, never silently dropped
        cv2.putText(v, f"+{len(hot) - BANNER_LINES} more active", (int(8 * k), y + int(11 * k)),
                    FONT, 0.44 * k, (180, 180, 180), 1, AA)

    if caption:
        cy = H - strip_h - cap_h
        cv2.rectangle(v, (0, cy), (W, H - strip_h), (0, 0, 0), -1)
        cv2.line(v, (0, cy), (W, cy), (90, 90, 90), 1)
        for i, line in enumerate(caption):
            cv2.putText(v, str(line)[:150], (int(10 * k), cy + int(22 * k) + i * int(18 * k)),
                        FONT, 0.5 * k if i == 0 else 0.44 * k,
                        (255, 255, 255) if i == 0 else (190, 190, 190), 1, AA)
    if strip:
        draw_strip(v, events, t_s, dur, k)
    return v


# ---------------------------------------------------------------- video


def render(video_path: str | Path, rows: Sequence[dict], events: Sequence[dict], meta: dict,
           out_path: str | Path, fps: float | None = None, stride: int = 1,
           stats: dict | None = None) -> Path:
    """Annotated mp4 of the whole clip. -> the written path.

    Only the frames pass A actually sampled are rendered, because only those carry rows; playback
    fps therefore defaults to the SIGNAL rate (achieved_hz / stride), not the source rate, so the
    output runs at wall-clock speed and a reviewer's stopwatch agrees with `t0`/`t1`. Passing `fps`
    overrides that -- useful for a fast flick-through, at the cost of the time axis meaning nothing.

    `stride` subsamples those signal frames (2 = every other sample), for a quick look.
    `stats` optional dict, filled in place with the measured render numbers.
    """
    by_f = index_rows(rows)
    frames = sorted(by_f)[::max(1, int(stride))]
    # An empty render would read downstream as "nothing happened", which is a worse failure than a
    # crash -- signals.py:209 makes the same call.
    if not frames:
        raise ValueError("no signal rows carry a frame index; nothing to render")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {video_path}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or meta.get("fps") or 25.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # MEASURED SEEK FIX, signals.py:227. Reading two of the six clips sequentially from frame 0
    # returns garbage for the first 7-22 frames; one seek to 0 fixes it. Pass A indexed its rows
    # AFTER that seek, so rendering must do the same or every `f` is off by the bad-lead count.
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    hz = float(meta.get("achieved_hz") or meta.get("sig_hz") or 0.0)
    if hz <= 0:
        hz = src_fps / max(1, int(meta.get("stride") or 1))
    out_fps = float(fps) if fps else max(1.0, hz / max(1, int(stride)))
    dur = clip_duration(meta, rows, events)
    tag = str(meta.get("tag") or Path(str(video_path)).stem)[:40]

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h))
    if not vw.isOpened():
        cap.release()
        raise ValueError(f"cannot open a writer for {out_path}")

    want, last = set(frames), frames[-1]
    buf = np.empty((h, w, 3), np.uint8)   # recycled: each frame is encoded before the next draw
    lat: list[float] = []
    f, n = -1, 0
    while f < last:
        # grab() without retrieve() on the frames nobody asked for: decoding them is the main
        # avoidable cost of this loop (signals.py:236 skips them the same way).
        if not cap.grab():
            break
        f += 1
        if f not in want:
            continue
        ok, fr = cap.retrieve()
        if not ok:
            break
        # t comes from the ROW, never recomputed from fps: the row carries the measured time and a
        # clip whose container fps lies would silently shift every event boundary.
        t = float(by_f[f][0]["t"])
        t0 = time.perf_counter()
        v = draw_alert_frame(fr, by_f[f], events, meta, t, tag=f"{tag} f{f}", out=buf,
                             duration=dur)
        lat.append((time.perf_counter() - t0) * 1000.0)
        vw.write(v)
        n += 1
    cap.release()
    vw.release()

    if stats is not None:
        stats.update({"out": str(out_path), "n_frames": n, "n_events": len(events),
                      "fps": round(out_fps, 3), "size": [w, h],
                      "bytes": out_path.stat().st_size if out_path.exists() else 0,
                      "draw_ms": {"median": round(float(np.median(lat)), 2),
                                  "p95": round(float(np.percentile(lat, 95)), 2),
                                  "max": round(float(np.max(lat)), 2)} if lat else {}})
    return out_path


# ---------------------------------------------------------------- still slides


def render_stills(video_path: str | Path, rows: Sequence[dict], events: Sequence[dict],
                  meta: dict, out_dir: str | Path, top_n: int = 8) -> list[Path]:
    """The peak-deviation frame of the `top_n` most confident events, fully annotated. -> paths.

    Slides, not evidence clips: the whole frame is drawn exactly as the video renders it (so a
    reader sees who else was in shot) plus a chevron on the subject, a caption carrying the event's
    own text, and the strip showing where in the clip this second sits.

    Read is SEQUENTIAL, not seeked. cv2 seeks on these mkvs land on the wrong frame often enough
    that events.py's stills are the one place ids and pictures can drift apart; walking the file
    with grab() costs about a second here and cannot drift.
    """
    ranked = sorted(events, key=lambda e: (-float(e.get("confidence") or 0.0),
                                           str(e.get("id") or "")))[:max(0, int(top_n))]
    if not ranked:
        return []
    by_f = index_rows(rows)
    sampled = sorted(by_f)

    # Resolve each event to a frame we can actually draw. peak_f is authoritative when pass A set
    # it; SEAT_VACATED and TRACKING_LOSS carry -1 by construction (there IS no observation at their
    # peak), so they fall back to the nearest sampled frame to peak_t -- which is honest: the frame
    # shows the absence.
    want: dict[int, list[dict]] = {}
    for e in ranked:
        f = int(e.get("peak_f", -1))
        if f not in by_f:
            if not sampled:
                continue
            tgt = float(e.get("peak_t") or e["t0"])
            f = min(sampled, key=lambda q: abs(float(by_f[q][0]["t"]) - tgt))
        want.setdefault(f, []).append(e)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)              # the same measured seek fix as render()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dur = clip_duration(meta, rows, events)
    tag = str(meta.get("tag") or Path(str(video_path)).stem)[:40]
    order = {str(e.get("id")): i for i, e in enumerate(ranked)}

    saved: dict[str, Path] = {}
    last = max(want)
    f = -1
    while f < last:
        if not cap.grab():
            break
        f += 1
        if f not in want:
            continue
        ok, fr = cap.retrieve()
        if not ok:
            break
        rows_f = by_f.get(f, [])
        t = float(rows_f[0]["t"]) if rows_f else float(want[f][0].get("peak_t") or 0.0)
        for e in want[f]:
            i = order.get(str(e.get("id")), 0)
            staff = e.get("role") == "staff"
            cap_lines = [
                f"{e.get('id') or '----'}  {e['pattern']}  severity {e['severity']}  "
                f"confidence {float(e['confidence']):.2f}"
                + ("   [STAFF - confidence already downgraded x0.35]" if staff else ""),
                str(e.get("text") or ""),
                f"t {float(e['t0']):.1f}-{float(e['t1']):.1f}s  hold {float(e.get('hold_s', 0)):.1f}s"
                f"  peak {float(e.get('peak_t') or 0):.1f}s ({float(e.get('peak_dev', 0)):.1f} MAD, "
                f"thr {e.get('thr_mad')})  coverage {float(e.get('coverage', 0)):.0%}"
                + (f"  co-firing {', '.join(e.get('co_firing') or [])}"
                   if e.get("co_firing") else "  co-firing none"),
            ]
            v = draw_alert_frame(fr, rows_f, events, meta, t,
                                 tag=f"{tag} f{f} STILL {i + 1}/{len(ranked)}", duration=dur,
                                 focus_sid=(int(e["sid"]) if int(e.get("sid", -1)) >= 0 else None),
                                 caption=cap_lines)
            dst = out_dir / f"{i:02d}_{e.get('id') or 'ev'}_{e['pattern']}.jpg"
            cv2.imwrite(str(dst), v, [cv2.IMWRITE_JPEG_QUALITY, 92])
            saved[str(e.get("id"))] = dst
    cap.release()
    return [saved[str(e.get("id"))] for e in ranked if str(e.get("id")) in saved]


# ---------------------------------------------------------------- self-test


def _synthetic(w: int = 960, h: int = 540, dur: float = 12.0, fps: float = 25.0,
               hz: float = 5.0) -> tuple[list[dict], list[dict], dict]:
    """Three students on a fixed grid, plus four events with KNOWN answers:

      s0  HAND_TO_HEAD        high  student  20.0-24.0 -> not reachable (past the clip): trimmed
      s0  HAND_TO_HEAD        high  student   4.0- 7.0
      s1  POSTURE_SHIFT_ABRUPT low  student   6.0- 6.4   (0.4 s: the tick-floor case)
      s2  LEAN_INTO_NEIGHBOUR  high  STAFF     5.0- 9.0   (must render visibly downgraded)
      --  TRACKING_LOSS        high  system    9.0-10.0   (sid -1: banner + strip, no box)

    s1 is deliberately parked at the top-left corner, under the banner, so _place has a real edge
    case to solve rather than a comfortable one.
    """
    stride = int(round(fps / hz))
    rows: list[dict] = []
    for kk in range(int(dur * hz)):
        t, f = kk / hz, kk * stride
        for sid, (cx, cy) in enumerate(((180.0, 300.0), (60.0, 40.0), (700.0, 320.0))):
            if sid == 2 and 2.0 <= t < 3.0:
                continue                   # a real observation gap: no box may be drawn there
            rows.append({"t": round(t, 3), "f": f, "sid": sid, "tid": sid,
                         "cx_px": cx + 6.0 * np.sin(t), "cy_px": cy, "box_h_px": 150.0,
                         "aspect": 0.55, "conf": 0.8})

    def ev(eid, pattern, sid, t0, t1, sev, conf, role="student", co=(), dev=4.2, thr=2.0):
        pf = int(round(((t0 + t1) / 2) / (1.0 / hz))) * stride if sid >= 0 else -1
        return {"id": eid, "pattern": pattern, "gaokao": [1], "tier": "B", "sid": sid,
                "seat_xy": [0, 0], "t0": t0, "t1": t1, "hold_s": round(t1 - t0, 2),
                "peak_t": round((t0 + t1) / 2, 2), "peak_f": pf, "peak_dev": dev, "thr_mad": thr,
                "min_hold_s": 2.0, "coverage": 0.9, "severity": sev, "attrs": {}, "role": role,
                "co_firing": list(co), "confidence": conf,
                "text": f"student {sid} {pattern.lower().replace('_', ' ')}"}

    events = [
        ev("ev0001", "HAND_TO_HEAD", 0, 4.0, 7.0, "high", 0.82, co=("HEAD_DOWN_SUSTAINED",)),
        ev("ev0002", "LEAN_INTO_NEIGHBOUR", 2, 5.0, 9.0, "high", 0.29, role="staff"),
        ev("ev0003", "POSTURE_SHIFT_ABRUPT", 1, 6.0, 6.4, "low", 0.55),
        ev("ev0004", "TRACKING_LOSS", -1, 9.0, 10.0, "high", 0.50, role="system"),
    ]
    meta = {"file": "synthetic.mp4", "tag": "selftest", "size": [w, h], "fps": fps,
            "duration_s": dur, "sig_hz": hz, "achieved_hz": hz, "stride": stride,
            "n_seats": 3, "warmup_s": 3.0, "seats": [[180, 300], [60, 40], [700, 320]]}
    return rows, events, meta


if __name__ == "__main__":
    import tempfile

    W, H, DUR, FPS = 960, 540, 12.0, 25.0
    rows, events, meta = _synthetic(W, H, DUR, FPS)

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # A blank-frame source video: flat mid-grey with a faint gradient so the encoder has
        # something to compress and so every pixel that differs afterwards is INK THIS FILE DREW.
        src = td / "blank.mp4"
        base = np.full((H, W, 3), 40, np.uint8)
        base[:, :, 1] = np.linspace(30, 70, W).astype(np.uint8)[None, :]
        vw = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        assert vw.isOpened(), "no mp4v writer available; cannot run the self-test"
        for _ in range(int(DUR * FPS)):
            vw.write(base)
        vw.release()
        assert src.exists() and src.stat().st_size > 1000, src.stat().st_size

        # ---- (a) the frame draw itself: input untouched, ink actually laid down
        before = base.copy()
        quiet = draw_alert_frame(base, [r for r in rows if r["f"] == 0], events, meta, 0.0,
                                 tag="quiet", duration=DUR)
        assert np.array_equal(base, before), "draw_alert_frame mutated the caller's frame"
        assert quiet.shape == base.shape and quiet.dtype == base.dtype
        assert not np.array_equal(quiet, base), "drew nothing"

        # ---- (b) alert state is VISIBLE: the same student, same geometry, event open vs closed
        f_hot = int(round(5.0 * 5.0)) * 5           # t = 5.0 s -> ev0001 (s0) and ev0002 (s2) open
        rows_hot = [r for r in rows if r["f"] == f_hot]
        hot = draw_alert_frame(base, rows_hot, events, meta, 5.0, tag="hot", duration=DUR)
        cold = draw_alert_frame(base, rows_hot, [], meta, 5.0, tag="hot", duration=DUR)
        d_alert = int((hot != cold).any(2).sum())
        assert d_alert > 2000, f"an open event renders almost identically to no event ({d_alert} px)"

        # ---- (c) STAFF is downgraded but never hidden. Same event, same student, role flipped.
        as_student = [dict(e, role="student") if e["id"] == "ev0002" else e for e in events]
        stu = draw_alert_frame(base, rows_hot, as_student, meta, 5.0, tag="hot", duration=DUR)
        d_staff = int((hot != stu).any(2).sum())
        s_only = draw_alert_frame(base, rows_hot, [e for e in events if e["id"] == "ev0002"],
                                  meta, 5.0, tag="hot", duration=DUR)
        assert d_staff > 200, f"role=staff renders identically to role=student ({d_staff} px)"
        assert not np.array_equal(s_only, base), "a staff event was hidden, not downgraded"

        # ---- (d) absence is not interpolated: s2 has no row at t=2.4 s, so no box may appear
        f_gap = int(round(2.4 * 5.0)) * 5
        gap_rows = [r for r in rows if r["f"] == f_gap]
        assert {r["sid"] for r in gap_rows} == {0, 1}, "the synthetic gap did not survive"

        # ---- (e) the deliverable: a rendered mp4
        st: dict = {}
        out = td / "alerts.mp4"
        t_wall = time.perf_counter()
        p = render(src, rows, events, meta, out, stats=st)
        wall = time.perf_counter() - t_wall
        assert p.exists(), p
        assert st["bytes"] > 20_000, f"output is trivially small: {st['bytes']} bytes"
        assert st["n_frames"] == len(index_rows(rows)), (st["n_frames"], len(index_rows(rows)))
        assert abs(st["fps"] - 5.0) < 1e-6, st["fps"]        # signal rate, so playback is real time

        chk = cv2.VideoCapture(str(p))
        n_read = int(chk.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, first = chk.read()
        chk.release()
        assert ok and first is not None, "the rendered mp4 does not decode"

        # ---- (f) stills
        slides = render_stills(src, rows, events, meta, td / "stills", top_n=4)
        sizes = [q.stat().st_size for q in slides]
        assert len(slides) == 4, [q.name for q in slides]
        assert all(s > 8_000 for s in sizes), sizes
        assert slides[0].name.startswith("00_ev0001_HAND_TO_HEAD"), slides[0].name

        print(f"synthetic source   {W}x{H} @{FPS:.0f}fps  {DUR:.0f}s blank frames, "
              f"{src.stat().st_size / 1024:.0f} KB")
        print(f"synthetic signals  {len(rows)} rows / {len(index_rows(rows))} sampled frames, "
              f"3 students (one with a deliberate 1.0 s observation gap)")
        print(f"synthetic events   {len(events)}: "
              + ", ".join(f"{e['id']}={e['pattern']}[{e['severity']}"
                          + (",STAFF" if e['role'] == 'staff' else "") + "]" for e in events))
        print(f"render             {st['n_frames']} frames @ {st['fps']} fps -> "
              f"{st['bytes'] / 1024:.0f} KB, decodes back {n_read} frames, {wall:.2f} s wall")
        print(f"draw cost          median {st['draw_ms']['median']} ms  "
              f"p95 {st['draw_ms']['p95']} ms  max {st['draw_ms']['max']} ms per frame")
        print(f"alert state        event open vs closed differs on {d_alert} px "
              f"(box colour + double outline + chips + banner + strip)")
        print(f"staff downgrade    role=staff vs role=student differs on {d_staff} px, and the "
              f"staff-only frame is still non-blank -> downgraded, not hidden")
        print(f"stills             {len(slides)} slides "
              + ", ".join(f"{q.name} {s / 1024:.0f}KB" for q, s in zip(slides, sizes)))
        print("\nalert_overlay.py self-test OK")
