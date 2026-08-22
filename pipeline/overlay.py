"""Phase 2.2 + 6.4: yellow box + persistent Student_ID, anomaly colour, feature glyphs and alert
state burnt onto the watched video. This is how Phase 2 gets VERIFIED -- id_metrics says ID
switches are rare, only an overlay proves the ID stuck to the same human. The ID drawn is always
the SEAT-anchored `sid`; a ByteTrack `tid` fragments (57 tracks measured for ~13 students) so tid
is a fallback only when a det carries no sid. Labels are filled so the ID reads over dark
clothing, in a deterministic per-sid hash colour so a reviewer spots an ID swap by colour alone.

READ-ONLY on scores: this file never computes, thresholds, smooths or rescales an anomaly value --
alert *policy* lives in the orchestrator -- and it prints the fused number beside its colour so the
colour is always auditable against the source value.

ABSENCE IS NEVER INTERPOLATED. No detection for a student means the detector found NOBODY, and that
is signal: bent fully double toward the floor is invisible to the detector AND a cheating posture.
So an unobserved student is never drawn at a stale box -- the SEAT is marked instead (magenta cross,
"s<n>?"), because a seat centre is a *measured* position from seats.py while the student's current
position is genuinely unknown, and the header names who is missing. The roster can only come from
the `scores`/`alerts` keys, since dets alone cannot tell "not there" from "never existed"; with both
None there is no roster and no claim is made about absence. Glyphs likewise show only the sub-scores
actually supplied plus any det["glyphs"] -- Phase 3.5's feature vector is not in the det schema yet,
so it is plumbed, not faked.

COORDINATES (the one bug that silently ruins this file): Stabilizer.offset(frame) is the shift of
THIS frame vs the reference, ref = raw - off, so raw = ref + off. Boxes use det["xyxy_raw"]
verbatim; seat centres (seats.build_seats emits REFERENCE coords) must have `off` ADDED back.
DSC_0030 drifts a measured 136 px, ~0.7 of a seat pitch: get this wrong and the seat marker lands
on the wrong student.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import cv2
import numpy as np

YELLOW = (0, 255, 255)                    # the owner asked for yellow boxes by name
FONT, AA = cv2.FONT_HERSHEY_SIMPLEX, cv2.LINE_AA
SEAT_DIM = (150, 150, 150)                # subordinate to the boxes: 1 px, grey, small text
ALERT = (0, 0, 255)
UNOBS = (200, 0, 200)                     # seat known, student NOT seen in this frame
RAMP = ((0, 255, 255), (0, 150, 255), (0, 0, 255))          # yellow -> orange -> red, BGR
GLYPHS = (("b1", (255, 200, 0)), ("b2", (0, 220, 120)), ("novelty", (255, 120, 255)))


def _sid_color(sid) -> tuple[int, int, int]:
    """Stable bright BGR per Student_ID: md5 -> hue, so the colour survives across a whole clip."""
    hue = int(hashlib.md5(str(sid).encode()).hexdigest()[:8], 16) % 180
    b, g, r = cv2.cvtColor(np.uint8([[[hue, 210, 255]]]), cv2.COLOR_HSV2BGR)[0][0]
    return int(b), int(g), int(r)


def _ramp(fused) -> tuple[int, int, int]:
    """Anomaly colour, CONTINUOUS in the fused score: banding it into buckets would render two
    different scores identically, the one thing an anomaly colour must not do. `None` means "no
    score supplied" and keeps the Phase 2.2 yellow -- it does not mean "scored zero"."""
    if fused is None:
        return YELLOW
    k = min(max(float(fused), 0.0), 1.0) * (len(RAMP) - 1)
    i = min(int(k), len(RAMP) - 2)
    a, b, t = RAMP[i], RAMP[i + 1], k - i
    return tuple(int(round(a[j] + (b[j] - a[j]) * t)) for j in range(3))


def _ovl(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _place(box, tw, th, shape, taken) -> tuple[int, int, int, int]:
    """Label rect: clamped inside the frame, then nudged off already-placed labels. Both failures
    are real in this corpus -- it peaks at 19 concurrent students so labels collide at the measured
    ~155 px seat pitch, and an edge box pushes its label out of frame, where an unreadable ID is
    worth exactly as much as no ID."""
    H, W = shape[:2]
    x1, y1, y2 = int(box[0]), int(box[1]), int(box[3])
    x, step = min(max(x1, 0), max(W - tw, 0)), th + 2
    cands = [y1 - th, y2] + [c + s * k * step for k in range(1, 6) for s in (-1, 1)
                             for c in (y1 - th, y2)] + [y1 + 2]
    for cy in cands:
        r = (x, min(max(cy, 0), max(H - th, 0)))
        r = (r[0], r[1], r[0] + tw, r[1] + th)
        if not any(_ovl(r, q) for q in taken):
            break
    return r                              # if everything collided: last candidate, still in frame


def draw_frame(bgr: np.ndarray, dets_f: list[dict], seats: dict | None = None,
               off: tuple[float, float] = (0.0, 0.0), tag: str = "",
               scores: dict | None = None, alerts=None, t_s: float | None = None,
               out: np.ndarray | None = None) -> np.ndarray:
    """One annotated frame; `dets_f` are the dets for THIS frame only. `bgr` is never modified.

    `scores` {student_id: {"b1","b2","fused","novelty","category"}} from 4.4, or None. Keys compare
             as str() so a JSON round-trip ("7" vs 7) still lines up, and any subset of the inner
             keys is fine -- missing ones are simply not drawn.
    `alerts` ids currently alerting. Marked by a DOUBLE outline as well as red, so the state
             survives a greyscale print or a colourblind reviewer. `t_s` is header-only.
    `out`    scratch buffer of matching shape/dtype to draw into. A fresh 1080p frame costs a
             measured ~7 ms to ALLOCATE vs ~1.2 ms to copy into a reused one, which dominates the
             entire draw, so the live path (write_overlay) recycles one. None is the safe default
             for callers that keep more than one returned frame alive.
    scores=None with alerts=None renders exactly as Phase 2.2 did.
    """
    v = out if (out is not None and out is not bgr and out.shape == bgr.shape
                and out.dtype == bgr.dtype) else np.empty_like(bgr)
    np.copyto(v, bgr)
    H, W = v.shape[:2]
    dx, dy = float(off[0]), float(off[1])
    sc = {str(k): val for k, val in (scores or {}).items()}
    al = {str(a) for a in (alerts or ())}
    seen = {str(d.get("sid", d.get("tid", "?"))) for d in dets_f}
    unobs = sorted((set(sc) | al) - seen)         # roster minus observed; empty when no roster
    hdr = (f"{tag}  n={len(dets_f)}" + (f"  t={float(t_s):.2f}s" if t_s is not None else "")
           + (f"  ALERT {','.join(sorted(al))}" if al else "")
           + (f"  unobs {','.join(unobs)}" if unobs else ""))   # never silent about who was missed
    hw = min(max(760, 20 * len(hdr)), W)

    for i, (cx, cy) in enumerate((seats or {}).get("seats", ())):   # ref -> raw: add offset back
        col = UNOBS if (miss := str(i) in unobs) else SEAT_DIM
        x, y = int(round(cx + dx)), int(round(cy + dy))
        cv2.circle(v, (x, y), 9, col, 1, AA)
        cv2.line(v, (x - 13, y), (x + 13, y), col, 1, AA)
        cv2.line(v, (x, y - 13), (x, y + 13), col, 1, AA)
        cv2.putText(v, f"s{i}?" if miss else f"s{i}", (x + 15, y - 6), FONT, .45, col, 1, AA)

    # The header is drawn last (it must not be occluded) but reserved FIRST so labels route around
    # it. Found the hard way: without this a top-row ID is placed legally inside the frame and then
    # painted over by the header -- in bounds but unreadable.
    taken: list[tuple] = [(0, 0, hw, 46)]
    for d in dets_f:
        box = d.get("xyxy_raw", d["xyxy"])
        x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
        sid = d.get("sid", d.get("tid", "?"))
        s = sc.get(str(sid)) or {}
        hot, fused = str(sid) in al, s.get("fused")
        col = _ramp(fused)
        cv2.rectangle(v, (x1, y1), (x2, y2), col, 2)
        if hot:                                          # shape cue, not colour alone
            cv2.rectangle(v, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), ALERT, 2)
        txt = (("! " if hot else "") + f"ID {sid}"
               + (f" {str(s['category'])[:8]}" if s.get("category") else "")
               + (f" {float(fused):.2f}" if fused is not None else ""))   # colour stays auditable
        (tw, th), base = cv2.getTextSize(txt, FONT, 0.8, 2)
        lx, ly, rx, ry = _place(box, tw + 8, th + base + 4, v.shape, taken)
        taken.append((lx, ly, rx, ry))
        cv2.rectangle(v, (lx, ly), (rx, ry), ALERT if hot
                      else (col if fused is not None else _sid_color(sid)), -1)
        cv2.putText(v, txt, (lx + 4, ry - base - 1), FONT, .8, (255,)*3 if hot else (0,)*3, 2, AA)
        # feature glyphs: micro-bars under the label. Slice writes, one per bar plus one for the
        # whole strip rather than cv2 calls -- 19 students x 3 glyphs adds up.
        gl = [(c, s[k]) for k, c in GLYPHS if isinstance(s.get(k), (int, float))]
        gl += [((220, 220, 220), val) for val in (d.get("glyphs") or {}).values()]
        if gl:
            gy, gx0 = min(ry + 2, H - 6), min(lx, max(W - 23 * len(gl) + 3, 0))
            v[gy:gy + 5, gx0:gx0 + 23 * len(gl) - 3] = (60, 60, 60)
            for j, (c, val) in enumerate(gl):
                gx = gx0 + j * 23
                v[gy:gy + 5, gx:gx + int(20 * min(max(float(val), 0.0), 1.0))] = c

    cv2.rectangle(v, (0, 0), (hw, 46), (0, 0, 0), -1)
    cv2.putText(v, hdr, (8, 33), FONT, 1.0, ALERT if al else YELLOW, 2, AA)
    return v


def write_overlay(video_path, dets: list[dict], seats: dict, out_path,
                  offsets: dict | None = None, stride: int = 2,
                  max_frames: int | None = None, fps: float | None = None,
                  sample_jpgs: int = 4, scores_by_f: dict | None = None,
                  alerts_by_f: dict | None = None, show_time: bool = False) -> dict:
    """Annotated mp4 + a few still jpgs. Returns {"out","n_frames","jpgs","fps","size","draw_ms"};
    draw_ms is the MEASURED per-frame overlay cost, separate from detection, for the 6.3 budget.

    `scores_by_f`/`alerts_by_f` are keyed by FRAME INDEX (the same "f" as dets), so a caller repeats
    a window's scores across the frames it covers -- overlay will not interpolate a score it was not
    given. Both None reproduces Phase 2.2 output exactly."""
    by_f: dict[int, list[dict]] = {}
    for d in dets:
        by_f.setdefault(int(d["f"]), []).append(d)
    offs = {int(k): (float(val[0]), float(val[1])) for k, val in (offsets or {}).items()}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"out": None, "n_frames": 0, "jpgs": [], "fps": 0.0, "size": [0, 0],
                "error": f"cannot open {video_path}"}
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    keys = [f for f in sorted(by_f) if max_frames is None or f < max_frames]
    kset, last = set(keys), (keys[-1] if keys else -1)
    # only strided frames carry dets, so the mp4 keeps just those and slows fps to match --
    # otherwise playback runs stride-times fast and a reviewer cannot follow an ID.
    out_fps = float(fps) if fps else max(1.0, src_fps / max(1, stride))
    picks = set(np.linspace(0, len(keys) - 1, min(sample_jpgs, len(keys))).astype(int).tolist()) \
        if keys else set()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h))
    stem, name = out_path.with_suffix(""), Path(str(video_path)).stem
    jpgs: list[str] = []
    lat: list[float] = []
    buf = np.empty((h, w, 3), np.uint8)   # recycled: each frame is encoded before the next draw
    n, f = 0, -1
    while True:
        ok, fr = cap.read()
        if not ok or f + 1 > last:
            break
        f += 1
        if f not in kset:
            continue
        t0 = time.perf_counter()
        v = draw_frame(fr, by_f[f], seats, offs.get(f, (0.0, 0.0)), f"{name} f{f}",
                       scores=(scores_by_f or {}).get(f), alerts=(alerts_by_f or {}).get(f),
                       t_s=(f / src_fps if show_time and src_fps else None), out=buf)
        lat.append((time.perf_counter() - t0) * 1000.0)
        vw.write(v)
        if n in picks:                    # jpgs, not the mp4, are what actually gets reviewed
            jp = f"{stem}_{f:05d}.jpg"
            cv2.imwrite(jp, v, [cv2.IMWRITE_JPEG_QUALITY, 90])
            jpgs.append(jp)
        n += 1
    cap.release()
    vw.release()
    return {"out": str(out_path), "n_frames": n, "jpgs": jpgs,
            "fps": round(out_fps, 3), "size": [w, h],
            "draw_ms": {"median": round(float(np.median(lat)), 3),
                        "p95": round(float(np.percentile(lat, 95)), 3),
                        "max": round(float(np.max(lat)), 3)} if lat else {}}


if __name__ == "__main__":
    import json

    ROOT = Path(__file__).resolve().parents[1]
    OUT = ROOT / "reports/overlay"
    OUT.mkdir(parents=True, exist_ok=True)
    W, H, N = 1920, 1080, 19              # corpus resolution + measured peak concurrent people

    # N students at the measured ~155 px seat pitch, so labels genuinely collide, plus two edge
    # traps: student 0 in the top-left corner (under the header), student 1 off the right edge.
    bg = cv2.GaussianBlur((np.random.default_rng(0).random((H, W, 3)) * 90 + 25)
                          .astype(np.uint8), (0, 0), 9)
    dets, seats = [], {"seats": []}
    for i in range(N):
        cx, cy = 150 + 155 * (i % 5), 130 + 210 * (i // 5)
        cx, cy = (44, 26) if i == 0 else ((W - 26, cy) if i == 1 else (cx, cy))
        b = [cx - 78.0, cy - 92.0, cx + 78.0, cy + 92.0]
        dets.append({"f": 0, "tid": 100 + i, "sid": i, "conf": 0.6, "xyxy": b, "xyxy_raw": b})
        seats["seats"].append([float(cx), float(cy)])
    sc = {i: {"b1": (i % 5) / 4, "b2": ((i + 2) % 4) / 3, "fused": i / (N - 1),
              "novelty": (i % 3) / 2, "category": ("normal", "lean", "phone")[i % 3]}
          for i in range(N)}

    before = bg.copy()
    plain = draw_frame(bg, dets, seats, tag="plain")               # scores=None, alerts=None
    assert plain.shape == bg.shape and plain.dtype == bg.dtype, plain.shape
    assert np.array_equal(bg, before), "draw_frame mutated the caller's array"
    assert not np.array_equal(plain, bg), "draw_frame drew nothing"
    hot = draw_frame(bg, dets, seats, scores=sc, alerts=[7])
    cold = draw_frame(bg, dets, seats, scores=sc, alerts=[])
    dpx = int((hot != cold).any(2).sum())
    assert dpx > 0, "a student in alerts renders identically to the same student not in alerts"
    cols = [_ramp(s) for s in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert len(set(cols)) == 5 and _ramp(None) == YELLOW, cols
    assert [c[2] for c in cols] == sorted(c[2] for c in cols), cols            # red rises
    assert [c[1] for c in cols] == sorted((c[1] for c in cols), reverse=True), cols  # green falls
    assert not np.array_equal(draw_frame(bg, dets[:1], scores={0: {"fused": 0.05}}),
                              draw_frame(bg, dets[:1], scores={0: {"fused": 0.95}})), "flat ramp"
    print(f"shape {plain.shape} == input, dtype {plain.dtype}; caller's array unmutated; "
          f"scores=None/alerts=None renders\nalerts=[7] vs alerts=[]: {dpx} px differ | ramp 0->1 "
          f"{cols} | _ramp(None)==YELLOW | fused 0.05 vs 0.95 differ on the frame")

    rects: list[tuple] = [(0, 0, 760, 46)]     # the header, reserved exactly as draw_frame does
    for d in dets:
        (tw, th), bs = cv2.getTextSize(f"! ID {d['sid']} normal 0.50", FONT, 0.8, 2)
        rects.append(_place(d["xyxy"], tw + 8, th + bs + 4, (H, W, 3), rects))
    oob = [r for r in rects if r[0] < 0 or r[1] < 0 or r[2] > W or r[3] > H]
    coll = [(i, j) for i, p in enumerate(rects)
            for j, q in enumerate(rects) if i < j and _ovl(p, q)]
    u1 = draw_frame(bg, dets[:15], seats, scores=sc)
    u2 = draw_frame(bg, dets[:15], seats, scores={k: v for k, v in sc.items() if k < 15})
    assert not oob and not coll, (oob, coll)
    assert not np.array_equal(u1, u2), "unobserved students 15-18 vanished silently"
    print(f"{len(rects) - 1} labels at {N} students incl. 2 edge traps + reserved header: "
          f"out-of-bounds {len(oob)}, overlapping pairs {len(coll)}\n15/19 observed: seats "
          f"15,16,17,18 marked unobserved and named in the header "
          f"({int((u1 != u2).any(2).sum())} px differ vs a roster that omits them)")

    # Latency on the worst realistic frame: peak crowd, every glyph, alerts, seats. This box is
    # noisy under load (one draw was seen at 900 ms), so MIN over many reps is the estimate of true
    # cost, with median/p95/max printed beside it rather than hidden.
    buf, lat = np.empty_like(bg), {}
    for nm, dd, kw in (("fresh alloc", dets, {}), ("reused buf", dets, {"out": buf}),
                       ("copy+seats only", [], {"out": buf})):
        t = []
        for _ in range(200):
            t0 = time.perf_counter()
            draw_frame(bg, dd, seats, tag="lat", scores=sc, alerts=[3, 7, 11], t_s=1.0, **kw)
            t.append((time.perf_counter() - t0) * 1000.0)
        lat[nm] = np.array(t)
        print(f"draw {W}x{H} {len(dd):2d} students+scores+glyphs+3 alerts+seats, n=200, {nm:16s}:"
              f" min {lat[nm].min():5.2f}  median {np.median(lat[nm]):5.2f}"
              f"  p95 {np.percentile(lat[nm], 95):5.2f}  max {lat[nm].max():6.2f} ms")
    draw_only = lat["reused buf"].min() - lat["copy+seats only"].min()
    print(f"  -> drawing {N} students costs {draw_only:.2f} ms; the "
          f"{lat['fresh alloc'].min() - lat['reused buf'].min():.2f} ms alloc/reuse gap is a fresh "
          f"{bg.nbytes / 1e6:.1f} MB frame, not drawing. write_overlay reuses a buffer.")
    assert lat["reused buf"].min() < 10.0, lat["reused buf"].min()      # the live path
    assert draw_only < 8.0, draw_only                                   # the part this file owns

    # Sample images. Provenance is burnt into every one: B1/B2 are NOT trained yet, so every score
    # here is fabricated even where the frame, the dets and the sids are real.
    def stamp(im, s):
        cv2.rectangle(im, (0, im.shape[0] - 32), (im.shape[1], im.shape[0]), (0, 0, 0), -1)
        cv2.putText(im, s, (8, im.shape[0] - 10), FONT, 0.6, (255, 255, 255), 1, AA)
        return im

    rp, saved = OUT / "real_dets_V5_front_overhead.json", []
    real = json.loads(rp.read_text()) if rp.exists() else None
    img = cv2.imread(str(ROOT / real["src"])) if real else None
    if img is not None:
        rd, ids = real["dets"], [d["sid"] for d in real["dets"]]
        low = {i: {"b1": 0.08, "b2": 0.12, "fused": 0.10 + 0.01 * (i % 4), "novelty": 0.07,
                   "category": "normal"} for i in ids}
        high = {**low, ids[4]: {"b1": 0.91, "b2": 0.78, "fused": 0.93, "novelty": 0.66,
                                "category": "phone"}}
        prov = (f"REAL frame {Path(real['src']).name} + REAL {real['weights']} person dets "
                f"(n={len(rd)}) + REAL seat sids | SCORES SYNTHETIC (B1/B2 untrained): ")
        for nm, dd, ss, aa, note in (
                ("01_real_normal", rd, low, None, "all fused ~0.10, nobody alerting"),
                ("02_real_high_anomaly", rd, high, [ids[4]], f"sid {ids[4]} fused 0.93 + ALERT"),
                ("03_real_unobserved", rd[:-3], high, None, "3 dets dropped -> seats marked ?")):
            saved.append(OUT / f"{nm}.png")
            cv2.imwrite(str(saved[-1]), stamp(draw_frame(img, dd, real["seats"], scores=ss,
                        alerts=aa, t_s=0.0, tag="V5 front-overhead f0"), prov + note))
    saved.append(OUT / "04_synthetic_crowded_19.png")
    cv2.imwrite(str(saved[-1]), stamp(draw_frame(bg, dets, seats, tag="crowd f0", scores=sc,
                alerts=[3, 7, 11], t_s=1.0),
                f"FULLY SYNTHETIC, NOT real footage: noise background, {N} fabricated students at "
                f"the measured 155 px pitch, fabricated scores. Label-collision + edge stress."))
    print(f"samples -> {OUT}: " + ", ".join(q.name for q in saved))
    if img is None:
        print(f"  NOTE {rp} missing -> only the synthetic sample was written, no real frame")
    print("overlay.py self-test OK")
