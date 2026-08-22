"""Timestamped frame sampling for the real-time path (plan 6.1).

No audio: `cv2.VideoCapture` does not decode audio at all, so "no audio" is a property of the
decoder, not a filter applied here. MEASURED on real local footage (V1/V2/V4/V5 + 224x224 crops,
25 files openable, 29-59.94 fps), because every number cv2 reports is a CLAIM by the file:
  * `CAP_PROP_POS_MSEC` read AFTER grab() is the PTS of the frame just grabbed. CAP_PROP_POS_FRAMES
    at that same point is i+1 -- the index of the NEXT frame -- so `i` is counted locally here and
    POS_FRAMES is read exactly once, to learn where a seek landed.
  * POS_MSEC vs i/fps_declared: max |dev| 0.161 ms, median-of-per-clip-medians 0.037 ms over the 11
    clips the self-test walks. They agree, so the choice is free -- and we still PREFER POS_MSEC,
    the container's own PTS, which stays right under VFR or dropped frames while i/fps_declared is a
    fiction built on the one number this corpus lies about. i/fps is the fallback: 0 files used it.
  * fps: declared vs PTS-implied disagree by >0.05 on 0/25 files (worst 0.0019); max PTS jitter
    0.200 ms. CFR footage, so declared fps is not lying *here* -- a measurement, not a licence to
    trust it elsewhere. Hence every `_declared` suffix.
  * n_frames_declared is NOT trustworthy: V5/DSC_0177.MOV declares 231 frames and decodes 10. The
    loop stops at the first failed grab() OR retrieve() and yields what exists -- never pads, never
    raises mid-stream. On that file it is grab() that fails, so the retrieve() guard is defensive
    and UNEXERCISED by any footage available locally.
  * ingest cost 0.044 s per yielded frame at stride 2 on 1080p (CPU, 0.022 s per source frame); the
    crops cost 0.001-0.08 s. Against the 2-3 s end-to-end target that is ~2% of the budget/frame.
`frames()` validates eagerly (before returning the generator) so a bad path raises at the call site,
not 300 frames into an orchestrator run. Corrupt-file authority is `track.is_corrupt`, not a second
list here: a bare-filename list was already measured to discard a healthy video.
"""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Iterator

import cv2

try:
    from .track import is_corrupt
except ImportError:                      # so `python pipeline/ingest.py` works too
    from track import is_corrupt

_BLANK = {"openable": False, "fps_declared": 0.0, "n_frames_declared": 0,
          "w": 0, "h": 0, "duration_s_declared": 0.0}


def probe(path: str) -> dict:
    """Container metadata, cheap (opens and closes, decodes nothing). Every value is what the file
    CLAIMS, hence `_declared`: fps can be wrong, n_frames is wrong on 47.2% of V5. Use it to decide
    whether to bother, then trust only what `frames()` yields. A known-corrupt or unopenable path
    reports `openable: False` rather than raising -- probe is the up-front check, so it has to be
    safe to call on anything."""
    if is_corrupt(path):
        return dict(_BLANK)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return dict(_BLANK)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return {"openable": True, "fps_declared": fps, "n_frames_declared": n, "w": w, "h": h,
            "duration_s_declared": (n / fps) if fps > 0 else 0.0}


def frames(path: str, *, stride: int = 2, max_frames: int | None = None,
           start_s: float = 0.0) -> Iterator[dict]:
    """Yield {"i", "t_ms", "t_s", "img"} for every `stride`-th frame from `start_s` onwards.

    `i` is the index in the SOURCE video, not in the yielded sequence: stride=2 from the top yields
    i = 0, 2, 4, ... Downstream joins detections on `i`, so an off-by-one here silently misaligns
    every detection in the run. After a seek the sequence anchors on the frame the seek landed on
    (i0, i0+stride, ...); it is not re-phased to a multiple of stride. Raises ValueError for a
    corrupt/unopenable path or stride < 1, and stops silently at the first failed retrieve() --
    the only correct answer for the 83 truncated V5 files."""
    if is_corrupt(path):
        raise ValueError(f"{path} is in track.CORRUPT (unopenable by every decoder tried)")
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"cannot open video: {path}")
    return _iter(cap, str(path), int(stride), max_frames, float(start_s))


def _iter(cap, path: str, stride: int, max_frames: int | None, start_s: float) -> Iterator[dict]:
    fps, i = float(cap.get(cv2.CAP_PROP_FPS) or 0.0), -1
    if start_s > 0.0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000.0)
        # POS_FRAMES now reads as the index of the next frame grab() will return: measured exact
        # (start_s=0.5 on 59.94 fps -> 30, whose PTS is 500.50 ms). Setting POS_FRAMES instead
        # lands on the identical frame, so POS_MSEC is used -- start_s is a time, not an index.
        i = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES))) - 1
    i0, kept, prev, fell_back = i + 1, 0, -1.0, 0
    try:
        while max_frames is None or kept < max_frames:
            if not cap.grab():
                break            # EOF -- or truncation: on V5/DSC_0177 grab() fails at 10 of 231
            i += 1
            if (i - i0) % stride:
                continue         # grab() without retrieve() skips BGR conversion: ~40% of the cost
            t = cap.get(cv2.CAP_PROP_POS_MSEC)   # ~0.9 us, so read it per kept frame, not per grab
            ok, img = cap.retrieve()
            if not ok:
                break            # other half of the truncation guard; unexercised by local footage
            if not (t == t and t > prev):        # NaN, stalled, or went backwards
                t = i * 1000.0 / fps if fps > 0 else prev + 1.0
                if t <= prev:                    # keep t_ms strictly monotone regardless
                    t = prev + (stride * 1000.0 / fps if fps > 0 else 1.0)
                fell_back += 1
            yield {"i": i, "t_ms": float(t), "t_s": float(t) / 1000.0, "img": img}
            prev, kept = float(t), kept + 1
    finally:
        cap.release()
    if fell_back:
        warnings.warn(f"{Path(path).name}: POS_MSEC unusable on {fell_back}/{kept} frames, "
                      f"timestamps there came from i/fps_declared={fps}")


if __name__ == "__main__":
    import glob
    import statistics
    import tempfile
    import time

    root = Path(__file__).resolve().parents[1]
    cand = sorted(glob.glob(str(root / "samples/examcheat_probe/*.MOV"))) + \
        sorted(glob.glob(str(root / "samples/speedtest/*.MOV"))) + \
        sorted(glob.glob(str(root / "samples/**/*.mp4"), recursive=True))
    real = next((p for p in cand if probe(p)["n_frames_declared"] >= 60), None)
    if real is None:
        # No footage reachable: synthesise at a KNOWN fps and count so items 1-4 still get measured.
        # Numbers from here are labelled SYNTH and say nothing about real footage.
        import numpy as np
        real = str(Path(tempfile.mkdtemp(prefix="ingest_")) / "synth.mp4")
        vw = cv2.VideoWriter(real, cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (320, 240))
        for k in range(80):
            vw.write(np.full((240, 320, 3), (k * 3) % 256, "uint8"))
        vw.release()
        TAG = "SYNTH (no real footage found locally)"
    else:
        TAG = "REAL"
    pr = probe(real)
    assert set(pr) == set(_BLANK), pr.keys()
    print(f"[{TAG}] {real}\n  probe: {pr}")

    def _pass(p, stride, **kw):        # images dropped as read: 405 1080p frames would be 2.5 GB
        t0 = time.perf_counter()
        out = [(d["i"], d["t_ms"], d["img"].shape) for d in frames(p, stride=stride, **kw)]
        return out, time.perf_counter() - t0

    def _dev(out, fps, stride):        # (|POS_MSEC - i/fps| per frame, fps implied by the PTS span)
        return ([abs(m - i * 1000.0 / fps) for i, m, _ in out],
                1000.0 * stride * (len(out) - 1) / (out[-1][1] - out[0][1]))

    # --- one full stride-2 pass: items 1, 2 and 4 on the chosen clip ---
    STRIDE, fpsd = 2, pr["fps_declared"]
    got, wall = _pass(real, STRIDE)
    idx, ms = [g[0] for g in got], [g[1] for g in got]
    assert len(got) > 2, f"only {len(got)} frames decoded from {real}"
    assert idx == list(range(0, STRIDE * len(got), STRIDE)), idx[:12]        # exact strided i
    assert all(b > a for a, b in zip(ms, ms[1:])), "t_ms not strictly monotone"
    assert all(s == (pr["h"], pr["w"], 3) for _, _, s in got), "img shape != probe w/h"
    dev, fps_pts = _dev(got, fpsd, STRIDE)
    d_ms = [b - a for a, b in zip(ms, ms[1:])]
    print(f"  1) POS_MSEC vs i/fps_declared over {len(got)} frames: max={max(dev):.3f} ms median="
          f"{statistics.median(dev):.3f} ms -> module uses POS_MSEC (PTS), falls back to i/fps\n"
          f"  2) fps declared={fpsd:.4f} PTS-implied={fps_pts:.4f} diff={abs(fpsd - fps_pts):.4f} "
          f"PTS-delta(stride {STRIDE}) min/med/max={min(d_ms):.4f}/"
          f"{statistics.median(d_ms):.4f}/{max(d_ms):.4f} ms")
    print(f"  4) ingest cost: {wall / len(got):.4f} s per YIELDED frame at stride={STRIDE} "
          f"({wall / (STRIDE * len(got)):.4f} s per source frame, {wall:.2f} s for the clip)")

    # --- items 1+2 across several files, so the headline number is not one lucky clip: one clip per
    # distinct declared fps, because a 59.94 fps .MOV has PTS at exact multiples of 16.6833 ms and
    # scores a suspicious 0.000 while the 30.022 fps clips do not. ---
    agg, seen = [], set()
    for p in [real] + [q for q in cand if q != real]:
        pp = probe(p)
        if not pp["openable"] or pp["fps_declared"] <= 0 or pp["fps_declared"] in seen:
            continue
        seen.add(pp["fps_declared"])
        o, w_ = _pass(p, 1, max_frames=60)
        if len(o) < 3:
            continue
        dv, sp = _dev(o, pp["fps_declared"], 1)
        agg.append((pp["fps_declared"], sp, max(dv), statistics.median(dv), w_ / len(o)))
        print(f"     {Path(p).name:16s} n={len(o):3d} fps_decl={pp['fps_declared']:8.4f} "
              f"fps_pts={sp:8.4f} dev max/med={max(dv):.3f}/{statistics.median(dv):.3f} ms"
              f" {w_ / len(o):.4f} s/frame")
    assert agg, "no clip was measurable -- cross-file dev/fps check did not run"
    assert max(abs(a[0] - a[1]) for a in agg) < 0.5, "declared fps disagrees with PTS-implied fps"
    print(f"  1+2) across {len(agg)} clips: worst dev={max(a[2] for a in agg):.3f} ms, med-of-meds="
          f"{statistics.median([a[3] for a in agg]):.3f} ms, worst |fps_decl - fps_pts|="
          f"{max(abs(a[0] - a[1]) for a in agg):.4f}, stride-1 cost "
          f"{min(a[4] for a in agg):.4f}-{max(a[4] for a in agg):.4f} s/frame")

    # --- max_frames == min(available, cap), and it must not silently change `i` ---
    n_avail = len(got)
    for mf, want in ((3, 3), (n_avail + 50, n_avail)):
        sub = [d["i"] for d in frames(real, stride=STRIDE, max_frames=mf)]
        assert len(sub) == min(n_avail, mf) == want and sub == idx[:len(sub)], (mf, len(sub), want)
    print(f"  max_frames: 3 -> 3 and {n_avail + 50} -> {n_avail} (available), same i sequence")

    # --- start_s actually seeks ---
    START = min(1.0, (n_avail * STRIDE - 4) / max(fpsd, 1.0) / 2)
    sk = [(d["i"], d["t_s"]) for d in frames(real, stride=STRIDE, max_frames=4, start_s=START)]
    exp_i = round(START * fpsd)
    assert sk and abs(sk[0][0] - exp_i) <= 1, (sk[0][0], exp_i)
    assert sk[0][1] >= START - 1.5 / fpsd, (sk[0][1], START)
    assert [i for i, _ in sk] == list(range(sk[0][0], sk[0][0] + STRIDE * len(sk), STRIDE))
    print(f"  start_s={START:.3f}s -> i={sk[0][0]} (expected ~{exp_i}) t_s={sk[0][1]:.4f}, "
          f"then i={[i for i, _ in sk]}")

    # --- item 3: declared vs actual on a file measured to truncate (one of the 83 V5 files) ---
    tr = root / "samples/examcheat_probe/DSC_0177.MOV"          # V5/DSC_0177.MOV
    if tr.exists():
        ptr = probe(str(tr))
        n = sum(1 for _ in frames(str(tr), stride=1))           # must not raise, must not pad
        assert 0 < n < ptr["n_frames_declared"], (n, ptr["n_frames_declared"])
        print(f"  3) V5/DSC_0177.MOV declares {ptr['n_frames_declared']} frames "
              f"({ptr['duration_s_declared']:.2f}s), frames() yielded {n} "
              f"({100 * n / ptr['n_frames_declared']:.1f}%) with no exception and no padding")
    else:
        print(f"  3) NOT MEASURED: {tr} absent, no local truncating file -- unverified here")

    # --- refusals. The corrupt path is a real, DECODABLE copy renamed to V5/DSC_0163.MOV, so these
    # fail if the is_corrupt() gate goes; a merely absent path would raise "cannot open" anyway. ---
    fake = Path(tempfile.mkdtemp(prefix="ingest_")) / "V5" / "DSC_0163.MOV"
    fake.parent.mkdir(parents=True)
    fake.write_bytes(Path(real).read_bytes())
    assert probe(str(fake)) == _BLANK, "probe() ignored track.is_corrupt on a decodable file"
    msg = {}
    for bad, why in ((str(fake), "corrupt"), (str(root / "nope.mp4"), "unopenable")):
        try:
            frames(bad)                  # eager: must raise HERE, not on first next()
            raise AssertionError(f"{why} path was accepted: {bad}")
        except ValueError as e:
            msg[why] = str(e)
            print(f"  refused ({why}): {e}")
    assert "CORRUPT" in msg["corrupt"] and "cannot open" in msg["unopenable"], msg
    assert [d["i"] for d in frames(real, stride=1, max_frames=5)] == [0, 1, 2, 3, 4]
    try:
        frames(real, stride=0)
        raise AssertionError("stride=0 accepted")
    except ValueError:
        pass
    print("  probe(V5/DSC_0163.MOV)=blank though it decodes; stride=1 -> i 0..4; stride=0 refused")
