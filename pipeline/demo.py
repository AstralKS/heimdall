"""Phase 3.5 — the thin vertical slice: detect -> track -> Student_ID -> features -> overlay, in
ONE live pass, producing the two artifacts the plan asks for: a per-student per-timestamp feature
CSV and an overlaid demo video.

WHY THIS RUNS THROUGH THE ORCHESTRATOR AND NOT A FRESH LOOP. An offline script could re-decode the
video, batch-detect, build every window and then paint the result, and it would look identical. It
would also be a different system from the one that has to ship: the live path has a warm-up in which
NO `Student_ID` exists, a score cadence, and a startup transient before the first window can close.
Rendering the offline version would produce a demo that cannot be reproduced live. So `run_demo`
drives `Orchestrator` and paints from inside its frame loop, which means the mp4 shows exactly what a
live operator would see, transient and all:

    t < warmup_s           yellow boxes, labels read `ID trkN` -- TRACK ids, deliberately not seat
                           ids, because no Student_ID exists yet and printing one would be a lie.
    warmup_s <= t          seat-anchored `ID n`, seat crosses, unobserved seats marked `sN?`.
    t >= first_score_s     anomaly colour, per-student score numbers, alert outlines.

THE CSV IS NOT A REIMPLEMENTATION. Every row is unrolled from the exact `(x, mask, meta)` tensor the
scorer was handed on that tick, captured by wrapping `score_fn`. A feature that disagrees between the
CSV and the model input is therefore impossible by construction rather than by review. Two
consequences are load-bearing:

  * `mask == 0` rows are WRITTEN, with `observed=0` and zeroed features. Dropping them would be the
    single most damaging thing this file could do: a student bent fully double is invisible to the
    detector, and that absence is a cheating feature, so a CSV that omits unobserved timesteps
    deletes the signal and silently turns a gap into a shorter, calmer-looking session.
  * `t_s` is absolute session time, from the window's stamped `t0` -- not the rebased window-local
    time the tensor carries internally.

Scores are NOT fabricated. With `scorer=None` every window comes back `category='unscored'` from the
orchestrator's null scorer and the overlay draws Phase 2.2 yellow: no colour ramp, no numbers. The
glyph bars under each label are the only per-student values drawn without a trained model, and they
are MEASURED features (mean `h_rel`, mean `speed`, window coverage) refreshed each hop, never
placeholders.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

try:                                                        # package vs flat import, as elsewhere
    from .orchestrator import Orchestrator, _null_score
    from .overlay import draw_frame
    from .windows import FEATS
except ImportError:                                         # pragma: no cover
    from orchestrator import Orchestrator, _null_score
    from overlay import draw_frame
    from windows import FEATS

CSV_COLS = ("video", "phase", "sid", "t0", "t_s", "cell", "observed", *FEATS,
            "coverage", "seat_x", "seat_y", "scale_px")
SCORE_KEYS = ("b1", "b2", "fused", "novelty", "category")


class _Capture:
    """Wraps the scorer so the CSV is written from what the model was actually fed, and keeps the
    latest per-student feature summary for the live glyph bars."""

    def __init__(self, inner, feat_hz: float):
        self.inner, self.feat_hz = inner, feat_hz
        self.rows: list[dict] = []
        self.glyphs: dict[str, dict] = {}
        self.n_calls = 0
        self.x_sum = 0.0                       # cross-checked against the CSV in the self-test
        self.n_obs = 0

    def __call__(self, x, mask, meta):
        self.n_calls += 1
        for j, m in enumerate(meta):
            xi, mi = np.asarray(x[j]), np.asarray(mask[j])
            for c in range(xi.shape[0]):
                self.rows.append({
                    "video": m.get("video", ""), "phase": m.get("phase", ""), "sid": m.get("sid"),
                    "t0": m.get("t0"), "t_s": round(float(m.get("t0", 0.0)) + c / self.feat_hz, 3),
                    "cell": c, "observed": int(mi[c] > 0),
                    **{k: round(float(xi[c, d]), 6) for d, k in enumerate(FEATS)},
                    "coverage": round(float(m.get("coverage", 0.0)), 4),
                    "seat_x": round(float(m.get("seat_xy", [0, 0])[0]), 1),
                    "seat_y": round(float(m.get("seat_xy", [0, 0])[1]), 1),
                    "scale_px": round(float(m.get("scale_px", 0.0)), 2)})
            obs = mi > 0
            self.n_obs += int(obs.sum())
            self.x_sum += float(xi[obs].sum())
            # glyphs are MEASURED features, refreshed every hop -- h_rel shrinks when a student bends
            # down, speed rises when they move, coverage falls when the detector loses them.
            self.glyphs[str(m.get("sid"))] = {
                "h_rel": float(xi[obs, 2].mean()) if obs.any() else 0.0,
                "speed": float(xi[obs, 5].mean()) if obs.any() else 0.0,
                "coverage": float(mi.mean())}
        return self.inner(x, mask, meta)


def write_feature_csv(rows: list[dict], path) -> dict:
    """Long-form CSV, one row per (Student_ID, window, feature cell). Returns measured counts."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(CSV_COLS), extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    n_obs = sum(r["observed"] for r in rows)
    return {"csv": str(path), "n_rows": len(rows), "n_observed": n_obs,
            "observed_frac": round(n_obs / max(len(rows), 1), 4),
            "n_sids": len({r["sid"] for r in rows}),
            "n_windows": len({(r["sid"], r["t0"]) for r in rows}),
            "t_s_span": [min((r["t_s"] for r in rows), default=None),
                         max((r["t_s"] for r in rows), default=None)],
            "bytes": path.stat().st_size}


def run_demo(video, *, out_dir="reports/demo35", phase="", scorer=None, alert_thr=0.5,
             win_s=10.0, hop_s=5.0, feat_hz=5.0, warmup_s=20.0, stride=2, merge_frac=2.0,
             max_frames=None, imgsz=1280, conf=0.25, weights="yolo11n.pt", device="cpu",
             detect_fn=None, fps=None, sample_jpgs=6, note="") -> dict:
    """One video, one pass: overlay mp4 + sample jpgs + feature CSV + measured summary json."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{phase}_{Path(video).stem}" if phase else Path(video).stem
    cap = _Capture(scorer or _null_score, feat_hz)
    o = Orchestrator(weights=weights, imgsz=imgsz, conf=conf, device=device, stride=stride,
                     win_s=win_s, hop_s=hop_s, feat_hz=feat_hz, merge_frac=merge_frac,
                     warmup_s=warmup_s, detect_fn=detect_fn, score_fn=cap)

    mp4 = out / f"{stem}_overlay.mp4"
    state = {"vw": None, "buf": None, "n": 0, "jpgs": [], "events": [], "first_id_f": None,
             "first_score_f": None}
    # Stills spread across the run. `max_frames` is in YIELDED frames (ingest.frames' contract), so
    # it is already the written-frame count when supplied; without it there is no way to know the
    # length in advance from inside a live loop, so a fixed cadence is used and said so.
    jpg_every = max(1, max_frames // max(sample_jpgs, 1)) if max_frames else 60

    def draw_fn(img, cur, seats, events, ctx):
        if state["vw"] is None:
            h, w = img.shape[:2]
            fps_out = max(1.0, float(ctx.get("fps") or 30.0) / max(stride, 1))
            state["vw"] = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (w, h))
            state["buf"] = np.empty((h, w, 3), np.uint8)
            state["fps_out"] = fps_out
        # run() truncates its returned events to 200 for report size; this is the live list, so the
        # json keeps all of them.
        state["events"] = events
        latest: dict[str, dict] = {}
        for e in events:                       # most recent score per student wins: what an operator
            latest[str(e.get("sid"))] = e      # actually has on screen at this instant
        sc = {k: {kk: e[kk] for kk in SCORE_KEYS if kk in e} for k, e in latest.items()}
        al = [k for k, e in latest.items()
              if isinstance(e.get("fused"), (int, float)) and e["fused"] >= alert_thr]
        warm = seats is not None
        # Before the seat map exists there is no Student_ID, so the label must not read like one.
        # `ID trk7` is a track id and unmistakably not a seat index; printing `ID 7` here would
        # invent the identity the warm-up exists to withhold.
        dd = [{**d, "glyphs": cap.glyphs.get(str(d.get("sid", -1)), {})} if warm
              else {**d, "tid": f"trk{d.get('tid')}"} for d in cur]
        tag = f"{stem} f{ctx['i']}" + ("" if warm else " WARMUP no Student_ID")
        v = draw_frame(img, dd, seats if warm else None, ctx["off"], tag,
                       scores=sc or None, alerts=al or None, t_s=ctx["t_s"], out=state["buf"])
        if warm and state["first_id_f"] is None:
            state["first_id_f"] = ctx["i"]
        if sc and state["first_score_f"] is None:
            state["first_score_f"] = ctx["i"]
        state["vw"].write(v)
        if state["n"] % jpg_every == 0 and len(state["jpgs"]) < sample_jpgs:
            jp = out / f"{stem}_f{ctx['i']:05d}.jpg"
            cv2.imwrite(str(jp), v, [cv2.IMWRITE_JPEG_QUALITY, 90])
            state["jpgs"].append(str(jp))
        state["n"] += 1

    try:
        rep = o.run(str(video), max_frames=max_frames, fps=fps, phase=phase, draw_fn=draw_fn)
    finally:
        if state["vw"] is not None:
            state["vw"].release()

    csv_info = write_feature_csv(cap.rows, out / f"{stem}_features.csv")
    # The tensor's own totals, carried beside the file's, so "the CSV is the model input" is a
    # checkable claim rather than an assurance in a docstring.
    csv_info.update({"tensor_n_observed": cap.n_obs,
                     "tensor_observed_sum": round(cap.x_sum, 4)})
    ev = [dict(e) for e in state["events"]]
    summary = {
        "video": str(video), "phase": phase, "stem": stem,
        "params": {"stride": stride, "imgsz": imgsz, "conf": conf, "weights": str(weights),
                   "device": device, "win_s": win_s, "hop_s": hop_s, "feat_hz": feat_hz,
                   "warmup_s": warmup_s, "merge_frac": merge_frac, "alert_thr": alert_thr,
                   "max_frames": max_frames},
        # scored=False means every category is 'unscored' and the overlay drew no numbers. It is
        # recorded so a demo made before B1/B2 were fitted can never be presented as a scored one.
        "scored": scorer is not None, "note": note,
        "run": {k: v for k, v in rep.items() if k != "events"},
        "features": csv_info,
        "overlay": {"mp4": str(mp4), "frames_written": state["n"], "fps": state.get("fps_out"),
                    "jpgs": state["jpgs"], "bytes": mp4.stat().st_size if mp4.exists() else 0},
        "live": {"first_frame_with_student_id": state["first_id_f"],
                 "first_frame_with_score": state["first_score_f"],
                 "n_score_calls": cap.n_calls, "n_events": len(ev)},
        "events": ev,
        "categories": {c: sum(1 for e in ev if e.get("category") == c)
                       for c in sorted({str(e.get("category")) for e in ev})},
    }
    (out / f"{stem}_demo.json").write_text(json.dumps(summary, indent=1, default=str),
                                          encoding="utf-8")
    summary["json"] = str(out / f"{stem}_demo.json")
    return summary


if __name__ == "__main__":
    import sys

    # Synthetic clip + injected detector, exactly as orchestrator.py's self-test: this validates the
    # slice's plumbing (CSV<->tensor identity, absence preservation, warm-up gating, overlay writing)
    # with no GPU and no trained weights. A real-footage run is a separate argument, because on real
    # footage none of these invariants can be checked against a known answer.
    FPS, N, W, H, NSTU = 30.0, 600, 960, 540, 6
    OUT = Path("reports/demo35")
    real = sys.argv[1] if len(sys.argv) > 1 else None

    if real is None:
        clip = Path("reports/demo35_synth.mp4")
        clip.parent.mkdir(parents=True, exist_ok=True)
        vw = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        rng = np.random.default_rng(0)
        for f in range(N):
            vw.write((rng.random((H, W, 3)) * 40 + 30).astype(np.uint8))
        vw.release()
        seat_x = [90 + 140 * k for k in range(NSTU)]

        def fake_det(img, i):
            """Six seated students; student 2 leans for 4 s, student 4 DISAPPEARS for 3 s (the
            bent-double posture that must survive into the CSV as observed=0)."""
            out = []
            for k, x in enumerate(seat_x):
                if k == 4 and 330 <= i < 420:
                    continue
                x0 = x + (40.0 if (k == 2 and 300 <= i < 420) else 0.0)
                out.append({"xyxy_raw": [x0, 240.0, x0 + 80, 400.0], "tid": k + 1, "conf": 0.9})
            return out

        r = run_demo(clip, out_dir=OUT, phase="TEST", warmup_s=4.0, win_s=10.0, hop_s=5.0,
                     feat_hz=5.0, fps=FPS, detect_fn=fake_det, sample_jpgs=4,
                     note="synthetic clip + injected detector; SELF-TEST only")
    else:
        r = run_demo(real, out_dir=OUT, phase=(sys.argv[2] if len(sys.argv) > 2 else ""),
                     warmup_s=float(sys.argv[3]) if len(sys.argv) > 3 else 20.0,
                     max_frames=int(sys.argv[4]) if len(sys.argv) > 4 else 450,
                     note="real footage, untrained scorer")

    run, ft, ov, lv = r["run"], r["features"], r["overlay"], r["live"]
    print(json.dumps({k: v for k, v in r.items() if k not in ("events", "run")}, indent=1,
                     default=str))
    print(f"\nvideo {run['video_s']}s | frames {run['n_frames']} | seats {run['n_seats']} "
          f"| score calls {lv['n_score_calls']} | events {lv['n_events']}")

    # [1] the CSV holds the whole tensor, gaps included. n_rows == n_windows * T, and the observed
    # count equals mask.sum() -- so nothing was dropped and nothing was invented.
    T = int(round(r["params"]["win_s"] * r["params"]["feat_hz"]))
    print(f"[1] csv rows {ft['n_rows']} = {ft['n_windows']} windows x T={T} "
          f"| observed {ft['n_observed']} ({ft['observed_frac']:.3f}) | sids {ft['n_sids']} "
          f"| t_s span {ft['t_s_span']}")
    assert ft["n_rows"] == ft["n_windows"] * T, "CSV row count does not match windows x T"
    assert ft["n_rows"] > 0 and ft["n_sids"] > 0

    # [2] absence survives: unobserved rows exist, are zeroed, and were NOT interpolated.
    rows = list(csv.DictReader(Path(ft["csv"]).open(encoding="utf-8")))
    unobs = [q for q in rows if q["observed"] == "0"]
    nz = [q for q in unobs if any(float(q[k]) != 0.0 for k in FEATS)]
    print(f"[2] unobserved rows {len(unobs)}/{len(rows)} written with observed=0; "
          f"non-zero features among them {len(nz)} (interpolation would make this > 0)")
    assert not nz, "an unobserved cell carries features: absence was interpolated"

    # [3] the CSV IS the model input. The file is read back and its observed-feature total compared
    # against the total accumulated from the tensors the scorer was handed, so a units bug, a column
    # shuffle or a lost row cannot survive review by looking plausible.
    rows_obs = [q for q in rows if q["observed"] == "1"]
    s_csv = sum(float(q[k]) for q in rows_obs for k in FEATS)
    print(f"[3] csv re-read: observed rows {len(rows_obs)} vs tensor {ft['tensor_n_observed']} | "
          f"observed-feature sum csv {s_csv:.4f} vs tensor {ft['tensor_observed_sum']:.4f}")
    assert len(rows_obs) == ft["tensor_n_observed"] == ft["n_observed"]
    assert abs(s_csv - ft["tensor_observed_sum"]) < 1e-2, "CSV disagrees with the scorer's input"

    # [4] the live transient is real and visible in the artifacts.
    print(f"[4] first frame with a Student_ID {lv['first_frame_with_student_id']} "
          f"(warm-up {run['warmup_s_actual']}s) | first frame with a score "
          f"{lv['first_frame_with_score']} (first_score_s {run['first_score_s']}s) "
          f"| categories {r['categories']}")
    assert lv["first_frame_with_student_id"] is not None, "no frame ever carried a Student_ID"
    if real is None:
        assert lv["first_frame_with_score"] > lv["first_frame_with_student_id"], \
            "a score appeared before/with the first Student_ID: the startup transient is gone"
        assert r["categories"] == {"unscored": lv["n_events"]}, \
            f"untrained run emitted a real category: {r['categories']}"

    # [5] the overlay actually got written, one frame per ingested frame.
    print(f"[5] overlay {ov['frames_written']} frames at {ov['fps']} fps -> "
          f"{ov['bytes'] / 1e6:.2f} MB, {len(ov['jpgs'])} stills | draw "
          f"p50 {run['stage_latency_s'].get('draw', {}).get('p50')}s "
          f"p95 {run['stage_latency_s'].get('draw', {}).get('p95')}s")
    assert ov["frames_written"] == run["n_frames"], "overlay dropped frames"
    assert ov["bytes"] > 10_000 and ov["jpgs"], "overlay produced no video/stills"

    print("\ndemo.py self-test OK" if real is None else "\ndemo run complete")
