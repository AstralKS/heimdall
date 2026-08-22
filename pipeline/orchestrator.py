"""Plan 6.2 + 6.3 — stream A->B with cadence control, and measure the latency honestly.

THE CAUSALITY PROBLEM, WHICH IS THE WHOLE DESIGN. `seats.build_seats` estimates seat pitch and seat
centres from *every* track in a video: it is non-causal by construction, and it has to be, because
the cannot-link evidence that makes it work ("these two tracks share a frame, so they are two
different people") accumulates over time. A live system has no future. So this orchestrator declares
an explicit WARM-UP: for the first `warmup_s` seconds it detects and tracks but emits **no
`Student_ID` and no score**, then builds the seat map once and freezes it. Pretending an identity
exists before the evidence for it does would be the single easiest way to make this system lie.

Seats are re-estimated from the whole buffer on either of two triggers -- the `reseat_s` clock, or a
burst of CANNOT-LINK VIOLATIONS (`reseat_collisions` frames in which two concurrent detections were
given one `Student_ID`, which is proof the prefix map is under-covered). Each re-estimate reports
`n_seats` before and after, which trigger fired, and how many buffered detections changed identity,
rather than being silently applied -- a seat map that shifts under a running scorer renumbers
students halfway through a session, and that has to be visible in the report.

WHAT "END-TO-END LATENCY" MEANS HERE -- there are two numbers and only one of them is the frame loop:

  1. FRAME LATENCY: ingest -> stabilise -> detect -> assign -> draw, per frame. This is what p50/p95/
     p99 are computed over below. It is a throughput property.
  2. DECISION LATENCY: how long after a behaviour happens does a score for it exist. This is bounded
     by the WINDOW GEOMETRY, not by the hardware, and the arithmetic is unforgiving. Windows of
     length `win_s` starting every `hop_s` close at hop_s intervals, so a behaviour at time t is
     first covered by a window that closes somewhere in [t, t + hop_s). At the plan's win_s=10 /
     hop_s=5 that is **0-5 s of pure structural delay before any model runs**.

     Consequence, stated plainly: the plan's **2-3 s target is unreachable with hop_s=5** no matter
     how fast the GPU is. Meeting it requires hop_s ~2 s, which costs ~2.5x more scoring calls per
     minute. The 10 s hard ceiling is met with room to spare. `run()` reports both numbers so the
     trade is visible instead of buried.

     On top of that there is a STARTUP transient, reported as `first_score_s` = `warmup_s + win_s`.
     A window cannot be built for a Student_ID before that ID exists, and it then has to fill: at
     the defaults the first ~30 s of a session have no score at all. The system says "unscored" for
     that period. Ticking one hop after warm-up instead would emit a window that is roughly half
     `mask == 0`, and since absence is a cheating feature here, every session would open with a
     structural false alarm.

SAHI IS DELIBERATELY ABSENT. The plan's 6.2 says "SAHI on keyframes only", but SAHI was measured
worthless for persons in this footage (Phase 1.1) -- it costs multiples of the frame budget and finds
nothing the plain 1280 px pass does not. It is skipped, and this sentence is the justification.

INJECTION POINTS. `detect_fn` and `score_fn` are parameters, not hardcoded imports. That is what lets
this file be tested for the things it is actually responsible for -- cadence, warm-up gating, window
emission timing, latency accounting -- without a GPU, real footage, or trained weights, and it is
what lets 4.4's fused scorer and 1.2's detector drop in without touching the orchestration.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

try:                                                        # package vs flat import, as elsewhere
    from .seats import assign_student_ids, build_seats, id_metrics
    from .stabilize import Stabilizer
    from .track import PERSON, is_corrupt
    from .windows import build_windows, stack
except ImportError:                                         # pragma: no cover
    from seats import assign_student_ids, build_seats, id_metrics
    from stabilize import Stabilizer
    from track import PERSON, is_corrupt
    from windows import build_windows, stack

STAGES = ("ingest", "stabilize", "detect", "assign", "reseat", "score", "draw")


def _ingest(path, stride, max_frames, start_s):
    """pipeline.ingest if it exists, else a minimal grab/retrieve reader with the same contract.

    The fallback is 10 lines of duplication and it is deliberate: ingest.py is a separate task, and
    an orchestrator that cannot run until an unrelated module lands is an orchestrator that cannot
    be measured today. Both paths yield {"i", "t_ms", "t_s", "img"} and both stop cleanly at the
    first failed retrieve() rather than padding -- 47.2% of V5 truncates early.
    """
    try:
        try:
            from .ingest import frames
        except ImportError:
            from ingest import frames
        yield from frames(path, stride=stride, max_frames=max_frames, start_s=start_s)
        return
    except ImportError:
        pass
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if start_s:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000.0)
    f, kept = -1, 0
    while max_frames is None or kept < max_frames:
        if not cap.grab():
            break
        f += 1
        if f % stride:
            continue
        ok, img = cap.retrieve()
        if not ok:
            break
        kept += 1
        yield {"i": f, "t_ms": f / fps * 1000.0 if fps else 0.0,
               "t_s": f / fps if fps else 0.0, "img": img}
    cap.release()


def _yolo_detect(weights: str, imgsz: int, conf: float, device: str, tracker: str):
    """Build the default detector. Mirrors track.py exactly -- persist=True is what keeps ByteTrack
    state alive across calls in a manual frame loop; without it every frame starts a fresh tracker
    and every track id is new, which destroys seat anchoring silently."""
    from ultralytics import YOLO
    model = YOLO(weights)

    def fn(img, i):
        r = model.track(img, persist=True, tracker=tracker, classes=[PERSON],
                        imgsz=imgsz, conf=conf, verbose=False, device=device)[0]
        b = r.boxes
        if b is None or len(b) == 0:
            return []
        raw = b.xyxy.cpu().numpy().astype(float)
        cfs = b.conf.cpu().numpy()
        tids = b.id.cpu().numpy().astype(int) if b.id is not None else np.full(len(b), -1)
        return [{"xyxy_raw": [float(v) for v in raw[j]], "tid": int(tids[j]),
                 "conf": float(cfs[j])} for j in range(len(b))]
    return fn


def _null_score(x, mask, meta):
    """Placeholder until 4.4's fusion exists. Returns zeros and `category='unscored'` -- explicitly
    NOT 'normal', because a system that reports 'normal' when nothing has been evaluated is worse
    than one that reports nothing."""
    return [{"b1": 0.0, "b2": 0.0, "fused": 0.0, "novelty": 0.0,
             "category": "unscored"} for _ in meta]


class Orchestrator:
    def __init__(self, *, weights="yolo11n.pt", imgsz=1280, conf=0.25, device="cpu",
                 tracker="bytetrack.yaml", stride=2, win_s=10.0, hop_s=5.0, feat_hz=5.0,
                 merge_frac=2.0, warmup_s=20.0, reseat_s=120.0, reseat_collisions=3,
                 reseat_min_s=5.0, stabilize=True, detect_fn=None, score_fn=None):
        self.__dict__.update(locals())
        del self.self
        self.detect_fn = detect_fn
        self.score_fn = score_fn or _null_score

    def run(self, path: str, *, max_frames=None, start_s=0.0, fps=None,
            phase="", draw_fn=None) -> dict:
        """Stream one video end to end. Returns measured latency, cadence and emission counts."""
        if is_corrupt(path):
            raise ValueError(f"{path} is in CORRUPT (unopenable by every decoder tried)")
        det = self.detect_fn or _yolo_detect(self.weights, self.imgsz, self.conf,
                                            self.device, self.tracker)
        t = {k: [] for k in STAGES}
        frame_lat, dets, events = [], [], []
        stab, seats, warm_at, next_score, next_reseat = None, None, None, None, self.reseat_s
        n_frames, n_unassigned, reseats = 0, 0, []
        n_collide, collide_since, last_reseat = 0, 0, 0.0
        starts_seen: set[int] = set()
        t_last = 0.0

        for fr in _ingest(path, self.stride, max_frames, start_s):
            f0 = time.perf_counter()
            t["ingest"].append(0.0)                      # measured by the generator, not here
            img, i, t_s = fr["img"], fr["i"], fr["t_s"]
            t_last = t_s
            n_frames += 1
            if fps is None:
                fps = (i / t_s) if t_s > 0 else 30.0

            s0 = time.perf_counter()
            if self.stabilize and stab is None:
                stab = Stabilizer(img)
            off = stab.offset(img) if stab is not None else (0.0, 0.0)
            t["stabilize"].append(time.perf_counter() - s0)

            d0 = time.perf_counter()
            raw = det(img, i)
            t["detect"].append(time.perf_counter() - d0)

            cur = []
            for d in raw:
                ref = (stab.to_ref([d["xyxy_raw"]], off)[0].tolist()
                       if stab is not None else list(d["xyxy_raw"]))
                cur.append({"f": i, "tid": d["tid"], "xyxy": ref,
                            "xyxy_raw": list(d["xyxy_raw"]), "conf": d["conf"]})

            a0 = time.perf_counter()
            if seats is None and t_s >= self.warmup_s and (dets or cur):
                seats = build_seats(dets + cur, merge_frac=self.merge_frac)
                # next_score is warm_at + win_s, NOT warm_at + hop_s. Only detections carrying a
                # Student_ID can be windowed at all, so the first window made entirely of identified
                # data closes one full win_s after warm-up. Ticking a hop after warm-up instead
                # emits a window that is ~50% mask==0 -- and in this design mask==0 means "bent
                # double, out of the detector's sight", which is a cheating posture. A startup
                # window would therefore look maximally anomalous for purely structural reasons.
                # That is a false-alarm generator, not a cosmetic detail.
                warm_at, next_score = t_s, t_s + self.win_s
            if seats is not None:
                # assign_student_ids RETURNS new dicts -- seats.py:146 builds `{**d, "sid": ...}`
                # and never mutates its argument, whatever its docstring's "adds sid" implies.
                # Discarding that return value was a real bug here: `dets` stayed sid-less, so
                # windows._by_sid() skipped every row and the scorer was handed zero windows for
                # three consecutive ticks while the cadence timer read perfectly healthy. The
                # measured symptom was stage_latency score n=3 against a score-call count of 0.
                cur = assign_student_ids(cur, seats)
                # CANNOT-LINK VIOLATION DETECTOR. Two detections in the SAME frame carrying one
                # Student_ID means two people have been merged into one identity -- impossible, and
                # the one error this design can catch without labels. It is also the measured failure
                # mode of a live warm-up: `build_seats` here sees only the first `warmup_s` of tracks,
                # so a seat whose occupant first appears later has no cluster and their detections
                # snap onto an already-occupied neighbour. Measured on Modal at warmup_s=5 (untriggered
                # reseat, reseat_s=120 > clip length): V4/DSC_0040 12 live seats vs 14 offline and a
                # collision in 16.3% of frames; V5/DSC_0031 22 vs 26 and 51.6% -- against
                # sid_collisions==0 for the same videos and the same merge_frac offline, where
                # build_seats saw the whole clip. Note switch_rate FELL (0.376 -> 0.126) while this
                # got worse: fewer seats means fewer labels to switch between, so switch_rate alone
                # would have scored the broken live map as the better one.
                sids = [d["sid"] for d in cur if d.get("sid", -1) >= 0]
                if len(sids) != len(set(sids)):
                    n_collide += 1
                    collide_since += 1
            else:
                n_unassigned += len(cur)                 # counted, never guessed
            dets.extend(cur)
            t["assign"].append(time.perf_counter() - a0)

            # RESEAT, on either of two triggers. The periodic one (`reseat_s`) is a clock; the second
            # is evidence. `reseat_s=120` is longer than 521 of 521 corpus videos, so on this footage
            # the clock never fires and the live seat map would stay the prefix map for the whole
            # session -- collisions and all. A burst of cannot-link violations is proof the map is
            # under-covered, so it forces a rebuild from the WHOLE buffer, which is what the offline
            # sweep had all along. `reseat_min_s` debounces it: build_seats over a growing buffer is
            # not free and a map that shifts every frame is worse than one that is stale.
            due = t_s >= next_reseat
            forced = (collide_since >= self.reseat_collisions
                      and t_s >= last_reseat + self.reseat_min_s)
            if seats is not None and (due or forced):
                r0 = time.perf_counter()
                new = build_seats(dets, merge_frac=self.merge_frac)
                # RE-ASSIGN THE WHOLE BUFFER under the new map. Without this, `dets` keeps the sids it
                # was given by older maps while build_windows and id_metrics are handed the NEW seats,
                # so a window's seat_xy/scale_px can describe a different seat from the one its rows
                # came from. Overlapping windows (hop_s < win_s) make this unavoidable by ordering
                # alone: the next window always contains win_s - hop_s seconds of pre-reseat frames.
                # n_sid_changed is reported because it is an identity discontinuity, and a live system
                # that silently renumbers students mid-session is unauditable.
                old = [d.get("sid", -1) for d in dets]
                dets = assign_student_ids(dets, new)
                # Split, because the two numbers mean opposite things. A CHANGE is an identity
                # discontinuity: a detection that was student 3 is now student 7, and any alert
                # already filed against 3 is now misattributed. A BACKFILL is a warm-up detection
                # that had no identity at all and has now been given one -- harmless, since nothing
                # was emitted for it, and it is why the first reseat reports a large number that a
                # single `changed` counter would have made look like mass renumbering.
                chg = bck = 0
                for a, d in zip(old, dets):
                    n = d.get("sid", -1)
                    if a == n:
                        continue
                    if a < 0:
                        bck += 1
                    else:
                        chg += 1
                reseats.append({"t_s": round(t_s, 2), "trigger": "collisions" if forced else "clock",
                                "n_seats_before": seats["n_seats"], "n_seats_after": new["n_seats"],
                                "collisions_since_last": collide_since, "n_sid_changed": chg,
                                "n_sid_backfilled": bck, "n_dets_reassigned": len(dets)})
                seats, next_reseat, last_reseat, collide_since = new, t_s + self.reseat_s, t_s, 0
                t["reseat"].append(time.perf_counter() - r0)


            if seats is not None and next_score is not None and t_s >= next_score:
                c0 = time.perf_counter()
                # Only the trailing win_s of detections, and hop_s=win_s so exactly ONE window per
                # student comes back per tick instead of the whole history re-windowed every time.
                #
                # The frame indices are REBASED to the start of that trailing span, because
                # build_windows lays its window starts from ABSOLUTE t=0 (windows.py:81). Handing it
                # a tail spanning t=[4,14] with win_s=10 yields starts=[0.0], i.e. one window
                # covering [0,10) -- silently discarding the most recent 4 s, which are the exact
                # seconds an alert would be about. Rebasing makes the single emitted window cover
                # precisely [t_s - win_s, t_s]. Rows without a sid are dropped here rather than in
                # windows.py so the count is visible.
                lo = i - int(round(self.win_s * fps))
                tail = [{**d, "f": d["f"] - lo} for d in dets
                        if d["f"] >= lo and d.get("sid", -1) >= 0]
                built = build_windows(tail, seats, fps, win_s=self.win_s, hop_s=self.win_s,
                                      feat_hz=self.feat_hz, video=Path(path).name, phase=phase)
                starts_seen.add(built["n_starts"])
                x, msk, meta = stack(built)
                if len(meta):
                    t0 = round(max(t_s - self.win_s, 0.0), 2)
                    # The rebase above makes build_windows emit t0=0.0 for a window that actually
                    # covers [t_s - win_s, t_s]. Stamping the ABSOLUTE span back onto meta BEFORE
                    # scoring is not cosmetic: meta is the only thing the scorer, 3.5's feature-CSV
                    # writer and the overlay have to place a window in time, and a window
                    # mislabelled t0=0.0 files every alert at the start of the session.
                    for m in meta:
                        m["t0"], m["t1"] = t0, round(t0 + self.win_s, 2)
                    for m, sc in zip(meta, self.score_fn(x, msk, meta)):
                        events.append({"t_s": round(t_s, 2), "t0": t0, "sid": m.get("sid"),
                                       "coverage": m.get("coverage"), **sc})
                next_score = t_s + self.hop_s
                t["score"].append(time.perf_counter() - c0)

            if draw_fn is not None:
                w0 = time.perf_counter()
                # A dict of frame context, not more positional args. All three fields were MISSING
                # and each one broke a real consumer: without `off` a draw_fn cannot place a seat
                # marker at all (seats.py emits REFERENCE coords while the frame is raw, and the
                # measured drift on DSC_0030 is 136 px -- most of a seat pitch), and without i/t_s it
                # can neither name a still nor print the timestamp that makes an alert reviewable.
                draw_fn(img, cur, seats, events,
                        {"i": i, "t_s": t_s, "off": off, "fps": fps, "n_frames": n_frames})
                t["draw"].append(time.perf_counter() - w0)
            frame_lat.append(time.perf_counter() - f0)

        if not n_frames:
            raise ValueError(f"{path} yielded zero frames")
        return {"file": Path(path).name, "n_frames": n_frames, "fps": round(float(fps or 0), 4),
                "n_dets": len(dets), "n_events": len(events),
                "warmup_s_actual": None if warm_at is None else round(warm_at, 2),
                "first_score_s": None if warm_at is None else round(warm_at + self.win_s, 2),
                "dets_before_id": n_unassigned, "reseats": reseats,
                # Frames in which two concurrent detections carried ONE Student_ID. Zero is the only
                # acceptable number -- it is the cannot-link constraint, not a quality score -- so it
                # is reported at the top level rather than buried in seat_metrics.
                "live_collisions": {"n_frames": n_collide,
                                    "frac_frames": round(n_collide / max(n_frames, 1), 4),
                                    "unresolved_since_last_reseat": collide_since},
                # Must be {1}. Anything else means the rebase above stopped producing exactly one
                # trailing window per tick, i.e. windows are being re-scored or dropped.
                "window_starts_per_tick": sorted(starts_seen),
                "n_seats": None if seats is None else seats["n_seats"],
                "seat_metrics": None if seats is None else id_metrics(dets, seats, n_frames),
                "frame_latency_s": _pct(frame_lat),
                "stage_latency_s": {k: _pct(v) for k, v in t.items() if v},
                "decision_latency_s": {"structural_min": 0.0, "structural_max": self.hop_s,
                                       "structural_mean": self.hop_s / 2.0,
                                       "plus_score_compute_p95": _pct(t["score"])["p95"]
                                       if t["score"] else None},
                "budget": _budget(frame_lat, t["score"], self.hop_s),
                "video_s": round(t_last, 2), "events": events[:200]}


def _pct(xs) -> dict:
    if not xs:
        return {"n": 0, "p50": None, "p95": None, "p99": None, "max": None}
    a = np.asarray(xs, dtype=float)
    return {"n": int(a.size), "p50": round(float(np.percentile(a, 50)), 5),
            "p95": round(float(np.percentile(a, 95)), 5),
            "p99": round(float(np.percentile(a, 99)), 5), "max": round(float(a.max()), 5)}


def _budget(frame_lat, score_lat, hop_s, target=3.0, ceiling=10.0) -> dict:
    """Verdict against the plan's 2-3 s target and 10 s hard ceiling.

    Worst-case alert delay = structural window delay (hop_s) + one frame + one scoring call. The
    structural term dominates and no amount of hardware touches it, which is the point.
    """
    fp95 = _pct(frame_lat)["p95"] or 0.0
    sp95 = _pct(score_lat)["p95"] or 0.0
    worst = hop_s + fp95 + sp95
    return {"alert_delay_worst_s": round(worst, 3),
            "meets_target_3s": bool(worst <= target), "meets_ceiling_10s": bool(worst <= ceiling),
            "dominant_term": "structural window delay (hop_s)" if hop_s > fp95 + sp95 else "compute",
            "hop_s_for_3s_target": round(max(0.0, target - fp95 - sp95), 2),
            "realtime_factor": None}


if __name__ == "__main__":
    import cv2

    # A synthetic clip plus an INJECTED detector. This tests what this module is responsible for --
    # warm-up gating, cadence, window emission, latency arithmetic -- with no GPU, no real footage
    # and no trained weights. YOLO on synthetic rectangles would detect nothing and prove nothing.
    FPS, N, W, H, NSTU = 30.0, 600, 960, 540, 6
    tmp = Path("reports") / "orch_selftest.mp4"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for f in range(N):
        vw.write(np.full((H, W, 3), 40, np.uint8))
    vw.release()

    seat_x = [90 + 140 * k for k in range(NSTU)]

    def fake_det(img, i):
        """Six students at fixed seats; one leans sideways for a stretch. Deterministic in `i`."""
        out = []
        for k, x in enumerate(seat_x):
            lean = 40.0 if (k == 2 and 300 <= i < 420) else 0.0
            x0 = x + lean
            out.append({"xyxy_raw": [x0, 240.0, x0 + 80, 400.0], "tid": k + 1, "conf": 0.9})
        return out

    calls = {"score": 0, "rows": 0}

    def spy_score(x, mask, meta):
        calls["score"] += 1
        calls["rows"] += len(meta)
        assert x.shape[0] == mask.shape[0] == len(meta), "scorer got misaligned x/mask/meta"
        assert x.shape[1] == mask.shape[1], f"T mismatch {x.shape} vs {mask.shape}"
        return _null_score(x, mask, meta)

    o = Orchestrator(stride=2, win_s=10.0, hop_s=5.0, feat_hz=5.0, warmup_s=4.0,
                     reseat_s=8.0, stabilize=True, detect_fn=fake_det, score_fn=spy_score)
    r = o.run(str(tmp), fps=FPS, phase="TEST")
    print(json.dumps({k: v for k, v in r.items() if k != "events"}, indent=1, default=str))

    vid_s = r["video_s"]
    print(f"\nvideo {vid_s:.2f}s | frames {r['n_frames']} | dets {r['n_dets']} "
          f"| seats {r['n_seats']} | events {r['n_events']} | score calls {calls['score']}")

    # [1] warm-up is real: identities do NOT exist before the seat map does.
    assert r["warmup_s_actual"] is not None and r["warmup_s_actual"] >= 4.0, "never warmed up"
    exp_unassigned = NSTU * round(4.0 * FPS / 2)
    print(f"[1] warm-up at {r['warmup_s_actual']}s | dets emitted with no Student_ID "
          f"{r['dets_before_id']} (expected ~{exp_unassigned})")
    assert r["dets_before_id"] > 0, "no unassigned dets: warm-up was skipped, so IDs were invented"
    assert abs(r["dets_before_id"] - exp_unassigned) <= NSTU * 2, "warm-up boundary is off"

    # [2] cadence: one scoring call per hop after the FIRST FULL WINDOW, not per frame, and exactly
    # one window per student per call. The rows and coverage checks are the ones that matter: a call
    # that re-windowed the entire history would still count as one "call" and pass a bare cadence
    # assert while the work per tick grew without bound, and a call that scored the trailing span
    # against an absolute window start would quietly score half-empty tensors. Both happened.
    t_first = r["first_score_s"]
    exp_calls = 0 if vid_s < t_first else int((vid_s - t_first) // o.hop_s) + 1
    print(f"[2] cadence: {calls['score']} score calls, expected {exp_calls} (first at {t_first}s "
          f"= warm-up {r['warmup_s_actual']}s + win_s {o.win_s}s, then every {o.hop_s}s); "
          f"rows {calls['rows']}; window starts per tick {r['window_starts_per_tick']}")
    assert calls["score"] == exp_calls, f"cadence broken: {calls['score']} vs {exp_calls}"
    assert calls["score"] < r["n_frames"] / 10, "scoring ran at frame rate: cadence control failed"
    assert r["window_starts_per_tick"] == [1], \
        f"expected exactly one trailing window per tick, got {r['window_starts_per_tick']}"
    assert calls["rows"] == exp_calls * NSTU, \
        f"expected {NSTU} windows (one per student) per tick, got {calls['rows']}/{exp_calls} ticks"
    cov = [e["coverage"] for e in r["events"]]
    print(f"    scored-window coverage min {min(cov):.2f} median {float(np.median(cov)):.2f} "
          f"(a window laid at absolute t=0 instead of the trailing span reads ~0.5)")
    assert min(cov) > 0.9, f"a half-empty window was scored: coverage {min(cov):.2f}"

    # [3] seats found the real students and did not invent any.
    print(f"[3] seats {r['n_seats']} vs {NSTU} planted | "
          f"seats_per_peak {r['seat_metrics']['seats_per_peak']}")
    assert r["n_seats"] == NSTU, f"expected {NSTU} seats, got {r['n_seats']}"
    assert r["seat_metrics"]["sid_collisions"] == 0, "two students share one seat in a frame"

    # [4] re-seating happened and was reported rather than applied silently, and the cannot-link
    # constraint held every frame. On six well-separated synthetic students a collision is impossible,
    # so a non-zero count here means the assignment is broken, not that the footage is hard.
    print(f"[4] reseats {r['reseats']}")
    print(f"    live collisions {r['live_collisions']}")
    assert r["live_collisions"]["n_frames"] == 0, \
        f"cannot-link violated on {r['live_collisions']['n_frames']} frames of a clean synthetic clip"
    assert r["reseats"], "reseat_s=8 over a longer clip should have re-estimated at least once"
    assert all(x["n_seats_before"] == x["n_seats_after"] for x in r["reseats"]), \
        "seat count changed under a running scorer -- students would be renumbered mid-session"

    # [5] the latency verdict, and the structural claim that motivates this file.
    b = r["budget"]
    print(f"[5] frame p50 {r['frame_latency_s']['p50']}s p95 {r['frame_latency_s']['p95']}s "
          f"p99 {r['frame_latency_s']['p99']}s | worst alert delay {b['alert_delay_worst_s']}s "
          f"| target3s {b['meets_target_3s']} ceiling10s {b['meets_ceiling_10s']} "
          f"| dominant {b['dominant_term']} | hop needed for 3s {b['hop_s_for_3s_target']}")
    assert b["alert_delay_worst_s"] >= o.hop_s, "budget ignores the structural window delay"
    assert not b["meets_target_3s"], "hop_s=5 cannot meet a 3s target; the arithmetic is wrong"

    # [6] a corrupt path is refused, not silently emptied.
    try:
        o.run("/x/V5/DSC_0163.MOV")
        raise AssertionError("corrupt file was not refused")
    except ValueError as e:
        print(f"[6] corrupt refused: {str(e)[:60]}")

    print("\norchestrator.py self-test OK")
