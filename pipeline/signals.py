"""Pass A -- one perception sweep per clip -> a per-student SIGNAL TIMELINE.

Everything else in this repo reasons about a single frame or a single 10 s window. This module is
the temporal spine: it turns a video into one row per (Student_ID, time) carrying head, torso,
hand, box and neighbour geometry, so a rule can ask "did this student hold a turn toward his
neighbour for four seconds" instead of "is this frame odd".

It is deliberately the ONLY expensive stage. Pose+track measures 0.21-0.28 s/frame at imgsz=1280 on
this ARM64 CPU, so a 5 Hz sweep of the five test clips is ~18 minutes and must never be repeated to
try a different threshold. Everything downstream reads signals.jsonl and runs in seconds. See
BEHAVIOUR_CONTRACT.md for the frozen row schema.

THREE THINGS MEASURED ON THIS FOOTAGE THAT THE ROW SCHEMA IS BUILT AROUND.

1. No absolute head threshold is usable here, so none is emitted as a verdict. `head_dir` labels
   91-97% of observations LEFT or RIGHT on these clips and |yaw| medians 1.27-1.60 against
   pose_overlay.SCORE_CLIP = 1.60 -- the score is saturated for the MEDIAN student. The cameras are
   corner-mounted while candidates face a monitor, so a profile view is the resting state. This
   module therefore emits `yaw`/`down` as raw per-observation scores and leaves every comparison to
   baseline.py, which normalises each student against their own history. Rules see MAD units.

2. Only some joints can carry a rule (tools/td_probe.py, reports/td_probe/td_probe.json).
   frac(conf > 0.5) across clips: shoulders 0.88-1.00, hips 0.68-0.97, nearer wrist 0.60-0.94, far
   wrist 0.47-0.94, nose 0.33-0.94, and ears strongly asymmetric in profile (clip 03: l_ear 0.94 /
   r_ear 0.04). So torso geometry is built on shoulders and hips, wrists always ship a visibility
   flag, and a wrist-confidence collapse while the torso stays confident is reported rather than
   hidden -- that is the "both hands out of view" posture, not a failure.

3. Reading a clip sequentially from frame 0 returns GARBAGE on 2 of the 6 clips. Measured leading
   frames with std < 40 against a healthy 74-85: clip 05 gives 22, clip 03 gives 7. A single
   cap.set(CAP_PROP_POS_FRAMES, 0) before the first read fixes both to 0/26. Those frames land
   exactly where the seat map is built, so `scan` always seeks first and records what it found in
   `meta["leading_bad_frames"]`.

CAUSALITY, STATED PLAINLY. `seats.build_seats` is non-causal -- it clusters track anchors over the
whole clip -- so the seat map here is an OFFLINE product, which is correct for analysing a recorded
clip and is what orchestrator.py's explicit warm-up exists to replace in a live deployment. The
BASELINE (baseline.py) is causal, and `meta["warmup_s"]` is the boundary before which no rule may
fire. Absence is carried as a MISSING ROW, never an interpolated one, for windows.py's reason: a
student bent fully double is missed by the detector, and that is itself a posture.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

try:
    from .pose_overlay import (DX_EYE, DX_SHO, EAR_CONF, KP_CONF, L_EAR, L_SHO, NOSE, R_EAR, R_SHO,
                               W_EAR, W_EYE, W_SHO, head_box, head_dir)
    from .seats import assign_student_ids, build_seats, id_metrics
    from .stabilize import Stabilizer
except ImportError:                      # so `python pipeline/signals.py` works too
    from pose_overlay import (DX_EYE, DX_SHO, EAR_CONF, KP_CONF, L_EAR, L_SHO, NOSE, R_EAR, R_SHO,
                              W_EAR, W_EYE, W_SHO, head_box, head_dir)
    from seats import assign_student_ids, build_seats, id_metrics
    from stabilize import Stabilizer

PERSON = 0
L_HIP, R_HIP = 11, 12                    # COCO-17, verified for this project alongside NOSE..R_SHO
WRI_L, WRI_R = 9, 10
WRIST_VIS = 0.5                          # `hands_vis` counts wrists above this. Same gate as
                                         # KP_CONF: a wrist below it is not a usable feature input.
SIG_HZ = 5.0                             # 5 Hz resolves a 1 s gesture in 5 samples and still lets
                                         # the slowest clip (8 fps) contribute 4 Hz honestly.
MAX_GAP_SAMPLES = 2                      # speed across a longer gap is a guess, so it is null
MIN_GAP_SAMPLES = 0.5                    # ...and BELOW this it is not motion at all: two rows for
                                         # one (sid, frame) means two boxes took the same id, so dt
                                         # is 0 and any velocity is a division artefact. Measured:
                                         # c01_phone has 2 such collisions (sid 2, frames 1755/1765)
                                         # and they produced speed = 402726 pitch/s -> |z| = 6.7e6,
                                         # which would have made every MAD-unit speed threshold
                                         # meaningless. See sid_frame_collisions in meta.
BAD_STD = 40.0                           # a decoded frame flatter than this is the decoder bug in
                                         # measurement 3, not a dark room (healthy frames: 74-85)


# --------------------------------------------------------------------------------------- geometry

def yaw_raw(cues: dict) -> float | None:
    """head_dir's weighted yaw WITHOUT pose_overlay's SCORE_CLIP = 1.6 saturation.

    Measured on the hero clip: |yaw| has p5/p50/p95 of 1.600/1.600/1.600 -- the clipped score is a
    two-valued flag for the median student, because these cameras are corner-mounted and a profile
    view is the resting state. A baseline needs gradation to measure a deviation against, and a
    saturated signal has none, so the unclipped sum is what the rules read. The clipped `yaw` is
    still emitted because it is what the existing overlay and HeadTracker use, and the two must not
    silently diverge.

    Same weights and denominators as head_dir, imported rather than restated so they cannot drift.
    """
    terms = []
    if "sho" in cues:
        terms.append((W_SHO, cues["sho"] / DX_SHO))
    if "eye" in cues:
        terms.append((W_EYE, cues["eye"] / DX_EYE))
    if "ear" in cues:
        terms.append((W_EAR, cues["ear"]))       # already divided by DEAR inside head_dir
    if not terms:
        return None
    return float(sum(w * v for w, v in terms) / sum(w for w, _ in terms))


def body_signals(xyxy, kp, sc) -> dict:
    """Scale-free body geometry for ONE detection. No seat, no neighbours, no time -- which is why
    it is unit-testable against hand-built keypoints, and why the self-test's assertions live here.

    Every length is divided by something belonging to the SAME observation (its own box height, its
    own shoulder width), so the whole dict is invariant to where the student sits and how big they
    appear. That is windows.py's leakage guard applied to pose: seat position IS identity in this
    design, so a feature that scales with seat distance would hand identity to the rule engine.

    A value is None when its inputs were not confident enough. None means "not measured" and must
    never be read as zero -- a zeroed wrist offset is a wrist resting at the sternum.
    """
    kp, sc = np.asarray(kp, np.float32), np.asarray(sc, np.float32)
    ok = (sc > KP_CONF) & (kp[:, 0] > 0) & (kp[:, 1] > 0)      # (0,0) is "absent", never a landmark
    x1, y1, x2, y2 = (float(q) for q in xyxy)
    box_h = max(y2 - y1, 1e-6)
    out: dict = {"sho_w": None, "sho_dx": None, "sho_tilt": None, "torso_len": None,
                 "sho_hip_dx": None, "hands_vis": 0, "head_src": None}
    for s in ("wl", "wr"):
        out |= {f"{s}_vis": 0.0, f"{s}_dx": None, f"{s}_dy": None,
                f"{s}_head": None, f"{s}_hip": None}

    hb, head_px, src = head_box(xyxy, kp, sc)
    head_c = np.array([(hb[0] + hb[2]) / 2.0, (hb[1] + hb[3]) / 2.0], np.float32)
    out["head_src"] = src                # "kp" or "geom": "geom" means no confident head landmark

    sho_mid = sho_w_px = None
    if ok[L_SHO] and ok[R_SHO]:
        v = kp[R_SHO] - kp[L_SHO]        # person's right shoulder minus their left
        sho_w_px = float(np.hypot(*v))
        if sho_w_px > 4.0:               # below this the two joints are the same blob
            sho_mid = (kp[L_SHO] + kp[R_SHO]) / 2.0
            out["sho_w"] = sho_w_px / box_h
            # SIGNED, unlike sho_w. Facing the lens the person's right shoulder is at viewer-LEFT
            # so sho_dx < 0; rotating toward the camera's other side swings it positive and it
            # crosses zero at true profile. Magnitude alone cannot tell those two rotations apart,
            # and TORSO_ROTATION needs the direction to agree with the head cue.
            out["sho_dx"] = float(v[0]) / box_h
            t = math.degrees(math.atan2(float(v[1]), float(v[0])))
            # fold to (-90, 90]: this is the angle of a LINE, so +170 deg and -10 deg are one tilt.
            # Without folding, a shoulder pair whose left/right order flips mid-clip produces a
            # 180 deg step that every velocity rule would read as an explosive movement.
            t = t - 180.0 if t > 90.0 else (t + 180.0 if t <= -90.0 else t)
            out["sho_tilt"] = t

    hip_mid = None
    if ok[L_HIP] and ok[R_HIP]:
        hip_mid = (kp[L_HIP] + kp[R_HIP]) / 2.0
    if sho_mid is not None and hip_mid is not None:
        out["torso_len"] = float(np.hypot(*(sho_mid - hip_mid))) / box_h
        out["sho_hip_dx"] = float(sho_mid[0] - hip_mid[0]) / box_h   # twist/lean of the upper body

    for side, j in (("wl", WRI_L), ("wr", WRI_R)):
        out[f"{side}_vis"] = float(sc[j])
        if not ok[j]:
            continue                     # leave the offsets None: not measured, not zero
        if sho_mid is not None:
            out[f"{side}_dx"] = float(kp[j][0] - sho_mid[0]) / box_h
            out[f"{side}_dy"] = float(kp[j][1] - sho_mid[1]) / box_h    # + is BELOW the shoulders
        if sho_w_px and sho_w_px > 4.0:
            # in shoulder-widths, not box heights: "hand at the head" is a fact about the head's
            # own scale, and a student leaning forward shortens the box without moving their ear.
            out[f"{side}_head"] = float(np.hypot(*(kp[j] - head_c))) / sho_w_px
        if hip_mid is not None:
            out[f"{side}_hip"] = float(kp[j][1] - hip_mid[1]) / box_h   # + is below the hip line
    # int() on EACH term: numpy bools add logically (True + True is True), so the obvious
    # int(a > t) + int(b > t) spelling is the only one that counts two hands as two.
    out["hands_vis"] = int(sc[WRI_L] > WRIST_VIS) + int(sc[WRI_R] > WRIST_VIS)
    return out | {"_head_c": head_c, "_head_px": float(head_px), "_sho_w_px": sho_w_px}


# ------------------------------------------------------------------------------------------ ingest

def leading_bad_frames(path: str, n: int = 26, std_t: float = BAD_STD) -> int:
    """How many of the first `n` sequentially-decoded frames are the measurement-3 garbage.

    Recorded in meta rather than merely worked around, because "this clip needed the seek fix" is a
    property of the footage a later reader will want to know, and because a silent workaround is
    indistinguishable from a bug that stopped reproducing.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return -1
    bad = 0
    for _ in range(n):
        ok, fr = cap.read()
        if not ok:
            break
        if float(np.asarray(fr).std()) < std_t:
            bad += 1
    cap.release()
    return bad


def scan(path: str, sig_hz: float = SIG_HZ, weights: str = "yolo11n-pose.pt", imgsz: int = 1280,
         conf: float = 0.25, stabilize: bool = True, device: str = "cpu",
         tracker: str = "bytetrack.yaml", max_s: float | None = None, merge_frac: float = 0.5,
         warmup_cap_s: float = 20.0, progress: int = 0) -> tuple[list[dict], dict]:
    """One pose+track sweep -> (rows, meta) per BEHAVIOUR_CONTRACT.md sections 1 and 2."""
    path = str(path)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        # An empty result reads as "nobody was detected" downstream, which is a worse failure than
        # a crash, so every no-data path raises. track.py:58 makes the same choice.
        raise ValueError(f"cannot open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0:
        raise ValueError(f"{path}: fps reported as {fps}, cannot place samples on a time grid")
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    size = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
    stride = max(1, int(round(fps / float(sig_hz))))
    f_limit = n_frames if max_s is None else min(n_frames, int(round(max_s * fps)))

    from ultralytics import YOLO           # ~2 s import, keep it off the module import path
    model = YOLO(weights)

    # MEASUREMENT 3. Seek to 0 before the first read. On clips 03 and 05 the first 7 and 22
    # sequentially-decoded frames are near-uniform mush (std 7.8 vs a healthy 74) and they land in
    # exactly the seconds the seat map is built from.
    bad_lead = leading_bad_frames(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    stab: Stabilizer | None = None
    raw: list[dict] = []                   # one entry per detection, pre-sid
    frame_counts: list[list[float]] = []
    lat: list[float] = []
    f, kept = -1, 0
    while f + 1 < f_limit:
        if not cap.grab():
            break
        f += 1
        if f % stride:
            continue                       # grab() without retrieve(): decoding thrown-away frames
        ok, frame = cap.retrieve()         # is the main avoidable cost of this loop
        if not ok:
            break
        if stabilize and stab is None:
            stab = Stabilizer(frame)       # first KEPT frame defines the reference frame
        off = stab.offset(frame) if stab is not None else (0.0, 0.0)
        t0 = time.perf_counter()
        # persist=True is what keeps tracker state alive across calls in a manual frame loop;
        # without it every frame starts a fresh tracker and every tid is new (track.py:90).
        r = model.track(frame, persist=True, tracker=tracker, classes=[PERSON], imgsz=imgsz,
                        conf=conf, verbose=False, device=device)[0]
        lat.append(time.perf_counter() - t0)
        kept += 1
        t = f / fps
        b = r.boxes
        nb = 0 if b is None else len(b)
        frame_counts.append([round(t, 3), int(nb)])
        if progress and kept % progress == 0:
            print(f"    f{f}/{f_limit} t={t:6.1f}s dets={nb} "
                  f"({np.median(lat):.2f}s/frame)", flush=True)
        if not nb:
            continue
        xy = b.xyxy.cpu().numpy().astype(float)
        cf = b.conf.cpu().numpy()
        tids = b.id.cpu().numpy().astype(int) if b.id is not None else np.full(nb, -1)
        ref = stab.to_ref(xy, off) if stab is not None else xy
        kps = np.zeros((nb, 17, 2), np.float32)
        kcs = np.zeros((nb, 17), np.float32)
        if r.keypoints is not None and r.keypoints.xy is not None:
            k = r.keypoints.xy.cpu().numpy()
            kps[:len(k)] = k
            if r.keypoints.conf is not None:
                kcs[:len(k)] = r.keypoints.conf.cpu().numpy()
        for i in range(nb):
            raw.append({"f": f, "t": t, "tid": int(tids[i]), "conf": float(cf[i]),
                        "xyxy": [float(v) for v in ref[i]],
                        "xyxy_raw": [float(v) for v in xy[i]],
                        "kp": kps[i], "kp_conf": kcs[i]})
    cap.release()
    if kept == 0:
        raise ValueError(f"{path} opened but yielded zero frames")
    if not raw:
        raise ValueError(f"{path}: {kept} frames scanned, zero person detections -- refusing to "
                         f"emit an empty timeline that would read as 'nobody did anything'")

    # ---- seat map (offline, see module docstring) and Student_ID
    dets = [{"f": d["f"], "tid": d["tid"], "conf": d["conf"],
             "xyxy": d["xyxy"], "xyxy_raw": d["xyxy_raw"]} for d in raw]
    seats = build_seats(dets, merge_frac=merge_frac)
    tagged = assign_student_ids(dets, seats)
    for d, g in zip(raw, tagged):
        d["sid"] = int(g["sid"])
    seats_arr = np.array(seats["seats"], float).reshape(-1, 2)
    pitch = float(seats["seat_pitch_px"]) or float(np.median([d["xyxy"][3] - d["xyxy"][1]
                                                             for d in raw])) or 1.0

    # ---- per-observation rows
    rows: list[dict] = []
    for d in raw:
        sid = d["sid"]
        x1, y1, x2, y2 = d["xyxy_raw"]
        rx1, ry1, rx2, ry2 = d["xyxy"]
        bs = body_signals(d["xyxy_raw"], d["kp"], d["kp_conf"])
        hd = head_dir(d["kp"], d["kp_conf"])
        seat = seats_arr[sid] if 0 <= sid < len(seats_arr) else np.array([(rx1 + rx2) / 2,
                                                                         (ry1 + ry2) / 2])
        box_h = max(y2 - y1, 1e-6)
        rows.append({
            "t": d["t"], "f": d["f"], "sid": sid, "tid": d["tid"],
            "yaw": hd["yaw"], "down": hd["down"], "dir": hd["dir"], "n_cues": hd["n_cues"],
            # yaw_raw is what the RULES read; yaw is what the overlay draws. See yaw_raw().
            "yaw_raw": yaw_raw(hd["cues"]),
            "cue_sho": hd["cues"].get("sho"), "cue_eye": hd["cues"].get("eye"),
            "cue_ear": hd["cues"].get("ear"), "cue_up": hd["cues"].get("up"),
            "ear_l": float(d["kp_conf"][L_EAR]), "ear_r": float(d["kp_conf"][R_EAR]),
            "sho_w": bs["sho_w"], "sho_dx": bs["sho_dx"], "sho_tilt": bs["sho_tilt"],
            "torso_len": bs["torso_len"], "sho_hip_dx": bs["sho_hip_dx"],
            "h_rel": box_h / pitch, "aspect": (x2 - x1) / box_h,
            "dx": ((rx1 + rx2) / 2.0 - float(seat[0])) / pitch,
            "dy": ((ry1 + ry2) / 2.0 - float(seat[1])) / pitch,
            "speed": None,                                  # filled below, needs the previous row
            "wl_vis": bs["wl_vis"], "wr_vis": bs["wr_vis"],
            "wl_dx": bs["wl_dx"], "wl_dy": bs["wl_dy"], "wr_dx": bs["wr_dx"], "wr_dy": bs["wr_dy"],
            "wl_head": bs["wl_head"], "wr_head": bs["wr_head"],
            "wl_hip": bs["wl_hip"], "wr_hip": bs["wr_hip"], "hands_vis": bs["hands_vis"],
            "nn_d": None, "nn_sid": -1, "nn_side": 0, "toward_nn": None,
            "conf": d["conf"], "head_src": bs["head_src"],
            "box_h_px": box_h, "cx_px": (x1 + x2) / 2.0, "cy_px": (y1 + y2) / 2.0,
            "xyxy_raw": [round(float(v), 1) for v in d["xyxy_raw"]],
            "_head_c": bs["_head_c"], "_ref_c": np.array([(rx1 + rx2) / 2.0, (ry1 + ry2) / 2.0]),
        })

    # ---- neighbours, measured WITHIN a frame (the only place two people are simultaneous)
    by_f: dict[int, list[int]] = {}
    for i, r_ in enumerate(rows):
        by_f.setdefault(r_["f"], []).append(i)
    for idxs in by_f.values():
        if len(idxs) < 2:
            continue                       # alone in frame: nn_d stays None, which is not "far"
        pts = np.array([rows[i]["_head_c"] for i in idxs], float)
        dd = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
        np.fill_diagonal(dd, np.inf)
        for k, i in enumerate(idxs):
            j = int(np.argmin(dd[k]))
            r_, o = rows[i], rows[idxs[j]]
            r_["nn_d"] = float(dd[k][j]) / pitch
            r_["nn_sid"] = o["sid"]
            r_["nn_side"] = int(np.sign(o["_head_c"][0] - r_["_head_c"][0]))
            a, bq = r_["sid"], o["sid"]
            if 0 <= a < len(seats_arr) and 0 <= bq < len(seats_arr) and a != bq:
                u = seats_arr[bq] - seats_arr[a]
                nu = float(np.linalg.norm(u))
                if nu > 1e-6:
                    # displacement from MY OWN SEAT projected at the neighbour's SEAT, not at their
                    # current position: seats are fixed, so this cannot be inflated by the
                    # neighbour also moving. + means leaning at them.
                    r_["toward_nn"] = float((r_["_ref_c"] - seats_arr[a]) @ (u / nu)) / pitch

    # ---- speed, per student, across OBSERVED samples only
    per_sid: dict[int, list[int]] = {}
    for i, r_ in enumerate(rows):
        per_sid.setdefault(r_["sid"], []).append(i)
    dt_s = stride / fps
    for idxs in per_sid.values():
        idxs.sort(key=lambda i: rows[i]["t"])
        for a, b_ in zip(idxs, idxs[1:]):
            dt = rows[b_]["t"] - rows[a]["t"]
            gap = dt / dt_s
            if MIN_GAP_SAMPLES <= gap <= MAX_GAP_SAMPLES + 1e-6:
                rows[b_]["speed"] = float(np.linalg.norm(rows[b_]["_ref_c"] - rows[a]["_ref_c"])
                                          / pitch / dt)
            # else: leave None. A jump across a 3 s dropout is not a measured velocity, and a jump
            # across dt = 0 (two boxes, one sid) is not a velocity at all -- the old
            # `max(dt, 1e-6)` guard turned that zero into a division by a microsecond instead.

    # ---- per-track diagnostics: correlate.py's staff heuristic reads these
    tracks: dict[str, dict] = {}
    by_tid: dict[int, list[int]] = {}
    for i, r_ in enumerate(rows):
        if r_["tid"] >= 0:
            by_tid.setdefault(r_["tid"], []).append(i)
    for tid, idxs in sorted(by_tid.items()):
        c = np.array([rows[i]["_ref_c"] for i in idxs], float)
        anchor = np.median(c, axis=0)
        dist = np.linalg.norm(c - anchor, axis=1)
        near = [int(np.argmin(np.linalg.norm(seats_arr - p, axis=1))) for p in c] \
            if len(seats_arr) else []
        tracks[str(tid)] = {
            "n_obs": len(idxs),
            "seat": int(seats["track_to_seat"].get(tid, -1)),
            # 2 x p95 radius, in seat pitches: an invigilator walking the aisle spans several,
            # a seated candidate spans well under one.
            "span_pitch": round(float(2 * np.percentile(dist, 95) / pitch), 3),
            "n_seats_visited": len(set(near)),
            "h_rel_median": round(float(np.median([rows[i]["h_rel"] for i in idxs])), 3),
            "t0": round(float(rows[idxs[0]]["t"]), 2), "t1": round(float(rows[idxs[-1]]["t"]), 2),
        }

    rows.sort(key=lambda r_: (r_["t"], r_["sid"]))
    for r_ in rows:
        r_.pop("_head_c", None)
        r_.pop("_ref_c", None)

    duration_s = n_frames / fps
    sid_t: dict[int, list[float]] = {}
    for r_ in rows:
        sid_t.setdefault(r_["sid"], []).append(r_["t"])
    # Two rows for one (sid, frame) means two boxes were assigned the same Student_ID in a single
    # frame. That directly contradicts the persistent-identity requirement, so it is COUNTED here
    # rather than silently deduplicated -- pass B calls dedupe_sid_frame() and reports the number.
    slots: dict[tuple[int, int], int] = {}
    for r_ in rows:
        k_ = (int(r_["sid"]), int(r_["f"]))
        slots[k_] = slots.get(k_, 0) + 1
    n_collide = sum(v - 1 for v in slots.values() if v > 1)
    meta = {
        "file": Path(path).name, "path": path, "size": size, "fps": round(fps, 3),
        "n_frames": n_frames, "duration_s": round(duration_s, 2),
        "sig_hz": float(sig_hz), "stride": stride,
        "achieved_hz": round(fps / stride, 3), "n_scanned": kept,
        "seats": [[round(v, 2) for v in s] for s in seats["seats"]],
        "n_seats": seats["n_seats"], "seat_pitch_px": round(pitch, 2),
        "peak_concurrent": seats["peak_concurrent"], "n_tracks": seats["n_tracks"],
        "id_metrics": {k: (round(v, 4) if isinstance(v, float) else v)
                       for k, v in id_metrics(dets, seats, kept).items()},
        "frame_counts": frame_counts,
        "sid_first_t": {str(k): round(min(v), 2) for k, v in sorted(sid_t.items())},
        "sid_last_t": {str(k): round(max(v), 2) for k, v in sorted(sid_t.items())},
        "sid_n_obs": {str(k): len(v) for k, v in sorted(sid_t.items())},
        # min(20 s, 25% of the clip): the 88 s hero clip cannot afford a flat 20 s, and
        # reports/demo35_scored's empty opening seconds are the documented cost of getting this
        # arithmetic wrong (orchestrator.py: first_score_s = warmup_s + win_s).
        "warmup_s": round(min(warmup_cap_s, 0.25 * duration_s), 2),
        "tracks": tracks,
        "latency_s": {"median": round(float(np.median(lat)), 3),
                      "p95": round(float(np.percentile(lat, 95)), 3)},
        "weights": weights, "imgsz": imgsz, "conf": conf, "stabilize": bool(stabilize),
        "tracker": tracker, "max_s": max_s,
        "seek_fix_applied": True, "leading_bad_frames": bad_lead,
        "sid_frame_collisions": n_collide,
        "n_rows": len(rows), "generated_by": "pipeline/signals.py",
    }
    return rows, meta


# ------------------------------------------------------------------------------------------- io

_R4 = ("yaw", "yaw_raw", "cue_sho", "cue_eye", "cue_ear", "cue_up", "down", "sho_w", "sho_dx",
       "sho_tilt", "torso_len", "sho_hip_dx", "h_rel", "aspect",
       "dx", "dy", "speed", "wl_vis", "wr_vis", "wl_dx", "wl_dy", "wr_dx", "wr_dy", "wl_head",
       "wr_head", "wl_hip", "wr_hip", "nn_d", "toward_nn", "conf", "ear_l", "ear_r",
       "box_h_px", "cx_px", "cy_px")


def _clean(r: dict) -> dict:
    o = dict(r)
    o["t"] = round(float(r["t"]), 3)
    for k in _R4:
        v = o.get(k)
        o[k] = None if v is None else round(float(v), 4)
    return o


def write_signals(rows: list[dict], meta: dict, out_dir: str) -> tuple[str, str]:
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    jl, mp = d / "signals.jsonl", d / "signals_meta.json"
    with jl.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(_clean(r), ensure_ascii=True) + "\n")
    mp.write_text(json.dumps(meta, indent=1, ensure_ascii=True), encoding="utf-8")
    return str(jl), str(mp)


def read_signals(out_dir: str) -> tuple[list[dict], dict]:
    d = Path(out_dir)
    rows = [json.loads(ln) for ln in (d / "signals.jsonl").read_text(
        encoding="utf-8").splitlines() if ln.strip()]
    meta = json.loads((d / "signals_meta.json").read_text(encoding="utf-8"))
    return rows, meta


def dedupe_sid_frame(rows: list[dict]) -> tuple[list[dict], int]:
    """Collapse (sid, frame) collisions, keeping the higher-confidence row. -> (rows, n_dropped)

    Two boxes holding one Student_ID in a single frame is a detector/tracker defect, not a posture,
    and it corrupts anything computed across consecutive samples: on c01_phone the two collisions at
    frames 1755/1765 gave dt = 0 and speed = 402726 pitch/s (|z| = 6.7e6). scan() now nulls speed
    across a sub-sample gap, but the cached pass A output predates that, and a duplicate row would
    still double-weight that student in every baseline window. Keeping the higher-confidence row is
    the same tie-break the overlay's duplicate suppression uses.

    This is a separate function, and returns its drop count, because pass B must be able to REPORT
    the defect. A silent dedupe inside read_signals() would hide a stated requirement violation.
    """
    best: dict[tuple[int, int], dict] = {}
    dropped = 0
    for r in rows:
        k = (int(r["sid"]), int(r["f"]))
        prev = best.get(k)
        if prev is None:
            best[k] = r
            continue
        dropped += 1
        if float(r.get("conf") or 0.0) > float(prev.get("conf") or 0.0):
            best[k] = r
    if not dropped:
        return rows, 0
    out = sorted(best.values(), key=lambda r: (float(r["t"]), int(r["sid"])))
    return out, dropped


def coverage_report(rows: list[dict], meta: dict) -> dict:
    """How much of each signal actually exists. A rule built on a signal that is null 70% of the
    time is a rule that fires on whoever happens to be visible, so this is read before thresholds
    are chosen, not after."""
    n = len(rows)
    fields = [k for k in _R4 if k not in ("box_h_px", "cx_px", "cy_px")]
    out: dict = {"n_rows": n, "n_sids": len(meta.get("sid_n_obs", {})),
                 "achieved_hz": meta.get("achieved_hz"),
                 "expected_rows": None, "occupancy": None, "null_frac": {}, "pctl": {}}
    exp = meta.get("n_scanned", 0) * max(meta.get("n_seats", 0), 1)
    if exp:
        out["expected_rows"] = exp
        out["occupancy"] = round(n / exp, 3)
    for k in fields:
        v = np.array([r[k] for r in rows if r.get(k) is not None], float)
        out["null_frac"][k] = round(1.0 - len(v) / max(n, 1), 3)
        if len(v):
            out["pctl"][k] = [round(float(np.percentile(v, p)), 3) for p in (5, 50, 95)]
    dirs: dict[str, int] = {}
    for r in rows:
        dirs[r["dir"]] = dirs.get(r["dir"], 0) + 1
    out["head_dir_frac"] = {k: round(v / max(n, 1), 3) for k, v in sorted(dirs.items())}
    out["head_src_geom_frac"] = round(sum(1 for r in rows if r.get("head_src") == "geom")
                                      / max(n, 1), 3)
    out["hands_vis_frac"] = {str(k): round(sum(1 for r in rows if r["hands_vis"] == k)
                                           / max(n, 1), 3) for k in (0, 1, 2)}
    return out


# ------------------------------------------------------------------------------------------ test

if __name__ == "__main__":
    import argparse
    import os
    import sys

    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="")
    ap.add_argument("--out", default="reports/behaviour/_signals_selftest")
    ap.add_argument("--max-s", type=float, default=10.0)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--sig-hz", type=float, default=SIG_HZ)
    ap.add_argument("--no-real", action="store_true")
    A = ap.parse_args()
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")

    # ---------------------------------------------------------------- (a) hand-built geometry
    # Assertions live here rather than on real frames, because a real frame has no ground truth for
    # "how rotated is this torso" while a synthetic skeleton has one by construction.
    def skel(sho_half=40.0, tilt=0.0, cx=500.0, cy=300.0, nose_dx=0.0, hip_dy=110.0,
             wl=(-60.0, 90.0), wr=(60.0, 90.0), wvis=0.9, box=(200.0, 400.0)):
        """One synthetic person. Coordinates are absolute px; `box` is (w, h) about the centre."""
        kp = np.zeros((17, 2), np.float32)
        sc = np.zeros(17, np.float32)
        th = math.radians(tilt)
        v = np.array([math.cos(th), math.sin(th)]) * sho_half
        kp[L_SHO], kp[R_SHO] = (cx, cy) - v, (cx, cy) + v
        kp[L_HIP], kp[R_HIP] = (cx - 30, cy + hip_dy), (cx + 30, cy + hip_dy)
        kp[NOSE] = (cx + nose_dx, cy - 55)
        kp[L_EAR], kp[R_EAR] = (cx - 22 + nose_dx * .4, cy - 60), (cx + 22 + nose_dx * .4, cy - 60)
        kp[WRI_L], kp[WRI_R] = (cx + wl[0], cy + wl[1]), (cx + wr[0], cy + wr[1])
        for j in (NOSE, L_EAR, R_EAR, L_SHO, R_SHO, L_HIP, R_HIP):
            sc[j] = 0.9
        sc[WRI_L] = sc[WRI_R] = wvis
        bw, bh = box
        return ([cx - bw / 2, cy - 130, cx + bw / 2, cy - 130 + bh], kp, sc)

    face = body_signals(*skel())                              # square to the lens
    prof = body_signals(*skel(sho_half=12.0, nose_dx=26.0))    # rotated toward viewer-right
    hand = body_signals(*skel(wr=(20.0, -50.0)))               # right hand up at the head
    print("(a) hand-built geometry")
    print(f"    facing : sho_w {face['sho_w']:.3f} sho_dx {face['sho_dx']:+.3f} "
          f"tilt {face['sho_tilt']:+.1f} torso {face['torso_len']:.3f} "
          f"wr_head {face['wr_head']:.2f} hands {face['hands_vis']}")
    print(f"    profile: sho_w {prof['sho_w']:.3f} sho_dx {prof['sho_dx']:+.3f} "
          f"tilt {prof['sho_tilt']:+.1f}")
    print(f"    hand-up: wr_head {hand['wr_head']:.2f} (vs facing {face['wr_head']:.2f}) "
          f"wr_dy {hand['wr_dy']:+.3f}")
    assert face["sho_w"] > 2.5 * prof["sho_w"], "rotation must shrink the shoulder width"
    assert face["sho_dx"] > 0 and prof["sho_dx"] > 0 and prof["sho_dx"] < face["sho_dx"]
    assert abs(face["sho_tilt"]) < 1e-6
    assert hand["wr_head"] < 0.9 < face["wr_head"], "hand-to-head must be nearer than a lap hand"
    assert hand["wr_dy"] < 0 < face["wr_dy"], "a raised wrist is ABOVE the shoulders (negative dy)"
    assert face["hands_vis"] == 2, "two confident wrists must count as two"

    # tilt folding: a shoulder pair whose left/right order flips must not jump 180 deg
    up, flip = body_signals(*skel(tilt=20.0)), body_signals(*skel(tilt=200.0))
    print(f"    tilt fold: 20deg -> {up['sho_tilt']:+.1f}, 200deg -> {flip['sho_tilt']:+.1f} "
          f"(same line, so must match)")
    assert abs(up["sho_tilt"] - flip["sho_tilt"]) < 1e-4

    # ------------------------------------------------------- (b) THE leakage guard: shift + zoom
    # windows.py:223 asserts the same property on its tensors. A signal that changes when the
    # camera moves or the student sits further away is a signal that learned the room.
    print("(b) invariance under translation and scale")
    SCALE_FREE = ("sho_w", "sho_dx", "sho_tilt", "torso_len", "sho_hip_dx",
                  "wl_dx", "wl_dy", "wr_dx", "wr_dy", "wl_head", "wr_head", "wl_hip", "wr_hip")
    # shifts stay positive on purpose: body_signals rejects non-positive coordinates as "absent"
    # (pose_overlay's (0,0) rule), so pushing the skeleton off the top-left would test the guard,
    # not the invariance.
    for shift, zoom in ((500.0, 1.0), (0.0, 1.7), (-100.0, 0.55)):
        box, kp, sc = skel(tilt=15.0, nose_dx=8.0)
        box2 = [v * zoom + shift for v in box]
        kp2 = kp * zoom + shift
        a, b2 = body_signals(box, kp, sc), body_signals(box2, kp2, sc)
        dmax = max(abs(a[k] - b2[k]) for k in SCALE_FREE if a[k] is not None)
        print(f"    shift {shift:+7.1f} zoom {zoom:4.2f}: max|d| over {len(SCALE_FREE)} "
              f"scale-free signals = {dmax:.2e}")
        assert dmax < 1e-4, f"not invariant: {dmax}"

    # -------------------------------------------------------------------- (c) absence, not zero
    print("(c) absence")
    inv = body_signals(*skel(wvis=0.2))                        # wrists below KP_CONF
    print(f"    wrists at conf 0.2 -> wr_dx {inv['wr_dx']} wr_head {inv['wr_head']} "
          f"wr_vis {inv['wr_vis']:.2f} hands_vis {inv['hands_vis']}")
    assert inv["wr_dx"] is None and inv["wr_head"] is None and inv["hands_vis"] == 0
    assert abs(inv["wr_vis"] - 0.2) < 1e-6, "the confidence itself is still reported -- that IS "\
        "the signal HANDS_OUT_OF_VIEW reads"
    bare = body_signals([0, 0, 100, 200], np.zeros((17, 2), np.float32), np.zeros(17, np.float32))
    assert bare["sho_w"] is None and bare["head_src"] == "geom" and bare["hands_vis"] == 0
    print(f"    no keypoints at all -> sho_w {bare['sho_w']}, head_src '{bare['head_src']}' "
          f"(geometric fallback, honestly labelled)")

    # ------------------------------------------------------------------------- (d) a real clip
    if A.no_real:
        print("\nsignals.py self-test OK (synthetic only, --no-real)")
        sys.exit(0)
    td = Path(__file__).resolve().parents[2] / "Testdataset"
    vid = A.video or str(next(iter(sorted(td.glob("**/Seat No. 12*.mkv"))), ""))
    if not vid or not Path(vid).exists():
        print(f"\n(d) SKIPPED: no clip found under {td}")
        print("signals.py self-test OK (synthetic only)")
        sys.exit(0)
    print(f"\n(d) real clip: {Path(vid).name}  (first {A.max_s}s at {A.sig_hz} Hz)")
    t0 = time.perf_counter()
    rows, meta = scan(vid, sig_hz=A.sig_hz, imgsz=A.imgsz, max_s=A.max_s, progress=10)
    el = time.perf_counter() - t0
    print(f"    {meta['n_scanned']} frames scanned in {el:.1f}s "
          f"({meta['latency_s']['median']:.2f}s/frame median), {len(rows)} rows")
    print(f"    {meta['size']} @ {meta['fps']}fps -> stride {meta['stride']} "
          f"= {meta['achieved_hz']}Hz | leading_bad_frames {meta['leading_bad_frames']} "
          f"(seek fix applied)")
    print(f"    seats {meta['n_seats']} pitch {meta['seat_pitch_px']}px peak {meta['peak_concurrent']} "
          f"tracks {meta['n_tracks']} | warmup {meta['warmup_s']}s")
    im = meta["id_metrics"]
    print(f"    id: switch_rate {im['switch_rate']} collisions {im['sid_collisions']} "
          f"seats_per_peak {im['seats_per_peak']} occupancy_median {im['occupancy_frac_median']}")
    cov = coverage_report(rows, meta)
    print(f"    occupancy {cov['occupancy']} ({cov['n_rows']}/{cov['expected_rows']} rows)")
    print(f"    head_dir {cov['head_dir_frac']}  head_src geom {cov['head_src_geom_frac']}")
    print(f"    hands_vis {cov['hands_vis_frac']}")
    print("    signal            null   p5 / p50 / p95")
    for k in ("yaw", "down", "sho_w", "sho_dx", "sho_tilt", "torso_len", "h_rel", "dx", "dy",
              "speed", "wr_head", "wr_dy", "nn_d", "toward_nn"):
        if k in cov["pctl"]:
            p = cov["pctl"][k]
            print(f"      {k:<15} {cov['null_frac'][k]:5.2f}   "
                  f"{p[0]:8.3f} {p[1]:8.3f} {p[2]:8.3f}")
    need = {"t", "f", "sid", "tid", "yaw", "down", "dir", "n_cues", "sho_w", "sho_dx", "sho_tilt",
            "torso_len", "h_rel", "aspect", "dx", "dy", "speed", "wl_vis", "wr_vis", "wl_head",
            "wr_head", "hands_vis", "nn_d", "nn_sid", "nn_side", "toward_nn", "conf", "box_h_px"}
    missing = need - set(rows[0])
    assert not missing, f"contract fields missing from row: {missing}"
    assert all(r["sid"] >= 0 for r in rows)
    assert meta["leading_bad_frames"] >= 0
    jl, mp = write_signals(rows, meta, A.out)
    rr, mm = read_signals(A.out)
    assert len(rr) == len(rows) and mm["n_rows"] == meta["n_rows"]
    print(f"    round-trip OK -> {jl} ({Path(jl).stat().st_size / 1024:.0f} KB)")

    # The measurement that forces baseline.py to exist, restated on THIS clip's own numbers.
    ys = np.abs([r["yaw"] for r in rows])
    print(f"\n    |yaw| median {np.median(ys):.2f} against SCORE_CLIP 1.60; "
          f"{(ys > 0.55).mean():.1%} of observations exceed YAW_T=0.55 "
          f"-> a global head threshold flags nearly everyone, which is why every rule is "
          f"scored against the student's OWN baseline.")
    print("\nsignals.py self-test OK")
