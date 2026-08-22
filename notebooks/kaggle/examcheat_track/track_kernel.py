# GENERATED -- edit runner.py and rerun build_kernel.py; do not hand-edit.
# Sources: pipeline/{stabilize,track,seats,overlay}.py + runner.py, imports hoisted to the top.
# Kaggle uploads one code file per script kernel, so the pipeline package cannot be imported.

from __future__ import annotations

import os

# Kaggle hands out a T4 (sm_75) or a P100 (sm_60) nondeterministically and its preinstalled torch
# is built sm_70+, so on a P100 every CUDA launch dies with cudaErrorNoKernelImageForDevice while
# torch.cuda.is_available() still returns True. Two runs already died this way.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import cv2
import hashlib
import json, os, subprocess, sys, time
import numpy as np
import time
import warnings
from importlib.util import find_spec
from pathlib import Path
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform

# ==============================================================================================
# ---- pipeline/stabilize.py ----
# ==============================================================================================
"""Global translation registration for the "fixed" exam-hall camera.

Measured on 42 tier-1 videos with cv2.phaseCorrelate (first vs last frame): median 2.25 px,
p95 42.8 px, max 138.2 px of pure translation -- DSC_0030 alone drifts 136 px vertically.
Seat pitch is ~200 px, so that worst case is ~0.7 of a seat: without registration a
seat-anchored Student_ID silently migrates to the neighbouring seat mid-video. This module
puts every frame's boxes into ONE reference frame so seat anchoring is done once.
"""


MIN_RESPONSE = 0.15


class Stabilizer:
    """Phase-correlation registration against a fixed reference frame."""

    def __init__(self, ref_bgr: np.ndarray, work_w: int = 480) -> None:
        h, w = ref_bgr.shape[:2]
        self.work_w = int(min(work_w, w))
        self.scale = w / float(self.work_w)      # measure at 480 px, report in native px
        self._ref = self._prep(ref_bgr)
        # offset() runs once per frame, so the reference image and the window -- both
        # constant -- are built once here instead of inside the hot path.
        self._win = cv2.createHanningWindow((self._ref.shape[1], self._ref.shape[0]), cv2.CV_32F)
        self.last_response: float = 1.0
        self.n_rejected: int = 0

    def _prep(self, bgr: np.ndarray) -> np.ndarray:
        """Grey, 480 px wide, float32 -- phaseCorrelate rejects anything else."""
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        wh = (self.work_w, max(1, int(round(g.shape[0] / self.scale))))
        # global translation is a low-frequency signal, so INTER_AREA downscaling keeps it
        # intact while cutting the correlation cost ~16x at 1920 -> 480.
        return cv2.resize(g, wh, interpolation=cv2.INTER_AREA).astype(np.float32)

    def offset(self, bgr: np.ndarray) -> tuple[float, float]:
        """Global (dx, dy) in NATIVE px that `bgr` is shifted by relative to the reference."""
        # SIGN CONVENTION (verified empirically in the self-test below, not reasoned about):
        # phaseCorrelate(ref, cur) returns cur's own displacement, so a feature at ref
        # (x, y) sits at (x + dx, y + dy) in this frame. Hence ref = raw - off, which is
        # exactly what to_ref does and what overlay.py inverts by adding off back.
        (dx, dy), resp = cv2.phaseCorrelate(self._ref, self._prep(bgr), self._win)
        self.last_response = float(resp)
        if self.last_response < MIN_RESPONSE:
            # A low peak means no single dominant translation was found (someone walking
            # across frame, heavy occlusion, a hard cut). Applying the resulting bogus
            # large shift would damage every box far more than assuming zero motion.
            self.n_rejected += 1
            return (0.0, 0.0)
        return (float(dx) * self.scale, float(dy) * self.scale)

    def to_ref(self, boxes_xyxy: np.ndarray, off: tuple[float, float]) -> np.ndarray:
        """Map boxes from this frame's coords into reference coords. New (N,4) float array."""
        b = np.array(boxes_xyxy, dtype=float).reshape(-1, 4)   # np.array copies: input is never touched
        b[:, [0, 2]] -= float(off[0])
        b[:, [1, 3]] -= float(off[1])
        return b
# ==============================================================================================
# ---- pipeline/track.py ----
# ==============================================================================================
"""Detect + ByteTrack students through one video, in reference AND raw coordinates.

Two coordinate systems come out of here on purpose: seats.py clusters on "xyxy" (reference /
stabilised, so a seat is one fixed point for the whole clip) while overlay.py draws
"xyxy_raw" (this frame's own pixels, so the box lands on the human). See stabilize.py for the
measured drift -- 138 px max, ~0.7 of the ~200 px seat pitch -- that forces the split.
"""




PERSON = 0                               # verified for this project: PERSON=0, PHONE=67, BOOK=73

# Keyed on PHASE/FILENAME, never on filename alone. Phases reuse filenames -- DSC_0032.MOV and
# DSC_0163.MOV each exist in two phases -- and the bare-filename version of this set was measured
# to be discarding a healthy video: V3/DSC_0163.MOV decodes 342/342 frames at 59.94 fps (26.3 MB),
# while only V5/DSC_0163.MOV is actually dead (isOpened() false, fps 0, 0 frames, 42.5 MB).
# NOTE this set is for files that cannot be OPENED. The 83 V5 files measured to truncate early
# (47.2% of V5) are deliberately NOT listed: the frame loop already stops cleanly at the first
# failed retrieve(), so they yield the frames they really have instead of a lie or a crash.
CORRUPT = {"V5/DSC_0163.MOV"}


def is_corrupt(path: str) -> bool:
    """True if `path` is a known-unopenable file. Matches on filename plus phase appearing anywhere
    in the path, because the Kaggle mount nests (.../<slug>/V5/V5/DSC_0163.MOV) and the Modal volume
    does not (/data/examcheat/V5/DSC_0163.MOV)."""
    p = Path(path)
    parts = {q.upper() for q in p.parts}
    return any(p.name == name and ph in parts
               for ph, name in (k.split("/", 1) for k in CORRUPT))

if find_spec("lap") is None:
    # Fail loudly HERE rather than 300 frames into a Kaggle run: ByteTrack's linear
    # assignment imports lap the first time a tracker is built.
    warnings.warn("ByteTrack needs the 'lap' solver and it is not installed: pip install lap")


def track_video(path: str, weights: str = "yolo11n.pt", imgsz: int = 1280,
                conf: float = 0.25, stride: int = 2, max_frames: int | None = None,
                stabilize: bool = True, device: str = "cpu",
                tracker: str = "bytetrack.yaml") -> dict:
    """Persons only, tracked. Keys are a contract with seats.py / overlay.py -- see module doc."""
    name = Path(path).name
    if is_corrupt(path):
        raise ValueError(f"{path} is in CORRUPT (unopenable by every decoder tried)")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        # An empty result would read as "no students detected" downstream, which is a far
        # worse failure than a crash, so every no-data path raises instead.
        raise ValueError(f"cannot open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    size = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]

    from ultralytics import YOLO          # ~2 s import, so keep it off the module import path
    model = YOLO(weights)

    stab: Stabilizer | None = None
    dets: list[dict] = []
    offsets: dict[int, list[float]] = {}
    lat: list[float] = []
    f, kept = -1, 0
    while max_frames is None or kept < max_frames:
        if not cap.grab():
            break
        f += 1
        if f % stride:
            continue                      # grab() without retrieve(): decoding thrown-away
        ok, frame = cap.retrieve()        # frames is the main avoidable cost of the loop
        if not ok:
            break
        if stabilize and stab is None:
            stab = Stabilizer(frame)      # first KEPT frame defines the reference frame
        off = stab.offset(frame) if stab is not None else (0.0, 0.0)
        offsets[f] = [float(off[0]), float(off[1])]
        t0 = time.perf_counter()
        # persist=True is what keeps track state alive across calls in a manual frame loop;
        # without it every frame starts a fresh tracker and every tid is new.
        r = model.track(frame, persist=True, tracker=tracker, classes=[PERSON],
                        imgsz=imgsz, conf=conf, verbose=False, device=device)[0]
        lat.append(time.perf_counter() - t0)
        kept += 1
        b = r.boxes
        if b is None or len(b) == 0:
            continue
        raw = b.xyxy.cpu().numpy().astype(float)
        cfs = b.conf.cpu().numpy()
        tids = b.id.cpu().numpy().astype(int) if b.id is not None else np.full(len(b), -1)
        ref = stab.to_ref(raw, off) if stab is not None else raw
        for i in range(len(b)):
            dets.append({"f": f, "tid": int(tids[i]),
                         "xyxy": [float(v) for v in ref[i]],
                         "xyxy_raw": [float(v) for v in raw[i]],
                         "conf": float(cfs[i])})
    cap.release()
    if kept == 0:
        raise ValueError(f"{path} opened but yielded zero frames")
    return {"file": name, "n_frames_read": kept, "fps": fps, "size": size,
            "stride": int(stride), "dets": dets, "offsets": offsets,
            "n_track_ids": len({d["tid"] for d in dets} - {-1}),
            "latency_s": {"median": float(np.median(lat)),
                          "p95": float(np.percentile(lat, 95))}}
# ==============================================================================================
# ---- pipeline/seats.py ----
# ==============================================================================================
"""Seat-anchored `Student_ID` assignment.

The camera is wall-mounted and the seats do not move, so seat position *is* identity — no
appearance re-ID is needed. That is the whole reason this module is 100 lines instead of a
embedding model: ByteTrack fragments (measured failure mode: a student bent fully double is
missed by the detector entirely), and every fragment that reappears at the same coordinates is
the same person. Anchoring to a seat converts "track id survived" into "seat was occupied",
which is a far weaker requirement.

Coordinates here are REFERENCE (stabilised) coords, i.e. `det["xyxy"]`. Feeding raw frame
coords in would smear each seat by up to the measured 138 px of camera drift, which is ~0.7 of a
seat pitch — the seats would merge into each other.
"""



_BIG = 1e9          # cannot-link sentinel; see build_seats for why it is not inf


def _centroid(xyxy) -> tuple[float, float]:
    x1, y1, x2, y2 = xyxy
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def _track_anchors(dets: list[dict]) -> tuple[list[int], np.ndarray]:
    """Time-*median* centroid per track. Median, not mean: a track that briefly latches onto a
    neighbour or a half-occluded body contributes outliers, and one bad frame must not drag the
    anchor toward the next seat."""
    by_tid: dict[int, list] = {}
    for d in dets:
        if d["tid"] < 0:  # tracker gave no id; still usable at assign time by nearest seat
            continue
        by_tid.setdefault(d["tid"], []).append(_centroid(d["xyxy"]))
    tids = sorted(by_tid)
    pts = np.array([np.median(np.array(by_tid[t]), axis=0) for t in tids], dtype=float)
    return tids, pts.reshape(-1, 2)


def _cooccur(dets: list[dict], tids: list[int]) -> tuple[np.ndarray, dict[int, set]]:
    """Two tracks detected in the SAME frame are two different people. That is a hard physical
    constraint, and it is the only ground truth available in unlabelled footage.

    Everything below is built on it, because the alternative (pure geometry) was measured to fail:
    on `DSC_0030` ByteTrack produced 57 tracks for ~13 students and geometry alone built 49 seats.
    """
    idx = {t: i for i, t in enumerate(tids)}
    per_frame: dict[int, set] = {}
    for d in dets:
        if d["tid"] in idx:
            per_frame.setdefault(d["f"], set()).add(idx[d["tid"]])
    m = np.zeros((len(tids), len(tids)), dtype=bool)
    for s in per_frame.values():
        a = np.fromiter(s, dtype=int, count=len(s))
        m[np.ix_(a, a)] = True
    np.fill_diagonal(m, False)
    return m, per_frame


def _pitch(pts: np.ndarray, per_frame: dict[int, set]) -> float:
    """Seat pitch from the data, never hardcoded — V3/V4/V5 are three different camera placements
    so px-per-seat differs per phase.

    Measured ONLY between tracks that share a frame, i.e. between people who provably are not each
    other. The naive version (median nearest-neighbour over all anchors) is corrupted by exactly the
    fragmentation this module exists to absorb: when a seat spawns 4 tracks, most nearest-neighbour
    pairs are two fragments of one seat, so the median measures fragment scatter, not seat spacing.
    Measured on the Phase 2 Kaggle A/B: corr(pitch, n_track_ids) = -0.670, and the worst video
    reported a 37.6 px pitch on a view whose students are >100 px wide. Small pitch -> small
    merge_px -> less merging -> more surviving fragments: the error feeds itself.
    """
    nn = []
    for s in per_frame.values():
        if len(s) < 2:
            continue
        p = pts[np.fromiter(s, dtype=int, count=len(s))]
        d = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=-1)
        np.fill_diagonal(d, np.inf)
        nn.append(float(np.median(d.min(axis=1))))
    if nn:
        return float(np.median(nn))
    if len(pts) < 2:                                   # single track, or no frame has two tracks
        return 0.0
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    return float(np.median(d.min(axis=1)))


def _reading_order(pts: np.ndarray, pitch: float) -> np.ndarray:
    """Row-major order so ids are stable across reruns. Rows found by clustering y alone (the hall
    is tiered, so rows separate cleanly in y), then left-to-right within each row."""
    if len(pts) == 1:
        return np.array([0])
    y = pts[:, 1:2]
    tol = max(pitch * 0.5, 1.0)
    rows = fcluster(linkage(y, method="single"), t=tol, criterion="distance")
    row_mean = {r: pts[rows == r, 1].mean() for r in np.unique(rows)}
    return np.array(sorted(range(len(pts)), key=lambda i: (row_mean[rows[i]], pts[i, 0])))


def build_seats(dets: list[dict], merge_frac: float = 0.5) -> dict:
    """Collapse fragmented tracks onto fixed seats. `merge_frac` is the one free parameter: two
    anchors closer than `merge_frac * seat_pitch` are the same seat — unless they were ever seen in
    the same frame, in which case they are two people and no distance may merge them."""
    tids, pts = _track_anchors(dets)
    if len(pts) == 0:
        return {"seats": [], "track_to_seat": {}, "seat_pitch_px": 0.0, "merge_px": 0.0,
                "n_tracks": 0, "n_seats": 0, "peak_concurrent": 0, "cannot_link_pairs": 0}
    cannot, per_frame = _cooccur(dets, tids)
    pitch = _pitch(pts, per_frame)
    merge_px = merge_frac * pitch
    peak = max((len(s) for s in per_frame.values()), default=0)
    if len(pts) == 1:
        lab = np.array([1])
    else:
        # average, NOT single linkage. Measured on the synthetic stress case (12 seats, 140px row
        # pitch): single chains a whole row once merge_px approaches the pitch and collapses 12
        # seats -> 4 -> 1, average holds at 8 -> 6. Both merge a seat's re-acquisition chain, but
        # only single also merges the *neighbouring* seat, and two students sharing one Student_ID
        # is the worst failure this module can produce.
        sq = squareform(pdist(pts))
        # BIG, not inf: average linkage averages the merged rows, and inf-inf is nan. BIG is diluted
        # at worst by the cluster size (~1e9/100 = 1e7) which still dwarfs any merge_px (~1e2), so
        # the constraint holds in practice. It is a hard veto, not a penalty.
        sq[cannot] = _BIG
        lab = fcluster(linkage(squareform(sq, checks=False), method="average"),
                       t=max(merge_px, 1e-6), criterion="distance")
    uniq = np.unique(lab)
    centres = np.array([pts[lab == c].mean(axis=0) for c in uniq]).reshape(-1, 2)
    order = _reading_order(centres, pitch)
    cluster_to_sid = {uniq[k]: sid for sid, k in enumerate(order)}
    return {"seats": [centres[k].tolist() for k in order],
            "track_to_seat": {int(t): int(cluster_to_sid[lab[i]]) for i, t in enumerate(tids)},
            "seat_pitch_px": pitch, "merge_px": merge_px,
            "n_tracks": len(tids), "n_seats": int(len(uniq)),
            "peak_concurrent": int(peak), "cannot_link_pairs": int(cannot.sum() // 2)}


def _nearest_sid(c, seats_arr: np.ndarray) -> int:
    return int(np.argmin(np.linalg.norm(seats_arr - np.asarray(c), axis=1)))


def assign_student_ids(dets: list[dict], seats: dict) -> list[dict]:
    """Adds `sid` to every det. Untracked dets (tid -1) fall back to the nearest seat — dropping
    them would lose exactly the hard frames the seat anchor exists to cover."""
    seats_arr = np.array(seats["seats"], dtype=float).reshape(-1, 2)
    t2s = seats["track_to_seat"]
    out = []
    for d in dets:
        sid = t2s.get(d["tid"])
        if sid is None:
            sid = _nearest_sid(_centroid(d["xyxy"]), seats_arr) if len(seats_arr) else -1
        out.append({**d, "sid": int(sid)})
    return out


def id_metrics(dets: list[dict], seats: dict, n_frames: int) -> dict:
    """Whether the anchoring actually held. `student_id_switches` is the honest one: it ignores
    track_to_seat and re-derives each det's seat from its own position, so it counts the times a
    student's box sat closer to a *different* seat than the id it was given."""
    seats_arr = np.array(seats["seats"], dtype=float).reshape(-1, 2)
    tagged = assign_student_ids(dets, seats)
    switches = sum(1 for d in tagged
                   if len(seats_arr) and _nearest_sid(_centroid(d["xyxy"]), seats_arr) != d["sid"])
    per_frame: dict[int, list[int]] = {}
    for d in tagged:
        per_frame.setdefault(d["f"], []).append(d["sid"])
    collisions = sum(1 for sids in per_frame.values() if len(sids) != len(set(sids)))
    # The physical audit. A classroom cannot have more occupied seats than the most people ever
    # visible at once, so seats_over_peak is an absolute, label-free upper bound on over-splitting.
    # It is what exposed the pitch-collapse bug: `DSC_0030` built 49 seats at peak ~13 (3.8x), while
    # every V3/V4 video sat at 1.00-1.06x. Report it always; a ratio far above 1 means the seat map
    # is wrong regardless of how clean the other metrics look.
    peak = max((len(s) for s in per_frame.values()), default=0)
    n_seats = len(seats_arr)
    frames = sorted(per_frame)
    occ, gaps = [], []
    for sid in range(len(seats_arr)):
        present = [f for f in frames if sid in per_frame[f]]
        occ.append(len(present) / max(len(frames), 1))
        idx = [frames.index(f) for f in present]
        gaps.append(max([b - a - 1 for a, b in zip(idx, idx[1:])], default=len(frames) - len(idx)))
    return {"n_seats": len(seats_arr), "n_tracks": seats["n_tracks"],
            "track_id_breaks": max(seats["n_tracks"] - len(seats_arr), 0),
            "student_id_switches": switches,
            "switch_rate": switches / max(len(tagged), 1),
            "sid_collisions": collisions,
            "collision_frame_frac": collisions / max(len(frames), 1),
            "peak_concurrent": int(peak),
            "seats_over_peak": int(n_seats - peak),
            "seats_per_peak": round(n_seats / peak, 3) if peak else 0.0,
            "occupancy_frac_median": float(np.median(occ)) if occ else 0.0,
            "occupancy_frac_min": float(np.min(occ)) if occ else 0.0,
            "max_gap_frames": int(max(gaps)) if gaps else 0,
            "n_frames_with_dets": len(frames), "n_frames": n_frames}
# ==============================================================================================
# ---- pipeline/overlay.py ----
# ==============================================================================================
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
# ==============================================================================================
# ---- notebooks/kaggle/examcheat_track/runner.py ----
# ==============================================================================================
"""Phase 2 ON KAGGLE: detect -> track -> stabilise -> seats -> Student_ID -> overlay.

Runs the whole persistent-ID chain on real ExamCheat videos, because the 24 GiB dataset only
exists here. Three questions, one kernel:

  A. A/B STABILISATION -- the same video tracked with stabilize=True and stabilize=False, metrics
     side by side. Phase 2.2 spent its budget on drift compensation on the strength of a measured
     p95 42.8 px / max 138 px first->last-frame drift. If the A/B shows no reduction in ID breaks
     the honest answer is "the drift work bought nothing", and this kernel must say so.

  B. merge_frac SWEEP -- the full table plus the selected value, now including seat_pitch_px and
     seats_per_peak per row. It is the design's only free parameter and real footage has no
     ground-truth seat count. Selection rule: smallest merge_frac reaching the n_seats plateau
     (see sweep_merge_frac for why the run-1 collision rule was replaced).

  C. VISUAL EVIDENCE -- yellow box + Student_ID overlays, drift case first. id_metrics can only
     show that IDs are stable, never that an ID stayed on the same human. Only the stills show that.

RUN 2. Run 1 (10 videos, 30.5 min) found the seat-pitch estimator collapsing under track
fragmentation: `DSC_0030` built 49 seats for ~13 students because pitch was measured as the median
nearest-neighbour distance over track anchors, and at ~4 fragments per student most of those pairs
are two fragments of one seat. corr(pitch, n_track_ids) was -0.670. seats.py now measures pitch only
between tracks that share a frame, and vetoes merging any such pair. Run 1's A/B verdict
("stabilisation hurts by 4.90/video") was also entirely one video -- DSC_0059 contributed +49 and
the other nine were identical -- and was computed on top of those broken seat maps, so it is void
and re-measured here.

`DSC_0030.MOV` is always included when present: 136 px of vertical drift over 906 frames, ~0.7 of
a seat pitch, i.e. the exact case a naive fixed-pixel seat anchor gets wrong.

Outputs: ovl_*.mp4, ovl_*.jpg, phase2_track.json
"""

# Kaggle hands out a T4 (sm_75) or a P100 (sm_60) nondeterministically and its preinstalled torch
# is built sm_70+, so on a P100 every CUDA launch dies with cudaErrorNoKernelImageForDevice while
# torch.cuda.is_available() still returns True. Two runs already died this way. Hide the device.
os.environ["CUDA_VISIBLE_DEVICES"] = ""



cv2.setNumThreads(4)
OUT = Path("/kaggle/working")
VID_EXT = {".mov", ".mp4"}
# NO local CORRUPT set here on purpose. build_kernel.py concatenates this file into ONE flat module
# with pipeline/track.py, so a module-level `CORRUPT = ...` here does not sit in a separate namespace
# -- it REBINDS track.py's phase-keyed set, and is_corrupt() then reads the bare name and dies with
# "ValueError: not enough values to unpack" on its first call. Measured, not theorised. The single
# authority is pipeline.track.CORRUPT / is_corrupt, imported above.
PHASES = ("V3", "V4", "V5")
DRIFT_CASE = "DSC_0030.MOV"               # measured worst case: 136 px vertical over 906 frames
MAX_FRAMES, STRIDE = 600, 2               # Kaggle CPU measured 0.297 s/frame for YOLO11n @1280 in
                                          # Phase 1.1, so 10 videos x 2 passes x 300 inferences is
                                          # ~30 min. 600 keeps that safe even if Kaggle runs slower.
# 0.4-0.6 UNDER-merges on the 12-seat / 140 px-pitch stress case; at 4 tracks-per-seat (the
# fragmentation rate measured on DSC_0030) the correct answer is 0.9, and 1.1/1.5 are now safe
# because cannot-link stops a big merge_px from fusing neighbours. Sweep has to reach past 0.9.
MERGE_FRACS = (0.4, 0.5, 0.6, 0.75, 0.9, 1.1)
DEFAULT_MF = 0.9                          # fallback only; the synthetic elbow at 4 frags/seat
N_OVERLAY = 3                             # IO budget: mp4 writing dominates the tail of the run


def bootstrap() -> None:
    """lap is what ultralytics' ByteTrack uses for linear assignment; without it ultralytics
    tries to pip-install itself mid-run, which has no internet guarantee at that point."""
    for mod, pkg in (("ultralytics", "ultralytics"), ("lap", "lap")):
        try:
            __import__(mod)
        except ImportError:
            print(f"installing {pkg} ...", flush=True)
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)


def find_root() -> Path:
    """The mount is NOT /kaggle/input/<slug>: it nests as .../<owner>/<slug>/V3/V3/..."""
    for p in Path("/kaggle/input").rglob("V3"):
        if p.is_dir() and any(q.suffix.lower() in VID_EXT for q in p.rglob("*")):
            return p.parent
    sys.exit("could not locate dataset root")


def vids_of(root: Path, ph: str) -> list[Path]:
    """All videos for a phase, deduped by filename. (The duration audit measured a path multiplicity
    of exactly 1 per phase, so the dedupe is belt-and-braces, not load-bearing -- an earlier comment
    here claimed the nesting yields each file twice, and that was wrong.)

    is_corrupt() is phase-aware: V3/DSC_0163.MOV is healthy (342/342 frames) and only the V5 copy is
    dead, so the old bare-filename skip was throwing away a good video."""
    seen, out = set(), []
    for p in sorted((root / ph).rglob("*")):
        if p.suffix.lower() in VID_EXT and not is_corrupt(p) and p.name not in seen:
            seen.add(p.name)
            out.append(p)
    return out


def sample(per_phase: dict) -> list[tuple[str, Path]]:
    """3 per phase at 1/6, 1/2, 5/6 of the sorted list (spans the range the way detect.py did),
    plus the known worst-case mover wherever it lives."""
    picks = []
    for ph in PHASES:
        v = per_phase[ph]
        picks += [(ph, v[i]) for i in dict.fromkeys(
            [len(v) // 6, len(v) // 2, 5 * len(v) // 6]) if v]
    have = {p.name for _, p in picks}
    if DRIFT_CASE not in have:
        # phases reuse filenames, so stop at the first copy -- one extra video is 2 more passes
        for ph in PHASES:
            hit = [p for p in per_phase[ph] if p.name == DRIFT_CASE]
            if hit:
                picks.append((ph, hit[0]))
                break
    return picks


def sweep_merge_frac(dets: list[dict], n_frames: int) -> tuple[list[dict], float | None]:
    """Full auditable merge_frac table + the selected value.

    Selection rule: the SMALLEST merge_frac that already reaches the sweep's minimum n_seats --
    the elbow of the plateau. Rationale, and why it replaced "largest collision-free value":

    Run 1 used sid_collisions as the selector, on the strength of the synthetic case where it went
    cleanly 0 -> 60 at the onset of over-merging. On real footage it returned None for 6/10 videos
    (no value was collision-free) and `DSC_0030` built 49 seats for ~13 students. Root cause was the
    seat-pitch estimator, now fixed (pipeline/seats.py). With co-occurrence cannot-link constraints,
    two people who share a frame can never be merged at any distance, so collisions no longer vary
    with merge_frac and cannot select it. n_seats does: it falls, then plateaus once every mergeable
    fragment has been absorbed. Verified on the synthetic case at 1/2/4 tracks-per-seat, where the
    elbow lands on 0.2/0.75/0.9 and each gives exactly the true 12 seats.

    Taking the smallest sufficient value rather than the largest also bounds the one risk cannot-link
    does not cover: two fragments of *different* seats whose lifetimes happen never to overlap.
    Collisions are still applied as a hard veto, so if the constraint ever leaks it is caught.
    """
    table = []
    for mf in MERGE_FRACS:
        s = build_seats(dets, merge_frac=mf)
        m = id_metrics(dets, s, n_frames)
        table.append({"merge_frac": mf, "n_seats": s["n_seats"],
                      "seat_pitch_px": round(s["seat_pitch_px"], 1),
                      "sid_collisions": m["sid_collisions"],
                      "peak_concurrent": m["peak_concurrent"],
                      "seats_per_peak": m["seats_per_peak"],
                      "student_id_switches": m["student_id_switches"],
                      "switch_rate": round(m["switch_rate"], 4)})
    ok = [r for r in table if r["sid_collisions"] == 0]
    if not ok:
        return table, None
    floor = min(r["n_seats"] for r in ok)
    return table, min(r["merge_frac"] for r in ok if r["n_seats"] == floor)


def one_pass(p: Path, stabilize: bool) -> tuple[dict, dict, list, dict]:
    tr = track_video(str(p), imgsz=1280, conf=0.25, stride=STRIDE, max_frames=MAX_FRAMES,
                     stabilize=stabilize, device="cpu")
    table, selected = sweep_merge_frac(tr["dets"], tr["n_frames_read"])
    # build the reported seats at the SELECTED merge_frac, not a hardcoded 0.5: run 1 swept the
    # parameter and then reported metrics and overlays from 0.5 anyway, so the sweep informed
    # nothing downstream. DEFAULT_MF only applies when every value collided (selected is None).
    seats = build_seats(tr["dets"], merge_frac=selected if selected is not None else DEFAULT_MF)
    dets = assign_student_ids(tr["dets"], seats)
    side = {"n_frames_read": tr["n_frames_read"], "fps": tr["fps"], "size": tr["size"],
            "n_dets": len(tr["dets"]), "n_track_ids": tr["n_track_ids"],
            "n_seats": seats["n_seats"], "seat_pitch_px": seats["seat_pitch_px"],
            "peak_concurrent": seats["peak_concurrent"],
            "cannot_link_pairs": seats["cannot_link_pairs"],
            "merge_frac_used": selected if selected is not None else DEFAULT_MF,
            "latency_s": tr["latency_s"],
            "metrics": id_metrics(dets, seats, tr["n_frames_read"]),
            "merge_sweep": table, "merge_frac_selected": selected}
    return tr, seats, dets, side


def ab_summary(recs: list[dict]) -> dict:
    """Mean of every numeric id_metrics key, stabilised vs not. No cherry-picking of keys."""
    keys: set = set()
    for r in recs:
        for s in ("stab", "nostab"):
            keys |= {k for k, v in r[s]["metrics"].items()
                     if isinstance(v, (int, float)) and not isinstance(v, bool)}
    out = {}
    for k in sorted(keys):
        a = [r["stab"]["metrics"][k] for r in recs if k in r["stab"]["metrics"]]
        b = [r["nostab"]["metrics"][k] for r in recs if k in r["nostab"]["metrics"]]
        if not a or not b:
            continue
        out[k] = {"stab_mean": round(float(np.mean(a)), 3),
                  "nostab_mean": round(float(np.mean(b)), 3),
                  "delta_stab_minus_nostab": round(float(np.mean(a) - np.mean(b)), 3)}
    return out


def verdict(summ: dict) -> str:
    hits = [k for k in ("track_id_breaks", "sid_collisions") if k in summ]
    if not hits:
        return "id_metrics exposed no track_id_breaks/sid_collisions key -- see ab_summary"
    d = sum(summ[k]["delta_stab_minus_nostab"] for k in hits)
    if d < -0.05:
        return f"stabilisation REDUCES {'+'.join(hits)} by {abs(d):.2f} per video (helps)"
    if d > 0.05:
        return f"stabilisation INCREASES {'+'.join(hits)} by {d:.2f} per video (hurts)"
    return f"stabilisation makes NO measurable difference to {'+'.join(hits)} on this sample"


def main() -> None:
    t0 = time.time()
    bootstrap()
    root = find_root()
    per_phase = {ph: vids_of(root, ph) for ph in PHASES}
    print(f"root={root}", flush=True)
    for ph, v in per_phase.items():
        print(f"  {ph}: {len(v)} videos", flush=True)

    picks = sample(per_phase)
    # drift case first so it is guaranteed an overlay: run 1 produced visual evidence only for the
    # two clean V3 videos, and the video that actually failed (49 seats) had none to inspect.
    picks.sort(key=lambda pv: pv[1].name != DRIFT_CASE)
    print(f"\n[A/B] {len(picks)} videos, max_frames={MAX_FRAMES} stride={STRIDE} cpu", flush=True)
    rep = {"config": {"max_frames": MAX_FRAMES, "stride": STRIDE, "merge_fracs": MERGE_FRACS,
                      "merge_frac_rule": "smallest merge_frac reaching the n_seats plateau; "
                                          "sid_collisions == 0 retained as a hard veto",
                      "drift_case": DRIFT_CASE, "root": str(root)},
           "videos": [], "overlays": []}
    recs = []
    for i, (ph, p) in enumerate(picks):
        rec = {"phase": ph, "file": p.name, "is_drift_case": p.name == DRIFT_CASE}
        t = time.time()
        try:
            tr, seats, dets, rec["stab"] = one_pass(p, True)
            _, _, _, rec["nostab"] = one_pass(p, False)
        except Exception as e:                                       # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}"
            rep["videos"].append(rec)
            print(f"  {ph}/{p.name}: FAILED {rec['error']}", flush=True)
            continue
        recs.append(rec)
        rec["merge_frac_selected"] = rec["stab"]["merge_frac_selected"]
        rep["videos"].append(rec)
        ms, mn = rec["stab"]["metrics"], rec["nostab"]["metrics"]
        br = (ms.get("track_id_breaks"), mn.get("track_id_breaks"))
        co = (ms.get("sid_collisions"), mn.get("sid_collisions"))
        # seats/collisions per merge_frac, not seats alone: collisions are what selects it
        sw = " ".join(f"{r['merge_frac']}:{r['n_seats']}/{r['sid_collisions']}"
                      for r in rec["stab"]["merge_sweep"])
        pk = f"peak={ms['peak_concurrent']} s/pk={ms['seats_per_peak']}"
        print(f"  {ph}/{p.name}: tids={rec['stab']['n_track_ids']} "
              f"seats={rec['stab']['n_seats']}/{rec['nostab']['n_seats']} "
              f"pitch={rec['stab']['seat_pitch_px']:.0f} {pk} "
              f"sweep[{sw}] sel={rec['merge_frac_selected']} breaks={br[0]}/{br[1]} "
              f"coll={co[0]}/{co[1]} lat={rec['stab']['latency_s'].get('median')}s "
              f"{time.time()-t:.0f}s", flush=True)

        if len(rep["overlays"]) < N_OVERLAY:
            ov = write_overlay(p, dets, seats, OUT / f"ovl_{ph}_{p.stem}.mp4",
                               offsets=tr["offsets"], stride=STRIDE, max_frames=MAX_FRAMES,
                               sample_jpgs=4)
            ov["file"] = p.name
            rep["overlays"].append(ov)
            print(f"    overlay {Path(str(ov['out'])).name} {ov['n_frames']}f "
                  f"jpgs={len(ov['jpgs'])}", flush=True)

    rep["ab_summary"] = ab_summary(recs)
    rep["verdict"] = verdict(rep["ab_summary"])
    rep["n_ok"], rep["elapsed_s"] = len(recs), round(time.time() - t0, 1)
    (OUT / "phase2_track.json").write_text(json.dumps(rep, indent=1, default=str))
    print("\n[summary]", flush=True)
    for k, v in rep["ab_summary"].items():
        print(f"  {k}: stab={v['stab_mean']} nostab={v['nostab_mean']} "
              f"delta={v['delta_stab_minus_nostab']}", flush=True)
    print(f"\nVERDICT: {rep['verdict']}", flush=True)
    sel = [r["merge_frac_selected"] for r in recs]
    print(f"merge_frac_selected per video: {sel}", flush=True)
    print(f"done {rep['n_ok']}/{len(picks)} videos in {rep['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
