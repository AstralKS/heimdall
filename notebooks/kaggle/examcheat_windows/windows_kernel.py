# GENERATED -- edit runner.py and rerun build_kernel.py; do not hand-edit.
# Sources: pipeline/{stabilize,track,seats,windows}.py + runner.py, imports hoisted to the top.
# Kaggle uploads one code file per script kernel, so the pipeline package cannot be imported.

from __future__ import annotations

import os

# Kaggle hands out a T4 (sm_75) or a P100 (sm_60) nondeterministically and its preinstalled torch
# is built sm_70+, so on a P100 every CUDA launch dies with cudaErrorNoKernelImageForDevice while
# torch.cuda.is_available() still returns True. Two runs already died this way.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import cv2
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
# ---- pipeline/windows.py ----
# ==============================================================================================
"""Phase 4.1 — sliding-window feature sequences per `Student_ID`.

Turns the per-frame detection/track/seat stream into the tensors B1 (4.2) and B2 (4.3) train on:
one `[T, D]` float array plus a `[T]` observation mask per (video, Student_ID, window).

Three design decisions carry most of the weight here.

1. **Every feature is seat- and scale-invariant, by construction.** Raw pixel coordinates would let
   the behaviour heads learn *where* a student sits rather than *what* they do — and since seat
   position IS identity in this design (fixed seats, wall-mounted camera), that is identity leakage
   straight into the label. So positions are emitted relative to the student's own seat centre and
   divided by the student's own median box height. The student's absolute position and absolute
   scale are recorded in the window metadata for auditing but are deliberately NOT in the tensor.
   `_self_test` asserts the invariance: translating a whole video by +500 px and rescaling it must
   leave the tensors unchanged.

2. **A fixed feature rate, not a fixed frame stride.** Features land on a `feat_hz` grid, so window
   tensors have the same length and the same physical meaning regardless of a video's fps or the
   stride the tracker happened to run at. Cells are aggregated by median over the frames falling in
   them, which also absorbs single-frame detector jitter.

3. **Absence is a feature, not a gap to be filled.** The measured A1 failure mode is that a student
   bent fully double toward the floor is missed by the detector entirely — and that is itself a
   cheating posture. So missing steps are carried as `mask == 0` and left zero in the tensor rather
   than interpolated over; a run of zeros in the mask is signal.

`cleanliness` (per plan 4.3, locked) is RECORDED, never used to drop a window. It requires phone
detections to be meaningful, so when none are supplied `cleanliness_available` is False — a window
with no phone detector must never be mistaken for a window measured to be clean.
"""



FEATS = ("dx", "dy", "h_rel", "aspect", "area_rel", "speed", "conf")
D = len(FEATS)


def _centroid(xyxy):
    x1, y1, x2, y2 = xyxy
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def _inside(pt, xyxy) -> bool:
    return xyxy[0] <= pt[0] <= xyxy[2] and xyxy[1] <= pt[1] <= xyxy[3]


def _by_sid(dets: list[dict], fps: float) -> dict[int, list[tuple]]:
    """(t_seconds, cx, cy, w, h, conf) per Student_ID, time-ordered."""
    out: dict[int, list[tuple]] = {}
    for d in dets:
        if d.get("sid", -1) < 0:
            continue
        x1, y1, x2, y2 = d["xyxy"]
        cx, cy = _centroid(d["xyxy"])
        out.setdefault(d["sid"], []).append(
            (d["f"] / fps, cx, cy, x2 - x1, y2 - y1, float(d.get("conf", 1.0))))
    for v in out.values():
        v.sort(key=lambda r: r[0])
    return out


def build_windows(dets: list[dict], seats: dict, fps: float, win_s: float = 10.0,
                  hop_s: float = 5.0, feat_hz: float = 5.0, phones: list[dict] | None = None,
                  video: str = "", phase: str = "") -> dict:
    """Sliding windows for every Student_ID.

    `win_s` is a parameter and not a constant on purpose: the corpus duration distribution that
    would fix it is under measurement, and the plan's <=10 s came from a claim that the Phase 2
    frame counts contradict. Nothing here assumes a particular length.
    """
    T = max(int(round(win_s * feat_hz)), 1)
    seats_arr = np.array(seats["seats"], dtype=float).reshape(-1, 2)
    per_sid = _by_sid(dets, fps)
    t_end_all = max((r[0] for v in per_sid.values() for r in v), default=0.0)
    ph_by_frame: dict[int, list] = {}
    for p in (phones or []):
        ph_by_frame.setdefault(p["f"], []).append(p["xyxy"])

    starts = [0.0] if t_end_all < win_s else [
        k * hop_s for k in range(int(np.floor((t_end_all - win_s) / hop_s)) + 1)]
    windows = []
    for sid, rows in sorted(per_sid.items()):
        arr = np.array(rows, dtype=float)                       # [n, 6]
        scale = float(np.median(arr[:, 4])) or 1.0              # student's own median box height
        seat = seats_arr[sid] if sid < len(seats_arr) else arr[:, 1:3].mean(axis=0)
        for w_i, t0 in enumerate(starts):
            cell = np.floor((arr[:, 0] - t0) * feat_hz).astype(int)
            keep = (cell >= 0) & (cell < T)
            if not keep.any():
                continue                                       # no observation at all: no window
            x = np.zeros((T, D), dtype=np.float32)
            mask = np.zeros(T, dtype=np.float32)
            cen = np.full((T, 2), np.nan)
            cellbox: dict[int, list] = {}
            for i in np.unique(cell[keep]):
                m = np.median(arr[keep][cell[keep] == i], axis=0)
                cx, cy, w, h, conf = m[1], m[2], m[3], m[4], m[5]
                cen[i] = (cx, cy)
                cellbox[int(i)] = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
                x[i, 0] = (cx - seat[0]) / scale                # seat-relative, scale-normalised
                x[i, 1] = (cy - seat[1]) / scale
                x[i, 2] = h / scale                             # bending down shrinks the box
                x[i, 3] = w / max(h, 1e-6)                      # leaning changes the aspect
                x[i, 4] = (w * h) / (scale * scale)
                x[i, 6] = conf
                mask[i] = 1.0
            # speed between consecutive OBSERVED cells only, so a gap is not read as a jump
            obs = np.flatnonzero(mask > 0)
            for a, b in zip(obs, obs[1:]):
                x[b, 5] = float(np.linalg.norm(cen[b] - cen[a]) / scale / (b - a))
            # cleanliness in CELLS, not raw detections: a detection count scales with fps and
            # stride, and plan 4.3 sweeps an exclusion threshold on this value across three phases
            # that need not share an fps -- a threshold on a unit that drifts per phase is not a
            # threshold. Cells are bounded by T and directly comparable.
            ph_cells: dict[int, list] = {}
            for f, boxes in ph_by_frame.items():
                i = int(np.floor((f / fps - t0) * feat_hz))
                if 0 <= i < T:
                    ph_cells.setdefault(i, []).extend(boxes)
            nph = sum(1 for i in obs
                      if any(_inside(_centroid(b), cellbox[int(i)])
                             for b in ph_cells.get(int(i), ())))
            windows.append({
                "video": video, "phase": phase, "sid": int(sid), "w_i": w_i,
                "t0": round(float(t0), 3), "t1": round(float(t0 + win_s), 3),
                "x": x, "mask": mask,
                "coverage": float(mask.mean()),
                "n_obs": int(mask.sum()),
                # recorded for audit, deliberately NOT features: absolute position and scale are
                # exactly the identity/row information the tensors are normalised to remove.
                "seat_xy": [float(seat[0]), float(seat[1])], "scale_px": scale,
                "cleanliness": int(nph),
                "cleanliness_frac": round(nph / max(int(mask.sum()), 1), 3),
                "cleanliness_available": phones is not None,
            })
    return {"windows": windows, "T": T, "D": D, "feats": list(FEATS),
            "win_s": win_s, "hop_s": hop_s, "feat_hz": feat_hz,
            "n_starts": len(starts), "duration_s": round(float(t_end_all), 2),
            "n_sids": len(per_sid), "n_windows": len(windows)}


def stack(built: dict) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """[N, T, D] tensor + [N, T] mask + aligned metadata, in deterministic order."""
    ws = built["windows"]
    if not ws:
        return (np.zeros((0, built["T"], built["D"]), np.float32),
                np.zeros((0, built["T"]), np.float32), [])
    x = np.stack([w["x"] for w in ws])
    m = np.stack([w["mask"] for w in ws])
    meta = [{k: v for k, v in w.items() if k not in ("x", "mask")} for w in ws]
    return x, m, meta


def coverage_report(built: dict) -> dict:
    """Coverage is recorded, not thresholded here. Unlike `cleanliness` (which plan 4.3 sweeps at
    training time) a zero-coverage window carries no information at all, so those are never emitted;
    everything else is handed on with its coverage attached for 4.3 to threshold and ablate."""
    ws = built["windows"]
    if not ws:
        return {"n_windows": 0}
    cov = np.array([w["coverage"] for w in ws])
    cl = np.array([w["cleanliness_frac"] for w in ws])
    return {"n_windows": len(ws), "n_sids": built["n_sids"], "T": built["T"], "D": built["D"],
            "duration_s": built["duration_s"], "n_starts": built["n_starts"],
            "coverage_mean": round(float(cov.mean()), 3),
            "coverage_p05": round(float(np.percentile(cov, 5)), 3),
            "coverage_median": round(float(np.median(cov)), 3),
            "coverage_min": round(float(cov.min()), 3),
            "frac_coverage_below_0.5": round(float((cov < 0.5).mean()), 3),
            "cleanliness_available": bool(ws[0]["cleanliness_available"]),
            "cleanliness_frac_mean": round(float(cl.mean()), 3),
            "frac_windows_with_phone": round(float((cl > 0).mean()), 3)}
# ==============================================================================================
# ---- notebooks/kaggle/examcheat_windows/runner.py ----
# ==============================================================================================
"""Phase 4.1 verification ON KAGGLE: detect -> track -> seats -> Student_ID -> windows -> tensors.

Produces the actual training artefact for 4.2/4.3 (one .npz per video) and answers the one design
question 4.1 cannot answer locally: how long should a window be.

Three things this measures:

  A. WINDOW LENGTH SWEEP -- win_s over {5, 10, 15, 20} s on the same videos, reporting window count
     and coverage for each. The plan fixed <=10 s on the strength of "only 2.9% of tier-1 videos
     reach 15 s", but the Phase 2 frame counts imply 8 of 10 sampled videos run 17-30 s
     (n_frames_read * stride / fps, and max_frames was never hit so every video reached EOF). A
     separate kernel is auditing the true duration distribution; this one settles the question the
     way that actually matters regardless of who is right, by measuring the trade-off directly:
     longer windows see more context but yield fewer, sparser windows per video.

  B. COVERAGE AND CLEANLINESS DISTRIBUTIONS per phase, which is 4.1's stated verify step.
     `cleanliness` cannot be measured yet -- the phone detector (3.4) is still being built, and
     COCO cell-phone is measured unusable at ~40-50% recall -- so it is reported as
     `cleanliness_available: false` rather than as zero. A window with no phone detector must never
     be recorded as a window measured to be clean.

  C. VISUAL EVIDENCE -- feature-tensor heatmaps for the highest- and lowest-motion windows, which
     is 4.1's "copy-vs-normal sequence visualized". There are no behaviour labels on tier 1, so
     these are candidates ranked by lateral displacement, not confirmed copying. Labelled as such.

Outputs: windows_*.npz, win_*.png, phase41_windows.json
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
MAX_FRAMES, STRIDE = 600, 2               # Kaggle CPU measured 0.297 s/frame for YOLO11n @1280
PER_PHASE = 5                             # 15 single passes ~= run 1's 20 passes / 30 min
WIN_SWEEP = (5.0, 10.0, 15.0, 20.0)
FEAT_HZ = 5.0
KEEP_WIN_S = 10.0                         # the length whose tensors get saved for 4.2/4.3
MERGE_FRACS = (0.4, 0.5, 0.6, 0.75, 0.9, 1.1)
DEFAULT_MF = 0.9
N_FIG = 2                                 # videos that get feature-heatmap figures


def bootstrap() -> None:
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
    """All videos for a phase, deduped by filename. is_corrupt() is phase-aware: only V5/DSC_0163.MOV
    is dead; the V3 copy decodes 342/342 frames and the old bare-name skip discarded it."""
    seen, out = set(), []
    for p in sorted((root / ph).rglob("*")):
        if p.suffix.lower() in VID_EXT and not is_corrupt(p) and p.name not in seen:
            seen.add(p.name)
            out.append(p)
    return out


def pick_merge_frac(dets: list[dict], n_frames: int) -> tuple[float, list[dict]]:
    """Smallest merge_frac reaching the n_seats plateau; collisions kept as a hard veto. Same rule
    as the Phase 2 runner -- see its sweep_merge_frac docstring for why it replaced the collision
    rule (cannot-link makes collisions constant in merge_frac, so they can no longer select it)."""
    table = []
    for mf in MERGE_FRACS:
        s = build_seats(dets, merge_frac=mf)
        m = id_metrics(dets, s, n_frames)
        table.append({"merge_frac": mf, "n_seats": s["n_seats"],
                      "seat_pitch_px": round(s["seat_pitch_px"], 1),
                      "sid_collisions": m["sid_collisions"],
                      "peak_concurrent": m["peak_concurrent"],
                      "seats_per_peak": m["seats_per_peak"]})
    ok = [r for r in table if r["sid_collisions"] == 0]
    if not ok:
        return DEFAULT_MF, table
    floor = min(r["n_seats"] for r in ok)
    return min(r["merge_frac"] for r in ok if r["n_seats"] == floor), table


def figure(built: dict, path: Path, title: str) -> str | None:
    """Feature heatmaps: the 2 highest- and 2 lowest-lateral-motion windows. Ranked candidates, NOT
    labels -- tier 1 has no behaviour annotations."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:                                                     # noqa: BLE001
        return None
    ws = [w for w in built["windows"] if w["n_obs"] >= 5]
    if len(ws) < 2:
        return None
    ws.sort(key=lambda w: float(np.abs(w["x"][:, 0]).max()), reverse=True)
    sel = ws[:2] + ws[-2:]
    fig, axes = plt.subplots(1, len(sel), figsize=(4 * len(sel), 3.4))
    for ax, w in zip(np.atleast_1d(axes), sel):
        ax.imshow(w["x"].T, aspect="auto", interpolation="nearest", cmap="coolwarm",
                  vmin=-2, vmax=2)
        ax.set_yticks(range(built["D"]))
        ax.set_yticklabels(built["feats"], fontsize=7)
        ax.set_xlabel(f"sid{w['sid']} t{w['t0']:.0f}s  cov {w['coverage']:.2f}\n"
                      f"max|dx| {float(np.abs(w['x'][:, 0]).max()):.2f}", fontsize=8)
    fig.suptitle(f"{title} -- 2 highest / 2 lowest lateral motion (candidates, unlabelled)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return str(path)


def main() -> None:
    t0 = time.time()
    bootstrap()
    root = find_root()
    per_phase = {ph: vids_of(root, ph) for ph in PHASES}
    print(f"root={root}", flush=True)
    for ph, v in per_phase.items():
        print(f"  {ph}: {len(v)} videos", flush=True)

    picks = []
    for ph in PHASES:
        v = per_phase[ph]
        idx = dict.fromkeys(int(round(i * (len(v) - 1) / max(PER_PHASE - 1, 1)))
                            for i in range(PER_PHASE))
        picks += [(ph, v[i]) for i in idx if v]
    print(f"\n[4.1] {len(picks)} videos, win_sweep={WIN_SWEEP}s feat_hz={FEAT_HZ} "
          f"max_frames={MAX_FRAMES} stride={STRIDE} cpu", flush=True)

    rep = {"config": {"per_phase": PER_PHASE, "max_frames": MAX_FRAMES, "stride": STRIDE,
                      "win_sweep": WIN_SWEEP, "feat_hz": FEAT_HZ, "keep_win_s": KEEP_WIN_S,
                      "merge_fracs": MERGE_FRACS, "root": str(root),
                      "cleanliness_available": False,
                      "cleanliness_note": "phone detector (3.4) not built yet; COCO cell-phone is "
                                          "measured unusable at ~40-50% recall. Windows carry "
                                          "cleanliness_available=false, NOT cleanliness=0."},
           "videos": [], "figures": [], "npz": []}

    for ph, p in picks:
        rec = {"phase": ph, "file": p.name}
        t = time.time()
        try:
            tr = track_video(str(p), imgsz=1280, conf=0.25, stride=STRIDE, max_frames=MAX_FRAMES,
                             stabilize=True, device="cpu")
            mf, table = pick_merge_frac(tr["dets"], tr["n_frames_read"])
            seats = build_seats(tr["dets"], merge_frac=mf)
            dets = assign_student_ids(tr["dets"], seats)
            m = id_metrics(dets, seats, tr["n_frames_read"])
            # duration measured by decoding, not from CAP_PROP_FRAME_COUNT which is unreliable on
            # these .MOV files: n_frames_read counts stride-filtered frames and max_frames was not
            # hit, so the video ran to EOF.
            rec.update({"n_frames_read": tr["n_frames_read"], "fps": tr["fps"],
                        "duration_s": round(tr["n_frames_read"] * STRIDE / max(tr["fps"], 1e-6), 2),
                        "n_dets": len(tr["dets"]), "n_track_ids": tr["n_track_ids"],
                        "merge_frac_used": mf, "n_seats": seats["n_seats"],
                        "seat_pitch_px": round(seats["seat_pitch_px"], 1),
                        "peak_concurrent": m["peak_concurrent"],
                        "seats_per_peak": m["seats_per_peak"],
                        "cannot_link_pairs": seats["cannot_link_pairs"],
                        "merge_sweep": table, "sweep": {}})
            for ws_ in WIN_SWEEP:
                b = build_windows(dets, seats, tr["fps"], win_s=ws_, hop_s=ws_ / 2,
                                  feat_hz=FEAT_HZ, video=p.name, phase=ph)
                rec["sweep"][str(ws_)] = coverage_report(b)
                if ws_ == KEEP_WIN_S:
                    x, msk, meta = stack(b)
                    f = OUT / f"windows_{ph}_{p.stem}.npz"
                    np.savez_compressed(f, x=x, mask=msk, meta=json.dumps(meta),
                                        feats=np.array(b["feats"]))
                    rep["npz"].append({"file": str(f), "shape": list(x.shape)})
                    rec["kept_shape"] = list(x.shape)
                    if len(rep["figures"]) < N_FIG:
                        g = figure(b, OUT / f"win_{ph}_{p.stem}.png", f"{ph}/{p.name}")
                        if g:
                            rep["figures"].append(g)
        except Exception as e:                                            # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}"
            rep["videos"].append(rec)
            print(f"  {ph}/{p.name}: FAILED {rec['error']}", flush=True)
            continue
        rep["videos"].append(rec)
        sw = " ".join(f"{k}s:{v['n_windows']}/{v['coverage_mean']:.2f}"
                      for k, v in rec["sweep"].items())
        print(f"  {ph}/{p.name}: {rec['duration_s']:5.1f}s seats={rec['n_seats']} "
              f"peak={rec['peak_concurrent']} s/pk={rec['seats_per_peak']} mf={mf} "
              f"pitch={rec['seat_pitch_px']:.0f} win[{sw}] {time.time()-t:.0f}s", flush=True)

    ok = [v for v in rep["videos"] if "error" not in v]
    # per-(phase, win_s) aggregate: the window-length trade-off, which is the point of the sweep
    agg = {}
    for ws_ in WIN_SWEEP:
        k = str(ws_)
        for ph in list(PHASES) + ["ALL"]:
            sel = [v for v in ok if ph in (v["phase"], "ALL")]
            if not sel:
                continue
            nw = [v["sweep"][k]["n_windows"] for v in sel]
            cv = [v["sweep"][k]["coverage_mean"] for v in sel]
            lo = [v["sweep"][k]["frac_coverage_below_0.5"] for v in sel]
            agg[f"{ph}@{k}s"] = {"n_videos": len(sel), "windows_total": int(np.sum(nw)),
                                 "windows_per_video": round(float(np.mean(nw)), 2),
                                 "coverage_mean": round(float(np.mean(cv)), 3),
                                 "frac_windows_coverage_below_0.5": round(float(np.mean(lo)), 3)}
    rep["window_length_tradeoff"] = agg
    rep["duration_s_measured"] = sorted(round(v["duration_s"], 1) for v in ok)
    rep["n_ok"], rep["elapsed_s"] = len(ok), round(time.time() - t0, 1)
    (OUT / "phase41_windows.json").write_text(json.dumps(rep, indent=1, default=str))

    print("\n[window length trade-off]  windows/video and mean coverage", flush=True)
    for k, v in agg.items():
        print(f"  {k:10s} n={v['n_videos']:2d} total={v['windows_total']:4d} "
              f"per_video={v['windows_per_video']:6.2f} cov={v['coverage_mean']:.3f} "
              f"low_cov_frac={v['frac_windows_coverage_below_0.5']:.3f}", flush=True)
    print(f"\ndurations measured: {rep['duration_s_measured']}", flush=True)
    print(f"npz saved: {len(rep['npz'])}, figures: {len(rep['figures'])}", flush=True)
    print(f"done {rep['n_ok']}/{len(picks)} videos in {rep['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
