# GENERATED -- edit runner.py and rerun build_kernel.py; do not hand-edit.
# Sources: pipeline/{stabilize,track,seats,windows}.py + runner.py, imports hoisted to the top.
# Kaggle uploads one code file per script kernel, so the pipeline package cannot be imported.

from __future__ import annotations

import os

# Kaggle hands out a T4 (sm_75) or a P100 (sm_60) nondeterministically and its preinstalled torch
# is built sm_70+, so on a P100 every CUDA launch dies with cudaErrorNoKernelImageForDevice while
# torch.cuda.is_available() still returns True. Two runs already died this way.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import collections, itertools, json, os, subprocess, sys, time
import cv2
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
# ---- notebooks/kaggle/examcheat_tier2/runner.py ----
# ==============================================================================================
"""Plan 4.2's training set: ExamCheat tier 2 (83 real-hall 224x224 crops) -> labelled tensors.

This is the ONLY labelled behaviour data the project has, so this kernel's job is to turn it into
the exact artefact 4.2 trains on: one `.npz` per crop holding `[N, T, D]` window tensors, a `[N, T]`
mask, and a binary label per row.

Four things decide whether that artefact is worth anything, and all four are MEASURED here.

  A. WHICH 83 FILES. The dataset ships 150 crops in one flat directory and the promised CSV
     annotations do not exist -- labels live only in the filename prefix. The 67 crops that must be
     excluded (one actor, one outfit, one red chair, and all of them cheating) are separated from
     the 83 real-hall ones by FPS ALONE: measured in reports/examcheat_crop_confound.json, the
     real-hall crops are 59.94 fps (same camera as tier 1) and every staged crop is 25/29/30 fps.
     So selection is `fps >= FPS_REAL_HALL_MIN`, re-measured from the decoder here, and the
     resulting class histogram is diffed against EXPECT. A mismatch is printed as a DISCREPANCY,
     not silently absorbed.

  B. DOES THE DETECTOR SEE ANYTHING AT 224x224. This is the headline risk. Every downstream number
     is void if YOLO11n finds ~0 persons in a 224 px frame, so `probe_imgsz` measures
     persons-per-frame and the fraction of frames containing a person at three inference sizes
     before the full pass runs, and the pass runs at whichever size actually detected the most.

  C. ONE SEAT IS NOT A SEAT MAP. A 224x224 crop is one student filling the frame, so seats.py's
     "seat position = identity" degenerates. Concretely: with no frame holding two tracks its pitch
     estimator returns 0.0 -> merge_px 0.0 -> every ByteTrack fragment of the ONE student becomes
     its own seat, which would shatter a single crop into several fake students each holding a
     partial window. `seats_for_crop` measures that case and collapses it, and reports what the
     unmodified estimator would have produced (`n_seats_raw`) so the collapse is auditable.
     windows.py already normalises absolute position and scale out of the tensor, so with one seat
     `dx`/`dy` simply become displacement from the student's own median position -- still meaningful
     (that is what leaning to a neighbour looks like), just no longer inter-seat.

  D. HOW 4.2 SPLITS IT. `phase` cannot: all 83 crops are the same phase, and the source video per
     crop is unknown (plan, open items). So each crop also carries an appearance `group` -- the
     connected components of a 0.90 cosine over 16x16 thumbnail signatures, the same grid and
     threshold data/audit.py and the verify kernel used -- so 4.2 can hold out whole groups instead
     of leaking near-duplicate crops of one student across the split.

`cleanliness` stays unavailable: the phone detector (3.4) is not wired in, so `phones` is never
passed and every window carries `cleanliness_available=False`. A window with no phone detector must
never be recorded as a window measured to be clean.

Outputs: tier2_<stem>.npz per crop (x [N,T,D], mask [N,T], label, group, dominant, meta) +
phase42_tier2.json
"""

# Kaggle hands out a T4 (sm_75) or a P100 (sm_60) nondeterministically and its preinstalled torch is
# built sm_70+, so on a P100 every CUDA launch dies with cudaErrorNoKernelImageForDevice while
# torch.cuda.is_available() still returns True and lies. Two runs already died this way.
os.environ["CUDA_VISIBLE_DEVICES"] = ""



cv2.setNumThreads(4)
# Overridable so the SHIPPED code is what gets smoke-tested locally, not a copy of it.
IN_ROOT = Path(os.environ.get("TIER2_IN", "/kaggle/input"))
OUT = Path(os.environ.get("TIER2_OUT", "/kaggle/working"))
LIMIT = int(os.environ.get("TIER2_LIMIT", "0"))       # >0: cap crops (smoke test only)

CROP_DIR = "sample_of_our"          # <root>/sample_of_our..._224x224_cropped_clips/224x224_.../*.mp4
PHASE = "crops224_real_hall"        # constant across tier 2 -- see (D): use `group`, not `phase`
FPS_REAL_HALL_MIN = 45.0            # real hall 59.94 vs staged 25/29/30 -- the only separator
CHEAT_CLS, NORMAL_CLS = ("c", "g", "m"), ("n", "nor")
EXPECT = {"c": 4, "g": 9, "m": 15, "n": 28, "nor": 27}     # examcheat_crop_confound.json, n=83
WIN_S, HOP_S, FEAT_HZ = 10.0, 5.0, 5.0                     # plan 4.1: windows are <=10 s
WIN_SWEEP = (5.0, 10.0)             # reported only; costs nothing (pure numpy, no re-decode)
SAMPLE_HZ = 10.0                    # 2 frames per 5 Hz cell to take a median over
CONF = 0.25
# 400 = guard only; the longest tier-2 crop is 11.95 s, i.e. 120 frames at SAMPLE_HZ. Overridable
# so the local smoke test can run the shipped code over a couple of seconds per crop.
MAX_FRAMES = int(os.environ.get("TIER2_MAXF", "400"))
IMGSZ_PROBE = (224, 640, 1280)
N_PROBE = 4
DEFAULT_MF = 0.9                    # only used when a crop provably shows >=2 people at once
SCENE_T, SIG_N, SIG_G = 0.90, 3, 16                        # group clustering; see (D)
SCENE_T_SWEEP = (0.90, 0.95, 0.98)  # reported: 0.90 chains transitively, so the choice needs numbers
# The crop is a per-STUDENT window, not a camera view: phase correlation would lock onto the
# student (the dominant moving content) and subtract exactly the motion the behaviour head needs.
# probe_imgsz measures what the stabiliser reports here so this is a number, not an opinion.
STABILIZE = False


def bootstrap() -> None:
    for mod in ("ultralytics", "lap"):
        try:
            __import__(mod)
        except ImportError:
            print(f"installing {mod} ...", flush=True)
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", mod], check=False)


def find_crops() -> list[Path]:
    """The mount is NOT /kaggle/input/<slug>; it nests, and yields each file more than once. Dedupe
    by filename (crop names are unique across the flat crop directory)."""
    seen, out = set(), []
    for p in sorted(IN_ROOT.rglob("*.mp4")):
        if not any(part.startswith(CROP_DIR) for part in p.parts) or p.name in seen:
            continue                 # V1/V2 also hold .mp4 files: match on the crop directory
        seen.add(p.name)
        out.append(p)
    if not out:
        sys.exit(f"no 224x224 crops found under {IN_ROOT} (looked for a '{CROP_DIR}*' directory)")
    return out


def label_of(stem: str) -> tuple[str, int]:
    """Prefix is the leading ALPHABETIC run, so `nor42` -> `nor` and not `n`. Both happen to be
    normal, but the class histogram that verifies the selection needs the real prefix."""
    cls = "".join(itertools.takewhile(str.isalpha, stem))
    return cls, 1 if cls in CHEAT_CLS else (0 if cls in NORMAL_CLS else -1)


def probe(p: Path) -> dict:
    """Decoder truth, not filename truth: fps is what selects tier 2, so it must be measured."""
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        return {"file": p.name, "error": "cv2 could not open"}
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps, nf = float(cap.get(cv2.CAP_PROP_FPS) or 0.0), int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    sig, idx = [], np.linspace(0, max(nf - 1, 0), SIG_N).astype(int)
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if ok else np.zeros((h or 1, w or 1), np.uint8)
        sig.append(cv2.resize(g, (SIG_G, SIG_G), interpolation=cv2.INTER_AREA).ravel())
    cap.release()
    cls, lab = label_of(p.stem)
    return {"file": p.name, "cls": cls, "label": lab, "w": w, "h": h, "fps": round(fps, 2),
            "n_frames": nf, "dur_s": round(nf / fps, 2) if fps else 0.0,
            "sig": np.concatenate(sig).astype(np.float32)}


def groups_of(metas: list[dict], thr: float = SCENE_T) -> list[int]:
    """Connected components of cosine >= thr over the thumbnail signatures -> group id per crop.
    Union-find, not clustering: leakage is transitive (a ~ b, b ~ c means all three are one group).
    That transitivity is also the risk -- measured on the real 83, thr=0.90 chains 30 crops into one
    component -- so the threshold is swept in the report and each crop's raw signature is saved in
    its .npz, letting 4.2 regroup without re-decoding anything."""
    s = np.stack([m["sig"] for m in metas])
    s = s / np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-9)
    parent = list(range(len(s)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in zip(*np.where(np.triu(s @ s.T >= thr, 1))):
        parent[find(int(i))] = find(int(j))
    root = {}
    return [root.setdefault(find(i), len(root)) for i in range(len(s))]


def stride_for(fps: float) -> int:
    """Sample on a PHYSICAL grid: ~SAMPLE_HZ regardless of the file's fps, so a feature cell always
    aggregates the same amount of real time (windows.py design decision 2)."""
    return max(1, int(round(fps / SAMPLE_HZ))) if fps > 0 else 1


def _cen(b) -> tuple[float, float]:
    return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0


def probe_imgsz(metas: list[dict], paths: dict) -> tuple[int, list[dict]]:
    """(B) + the STABILIZE evidence. 224x224 is 5.7x below the 1280 px the tier-1 detector was
    measured at, so whether a person is found at all is an open question -- answered here at three
    inference sizes, on crops spread across the classes. `stabilize=True` ONLY here, to measure the
    translation phase correlation reports on a crop whose dominant content is the student."""
    table = []
    for imgsz in IMGSZ_PROBE:
        ppf, lat, off, nz = [], [], [], 0
        for m in metas:
            tr = track_video(str(paths[m["file"]]), imgsz=imgsz, conf=CONF,
                             stride=stride_for(m["fps"]), max_frames=MAX_FRAMES,
                             stabilize=True, device="cpu")
            per = collections.Counter(d["f"] for d in tr["dets"])
            ppf += [per.get(f, 0) for f in tr["offsets"]]        # frames with 0 dets count as 0
            lat.append(tr["latency_s"]["median"])
            off += [max(abs(o[0]), abs(o[1])) for o in tr["offsets"].values()]
            nz += int(len(tr["dets"]) == 0)
        a = np.array(ppf, dtype=float)
        table.append({"imgsz": imgsz, "n_crops": len(metas), "n_frames": len(a),
                      "persons_per_frame_mean": round(float(a.mean()), 3),
                      "persons_per_frame_max": int(a.max()) if len(a) else 0,
                      "frac_frames_with_person": round(float((a > 0).mean()), 3),
                      "frac_frames_multi_person": round(float((a > 1).mean()), 3),
                      "crops_with_zero_dets": nz,
                      "latency_median_s": round(float(np.median(lat)), 3),
                      "stab_offset_px_p95": round(float(np.percentile(off, 95)), 1),
                      "stab_offset_px_max": round(float(np.max(off)), 1)})
        r = table[-1]
        print(f"  imgsz {imgsz:4d}: persons/frame {r['persons_per_frame_mean']:.3f} "
              f"frames_with_person {r['frac_frames_with_person']:.3f} "
              f"zero_det_crops {nz}/{len(metas)} {r['latency_median_s']:.3f}s/frame "
              f"stab_off p95/max {r['stab_offset_px_p95']}/{r['stab_offset_px_max']}px", flush=True)
    best = max(table, key=lambda r: (r["frac_frames_with_person"], -r["imgsz"]))
    return best["imgsz"], table


def seats_for_crop(dets: list[dict]) -> tuple[dict, dict, bool]:
    """(C). Build the seat map normally for its diagnostics, then collapse to ONE seat when the crop
    provably never shows two people at once. `peak_concurrent >= 2` is a hard physical fact (two
    tracks in one frame are two people), so those crops keep the real multi-seat map."""
    s = build_seats(dets, merge_frac=DEFAULT_MF)
    diag = {"n_tracks": s["n_tracks"], "n_seats_raw": s["n_seats"],
            "peak_concurrent": s["peak_concurrent"], "pitch_px_raw": round(s["seat_pitch_px"], 1)}
    if not dets or s["peak_concurrent"] >= 2:
        return s, diag, False
    c = np.median(np.array([_cen(d["xyxy"]) for d in dets]), axis=0)
    return ({"seats": [c.tolist()], "track_to_seat": {t: 0 for t in s["track_to_seat"]},
             "seat_pitch_px": 0.0, "merge_px": 0.0, "n_tracks": s["n_tracks"], "n_seats": 1,
             "peak_concurrent": s["peak_concurrent"], "cannot_link_pairs": 0}, diag, True)


def main() -> None:
    t0 = time.time()
    bootstrap()
    paths = {p.name: p for p in find_crops()}
    metas = [probe(p) for p in paths.values()]
    bad = [m for m in metas if "error" in m]
    sel = sorted((m for m in metas if "error" not in m
                  and m["fps"] >= FPS_REAL_HALL_MIN and m["label"] >= 0),
                 key=lambda m: m["file"])
    for gid, m in zip(groups_of(sel) if sel else [], sel):
        m["group"] = gid
    counts = collections.Counter(m["cls"] for m in sel)
    n_ch = sum(1 for m in sel if m["label"] == 1)
    disc = {k: {"expected": EXPECT.get(k, 0), "found": counts.get(k, 0)}
            for k in set(EXPECT) | set(counts) if EXPECT.get(k, 0) != counts.get(k, 0)}
    print(f"root={IN_ROOT}  crops found={len(paths)} unreadable={len(bad)}  "
          f"tier-2 selected={len(sel)} (fps>={FPS_REAL_HALL_MIN})", flush=True)
    print(f"labels from filename prefix: {dict(sorted(counts.items()))} -> "
          f"cheat={n_ch} normal={len(sel) - n_ch}", flush=True)
    if disc or len(sel) != 83 or n_ch != 28:
        print(f"\n*** DISCREPANCY *** expected 83 crops / 28 cheat / 55 normal and "
              f"{EXPECT}; got {len(sel)} / {n_ch} / {len(sel) - n_ch}. Per-class: {disc}\n",
              flush=True)
    sizes = collections.Counter((m["w"], m["h"]) for m in sel)
    gsz = collections.Counter(collections.Counter(m["group"] for m in sel).values())
    gsweep = {}
    for thr in SCENE_T_SWEEP:
        g = groups_of(sel, thr) if sel else []
        c = collections.Counter(g)
        gsweep[str(thr)] = {"n_groups": len(c), "largest_group": max(c.values(), default=0),
                            "singletons": sum(1 for v in c.values() if v == 1)}
    print(f"resolutions={dict(sizes)}  groups@{SCENE_T}={len({m['group'] for m in sel})} "
          f"(size->count {dict(sorted(gsz.items()))})", flush=True)
    print(f"  group threshold sweep: {gsweep}", flush=True)
    if LIMIT:
        # evenly spaced, not the first N, so a smoke run still sees both labels and both prefixes
        sel = [sel[i] for i in dict.fromkeys(np.linspace(0, len(sel) - 1, LIMIT).astype(int))]
        print(f"LIMIT={LIMIT}: smoke run on {[m['file'] for m in sel]}", flush=True)

    pidx = np.linspace(0, len(sel) - 1, min(N_PROBE, len(sel))).astype(int)
    print(f"\n[B] detector on 224x224, imgsz sweep {IMGSZ_PROBE} on "
          f"{[sel[i]['file'] for i in dict.fromkeys(pidx)]}", flush=True)
    imgsz, itab = probe_imgsz([sel[i] for i in dict.fromkeys(pidx)], paths)
    print(f"  -> running the full pass at imgsz={imgsz}", flush=True)

    rep = {"config": {"in_root": str(IN_ROOT), "phase": PHASE, "win_s": WIN_S, "hop_s": HOP_S,
                      "feat_hz": FEAT_HZ, "win_sweep": WIN_SWEEP, "sample_hz": SAMPLE_HZ,
                      "conf": CONF, "imgsz_selected": imgsz, "imgsz_probe": IMGSZ_PROBE,
                      "stabilize": STABILIZE, "default_merge_frac": DEFAULT_MF,
                      "fps_real_hall_min": FPS_REAL_HALL_MIN, "scene_t": SCENE_T,
                      "cleanliness_available": False,
                      "cleanliness_note": "phone detector (3.4) not built; COCO cell-phone measured "
                                          "unusable at ~40-50% recall. Windows carry "
                                          "cleanliness_available=false, NOT cleanliness=0."},
           "selection": {"n_crops_in_dir": len(paths), "unreadable": [m["file"] for m in bad],
                         "n_selected": len(sel), "cheat": n_ch, "normal": len(sel) - n_ch,
                         "per_class": dict(sorted(counts.items())), "expected_per_class": EXPECT,
                         "discrepancy": disc, "resolutions": {f"{k[0]}x{k[1]}": v
                                                              for k, v in sizes.items()},
                         "files": [m["file"] for m in sel],
                         "n_groups": len({m["group"] for m in sel}),
                         "group_size_hist": {str(k): v for k, v in sorted(gsz.items())},
                         "group_threshold_sweep": gsweep},
           "imgsz_probe": itab, "crops": [], "npz": []}

    xs, ys, ds, feats = [], [], [], []
    for m in sel:
        rec = {k: m[k] for k in ("file", "cls", "label", "fps", "dur_s", "n_frames", "group")}
        t = time.time()
        try:
            tr = track_video(str(paths[m["file"]]), imgsz=imgsz, conf=CONF,
                             stride=stride_for(m["fps"]), max_frames=MAX_FRAMES,
                             stabilize=STABILIZE, device="cpu")
            per = collections.Counter(d["f"] for d in tr["dets"])
            ppf = np.array([per.get(f, 0) for f in tr["offsets"]], dtype=float)
            seats, diag, collapsed = seats_for_crop(tr["dets"])
            dets = assign_student_ids(tr["dets"], seats)
            rec.update({"n_frames_read": tr["n_frames_read"], "stride": tr["stride"],
                        "n_dets": len(tr["dets"]), "n_track_ids": tr["n_track_ids"],
                        "persons_per_frame_mean": round(float(ppf.mean()), 3),
                        "persons_per_frame_max": int(ppf.max()) if len(ppf) else 0,
                        "frac_frames_with_person": round(float((ppf > 0).mean()), 3),
                        "seat_diag": diag, "seats_collapsed_to_one": collapsed,
                        "n_seats": seats["n_seats"], "sweep": {}})
            if dets and seats["seats"]:
                rec["id_metrics"] = {k: id_metrics(dets, seats, tr["n_frames_read"])[k]
                                     for k in ("sid_collisions", "occupancy_frac_median",
                                               "max_gap_frames", "seats_per_peak")}
            for ws in WIN_SWEEP:
                # phones deliberately NOT passed -> cleanliness_available=False on every window
                b = build_windows(dets, seats, tr["fps"], win_s=ws, hop_s=ws / 2, feat_hz=FEAT_HZ,
                                  video=m["file"], phase=PHASE)
                rec["sweep"][str(ws)] = coverage_report(b)
                if ws != WIN_S:
                    continue
                x, msk, meta = stack(b)
                # A crop is ONE labelled bag (the label is crop-level, from the filename), and
                # measured on the real crops some crops yield 2 sids -- a neighbour's body edges
                # into the 224 px window. Those rows inherit the crop's label, which is label noise
                # on the wrong person, so the sid holding the most observations is flagged: 4.2 can
                # either drop the rest or rely on MIL over the bag, but it must be able to tell.
                dom = max(((md["sid"], md["n_obs"]) for md in meta), key=lambda r: r[1],
                          default=(-1, 0))[0]
                for md in meta:
                    md.update({k: m[k] for k in ("cls", "label", "group", "fps", "dur_s")})
                    md["source_file"] = m["file"]
                    md["is_dominant_sid"] = bool(md["sid"] == dom)
                f = OUT / f"tier2_{Path(m['file']).stem}.npz"
                np.savez_compressed(f, x=x, mask=msk, meta=json.dumps(meta),
                                    feats=np.array(b["feats"]),
                                    label=np.full(len(meta), m["label"], np.int64),
                                    group=np.full(len(meta), m["group"], np.int64),
                                    dominant=np.array([md["is_dominant_sid"] for md in meta]),
                                    sig=m["sig"])       # so 4.2 can regroup at any threshold
                rec["kept_shape"] = list(x.shape)
                rep["npz"].append({"file": str(f), "shape": list(x.shape), "label": m["label"],
                                   "group": m["group"]})
                feats = b["feats"]
                xs += [w for w in x]
                ys += [m["label"]] * len(x)
                ds += [md["is_dominant_sid"] for md in meta]
        except Exception as e:                                                # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}"
            print(f"  {m['file']}: FAILED {rec['error']}", flush=True)
        rep["crops"].append(rec)
        if "error" not in rec:
            c10 = rec["sweep"][str(WIN_S)]
            print(f"  {m['file']:11s} y={m['label']} g{m['group']:<3d} {m['dur_s']:5.2f}s "
                  f"ppf={rec['persons_per_frame_mean']:.2f} seen={rec['frac_frames_with_person']:.2f} "
                  f"tracks={rec['n_track_ids']} seats={rec['n_seats']}"
                  f"{'(collapsed from ' + str(rec['seat_diag']['n_seats_raw']) + ')' if rec['seats_collapsed_to_one'] else ''} "
                  f"win={c10['n_windows']} cov={c10.get('coverage_mean', 0):.2f} "
                  f"{time.time() - t:.0f}s", flush=True)

    ok = [c for c in rep["crops"] if "error" not in c]
    ppf = np.array([c["persons_per_frame_mean"] for c in ok]) if ok else np.zeros(0)
    seen = np.array([c["frac_frames_with_person"] for c in ok]) if ok else np.zeros(0)
    agg = {"n_ok": len(ok), "n_failed": len(rep["crops"]) - len(ok),
           "crops_with_zero_dets": int((ppf == 0).sum()),
           "persons_per_frame_mean": round(float(ppf.mean()), 3) if len(ppf) else None,
           "persons_per_frame_median": round(float(np.median(ppf)), 3) if len(ppf) else None,
           "persons_per_frame_min": round(float(ppf.min()), 3) if len(ppf) else None,
           "persons_per_frame_max": round(float(ppf.max()), 3) if len(ppf) else None,
           "frac_frames_with_person_mean": round(float(seen.mean()), 3) if len(seen) else None,
           "frac_frames_with_person_min": round(float(seen.min()), 3) if len(seen) else None,
           "n_crops_seats_collapsed": sum(1 for c in ok if c["seats_collapsed_to_one"]),
           "n_crops_multi_seat": sum(1 for c in ok if c["n_seats"] > 1),
           "seats_raw_gt_1": sum(1 for c in ok if c["seat_diag"]["n_seats_raw"] > 1)}
    for ws in WIN_SWEEP:
        s = [c["sweep"][str(ws)] for c in ok if str(ws) in c["sweep"]]
        nw = [r["n_windows"] for r in s]
        cv = [r["coverage_mean"] for r in s if r["n_windows"]]
        agg[f"win_{ws}s"] = {"windows_total": int(np.sum(nw)),
                             "windows_per_crop": round(float(np.mean(nw)), 2) if nw else 0,
                             "crops_with_zero_windows": int(sum(1 for n in nw if n == 0)),
                             "coverage_mean": round(float(np.mean(cv)), 3) if cv else None,
                             "coverage_min": round(float(np.min(cv)), 3) if cv else None}
    if xs:
        a, yy = np.stack(xs), np.array(ys)
        agg["tensor_shape_all"] = list(a.shape)
        agg["label_counts_windows"] = {"cheat": int((yy == 1).sum()), "normal": int((yy == 0).sum())}
        agg["windows_on_dominant_sid"] = int(np.sum(ds))
        # per-class temporal variability per feature: the cheapest measurable answer to "do the
        # labels correspond to anything in these features", reported as numbers not a claim.
        if (yy == 1).any() and (yy == 0).any():
            agg["per_class_feature_std"] = {
                nm: {"cheat": round(float(a[yy == 1][:, :, i].std()), 4),
                     "normal": round(float(a[yy == 0][:, :, i].std()), 4)}
                for i, nm in enumerate(feats)}
        else:
            agg["per_class_feature_std"] = "not measured: only one class present in this run"
    rep["aggregate"] = agg
    rep["elapsed_s"] = round(time.time() - t0, 1)
    (OUT / "phase42_tier2.json").write_text(json.dumps(rep, indent=1, default=str))

    print(f"\n[HEADLINE] detector on 224x224 crops at imgsz={imgsz}: "
          f"persons/frame mean {agg['persons_per_frame_mean']} "
          f"(min {agg['persons_per_frame_min']}, max {agg['persons_per_frame_max']}), "
          f"frames containing a person {agg['frac_frames_with_person_mean']}, "
          f"crops with ZERO detections {agg['crops_with_zero_dets']}/{len(ok)}", flush=True)
    for k in ("n_crops_seats_collapsed", "n_crops_multi_seat", "seats_raw_gt_1"):
        print(f"  {k}: {agg[k]}", flush=True)
    for ws in WIN_SWEEP:
        print(f"  win_s={ws}: {agg[f'win_{ws}s']}", flush=True)
    print(f"  tensor {agg.get('tensor_shape_all')} labels {agg.get('label_counts_windows')} "
          f"npz={len(rep['npz'])} cleanliness_available=False", flush=True)
    print(f"done {len(ok)}/{len(rep['crops'])} crops in {rep['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
