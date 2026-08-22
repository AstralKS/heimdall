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

from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform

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


if __name__ == "__main__":
    RPITCH, CPITCH, ROWS, COLS = 140, 200, 3, 4

    def synth(frags: int, n_frames: int = 60, seed: int = 0):
        """`frags` = tracks per seat. frags=1 is a perfect tracker; the Phase 2 Kaggle A/B measured
        57 tracks for ~13 students on `DSC_0030`, i.e. frags~4, which is what broke the old pitch
        estimator. Fragments are consecutive time slices, so they never share a frame — that is what
        makes them merge candidates, and co-occurring people never are."""
        rng = np.random.default_rng(seed)
        truth = [(300 + c * CPITCH, 200 + r * RPITCH) for r in range(ROWS) for c in range(COLS)]
        dets, tid = [], 0
        span = n_frames // frags
        for i, (cx, cy) in enumerate(truth):
            for k in range(frags):
                tid += 1
                # seat 0's re-acquisitions land 80px off (the student sat back down displaced) --
                # that is what makes merge_frac matter at all.
                shift = 80.0 if (i == 0 and k) else (10.0 if k else 0.0)
                for f in range(k * span, (k + 1) * span if k < frags - 1 else n_frames):
                    if i == 5 and 20 <= f < 35:
                        continue  # a 15-frame dropout: the bent-double posture the detector misses
                    j = rng.normal(0, 35, 2)
                    lean = 0.6 * CPITCH if (i == 7 and 40 <= f < 55) else 0.0   # lean to a neighbour
                    x, y = cx + j[0] + shift + lean, cy + j[1]
                    dets.append({"f": f * 2, "tid": tid, "conf": 0.9,
                                 "xyxy": [x - 40, y - 80, x + 40, y + 80],
                                 "xyxy_raw": [cx - 40, cy - 80, cx + 40, cy + 80]})
        return truth, dets

    for frags in (1, 2, 4):
        truth, dets = synth(frags)
        ntr = len({d["tid"] for d in dets})
        # the estimator this replaced: median nearest-neighbour over ALL track anchors
        tids, pts = _track_anchors(dets)
        d0 = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
        np.fill_diagonal(d0, np.inf)
        naive = float(np.median(d0.min(axis=1)))
        print(f"\n=== {ROWS}x{COLS}={len(truth)} seats, row/col pitch {RPITCH}/{CPITCH}px, "
              f"{frags} track(s)/seat -> {ntr} tracks, {len(dets)} dets ===")
        print(f"  pitch: co-occurrence {build_seats(dets)['seat_pitch_px']:6.1f}px   "
              f"naive-NN {naive:6.1f}px   (truth {RPITCH})")
        for mf in (0.2, 0.4, 0.5, 0.75, 0.9, 1.1, 1.5):
            s = build_seats(dets, merge_frac=mf)
            m = id_metrics(dets, s, n_frames=60)
            flag = "  <-- correct" if s["n_seats"] == len(truth) else ""
            print(f"  merge_frac {mf:4.2f}  merge_px {s['merge_px']:6.1f}  n_seats {s['n_seats']:2d} "
                  f"(want {len(truth)})  peak {m['peak_concurrent']:2d}  "
                  f"seats/peak {m['seats_per_peak']:4.2f}  collisions {m['sid_collisions']:3d}  "
                  f"switch_rate {m['switch_rate']:.3f}  max_gap {m['max_gap_frames']:2d}{flag}")

    truth, dets = synth(4)
    s = build_seats(dets, merge_frac=0.9)
    err = [min(np.linalg.norm(np.array(t) - np.array(p)) for p in s["seats"]) for t in truth]
    print(f"\n@frags=4 mf=0.9: seat-centre error vs truth max {max(err):.1f}px mean {np.mean(err):.1f}px"
          f"  cannot_link_pairs {s['cannot_link_pairs']}")
    tagged = assign_student_ids(dets, s)
    ids = sorted({d["sid"] for d in tagged})
    print(f"  sids contiguous 0..n-1: {ids == list(range(s['n_seats']))}")
    print(f"  reading order (first 4 seats): {[[round(v) for v in c] for c in s['seats'][:4]]}")
