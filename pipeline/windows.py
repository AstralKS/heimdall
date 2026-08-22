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

from __future__ import annotations

import numpy as np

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


if __name__ == "__main__":
    FPS, STRIDE = 29.97, 2

    def synth(shift=0.0, zoom=1.0, seed=0, n_src=900):
        """3 students, 30 s at 29.97 fps. Student 1 has a 3 s detector dropout (the bent-double
        posture); student 2 leans hard to a neighbour for 2 s. `shift`/`zoom` exist to test the
        seat/scale invariance that stops the heads learning seat identity."""
        rng = np.random.default_rng(seed)
        seats_xy = [(400.0, 500.0), (700.0, 500.0), (1000.0, 500.0)]
        dets, ph = [], []
        for sid, (sx, sy) in enumerate(seats_xy):
            for f in range(0, n_src, STRIDE):
                t = f / FPS
                if sid == 1 and 10.0 <= t < 13.0:
                    continue
                lean = 160.0 if (sid == 2 and 5.0 <= t < 7.0) else 0.0
                j = rng.normal(0, 6, 2)
                cx, cy, w, h = sx + j[0] + lean, sy + j[1], 160.0, 320.0
                dets.append({"f": f, "sid": sid, "conf": 0.9, "xyxy": [
                    (cx - w / 2) * zoom + shift, (cy - h / 2) * zoom + shift,
                    (cx + w / 2) * zoom + shift, (cy + h / 2) * zoom + shift]})
                if sid == 0 and 2.0 <= t < 4.0:                 # a phone in student 0's lap
                    ph.append({"f": f, "xyxy": [(cx - 10) * zoom + shift, (cy + 40) * zoom + shift,
                                                (cx + 10) * zoom + shift, (cy + 70) * zoom + shift]})
        seats = {"seats": [[x * zoom + shift, y * zoom + shift] for x, y in seats_xy]}
        return dets, seats, ph

    dets, seats, ph = synth()
    b = build_windows(dets, seats, FPS, win_s=10.0, hop_s=5.0, feat_hz=5.0, phones=ph,
                      video="synth.MOV", phase="V4")
    x, m, meta = stack(b)
    print(f"duration {b['duration_s']}s -> {b['n_starts']} window starts x {b['n_sids']} sids "
          f"= {b['n_windows']} windows; tensor {x.shape} mask {m.shape}")
    assert x.shape == (b["n_windows"], b["T"], D) and m.shape == (b["n_windows"], b["T"])
    print(f"  feats {FEATS}")
    for k, v in coverage_report(b).items():
        print(f"  {k}: {v}")

    # 1. the dropout must show up as mask zeros, not as interpolated motion
    w1 = [w for w in b["windows"] if w["sid"] == 1 and w["t0"] == 10.0][0]
    w0 = [w for w in b["windows"] if w["sid"] == 0 and w["t0"] == 10.0][0]
    print(f"\n  dropout: sid1 t0=10 coverage {w1['coverage']:.2f} vs sid0 {w0['coverage']:.2f} "
          f"(expect ~0.70 vs 1.00)")
    assert w1["coverage"] < 0.8 and w0["coverage"] > 0.95

    # 2. THE leakage guard: translate the whole scene +500px and zoom 1.6x -> identical tensors
    for shift, zoom in ((500.0, 1.0), (0.0, 1.6), (500.0, 1.6)):
        x2, m2, _ = stack(build_windows(*synth(shift, zoom)[:2], FPS, phones=synth(shift, zoom)[2]))
        dmax = float(np.abs(x - x2).max())
        print(f"  invariance shift={shift:5.0f} zoom={zoom:3.1f}: max|dx| {dmax:.2e} "
              f"mask identical {np.array_equal(m, m2)}")
        assert dmax < 1e-3 and np.array_equal(m, m2)

    # 3. lean must be visible in dx, and only for the leaning student in the leaning window
    lean_w = [w for w in b["windows"] if w["sid"] == 2 and w["t0"] == 0.0][0]
    calm_w = [w for w in b["windows"] if w["sid"] == 0 and w["t0"] == 0.0][0]
    print(f"  lean: sid2 max|dx| {np.abs(lean_w['x'][:, 0]).max():.3f} vs "
          f"sid0 {np.abs(calm_w['x'][:, 0]).max():.3f} (160px lean / 320px scale = 0.5)")
    assert np.abs(lean_w["x"][:, 0]).max() > 0.4 > np.abs(calm_w["x"][:, 0]).max()

    # 4. cleanliness counts the phone, and is honestly flagged unavailable when none are given
    dirty = [w for w in b["windows"] if w["cleanliness"] > 0]
    nb = build_windows(dets, seats, FPS)
    print(f"  cleanliness: {len(dirty)} window(s) flagged frac="
          f"{[w['cleanliness_frac'] for w in dirty]}, sids {sorted({w['sid'] for w in dirty})} "
          f"(phone was in sid0 at t=2-4s); available flag without phones = "
          f"{nb['windows'][0]['cleanliness_available']}")
    assert {w["sid"] for w in dirty} == {0} and nb["windows"][0]["cleanliness_available"] is False
    assert all(w["cleanliness"] == 0 for w in nb["windows"])
    print("\nall assertions passed")
