"""pipeline/proof_overlay.py -- draw the PERCEPTION MODELS underneath the behaviour layer.

`alert_overlay.py` proves the reasoning: which student, which pattern, how long, how confident. It
draws nothing that a viewer can trace back to a model actually running. This module supplies that
missing half -- the 17-joint skeleton, the head box, the gaze arrow and the object detector's raw
output, rendered live on the frame -- so a reviewer can see the models working rather than take the
boxes on trust.

    raw frame
      -> [live inference]  YOLO11n-pose  (person boxes + COCO-17 keypoints)
                           head_box / head_dir  (keypoint-derived, geometric fallback)
                           phone detector       (drawn, NEVER a trigger -- see below)
      -> draw_perception() L2 head box, L3 gaze arrow, L4 skeleton, L5 objects
      -> alert_overlay.draw_alert_frame()  the behaviour layer on top
      -> annotated frame

Layer 1 (person box + Student_ID) is deliberately NOT drawn here: `alert_overlay` already owns it
and colours it by alert severity. Drawing it twice puts two boxes of different colours around one
student, which reads as two detections.

**The object detector is shown, not trusted, and the frame says so.** doc.md section 3.3 measured
`phone_v8n_indusv.pt` firing 0.94 on a monitor, 0.68 on a desk and 0.50 on a cubicle wall while
missing the one candidate actually holding a phone to her ear -- and clip 03, titled "CCTV Mobile
Usage", scores zero COCO phones. So its boxes are drawn dashed and tagged `UNVERIFIED`, no rule
reads them, and no event's confidence moves because of them. Showing a detector's raw output is
evidence that inference ran; presenting it as a finding would be a claim the measurements refuse.

Sids come from the CACHED pass A rows, never from this inference pass: live boxes are matched to
`rows_f` by centroid, so the identity a viewer sees is the same seat-anchored one the rules reasoned
about. Re-deriving identity at render time would let the video disagree with events.json.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

try:                                        # tolerate both package and flat-script import
    from . import pose_overlay as PO
    from .alert_overlay import draw_alert_frame, index_rows
except ImportError:                         # pragma: no cover
    import pose_overlay as PO               # type: ignore
    from alert_overlay import draw_alert_frame, index_rows  # type: ignore

# ---------------------------------------------------------------- appearance

SKEL_ALPHA = 0.55        # the skeleton is a proof layer, not the subject: blended so it never
                         # competes with the severity outline that carries the actual finding.
HEAD_COL = (255, 200, 60)        # BGR, cyan-ish: distinct from every severity colour
GAZE_COL = (60, 220, 255)
OBJ_COL = (150, 150, 150)        # deliberately grey. An unverified detection must not look urgent.
DASH = 9

# A phone in this camera spans a few percent of the frame diagonal at most; the detector, measured
# in doc.md 3.3, instead fires on monitors, desks and cubicle walls -- boxes whose diagonal runs
# 10-59% of the frame. Drawing those, even dashed and tagged UNVERIFIED, reads as "the system thinks
# that monitor is a phone" and taints the layers that are correct. So an object box larger than a
# phone could plausibly be is dropped from the DRAWING (not from the scan): the model still runs and
# the legend still reports it ran, we simply refuse to paint a furniture-sized "phone" on the frame.
PHONE_MAX_DIAG_FRAC = 0.06


def plausible_phones(objects: Sequence[dict], w: int, h: int,
                     max_diag_frac: float = PHONE_MAX_DIAG_FRAC) -> list[dict]:
    """Object detections small enough to be a phone in this frame. See PHONE_MAX_DIAG_FRAC."""
    fdiag = math.hypot(w, h) or 1.0
    out: list[dict] = []
    for o in objects:
        b = np.asarray(o["xyxy"], float).ravel()[:4]
        if math.hypot(b[2] - b[0], b[3] - b[1]) / fdiag <= max_diag_frac:
            out.append(o)
    return out


def _dashed_rect(v: np.ndarray, p0: tuple[int, int], p1: tuple[int, int],
                 col: tuple[int, int, int], thick: int = 1, dash: int = DASH) -> None:
    """A dashed box. Solid boxes read as findings; this detector's output is not one."""
    x0, y0 = p0
    x1, y1 = p1
    for x in range(x0, x1, dash * 2):
        cv2.line(v, (x, y0), (min(x + dash, x1), y0), col, thick)
        cv2.line(v, (x, y1), (min(x + dash, x1), y1), col, thick)
    for y in range(y0, y1, dash * 2):
        cv2.line(v, (x0, y), (x0, min(y + dash, y1)), col, thick)
        cv2.line(v, (x1, y), (x1, min(y + dash, y1)), col, thick)


# ---------------------------------------------------------------- inference


class PerceptionRunner:
    """Loads the models once and runs them per frame. Lazy: nothing loads until first use."""

    def __init__(self, repo: Path | str, weights: str = "yolo11n-pose.pt",
                 phone_weights: str | None = None, imgsz: int = 960, conf: float = 0.25,
                 device: str | None = None) -> None:
        self.repo = Path(repo)
        self.weights = weights
        self.phone_weights = phone_weights
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self._pose = None
        self._phone = None
        self.device = device if device is not None else self._auto_device()

    @staticmethod
    def _auto_device() -> str:
        try:
            import torch
            return "0" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    @property
    def pose(self):
        if self._pose is None:
            from ultralytics import YOLO
            self._pose = YOLO(str(self.repo / self.weights))
        return self._pose

    @property
    def phone(self):
        if self._phone is None and self.phone_weights:
            from ultralytics import YOLO
            p = self.repo / self.phone_weights
            self._phone = YOLO(str(p)) if p.exists() else False
        return self._phone or None

    def infer(self, frame: np.ndarray) -> tuple[list[dict], list[dict]]:
        """-> (insts, objects). `insts` carry xyxy + kp + kp_conf; `objects` are raw detections."""
        r = self.pose.predict(frame, imgsz=self.imgsz, conf=self.conf, device=self.device,
                              verbose=False)[0]
        insts: list[dict] = []
        if r.boxes is not None and len(r.boxes):
            xyxy = r.boxes.xyxy.cpu().numpy()
            kps = r.keypoints.xy.cpu().numpy() if r.keypoints is not None else None
            kcf = r.keypoints.conf.cpu().numpy() if (r.keypoints is not None
                                                     and r.keypoints.conf is not None) else None
            for i in range(len(xyxy)):
                d: dict = {"xyxy": xyxy[i]}
                if kps is not None:
                    d["kp"] = kps[i]
                    d["kp_conf"] = kcf[i] if kcf is not None else np.ones(len(kps[i]), np.float32)
                insts.append(d)

        objects: list[dict] = []
        m = self.phone
        if m is not None:
            ro = m.predict(frame, imgsz=self.imgsz, conf=0.25, device=self.device, verbose=False)[0]
            if ro.boxes is not None and len(ro.boxes):
                ob = ro.boxes.xyxy.cpu().numpy()
                oc = ro.boxes.conf.cpu().numpy()
                names = getattr(ro, "names", {}) or {}
                ocl = ro.boxes.cls.cpu().numpy().astype(int)
                for i in range(len(ob)):
                    objects.append({"xyxy": ob[i], "conf": float(oc[i]),
                                    "name": str(names.get(int(ocl[i]), int(ocl[i])))})
        return insts, objects


# ---------------------------------------------------------------- sid matching


def attach_sids(insts: list[dict], rows_f: Sequence[dict]) -> list[dict]:
    """Give each live detection the seat-anchored sid of the nearest cached row on this frame.

    Greedy nearest-centroid, gated at half the cached box height so a detection with no plausible
    cached partner stays unlabelled rather than borrowing a stranger's identity. Unmatched
    detections keep sid -1: they are still drawn (the skeleton is proof that inference ran) but no
    behaviour is ever attributed to them.
    """
    if not rows_f:
        for d in insts:
            d["sid"] = -1
        return insts

    cand = [(float(r["cx_px"]), float(r["cy_px"]), float(r.get("box_h_px") or 0.0), int(r["sid"]))
            for r in rows_f if r.get("cx_px") is not None]
    used: set[int] = set()
    for d in insts:
        x0, y0, x1, y1 = (float(v) for v in d["xyxy"])
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        best, best_d = -1, 1e18
        for k, (rx, ry, rh, sid) in enumerate(cand):
            if k in used:
                continue
            dist = math.hypot(cx - rx, cy - ry)
            gate = max(40.0, 0.5 * (rh or (y1 - y0)))
            if dist < best_d and dist <= gate:
                best, best_d = k, dist
        if best >= 0:
            used.add(best)
            d["sid"] = cand[best][3]
        else:
            d["sid"] = -1
    return insts


# ---------------------------------------------------------------- motion


TRAIL_S = 3.0            # how much history a trail shows. Long enough to read a lean or a reach,
                         # short enough that a 280 s clip does not become a plate of spaghetti.
TRAIL_COL = (120, 255, 120)
FAST_COL = (60, 120, 255)        # BGR orange-red: this student is moving unusually fast FOR THEM


class MotionTrails:
    """Per-student centroid history, for drawing where a body actually went.

    The trail is the only layer that shows MOTION rather than a pose: `speed` is one of the signals
    a rule reads (POSTURE_SHIFT_ABRUPT), and a reviewer cannot check a velocity claim against a
    still box. Positions come from the cached rows -- the same numbers the rule saw -- so the trail
    and the event cannot disagree.

    Gaps are NOT bridged. A trail that stops and restarts is a student the detector lost, and
    joining those two ends with a straight line would draw a movement that never happened.
    """

    def __init__(self, rows: Sequence[dict], trail_s: float = TRAIL_S,
                 max_gap_s: float = 0.6) -> None:
        self.trail_s = float(trail_s)
        self.max_gap_s = float(max_gap_s)
        self.by_sid: dict[int, list[tuple[float, float, float, float | None]]] = {}
        for r in rows:
            if r.get("cx_px") is None:
                continue
            self.by_sid.setdefault(int(r["sid"]), []).append(
                (float(r["t"]), float(r["cx_px"]), float(r["cy_px"]),
                 None if r.get("speed") is None else float(r["speed"])))
        for v in self.by_sid.values():
            v.sort()

    def segments(self, sid: int, t: float) -> tuple[list[list[tuple[int, int]]], float | None]:
        """-> (polyline segments within the trail window, latest speed). Segments break on gaps."""
        hist = self.by_sid.get(int(sid))
        if not hist:
            return [], None
        lo = t - self.trail_s
        pts = [p for p in hist if lo <= p[0] <= t + 1e-6]
        if len(pts) < 2:
            return [], (pts[-1][3] if pts else None)
        segs: list[list[tuple[int, int]]] = [[]]
        prev_t = None
        for (tt, x, y, _s) in pts:
            if prev_t is not None and (tt - prev_t) > self.max_gap_s:
                segs.append([])                       # absence breaks the line, never bridges it
            segs[-1].append((int(x), int(y)))
            prev_t = tt
        return [s for s in segs if len(s) >= 2], pts[-1][3]


def draw_motion(v: np.ndarray, trails: "MotionTrails", rows_f: Sequence[dict], t_s: float,
                fast_z: dict[int, float] | None = None) -> int:
    """Fading centroid trails + a velocity arrow. -> number of trails drawn."""
    H, W = v.shape[:2]
    k = min(max(H / 720.0, 0.8), 1.4)
    n = 0
    for r in rows_f:
        sid = int(r["sid"])
        segs, speed = trails.segments(sid, t_s)
        if not segs:
            continue
        n += 1
        hot = bool(fast_z and abs(fast_z.get(sid, 0.0)) >= 4.0)
        col = FAST_COL if hot else TRAIL_COL
        for seg in segs:
            # fade toward the past: the head of the trail is now, the tail is 3 s ago
            for i in range(1, len(seg)):
                a = i / len(seg)
                c = tuple(int(ch * (0.35 + 0.65 * a)) for ch in col)
                cv2.line(v, seg[i - 1], seg[i], c, max(1, int((1 + 1.5 * a) * k)), cv2.LINE_AA)
        tip = segs[-1][-1]
        if len(segs[-1]) >= 3:
            src = segs[-1][-3]
            dx, dy = tip[0] - src[0], tip[1] - src[1]
            if (dx * dx + dy * dy) > 9:                # only draw a heading that actually exists
                m = math.hypot(dx, dy)
                L = min(46.0, 4.0 * m)
                end = (int(tip[0] + dx / m * L), int(tip[1] + dy / m * L))
                cv2.arrowedLine(v, tip, end, col, max(1, int(2 * k)), tipLength=0.35)
        if hot and speed is not None:
            cv2.putText(v, f"v={speed:.2f}", (tip[0] + 6, tip[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40 * k, FAST_COL, 1, cv2.LINE_AA)
    return n


# ---------------------------------------------------------------- drawing


def draw_perception(bgr: np.ndarray, insts: Sequence[dict], objects: Sequence[dict] = (),
                    out: np.ndarray | None = None, skel_alpha: float = SKEL_ALPHA) -> np.ndarray:
    """L2 head box + L3 gaze arrow + L4 skeleton + L5 unverified objects. `bgr` is not modified."""
    v = out if (out is not None and out is not bgr and out.shape == bgr.shape
                and out.dtype == bgr.dtype) else np.empty_like(bgr)
    np.copyto(v, bgr)
    H, W = v.shape[:2]
    k = min(max(H / 720.0, 0.8), 1.4)

    # ---- L4 skeleton on its own layer, blended down, so it tints rather than obscures ----------
    posed = [d for d in insts if d.get("kp") is not None]
    if posed:
        s = np.empty_like(v)
        np.copyto(s, v)
        for d in posed:
            box = d["xyxy"]
            bh = max(1.0, float(box[3]) - float(box[1]))
            PO.draw_skeleton(s, d["kp"], d["kp_conf"], 2 if bh >= 260 else 1, 3 if bh >= 260 else 2)
        cv2.addWeighted(s, skel_alpha, v, 1.0 - skel_alpha, 0.0, dst=v)

    # ---- L2 head box + L3 gaze ------------------------------------------------------------------
    # Only for detections matched to a cached seat-row. A sid=-1 pose is either a back-row student
    # pass A never tracked or a low-confidence phantom (chair, monitor); either way the system is not
    # tracking that individual's attention, so painting a head box + gaze + a "RIGHT" label on it
    # would assert a per-person reading we do not have. Its skeleton stays (above): honest proof that
    # inference fired there, with nothing attributed. Callers that skip attach_sids get the old
    # behaviour -- everything decorated -- so standalone use is unchanged.
    has_sids = any("sid" in d for d in insts)
    for d in insts:
        kp, sc = d.get("kp"), d.get("kp_conf")
        if kp is None:
            continue
        if has_sids and int(d.get("sid", -1)) < 0:
            continue
        try:
            # head_box -> (box_xyxy, head_px, source). `source` is "kp" or "geom"; drawing it is the
            # honest way to say "this head box was inferred from geometry, not a confident keypoint"
            # -- usually a back-row student too small to resolve.
            hb, head_px, hsrc = PO.head_box(d["xyxy"], kp, sc)
        except Exception:
            continue
        hb = np.asarray(hb, float).ravel()[:4]
        p0 = (int(hb[0]), int(hb[1]))
        p1 = (int(hb[2]), int(hb[3]))
        # dashed when geometric, solid when keypoint-backed: the picture states its own provenance
        if hsrc == "kp":
            cv2.rectangle(v, p0, p1, HEAD_COL, 1)
        else:
            _dashed_rect(v, p0, p1, HEAD_COL, 1, dash=4)

        try:
            hd = PO.head_dir(kp, sc)
        except Exception:
            hd = None
        if hd:
            # head_dir returns a signed SCORE, never an angle -- the README is explicit that yaw
            # here is a score. So the arrow length encodes magnitude and nothing prints degrees.
            yaw = float(hd.get("yaw") or 0.0)
            cx = (p0[0] + p1[0]) // 2
            cy = (p0[1] + p1[1]) // 2
            L = max(14, int((p1[0] - p0[0]) * 0.9))
            tip = (int(cx + yaw / 1.6 * L), cy)
            cv2.arrowedLine(v, (cx, cy), tip, GAZE_COL, max(1, int(2 * k)), tipLength=0.35)
            lab = str(hd.get("dir") or "?")
            cv2.putText(v, lab, (p0[0], max(10, p0[1] - 3)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.38 * k, HEAD_COL, 1, cv2.LINE_AA)

    # ---- L5 objects: drawn, dashed, and explicitly labelled unverified --------------------------
    for o in objects:
        b = np.asarray(o["xyxy"], float).ravel()[:4]
        p0 = (int(b[0]), int(b[1]))
        p1 = (int(b[2]), int(b[3]))
        _dashed_rect(v, p0, p1, OBJ_COL, 1)
        txt = f"{o.get('name', 'obj')} {o.get('conf', 0):.2f} UNVERIFIED"
        cv2.putText(v, txt, (p0[0], min(H - 4, p1[1] + int(12 * k))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36 * k, OBJ_COL, 1, cv2.LINE_AA)

    return v


def perception_legend(v: np.ndarray, runner: "PerceptionRunner", n_pose: int,
                      n_obj_scanned: int, n_obj_drawn: int, y0: int | None = None) -> None:
    """A one-line receipt of what actually ran on this frame, bottom-left."""
    H, W = v.shape[:2]
    k = min(max(H / 720.0, 0.8), 1.4)
    y = (H - int(8 * k)) if y0 is None else y0
    txt = (f"models live: YOLO11n-pose({runner.imgsz}) dev={runner.device} "
           f"poses={n_pose} | skeleton COCO-17 | head box+gaze from keypoints "
           f"| motion trail {TRAIL_S:.0f}s")
    if runner.phone_weights:
        # scanned vs drawn: the detector ran on every frame (proof of inference); `drawn` is what
        # survived the phone-size gate. drawn<scanned is the honest signature of furniture rejected.
        gate = f"drawn={n_obj_drawn}" + ("" if n_obj_drawn == n_obj_scanned else " (size-gated)")
        txt += f" | {Path(runner.phone_weights).name} scanned={n_obj_scanned} {gate} UNVERIFIED"
    cv2.putText(v, txt, (int(6 * k), y), cv2.FONT_HERSHEY_SIMPLEX, 0.40 * k,
                (235, 235, 235), 1, cv2.LINE_AA)


# ---------------------------------------------------------------- render


def render_proof(video_path: str | Path, rows: Sequence[dict], events: Sequence[dict], meta: dict,
                 out_path: str | Path, runner: "PerceptionRunner | None" = None,
                 repo: Path | str | None = None, phone_weights: str | None = None,
                 fps: float | None = None, stride: int = 1, imgsz: int = 960,
                 t0: float | None = None, t1: float | None = None,
                 stats: dict | None = None) -> Path:
    """Annotated mp4 with the perception layers drawn live under the behaviour layer.

    `t0`/`t1` restrict rendering to a time window -- that is how an evidence clip gets the same
    treatment as the full render without a second code path.
    """
    repo = Path(repo) if repo is not None else Path(__file__).resolve().parents[1]
    runner = runner or PerceptionRunner(repo, phone_weights=phone_weights, imgsz=imgsz)

    by_f = index_rows(rows)
    frames = sorted(by_f)
    if t0 is not None or t1 is not None:
        lo = -1e18 if t0 is None else float(t0)
        hi = 1e18 if t1 is None else float(t1)
        frames = [f for f in frames if lo <= float(by_f[f][0]["t"]) <= hi]
    frames = frames[::max(1, int(stride))]
    if not frames:
        raise ValueError("no signal rows in the requested window; nothing to render")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {video_path}")
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    hz = float(meta.get("achieved_hz") or meta.get("sig_hz") or 5.0)
    out_fps = float(fps) if fps else max(1.0, hz / max(1, int(stride)))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (W, H))

    dur = float(meta.get("duration_s") or 0.0)
    tag = str(meta.get("file") or "")
    n_written = n_pose_total = n_obj_scanned = n_obj_drawn = n_trail_total = 0
    scratch_a = np.empty((H, W, 3), np.uint8)
    scratch_b = np.empty((H, W, 3), np.uint8)

    trails = MotionTrails(rows)
    # A trail turns "hot" while that student has an abrupt-motion event open. Deriving it from the
    # EVENTS rather than recomputing a z-score here guarantees the colour and the alert agree.
    shift_ev = [e for e in events if e.get("pattern") == "POSTURE_SHIFT_ABRUPT"]

    for f in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, frame = cap.read()
        if not ok:
            continue
        rows_f = by_f[f]
        t_s = float(rows_f[0]["t"])

        insts, objects = runner.infer(frame)
        attach_sids(insts, rows_f)
        objects_drawn = plausible_phones(objects, W, H)
        n_pose_total += len(insts)
        n_obj_scanned += len(objects)
        n_obj_drawn += len(objects_drawn)

        base = draw_perception(frame, insts, objects_drawn, out=scratch_a)
        hot = {int(e["sid"]): 9.9 for e in shift_ev
               if float(e["t0"]) <= t_s <= float(e["t1"]) and int(e.get("sid", -1)) >= 0}
        n_trail_total += draw_motion(base, trails, rows_f, t_s, fast_z=hot)
        v = draw_alert_frame(base, rows_f, events, meta, t_s, tag=tag, out=scratch_b,
                             duration=dur or None)
        perception_legend(v, runner, len(insts), len(objects), len(objects_drawn))
        vw.write(v)
        n_written += 1

    cap.release()
    vw.release()
    if stats is not None:
        stats.update({"frames": n_written, "fps": out_fps, "poses": n_pose_total,
                      "objects_scanned": n_obj_scanned, "objects_drawn": n_obj_drawn,
                      "trails": n_trail_total, "device": runner.device})
    return out_path


def cut_evidence_proof(events: Sequence[dict], video_path: str | Path, out_dir: str | Path,
                       rows: Sequence[dict], meta: dict, *, runner: "PerceptionRunner | None" = None,
                       repo: Path | str | None = None, phone_weights: str | None = None,
                       imgsz: int = 960, pre_s: float = 10.0, post_s: float = 10.0,
                       stats: dict | None = None) -> int:
    """A per-event evidence clip WITH the perception layer -- the proof-rendered `cut_evidence`.

    Drop-in for `events.cut_evidence`: writes `alerts/<id>.mp4`, sets `clip_path`/`clip_t0`/`clip_t1`
    on each event and returns the count. The difference is what a reviewer sees when they open the
    clip a finding cites -- the same skeleton, head box, gaze and size-gated object layer the proof
    render draws, on the exact 20 s the citation points at. The evidence a finding rests on then
    shows the models that produced it, rather than a bare cut a viewer has to take on trust.

    This lives here, not in `events.py`, on purpose: `events.py` is cv2-only and must import without
    torch/ultralytics, so the perception dependency stays on this side of the line. One
    PerceptionRunner is built once and reused across every clip -- the model loads a single time.
    An event whose window holds no cached signal row leaves `clip_path` None (render_proof raises,
    we catch), matching cut_evidence's contract that absence is reported, never faked.
    """
    repo = Path(repo) if repo is not None else Path(__file__).resolve().parents[1]
    runner = runner or PerceptionRunner(repo, phone_weights=phone_weights, imgsz=imgsz)

    dur = float(meta.get("duration_s") or 0.0)
    if dur <= 0.0:                                   # meta had no duration -> probe the file once
        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            dur = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0) / (fps or 25.0)
        cap.release()

    alerts = Path(out_dir) / "alerts"
    alerts.mkdir(parents=True, exist_ok=True)

    agg = {"poses": 0, "objects_scanned": 0, "objects_drawn": 0}
    written = 0
    for ev in events:
        peak = float(ev.get("peak_t") or ev["t0"])
        t0 = max(0.0, peak - pre_s)
        t1 = min(dur, peak + post_s) if dur else peak + post_s
        dst = alerts / f"{ev['id']}.mp4"
        st: dict = {}
        try:
            render_proof(video_path, rows, events, meta, dst, runner=runner,
                         t0=t0, t1=t1, stats=st)
        except ValueError:                           # no signal rows in this window -> honest skip
            ev.setdefault("clip_path", None)
            continue
        ev["clip_path"] = str(Path("alerts") / f"{ev['id']}.mp4")
        ev["clip_t0"] = round(t0, 2)
        ev["clip_t1"] = round(t1, 2)
        for k in agg:
            agg[k] += int(st.get(k, 0))
        written += 1

    if stats is not None:
        stats.update({"clips": written, "device": runner.device, **agg})
    return written


if __name__ == "__main__":
    import json
    import sys
    import time

    REPO = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(REPO))
    from pipeline.baseline import zscores            # noqa: E402
    from pipeline.correlate import correlate         # noqa: E402
    from pipeline.events import assign_ids           # noqa: E402
    from pipeline.patterns import required_signals, scan_all   # noqa: E402
    from pipeline.signals import read_signals        # noqa: E402

    tag = sys.argv[1] if len(sys.argv) > 1 else "hero_seat12"
    d = REPO / "reports" / "behaviour" / tag
    rows, meta = read_signals(str(d))
    zs = zscores(rows, meta, signals=required_signals())
    events = assign_ids(correlate(scan_all(rows, zs, meta), meta, rows))

    vid = REPO.parent / "Test_dataset" / str(meta["file"])
    print(f"{tag}: {len(rows)} rows, {len(events)} events, video={vid.name}")

    runner = PerceptionRunner(REPO, phone_weights="weights/phone/phone_v8n_indusv.pt", imgsz=960)
    out = REPO / "reports" / "behaviour" / tag / "proof_sample.mp4"
    st: dict = {}
    t = time.time()
    # A short window keeps the self-test honest about cost without rendering the whole clip.
    render_proof(vid, rows, events, meta, out, runner=runner, t0=20.0, t1=32.0, stats=st)
    wall = time.time() - t

    print(f"rendered {st['frames']} frames -> {out.name} "
          f"({out.stat().st_size / 1024:.0f} KB) in {wall:.1f}s on device={st['device']}")
    print(f"  poses drawn {st['poses']} ({st['poses'] / max(1, st['frames']):.1f}/frame), "
          f"phone dets scanned {st['objects_scanned']} drawn {st['objects_drawn']} "
          f"(furniture-sized rejected: {st['objects_scanned'] - st['objects_drawn']})")

    assert out.exists() and out.stat().st_size > 20_000, "render produced no usable file"
    assert st["frames"] > 0 and st["poses"] > 0, "no poses were drawn -- inference did not run"

    c = cv2.VideoCapture(str(out))
    n = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
    c.release()
    print(f"  decodes back to {n} frames")
    assert n > 0
    print("\nproof_overlay.py self-test OK")
