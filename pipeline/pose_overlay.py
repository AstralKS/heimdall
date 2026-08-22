"""Body-pose skeletons + head direction/movement, drawn in pipeline/overlay.py's visual language.

ADDITIVE, NOT A REPLACEMENT. overlay.py owns boxes/IDs/seats/anomaly colour and is untouched by
this file; this module owns the two things it does not draw -- a COCO-17 skeleton and where the head
is pointing -- and imports overlay's own `_place`/`_sid_color`/colours so a frame drawn here is the
same product as a frame drawn there.

WHY A KEYPOINT HEURISTIC AND NOT A HEAD-POSE NET. Phase 3.1 ran the plan's model (6DRepNet) on this
corpus and its own label-free mirror test failed it: reports/k_headpose/phase3_headpose.json says
"UNRELIABLE: mirror test disagrees by 25.5 deg median", and 44.0 deg on the <40 px back-row heads.
So there is no accurate angle to lose here. What Phase 3.3 DID establish (reports/k_pose) is that
yolo11n-pose is reliable on exactly the parts this file uses: nose 0.947-0.957 and shoulders
0.964-0.969 mean confidence even in the <120 px person bucket, found_pct 98.9%. This file therefore
derives a DIRECTION (a discrete label + a sign) from those strong keypoints instead of an angle from
a weak model, and never prints a degree figure it cannot defend.

SIGN CONVENTION, derived once so nobody flips it later. Camera at +z, image x rightward. A person
facing the lens has their own right side on the VIEWER's left (x<0). Rotate the head by t about the
vertical axis (x' = x cos t + z sin t, z' = -x sin t + z cos t):
    nose      (0, R)  -> x' = +R sin t          protrudes, so it swings the furthest
    left ear  (+R, 0) -> z' = -R sin t          t>0 pushes it BEHIND the head -> occluded
    right ear (-R, 0) -> z' = +R sin t          t>0 brings it toward the lens  -> visible
so t>0 <=> nose right of the eye/shoulder midline <=> ONLY THE RIGHT EAR VISIBLE <=> the face points
toward the VIEWER's right. Verified on samples/speedtest/DSC_0098.MOV f252, where the two cues are
independent and agreed on all 9 detected students, ground-truthed by eye on zoomed head crops:
  (594,128) grey hijab  nose_dx +0.24  ears L 0.27 / R 0.93 -> RIGHT   (face points image-right)
  (587,205) glasses     nose_dx +0.24  ears L 0.32 / R 0.95 -> RIGHT   (face points image-right)
  (1221,226) floral     nose_dx -0.17  ears L 0.90 / R 0.51 -> LEFT    (face points image-left)
  (1278,348) red shirt  nose_dx -0.30  ears L 0.97 / R 0.16 -> LEFT    (turned at his neighbour)
LABELS ARE VIEWER-FRAME ("LEFT" = toward the left of the image) because a human reviewer is looking
at the image, not sitting in the chair. The header says so on every frame.

NEVER DRAWN AT (0,0). yolo11n-pose emits absent keypoints as (0,0) conf~0, and a limb to the frame
corner is the classic way a pose overlay ruins a frame. Every joint passes both a confidence gate
and a positive-coordinate gate, and a limb needs BOTH ends to pass.
"""
from __future__ import annotations

from collections import Counter, deque

import cv2
import numpy as np

try:                                     # so `python pipeline/pose_overlay.py` works too
    from .overlay import ALERT, AA, FONT, UNOBS, YELLOW, _place, _sid_color
except ImportError:                      # pragma: no cover
    from overlay import ALERT, AA, FONT, UNOBS, YELLOW, _place, _sid_color

# COCO-17 order, verified for this project in notebooks/kaggle/examcheat_pose/pose.py
NOSE, L_EYE, R_EYE, L_EAR, R_EAR, L_SHO, R_SHO = 0, 1, 2, 3, 4, 5, 6
WRISTS = (9, 10)

# pose.py's SKEL minus (0,5)/(0,6): those two nose->shoulder lines draw a big filled-looking triangle
# over the chest of every student (see reports/k_pose/pose_V4_DSC_0049_050.jpg) and swamp a 10-student
# frame. One neck line to the shoulder midpoint carries the same information at a third of the ink.
SKEL = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
        (11, 13), (13, 15), (12, 14), (14, 16)]
HEAD_LINKS = [(NOSE, L_EYE), (NOSE, R_EYE), (L_EYE, L_EAR), (R_EYE, R_EAR)]

KP_CONF = 0.5           # pose.py's threshold: below this a keypoint is not a usable feature input
EAR_CONF = 0.45         # measured on DSC_0098 f252: a visible ear scores 0.63-0.97, an occluded
                        # one 0.16-0.35. 0.45 sits in the empty gap between those two populations.
LIMB = (0, 230, 0)      # pose.py's green
HEAD_C = (255, 255, 0)  # cyan: the face links, the part this file reasons about
JOINT = (255, 200, 0)   # pose.py's amber
WRIST_C = (255, 0, 255) # pose.py's magenta -- hands are a Phase 3.5 feature, keep them findable
ARROW = {"FWD": YELLOW, "DOWN": (0, 200, 255), "LEFT": (0, 140, 255), "RIGHT": (0, 140, 255)}

# --- head geometry scales. Denominators are the measured full-turn magnitude of each cue on
# DSC_0098 f252, so a score of 1.0 means "as turned as the most turned student in that frame".
DX_SHO, DX_EYE, DEAR = 0.30, 0.55, 0.60
W_SHO, W_EYE, W_EAR = 1.0, 0.6, 0.8      # shoulders are the most confident keypoints -> most weight
YAW_T = 0.55                             # |score| above this is LEFT/RIGHT rather than FWD
UP_REF, UP_SPAN = 0.45, 0.45             # (shoulder_mid.y - nose.y)/shoulder_w: 0.54 head up
DOWN_T = 0.55                            # (measured, upright student) .. -0.11 (bowed over paper)
SCORE_CLIP = 1.6


def head_dir(kp, sc) -> dict:
    """-> {"dir","yaw","down","cues","n_cues"} for one person's (17,2) keypoints + (17,) confidences.

    `dir` is FWD / LEFT / RIGHT / DOWN (viewer-frame) or "?" when the head keypoints cannot support
    a claim -- "?" is a real answer here and is drawn as such, because a guessed direction on a
    40 px back-row head is worse than an admitted gap. `yaw` is a SIGNED SCORE, not degrees: no
    calibrated angle exists for this corpus (see module docstring), so none is invented.
    """
    kp, sc = np.asarray(kp, np.float32), np.asarray(sc, np.float32)
    ok = (sc > KP_CONF) & (kp[:, 0] > 0) & (kp[:, 1] > 0)      # (0,0) is "absent", never a landmark
    cues: dict[str, float] = {}
    terms: list[tuple[float, float]] = []

    if ok[L_SHO] and ok[R_SHO]:
        smid = (kp[L_SHO] + kp[R_SHO]) / 2.0
        sw = float(np.hypot(*(kp[L_SHO] - kp[R_SHO])))
        if sw > 4.0:
            if ok[NOSE]:
                cues["sho"] = float((kp[NOSE][0] - smid[0]) / sw)
                terms.append((W_SHO, cues["sho"] / DX_SHO))
                cues["up"] = float((smid[1] - kp[NOSE][1]) / sw)
    if ok[L_EYE] and ok[R_EYE] and ok[NOSE]:
        emid = (kp[L_EYE] + kp[R_EYE]) / 2.0
        iod = float(np.hypot(*(kp[L_EYE] - kp[R_EYE])))
        if iod > 3.0:
            cues["eye"] = float((kp[NOSE][0] - emid[0]) / iod)
            terms.append((W_EYE, cues["eye"] / DX_EYE))
    # Ear asymmetry needs no nose and survives a head turned far enough to hide it, which is exactly
    # the case the offset cues lose. Only used when at least one ear is CONFIDENTLY visible: two
    # weak ears mean "covered" (hijab/niqab/hair) or "too small", not "facing forward".
    cl, cr = float(sc[L_EAR]), float(sc[R_EAR])
    if max(cl, cr) > EAR_CONF:
        cues["ear"] = (cr - cl) / DEAR                          # +ve: right ear seen -> viewer-right
        terms.append((W_EAR, cues["ear"]))

    if not terms:
        return {"dir": "?", "yaw": 0.0, "down": 0.0, "cues": cues, "n_cues": 0}
    yaw = float(np.clip(sum(w * v for w, v in terms) / sum(w for w, _ in terms),
                        -SCORE_CLIP, SCORE_CLIP))
    down = float((UP_REF - cues["up"]) / UP_SPAN) if "up" in cues else 0.0
    # Lateral wins over pitch on purpose: every student in an exam has their head down over a paper,
    # so DOWN is the resting state and a turn is the event. A turned-AND-bowed head still reads as
    # turned, and the arrow keeps the pitch.
    d = ("LEFT" if yaw < 0 else "RIGHT") if abs(yaw) >= YAW_T else \
        ("DOWN" if down >= DOWN_T else "FWD")
    return {"dir": d, "yaw": round(yaw, 3), "down": round(down, 3),
            "cues": {k: round(v, 3) for k, v in cues.items()}, "n_cues": len(terms)}


class HeadTracker:
    """Per-track-id head history -> sustained-turn flag. "Looking at a neighbour" is a HELD turn;
    a single frame of LEFT is head-scratching or keypoint noise, so a lateral direction only counts
    once it has survived HOLD_S. FRAC<1 means one flickered frame does not reset the clock, which it
    otherwise does constantly at 30 samples/s."""

    WIN_S, HOLD_S, FRAC, MIN_N = 2.0, 0.5, 0.7, 3

    def __init__(self, hold_s: float = HOLD_S):
        self.hold_s = float(hold_s)
        self.h: dict[int, deque] = {}

    def update(self, tid: int, t_s: float, hd: dict) -> dict:
        """-> {"sustained": "LEFT"|"RIGHT"|None, "hold_s": float, "move": float, "n": int}."""
        h = self.h.setdefault(int(tid), deque())
        h.append((float(t_s), float(hd["yaw"]), hd["dir"]))
        while len(h) > 1 and t_s - h[0][0] > self.WIN_S:
            h.popleft()
        yaws = [q[1] for q in h]
        move = float(np.clip(np.std(yaws) / 0.5, 0.0, 1.0)) if len(yaws) > 2 else 0.0
        out = {"sustained": None, "hold_s": 0.0, "move": round(move, 3), "n": len(h)}
        lat = [q for q in h if q[2] in ("LEFT", "RIGHT")]
        if len(h) < self.MIN_N or not lat:
            return out
        cand = Counter(q[2] for q in lat).most_common(1)[0][0]
        if cand not in (h[-1][2], h[-2][2]):        # the turn must still be happening now
            return out
        n = m = 0
        first = None
        for i in range(len(h) - 1, -1, -1):         # longest trailing stretch holding FRAC agreement
            n += 1
            m += h[i][2] == cand
            if m / n >= self.FRAC:
                first = i
        if first is None:
            return out
        out["hold_s"] = round(h[-1][0] - h[first][0], 3)
        if out["hold_s"] >= self.hold_s and n - first >= self.MIN_N:
            out["sustained"] = cand
        return out


def _pt(kp, j) -> tuple[int, int]:
    return int(round(float(kp[j][0]))), int(round(float(kp[j][1])))


def draw_skeleton(v, kp, sc, thick: int = 1, rad: int = 2) -> None:
    """COCO-17 limbs onto `v` in place. Thin by design: 10-19 students at 1920x1080 means the
    skeleton must read as annotation, not as a second image."""
    kp, sc = np.asarray(kp, np.float32), np.asarray(sc, np.float32)
    ok = (sc > KP_CONF) & (kp[:, 0] > 0) & (kp[:, 1] > 0)
    for a, b in SKEL:
        if ok[a] and ok[b]:
            cv2.line(v, _pt(kp, a), _pt(kp, b), LIMB, thick, AA)
    if ok[L_SHO] and ok[R_SHO] and ok[NOSE]:        # neck, replacing pose.py's two long face lines
        smid = ((kp[L_SHO] + kp[R_SHO]) / 2.0).astype(int)
        cv2.line(v, (int(smid[0]), int(smid[1])), _pt(kp, NOSE), LIMB, thick, AA)
    for a, b in HEAD_LINKS:
        if ok[a] and ok[b]:
            cv2.line(v, _pt(kp, a), _pt(kp, b), HEAD_C, 1, AA)
    for j in range(17):
        if not ok[j]:
            continue
        c, r = (WRIST_C, rad + 1) if j in WRISTS else (JOINT, rad)
        cv2.circle(v, _pt(kp, j), r, c, -1, AA)
    if ok[NOSE]:
        cv2.circle(v, _pt(kp, NOSE), rad, (255, 255, 255), -1, AA)


def draw_head_arrow(v, kp, sc, hd: dict, scale: float, hot: bool) -> None:
    """Short arrow from the nose along (yaw, down). Length grows with |yaw| so a big turn is visible
    at a glance without printing a number this file cannot justify."""
    kp, sc = np.asarray(kp, np.float32), np.asarray(sc, np.float32)
    if hd["dir"] == "?" or not (sc[NOSE] > KP_CONF and kp[NOSE][0] > 0 and kp[NOSE][1] > 0):
        return
    dx, dy = hd["yaw"], max(hd["down"], 0.0) * 0.8
    n = float(np.hypot(dx, dy))
    if n < 1e-3:
        dx, dy, n = 0.0, 1.0, 1.0                  # FWD with no pitch cue: nod the arrow downward
    L = max(13.0, scale * (0.35 + 0.5 * min(abs(hd["yaw"]), 1.2)))
    x0, y0 = _pt(kp, NOSE)
    tip = (int(round(x0 + L * dx / n)), int(round(y0 + L * dy / n)))
    cv2.arrowedLine(v, (x0, y0), tip, ALERT if hot else ARROW[hd["dir"]],
                    2 if hot else 1, AA, tipLength=0.35)


def draw_pose_frame(bgr: np.ndarray, insts: list[dict], tag: str = "",
                    t_s: float | None = None, out: np.ndarray | None = None,
                    legend: bool = True, box: bool = True) -> np.ndarray:
    """One annotated frame. `bgr` is never modified (overlay.py's contract, kept).

    `insts` one dict per student: {"xyxy", "tid"|"sid", "kp" (17,2), "kp_conf" (17,), "head", "state"}
            where "head" is head_dir() and "state" is HeadTracker.update(), both optional.
    `out`   scratch buffer of matching shape/dtype -- a fresh 1080p frame costs ~7 ms to allocate vs
            ~1.2 ms to copy into a reused one, so the video path recycles one (same as overlay.py).
    """
    v = out if (out is not None and out is not bgr and out.shape == bgr.shape
                and out.dtype == bgr.dtype) else np.empty_like(bgr)
    np.copyto(v, bgr)
    H, W = v.shape[:2]
    n_hdr = 46 + (22 if legend else 0)
    taken: list[tuple] = [(0, 0, min(W, 900), n_hdr)]       # header reserved first, as overlay.py
    tally: Counter = Counter()

    for d in insts:
        x1, y1, x2, y2 = (int(round(float(q))) for q in d.get("xyxy_raw", d["xyxy"]))
        sid = d.get("sid", d.get("tid", "?"))
        hd = d.get("head") or {"dir": "?", "yaw": 0.0, "down": 0.0}
        st = d.get("state") or {}
        hot = bool(st.get("sustained"))
        tally[hd["dir"]] += 1
        bh = max(1, y2 - y1)
        thick, rad = (2, 3) if bh >= 240 else (1, 2)
        if box:
            cv2.rectangle(v, (x1, y1), (x2, y2), YELLOW, 1 if bh < 240 else 2)
        if hot:                                              # overlay.py's alert cue: shape, not
            cv2.rectangle(v, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), ALERT, 2)   # colour alone
        if d.get("kp") is not None:
            draw_skeleton(v, d["kp"], d["kp_conf"], thick, rad)
            kp, sc = np.asarray(d["kp"], np.float32), np.asarray(d["kp_conf"], np.float32)
            sw = float(np.hypot(*(kp[L_SHO] - kp[R_SHO]))) \
                if (sc[L_SHO] > KP_CONF and sc[R_SHO] > KP_CONF) else bh * 0.45
            draw_head_arrow(v, kp, sc, hd, max(sw, 20.0), hot)

        txt = ("! " if hot else "") + f"ID {sid} {hd['dir']}" \
              + (f" {st['hold_s']:.1f}s" if hot else "")
        fs = 0.8 if bh >= 150 else 0.62
        (tw, th), base = cv2.getTextSize(txt, FONT, fs, 2)
        lx, ly, rx, ry = _place((x1, y1, x2, y2), tw + 8, th + base + 4, v.shape, taken)
        taken.append((lx, ly, rx, ry))
        cv2.rectangle(v, (lx, ly), (rx, ry),
                      ALERT if hot else (UNOBS if hd["dir"] == "?" else _sid_color(sid)), -1)
        cv2.putText(v, txt, (lx + 4, ry - base - 1), FONT, fs,
                    (255,) * 3 if hot else (0,) * 3, 2, AA)
        # movement micro-bar, overlay.py's glyph strip: |yaw| then head-movement over the window.
        gl = [((0, 140, 255), min(abs(hd["yaw"]), 1.0)), ((255, 120, 255), st.get("move", 0.0))]
        gy, gx0 = min(ry + 2, H - 6), min(lx, max(W - 23 * len(gl) + 3, 0))
        v[gy:gy + 4, gx0:gx0 + 23 * len(gl) - 3] = (60, 60, 60)
        for j, (c, val) in enumerate(gl):
            gx = gx0 + j * 23
            v[gy:gy + 4, gx:gx + int(20 * min(max(float(val), 0.0), 1.0))] = c

    alerts = sorted(str(d.get("sid", d.get("tid", "?"))) for d in insts
                    if (d.get("state") or {}).get("sustained"))
    hdr = (f"{tag}  n={len(insts)}" + (f"  t={float(t_s):.2f}s" if t_s is not None else "")
           + (f"  TURN {','.join(alerts)}" if alerts else ""))
    hw = min(max(760, 20 * len(hdr)), W)
    cv2.rectangle(v, (0, 0), (hw, 46), (0, 0, 0), -1)
    cv2.putText(v, hdr, (8, 33), FONT, 1.0, ALERT if alerts else YELLOW, 2, AA)
    if legend:
        # The sign convention is the one thing a reviewer cannot infer from the picture, so it is
        # burnt into every frame rather than living in a README.
        leg = ("head dir = VIEWER frame (LEFT = toward left of image) | "
               + " ".join(f"{k}:{tally[k]}" for k in ("FWD", "LEFT", "RIGHT", "DOWN", "?"))
               + f" | TURN = same side held >{HeadTracker.HOLD_S}s")
        cv2.rectangle(v, (0, 46), (min(W, 1180), 46 + 22), (0, 0, 0), -1)
        cv2.putText(v, leg, (8, 62), FONT, 0.48, (200, 200, 200), 1, AA)
    return v


# =============================================================================================
# Phase 3.5 ADDITION: the four-layer combined overlay (tools/combined_demo.py).
#
# Everything above draws TWO layers (person box + skeleton/heuristic arrow). The hero visual needs
# FOUR on one 1920x1080 frame, which is a legibility problem before it is a CV problem: at the
# measured ~155 px seat pitch, four full-strength layers plus a label per student is soup. Three
# deliberate choices keep it readable, each of which was tried the other way first:
#   1. THE SKELETON IS ALPHA-BLENDED and everything else is not. The skeleton is the only layer made
#      of long lines crossing the whole torso, so it is the only one that can hide another layer.
#      Boxes/arrows/labels stay at full opacity and therefore always win.
#   2. ONE COLOUR PER LAYER, and the skeleton's joints/limbs are shades of ONE hue so the skeleton
#      reads as a single object rather than as three more layers.
#   3. LAYER ORDER = cheapest-to-lose first: skeleton, person box, head box, gaze arrow, label.
#
# THE TWO YAW CONVENTIONS ARE OPPOSITE. This is the single sign trap in the combined frame and it
# is checked in the self-test below:
#     head_dir() above:  yaw > 0  <=>  face points toward the VIEWER'S RIGHT   (derived, module top)
#     6DRepNet:          yaw > 0  <=>  face points toward the VIEWER'S LEFT
# The 6DRepNet sign is read off its OWN arrow formula, which headpose.py copied from the model's
# demo: tip_x = cx + L*sin(-yaw), so +yaw moves the tip to smaller x, i.e. image-left. Confirmed by
# eye on reports/k_headpose/hp_V4_DSC_0032.jpg, where `y+35` and `y+69` point image-left while
# `y-39` and `y-44` point image-right. So agreement between the two estimators means OPPOSITE signs,
# and `hp_dir()` below flips 6DRepNet into the viewer frame that every label on the frame uses.
#
# 6DRepNet's NUMBERS ARE NOT TRUSTED SILENTLY. reports/k_headpose/phase3_headpose.json fails the
# model on its own label-free mirror test (flip_yaw_err median 25.5 deg overall, 44.0 deg on <40 px
# heads; only phase V4 passes at 14.7 deg). The angles are still drawn -- they are the requested
# layer and they are right often enough to be useful -- but a head whose mirror disagreement exceeds
# FLIP_WARN is prefixed `~` on the frame, so a reviewer can never read a fabricated angle as a
# measured one, and the legend says what `~` means.
PERSON_C = YELLOW           # L1 person box: overlay.py's yellow, so a box means the same thing here
HEADBOX_C = (255, 0, 255)   # L2 head box: magenta -- the one bright hue not used by any other layer
GAZE_C = (0, 0, 255)        # L3 6DRepNet gaze arrow: headpose.py's red, unchanged
SKEL_LIMB = (90, 225, 90)   # L4 RTMPose limbs   \  one hue: the skeleton must read as ONE object,
SKEL_JOINT = (170, 255, 170)  # L4 joints         > not as three more layers competing with L1-L3
SKEL_WRIST = (0, 200, 255)  # L4 wrists: amber, the only joint promoted -- hands are the phone cue
SK_ALPHA = 0.62             # skeleton opacity; boxes/arrows/labels stay at 1.0 and always win
DIS_C = (0, 165, 255)       # "the two head-direction estimators disagree" marker

YAW_T_DEG = 30.0            # |yaw| above this is LEFT/RIGHT. 30 is not arbitrary: it is the
                            # threshold phase3_headpose.json already reports (frac_abs_yaw_gt30).
PITCH_T_DEG = -25.0         # pitch below this is DOWN. 6DRepNet pitch is NEGATIVE looking down
                            # (its own arrow: tip_y = cy - L*cos(yaw)*sin(pitch)); corpus median
                            # is -16.4 deg because an exam room is a heads-down room.
FLIP_WARN = 15.0            # mirror-test disagreement above which an angle is drawn as `~y..`

# Head box from keypoints, sized by headpose.py's geometry. SIZE starts from headpose.py's proven
# min(KH*h, KW*w) (11/11 heads on V4/DSC_0032) because it is scale-robust across the 0.42-1.73
# person-box aspect ratios this viewpoint produces; the CENTRE comes from the keypoints because that
# is the part geometry gets wrong -- geometry assumes the head sits top-centre of the person box, and
# every student here is bent over a paper or leaning at a neighbour, which is exactly when it does
# not. The keypoint SIZE refines it but is clamped into [S_LO, S_HI] x the geometric size, so one bad
# keypoint cannot produce a 10 px or a 600 px head.
#   K_SPAN: the widest pair of head landmarks is ear-to-ear, i.e. roughly the head's width.
#   K_SHO:  biacromial width is ~2x head width, so half the shoulder span is the head. Both were
#           first set at 2.15/0.78 and the rendered frame showed head boxes swallowing whole torsos
#           (a bowed student's nose-to-ear span is a diagonal across the skull, not its width);
#           reports/demo35_combined/_smoke is that failure preserved.
# TWO BOXES, DELIBERATELY. What gets DRAWN is the tight box (side == head_px), because a padded box
# is what made the smoke frame unreadable. What gets FED to 6DRepNet is expand(box, HEAD_PAD), which
# is the ~20% context its own demo crops. headpose.py drew the padded one; at these head sizes, with
# three other layers on the frame, that is not legible.
KH, KW, HEAD_PAD = 0.42, 0.55, 0.25     # headpose.py's constants, unchanged
HEAD_KPS = (NOSE, L_EYE, R_EYE, L_EAR, R_EAR)
K_SPAN, K_SHO = 1.35, 0.52              # head size as a multiple of head-kpt span / shoulder width
S_LO, S_HI = 0.55, 1.25                 # keypoint size must stay within this band of s_geo
HEAD_UP = 0.14                          # lift the centre by this x size: the head-keypoint centroid
                                        # sits at eye/nose level, below the middle of the skull


def hp_dir(yaw: float, pitch: float) -> str:
    """6DRepNet angles -> the SAME viewer-frame vocabulary head_dir() uses (FWD/LEFT/RIGHT/DOWN).

    Note the sign flip: 6DRepNet's +yaw is image-LEFT (see the block comment above), so LEFT is the
    POSITIVE branch here and RIGHT the negative one -- the opposite of head_dir(), on purpose."""
    if yaw >= YAW_T_DEG:
        return "LEFT"
    if yaw <= -YAW_T_DEG:
        return "RIGHT"
    return "DOWN" if pitch <= PITCH_T_DEG else "FWD"


def expand(box, pad: float = HEAD_PAD) -> np.ndarray:
    """Grow a square box about its centre by `pad` on each side -- the head-pose CROP, not the box
    that gets drawn. Kept separate so the frame can show the head and the model can see its context.
    """
    x1, y1, x2, y2 = (float(q) for q in box)
    cx, cy, s2 = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) * (1 + 2 * pad)
    return np.array([cx - s2 / 2, cy - s2 / 2, cx + s2 / 2, cy + s2 / 2], np.float32)


def head_box(xyxy, kp=None, sc=None):
    """-> (tight_box_xyxy float4, head_px, source) for ONE student. `source` is "kp" or "geom" and is
    counted in the report, because "the head box came from geometry" is the honest way to say "no
    confident head keypoint here" -- usually a back-row student too small to resolve.

    There is NO matching step and so no chance of pairing a head to the wrong student: the box and
    the keypoints are the same detection row, so this head IS that student's head by construction.
    """
    x1, y1, x2, y2 = (float(q) for q in xyxy)
    s_geo = min(KH * (y2 - y1), KW * (x2 - x1))
    cx, cy, s, src = (x1 + x2) / 2.0, y1 + s_geo / 2.0, s_geo, "geom"
    if kp is not None and sc is not None:
        kp, sc = np.asarray(kp, np.float32), np.asarray(sc, np.float32)
        ok = (sc > KP_CONF) & (kp[:, 0] > 0) & (kp[:, 1] > 0)   # (0,0) is "absent", never a landmark
        pts = np.array([kp[j] for j in HEAD_KPS if ok[j]], np.float32)
        if len(pts):
            cx, cy, src = float(pts[:, 0].mean()), float(pts[:, 1].mean()), "kp"
            s_kp = 0.0
            if len(pts) > 1:            # widest pair of head landmarks ~ the head's visible width
                s_kp = K_SPAN * float(max(np.hypot(*(a - b)) for a in pts for b in pts))
            if ok[L_SHO] and ok[R_SHO]:
                s_kp = max(s_kp, K_SHO * float(np.hypot(*(kp[L_SHO] - kp[R_SHO]))))
            s = float(np.clip(s_kp, S_LO * s_geo, S_HI * s_geo)) if s_kp > 0 else s_geo
            cy -= HEAD_UP * s
    return (np.array([cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2], np.float32),
            float(s), src)


def draw_gaze(v, box, yaw: float, pitch: float, thick: int = 2) -> None:
    """6DRepNet's OWN Z-axis arrow, verbatim from headpose.py, so the picture cannot disagree with
    the model's sign convention -- it points where the model says the nose points."""
    x1, y1, x2, y2 = (int(round(float(q))) for q in box)
    cx, cy, L = (x1 + x2) // 2, (y1 + y2) // 2, max(16, (x2 - x1) // 2)
    yw, pt = -np.deg2rad(float(yaw)), np.deg2rad(float(pitch))
    tip = (int(cx + L * np.sin(yw)), int(cy - L * np.cos(yw) * np.sin(pt)))
    cv2.arrowedLine(v, (cx, cy), tip, GAZE_C, thick, AA, tipLength=0.3)


def _ovl_area(a, b) -> int:
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


LBL_GAP = 3          # px between stacked labels
LBL_NY, LBL_NX = 20, 5   # candidate rows tried above/below the box, and horizontal nudges per row


def _place_lbl(box, tw, th, shape, taken):
    """-> (x1, y1, x2, y2, displaced). overlay.py's `_place` with a wider search and a real cost.

    WHY NOT `_place`: it tries 22 candidates and, when they all collide, returns the LAST one
    regardless -- "still in frame" but overlapping. At 12 students in three rows that is exactly what
    happens: reports/demo35_combined/sharp58_DSC_0058_HERO_f00262.jpg (kept as the before-shot) has
    ID 8 / ID 11 / ID 12 / ID 2 stacked into an unreadable pile with ID 2's direction word completely
    painted over. This searches 20 rows x 5 horizontal nudges, returns the FIRST rect that overlaps
    nothing, and if every candidate collides returns the one with the least overlap instead of the
    last one tried. `taken` here also holds the HEAD BOXES, so a label can never cover the head it
    is describing.

    `displaced` says the label ended up somewhere a reader would not guess from its position, which
    is what earns it a leader line back to its student.
    """
    H, W = shape[:2]
    x1, y1, x2, y2 = (int(q) for q in box)
    step = th + LBL_GAP
    xs = [x1, x1 - tw // 3, x1 + tw // 3, x2 - tw, x1 - tw + 8][:LBL_NX]
    best, best_cost = None, None
    for k in range(LBL_NY):
        for cy in ((y1 - th - k * step, y2 + k * step) if k else (y1 - th, y2)):
            for xi, cx in enumerate(xs):
                px, py = min(max(cx, 0), max(W - tw, 0)), min(max(cy, 0), max(H - th, 0))
                r = (px, py, px + tw, py + th)
                ov = sum(_ovl_area(r, q) for q in taken)
                if not ov:
                    return (*r, k > 1 or xi > 1)
                cost = ov * 4096 + k * 8 + xi        # least overlap, then nearest, then least shift
                if best_cost is None or cost < best_cost:
                    best, best_cost = r, cost
    return (*best, True)


def _lead(v, lbl, box, col) -> None:
    """Thin leader from a displaced label to its student's box. Only drawn when the label has been
    pushed clear of the box, because a leader from a label already touching its box is pure ink."""
    lx1, ly1, lx2, ly2 = lbl
    bx1, by1, bx2, by2 = (int(q) for q in box)
    ax = int(min(max((bx1 + bx2) // 2, lx1 + 2), lx2 - 2))      # label edge nearest the box
    ay = ly2 if (by1 + by2) / 2 > ly2 else ly1
    tx = int(min(max(ax, bx1), bx2))
    ty = by1 if ay <= by1 else (by2 if ay >= by2 else ay)
    if abs(ay - ty) > 4:
        cv2.line(v, (ax, ay), (tx, ty), col, 1, AA)


def draw_combined_frame(bgr: np.ndarray, insts: list[dict], tag: str = "",
                        t_s: float | None = None, out: np.ndarray | None = None,
                        sk: np.ndarray | None = None, legend: bool = True,
                        sk_alpha: float = SK_ALPHA) -> np.ndarray:
    """All four detection stages on one frame. `bgr` is never modified (overlay.py's contract).

    `insts` one dict per student, all keys optional except "xyxy":
        "xyxy"/"xyxy_raw" person box      -> L1   "tid"/"sid" the id drawn in the label
        "head_box","head_px","head_src"   -> L2   (from head_box() above)
        "hp" {"yaw","pitch","flip_yaw_err"} -> L3 (6DRepNet; None/absent = no angle, drawn `y? p?`)
        "kp" (17,2) + "kp_conf" (17,)     -> L4   (RTMPose COCO-17)
        "head" head_dir() dict, "state" HeadTracker.update() dict -> the AUDIT word + TURN cue
    `out`/`sk` recycled scratch buffers (a fresh 1080p frame costs ~7 ms to allocate, ~1.2 ms to
        copy into); `sk` is the layer the skeleton is drawn on before being blended down.

    THE LABEL'S DIRECTION WORD IS DERIVED FROM THE ANGLES PRINTED NEXT TO IT. It has to be, or the
    frame contradicts itself -- an earlier version printed 6DRepNet's `y+68` beside the KEYPOINT
    heuristic's word `DOWN` and a HUD claiming zero disagreements, because the disagreement counter
    only fired when both estimators said LEFT/RIGHT. So `word = hp_dir(the printed yaw, the printed
    pitch)` and the keypoint heuristic became the AUDITOR: where it differs, the label says
    `!=kp DOWN` in full and the HUD counts it, split into `flip` (both say a side, opposite sides --
    the dangerous one) and `axis` (one says a side, the other says forward/down).
    """
    v = out if (out is not None and out is not bgr and out.shape == bgr.shape
                and out.dtype == bgr.dtype) else np.empty_like(bgr)
    np.copyto(v, bgr)
    H, W = v.shape[:2]

    # ---- L4 RTMPose skeleton, on its own layer, blended down before anything else is drawn -------
    posed = [d for d in insts if d.get("kp") is not None]
    if posed:
        s = sk if (sk is not None and sk.shape == v.shape and sk.dtype == v.dtype) \
            else np.empty_like(v)
        np.copyto(s, v)
        for d in posed:
            box = d.get("xyxy_raw", d["xyxy"])
            bh = max(1.0, float(box[3]) - float(box[1]))
            _skel(s, d["kp"], d["kp_conf"], 2 if bh >= 260 else 1, 3 if bh >= 260 else 2)
        cv2.addWeighted(s, sk_alpha, v, 1.0 - sk_alpha, 0.0, dst=v)

    # ---- L1/L2/L3 for EVERY student before ANY label. Boxes and labels used to be drawn in one
    # pass per student, so student 11's yellow box painted over student 2's label; the fix is
    # ordering, not colour.
    tally: Counter = Counter()
    n_head = n_hp = n_flip = n_axis = 0
    rows: list[dict] = []
    for d in insts:
        box = d.get("xyxy_raw", d["xyxy"])
        x1, y1, x2, y2 = (int(round(float(q))) for q in box)
        sid = d.get("sid", d.get("tid", "?"))
        big = (y2 - y1) >= 240
        hd = d.get("head") or {"dir": "?", "yaw": 0.0, "down": 0.0}
        st = d.get("state") or {}
        hot = bool(st.get("sustained"))
        hp, hb = d.get("hp"), d.get("head_box")

        cv2.rectangle(v, (x1, y1), (x2, y2), PERSON_C, 2 if big else 1, AA)     # ---- L1
        if hot:                                   # overlay.py's alert cue: shape, not colour alone
            cv2.rectangle(v, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), GAZE_C, 2)
        if hb is not None:                                                      # ---- L2
            hx1, hy1, hx2, hy2 = (int(round(float(q))) for q in hb)
            cv2.rectangle(v, (hx1, hy1), (hx2, hy2), HEADBOX_C, 1, AA)
            n_head += 1
        if hp is not None and hb is not None:                                   # ---- L3
            draw_gaze(v, hb, hp["yaw"], hp["pitch"], 2 if big else 1)
            n_hp += 1

        # The word follows the numbers printed beside it; the keypoint heuristic audits both.
        if hp is not None:
            shaky = float(hp.get("flip_yaw_err", 0.0)) > FLIP_WARN
            # ROUNDED, so the word is derived from the exact digits the reader sees: a yaw of 29.6
            # prints `y+30` and must therefore read LEFT, not FWD from the unrounded value.
            yy, pp = round(float(hp["yaw"])), round(float(hp["pitch"]))
            ang = f"{'~' if shaky else ''}y{yy:+.0f} p{pp:+.0f}"
            word, mark = hp_dir(yy, pp), ""
            if hd["dir"] != "?" and hd["dir"] != word:
                lat = ("LEFT", "RIGHT")
                bad = word in lat and hd["dir"] in lat        # both say a side, opposite sides
                n_flip, n_axis = n_flip + bad, n_axis + (not bad)
                mark = f" {'!=' if bad else '?='}kp {hd['dir']}"
        else:                                     # no angle: fall back to the audited estimator and
            ang, word = "y? p?", hd["dir"]        # say so, rather than print a number that is absent
            mark = " (kp)" if word != "?" else ""
        tally[word] += 1
        txt = ("! " if hot else "") + f"ID {sid} | {ang} | {word}{mark}"
        small = float(d.get("head_px") or 999) < 40      # back row: real, but not where the eye goes
        fs = 0.46 if small else (0.62 if big else 0.54)
        (tw, th), base = cv2.getTextSize(txt, FONT, fs, 1 if small else 2)
        rows.append({"box": (x1, y1, x2, y2), "sid": sid, "txt": txt, "fs": fs, "small": small,
                     "hot": hot, "mark": mark, "tw": tw + 8, "th": th + base + 4, "base": base,
                     "yaw": hd["yaw"], "move": st.get("move", 0.0), "y1": y1})

    # ---- labels last, de-collided against each other, the header AND the head boxes -------------
    n_hdr = 46 + (40 if legend else 0)
    taken: list[tuple] = [(0, 0, min(W, 1290), n_hdr)]
    taken += [tuple(int(round(float(q))) for q in d["head_box"])
              for d in insts if d.get("head_box") is not None]
    n_disp = 0
    for r in sorted(rows, key=lambda q: q["y1"]):        # top-down: predictable, stable stacking
        lx, ly, rx, ry, disp = _place_lbl(r["box"], r["tw"], r["th"], v.shape, taken)
        taken.append((lx, ly, rx, ry))
        col = _sid_color(r["sid"])
        if r["small"]:                                   # dimmed, so the eye goes to the front rows
            col = tuple(int(c * 0.45) for c in col)
        fill = GAZE_C if r["hot"] else col
        if disp:
            n_disp += 1
            _lead(v, (lx, ly, rx, ry), r["box"], fill)
        cv2.rectangle(v, (lx, ly), (rx, ry), fill, -1)
        cv2.putText(v, r["txt"], (lx + 4, ry - r["base"] - 1), FONT, r["fs"],
                    (255,) * 3 if (r["hot"] or r["small"]) else (0,) * 3, 1 if r["small"] else 2, AA)
        if "!=" in r["mark"]:            # survives a greyscale print / a colourblind reviewer
            cv2.rectangle(v, (lx - 1, ly - 1), (rx + 1, ry + 1), DIS_C, 1)
        # overlay.py's glyph strip: |heuristic yaw| then head MOVEMENT over the tracker's window.
        gl = [((0, 140, 255), min(abs(r["yaw"]), 1.0)), ((255, 120, 255), r["move"])]
        gy, gx0 = min(ry + 2, H - 6), min(lx, max(W - 23 * len(gl) + 3, 0))
        v[gy:gy + 4, gx0:gx0 + 23 * len(gl) - 3] = (60, 60, 60)
        for j, (c, val) in enumerate(gl):
            gx = gx0 + j * 23
            v[gy:gy + 4, gx:gx + int(20 * min(max(float(val), 0.0), 1.0))] = c

    alerts = sorted(str(d.get("sid", d.get("tid", "?"))) for d in insts
                    if (d.get("state") or {}).get("sustained"))
    hdr = (f"{tag}  students={len(insts)} heads={n_head} pose={len(posed)} 6DRepNet={n_hp}"
           + (f"  t={float(t_s):.2f}s" if t_s is not None else "")
           + (f"  TURN {','.join(alerts)}" if alerts else ""))
    hw = min(max(900, 19 * len(hdr)), W)
    cv2.rectangle(v, (0, 0), (hw, 46), (0, 0, 0), -1)
    cv2.putText(v, hdr, (8, 33), FONT, 0.95, GAZE_C if alerts else YELLOW, 2, AA)
    if legend:
        cv2.rectangle(v, (0, 46), (min(W, 1290), 46 + 40), (0, 0, 0), -1)
        for parts, y in (([("L1 person+ID", PERSON_C), ("L2 head box", HEADBOX_C),
                           ("L3 6DRepNet gaze", (80, 80, 255)),
                           ("L4 RTMPose-17 skeleton", SKEL_LIMB), ("wrists", SKEL_WRIST),
                           ("dim = head <40px", (120, 120, 120))], 62),
                         ([("dir from the yaw/pitch shown, VIEWER frame (LEFT = toward image-left): "
                            + " ".join(f"{k}:{tally[k]}" for k in
                                       ("FWD", "LEFT", "RIGHT", "DOWN", "?") if tally[k]),
                           (200, 200, 200)),
                           (f"~y = 6DRepNet mirror self-check off >{FLIP_WARN:.0f}deg",
                            (200, 200, 200)),
                           (f"!=kp side-flip {n_flip} / ?=kp axis {n_axis}", DIS_C)], 80)):
            x = 8
            for j, (s_, c) in enumerate(parts):
                s_ = ("| " if j else "") + s_ + " "
                cv2.putText(v, s_, (x, y), FONT, 0.46, c, 1, AA)
                x += cv2.getTextSize(s_, FONT, 0.46, 1)[0][0]
    return v


def _skel(v, kp, sc, thick: int = 1, rad: int = 2) -> None:
    """draw_skeleton() with the combined frame's palette. Same (0,0)/confidence gates: a limb needs
    BOTH ends to pass, so an absent keypoint can never draw a line to the frame corner."""
    kp, sc = np.asarray(kp, np.float32), np.asarray(sc, np.float32)
    ok = (sc > KP_CONF) & (kp[:, 0] > 0) & (kp[:, 1] > 0)
    for a, b in SKEL:
        if ok[a] and ok[b]:
            cv2.line(v, _pt(kp, a), _pt(kp, b), SKEL_LIMB, thick, AA)
    if ok[L_SHO] and ok[R_SHO] and ok[NOSE]:
        smid = ((kp[L_SHO] + kp[R_SHO]) / 2.0).astype(int)
        cv2.line(v, (int(smid[0]), int(smid[1])), _pt(kp, NOSE), SKEL_LIMB, thick, AA)
    for a, b in HEAD_LINKS:
        if ok[a] and ok[b]:
            cv2.line(v, _pt(kp, a), _pt(kp, b), SKEL_LIMB, 1, AA)
    for j in range(17):
        if ok[j]:
            c, r = (SKEL_WRIST, rad + 1) if j in WRISTS else (SKEL_JOINT, rad)
            cv2.circle(v, _pt(kp, j), r, c, -1, AA)


if __name__ == "__main__":
    # Self-test: the SIGN is what breaks silently, so it is checked against synthetic heads whose
    # true direction is known by construction, then against the real DSC_0098 f252 numbers that were
    # ground-truthed by eye (see module docstring).
    def _mk(nose_dx=0.0, eye_dx=0.0, ear=(0.9, 0.9), up=0.5, sw=100.0):
        kp, sc = np.zeros((17, 2), np.float32), np.zeros(17, np.float32)
        cx, cy = 500.0, 300.0
        kp[L_SHO], kp[R_SHO] = (cx + sw / 2, cy), (cx - sw / 2, cy)
        sc[L_SHO] = sc[R_SHO] = 0.99
        kp[NOSE] = (cx + nose_dx * sw, cy - up * sw)
        sc[NOSE] = 0.98
        iod = 0.2 * sw
        emid = kp[NOSE][0] - eye_dx * iod
        kp[L_EYE], kp[R_EYE] = (emid + iod / 2, kp[NOSE][1] - 8), (emid - iod / 2, kp[NOSE][1] - 8)
        sc[L_EYE] = sc[R_EYE] = 0.95
        kp[L_EAR], kp[R_EAR] = (cx + 0.3 * sw, cy - up * sw), (cx - 0.3 * sw, cy - up * sw)
        sc[L_EAR], sc[R_EAR] = ear
        return kp, sc

    fwd = head_dir(*_mk())
    right = head_dir(*_mk(nose_dx=+0.25, eye_dx=+0.12, ear=(0.30, 0.93)))
    left = head_dir(*_mk(nose_dx=-0.30, eye_dx=-0.53, ear=(0.97, 0.16)))
    down = head_dir(*_mk(up=-0.11))
    assert fwd["dir"] == "FWD" and fwd["yaw"] == 0.0, fwd
    assert right["dir"] == "RIGHT" and right["yaw"] > 0, right
    assert left["dir"] == "LEFT" and left["yaw"] < 0, left
    assert down["dir"] == "DOWN" and down["down"] > 1.0, down
    print(f"sign: nose-right + right-ear-only -> {right['dir']} yaw {right['yaw']:+.2f} | "
          f"nose-left + left-ear-only -> {left['dir']} yaw {left['yaw']:+.2f} | "
          f"bowed -> {down['dir']} down {down['down']:.2f} | neutral -> {fwd['dir']}")

    # A head turned so far the nose is lost: ear asymmetry alone must still answer, not shrug.
    kp, sc = _mk(nose_dx=-0.30, ear=(0.97, 0.16))
    sc[NOSE] = sc[L_EYE] = sc[R_EYE] = 0.05
    only_ear = head_dir(kp, sc)
    assert only_ear["dir"] == "LEFT" and only_ear["n_cues"] == 1, only_ear
    # Both ears weak = covered (hijab/niqab) or too small. That must NOT read as "facing forward".
    kp2, sc2 = _mk(ear=(0.20, 0.18))
    covered = head_dir(kp2, sc2)
    blank = head_dir(np.zeros((17, 2), np.float32), np.zeros(17, np.float32))
    assert "ear" not in covered["cues"] and covered["n_cues"] == 2, covered
    assert blank["dir"] == "?" and blank["n_cues"] == 0, blank
    print(f"nose+eyes lost, ears only -> {only_ear['dir']} (n_cues={only_ear['n_cues']}) | "
          f"both ears covered -> {covered['dir']} without an ear cue (n_cues={covered['n_cues']}) | "
          f"no head keypoints at all -> {blank['dir']}, never a guessed direction")

    # REAL numbers, DSC_0098 f252, transcribed from the calibration run in the module docstring.
    REAL = [("grey hijab back row", +0.237, +0.115, (0.27, 0.93), 0.273, "RIGHT"),
            ("glasses, head down", +0.242, +0.113, (0.32, 0.95), 0.171, "RIGHT"),
            ("floral hijab", -0.165, -0.246, (0.90, 0.51), 0.197, "LEFT"),
            ("red shirt at neighbour", -0.300, -0.532, (0.97, 0.16), 0.537, "LEFT"),
            ("niqab, bowed over paper", -0.024, -0.074, (0.45, 0.35), -0.110, "DOWN"),
            ("striped shirt writing", +0.089, -0.066, (0.63, 0.88), 0.184, "DOWN")]
    bad = []
    for nm, dsho, deye, ear, up, want in REAL:
        got = head_dir(*_mk(nose_dx=dsho, eye_dx=deye, ear=ear, up=up))
        if got["dir"] != want:
            bad.append((nm, want, got["dir"], got["yaw"]))
        print(f"  {nm:26s} nose_dx{dsho:+.3f} ears L{ear[0]:.2f}/R{ear[1]:.2f} up{up:+.3f} "
              f"-> {got['dir']:5s} yaw{got['yaw']:+.2f} down{got['down']:+.2f}")
    assert not bad, bad

    # Sustained turn: 0.5 s of held LEFT fires, one flicker frame does not reset it, and a lateral
    # frame that has stopped happening stops being flagged.
    ht = HeadTracker()
    seq = [("LEFT", -0.9)] * 3 + [("FWD", -0.2)] + [("LEFT", -0.9)] * 20
    res = [ht.update(7, i / 30.0, {"dir": d, "yaw": y}) for i, (d, y) in enumerate(seq)]
    fired = [i / 30.0 for i, r in enumerate(res) if r["sustained"]]
    after = [ht.update(7, (len(seq) + i) / 30.0, {"dir": "FWD", "yaw": 0.0}) for i in range(8)]
    solo = HeadTracker().update(3, 0.0, {"dir": "LEFT", "yaw": -0.9})
    assert fired and fired[0] >= HeadTracker.HOLD_S, fired[:3]
    assert res[-1]["sustained"] == "LEFT" and res[-1]["hold_s"] >= 0.5, res[-1]
    assert after[-1]["sustained"] is None, after[-1]
    assert solo["sustained"] is None, solo             # one frame is never a sustained turn
    print(f"sustained: fires at t={fired[0]:.2f}s (hold>={HeadTracker.HOLD_S}s) despite a flicker "
          f"frame, holds {res[-1]['hold_s']:.2f}s, clears {(len(after) - 1) / 30:.2f}s after the "
          f"turn ends; 1 frame alone never fires")

    # Draw contract: input untouched, nothing painted at the frame corner by absent keypoints.
    rng = np.random.default_rng(0)
    bg = cv2.GaussianBlur((rng.random((1080, 1920, 3)) * 80 + 30).astype(np.uint8), (0, 0), 9)
    kp3, sc3 = _mk(nose_dx=-0.30, ear=(0.97, 0.16), sw=140.0)
    kp3[7:] = 0.0                                      # elbows down: absent, i.e. exactly (0,0)
    sc3[7:] = 0.0
    insts = [{"tid": 7, "xyxy": [420, 180, 700, 460], "kp": kp3, "kp_conf": sc3,
              "head": head_dir(kp3, sc3), "state": {"sustained": "LEFT", "hold_s": 0.8,
                                                    "move": 0.4}}]
    before = bg.copy()
    v = draw_pose_frame(bg, insts, tag="selftest f0", t_s=1.0)
    assert np.array_equal(bg, before), "draw_pose_frame mutated the caller's array"
    assert not np.array_equal(v, bg), "drew nothing"
    corner = int((v[:70, :70] != bg[:70, :70]).any(2).sum())
    far = int((v[900:, 1400:] != bg[900:, 1400:]).any(2).sum())
    assert far == 0, f"{far} px painted far from the only student -- absent keypoints leaked"
    print(f"draw: caller's array unmutated, {int((v != bg).any(2).sum())} px drawn, and the "
          f"opposite corner of the frame is untouched ({far} px) with 10/17 keypoints absent")

    # --- the four-layer combined overlay -------------------------------------------------------
    # THE SIGN TRAP: 6DRepNet's +yaw and head_dir()'s +yaw mean OPPOSITE sides. Asserted both as a
    # label (hp_dir) and as a picture (the arrow tip must move to smaller x for +yaw), because the
    # two could be flipped independently and either alone would put a red arrow on the wrong side.
    assert (hp_dir(+40, 0), hp_dir(-40, 0), hp_dir(0, -40), hp_dir(0, 0)) \
        == ("LEFT", "RIGHT", "DOWN", "FWD"), [hp_dir(+40, 0), hp_dir(-40, 0), hp_dir(0, -40)]
    assert head_dir(*_mk(nose_dx=+0.25, ear=(0.30, 0.93)))["dir"] == "RIGHT" \
        and hp_dir(+40, 0) == "LEFT", "the two yaw conventions are no longer opposite"
    arr = np.zeros((200, 200, 3), np.uint8)
    draw_gaze(arr, (60, 60, 140, 140), +60, 0)
    ys, xs = np.nonzero(arr.any(2))
    arr2 = np.zeros((200, 200, 3), np.uint8)
    draw_gaze(arr2, (60, 60, 140, 140), -60, 0)
    # The box centre is x=100. "Points left" is asserted on the arrow's CENTRE OF MASS, not its
    # extent: a 2 px-thick arrowhead legitimately bleeds a pixel or two past the origin.
    assert xs.mean() < 100 - 10 and np.nonzero(arr2.any(2))[1].mean() > 100 + 10, \
        (xs.mean(), np.nonzero(arr2.any(2))[1].mean())
    print(f"combined sign: 6DRepNet y+40 -> {hp_dir(+40, 0)} while the keypoint heuristic's +yaw "
          f"-> RIGHT (opposite by convention); the y+60 arrow's mass sits at x={xs.mean():.0f} and "
          f"y-60's at x={np.nonzero(arr2.any(2))[1].mean():.0f} either side of the box centre 100, "
          f"i.e. +yaw points image-left exactly as 6DRepNet's own demo draws it")

    # Head box: the SIZE must come from headpose.py's geometry and the CENTRE from the keypoints,
    # so a leaning student's box follows the head instead of the middle of the person box, and the
    # DRAWN box must be the tight one (side == head_px) with the padding applied only to the crop.
    pbox = (400.0, 200.0, 600.0, 560.0)                       # 200x360 person box
    g_box, g_px, g_src = head_box(pbox)
    assert g_src == "geom" and abs(g_px - min(0.42 * 360, 0.55 * 200)) < 1e-3, (g_px, g_src)
    assert abs((g_box[2] - g_box[0]) - g_px) < 1e-3, (g_box, g_px)          # tight, not padded
    assert abs((expand(g_box)[2] - expand(g_box)[0]) - g_px * 1.5) < 1e-3, expand(g_box)
    lean = np.zeros((17, 2), np.float32), np.zeros(17, np.float32)
    lean[0][NOSE], lean[1][NOSE] = (415.0, 250.0), 0.95       # head hard against the left edge
    lean[0][L_SHO], lean[1][L_SHO] = (470.0, 320.0), 0.97
    lean[0][R_SHO], lean[1][R_SHO] = (400.0, 330.0), 0.97
    k_box, k_px, k_src = head_box(pbox, *lean)
    kc, gc = (k_box[0] + k_box[2]) / 2, (g_box[0] + g_box[2]) / 2
    assert k_src == "kp" and abs(kc - 415.0) < 2.0 and gc == 500.0, (k_src, kc, gc)
    assert S_LO * g_px <= k_px <= S_HI * g_px and k_px < g_px, (k_px, g_px)
    huge = np.zeros((17, 2), np.float32), np.zeros(17, np.float32)
    huge[0][NOSE], huge[1][NOSE] = (500.0, 300.0), 0.95       # one absurd shoulder pair -> the
    huge[0][L_SHO], huge[1][L_SHO] = (100.0, 300.0), 0.97     # keypoint SIZE must be clamped, not
    huge[0][R_SHO], huge[1][R_SHO] = (1900.0, 300.0), 0.97    # drawn as a 900 px head
    assert abs(head_box(pbox, *huge)[1] - S_HI * g_px) < 1e-3, head_box(pbox, *huge)[1]
    print(f"head box: geometry alone centres at x={gc:.0f} (middle of the person box) while the "
          f"keypoint version follows the leaning head to x={kc:.0f}; its {k_px:.0f}px size stays "
          f"inside [{S_LO}, {S_HI}]x the geometric {g_px:.0f}px, a 1800px shoulder span clamps to "
          f"{head_box(pbox, *huge)[1]:.0f}px, and the drawn box is tight while expand() adds "
          f"6DRepNet's {HEAD_PAD:.0%} context")

    # Draw contract, four layers: input untouched, nothing at the frame corner from absent keypoints,
    # and every layer's colour actually present on the frame -- a silently-missing layer is the whole
    # risk of a combined visual.
    hb, hpx, _ = head_box([420, 180, 700, 460], kp3, sc3)
    ci = [{"tid": 7, "xyxy": [420, 180, 700, 460], "kp": kp3, "kp_conf": sc3,
           "head_box": hb, "head_px": hpx, "head_src": "kp", "head": head_dir(kp3, sc3),
           "hp": {"yaw": -48.0, "pitch": -12.0, "flip_yaw_err": 31.0},
           "state": {"sustained": "LEFT", "hold_s": 0.8, "move": 0.4}}]
    before = bg.copy()
    full = draw_combined_frame(bg, ci, tag="selftest f0", t_s=1.0)
    assert np.array_equal(bg, before), "draw_combined_frame mutated the caller's array"
    far = int((full[900:, 1400:] != bg[900:, 1400:]).any(2).sum())
    assert far == 0, f"{far} px painted far from the only student -- absent keypoints leaked"

    # Every layer must be individually visible. Asserted by SUPPRESSION, not by exact pixel colour:
    # 1 px LINE_AA strokes are alpha-blended into the background so they never match their own BGR
    # triple exactly, and an exact-colour count silently reported the head box and the skeleton as
    # missing when both were plainly drawn.
    def _minus(**kw):
        return draw_combined_frame(bg, [{**ci[0], **kw}], tag="selftest f0", t_s=1.0)

    layers = {"L4 skeleton": _minus(kp=None, kp_conf=None), "L3 gaze": _minus(hp=None),
              "L2 head box + L3 gaze": _minus(head_box=None, hp=None),
              "L1 person box": draw_combined_frame(bg, [], tag="selftest f0", t_s=1.0)}
    gone = {nm: int((full != im).any(2).sum()) for nm, im in layers.items()}
    assert all(v > 200 for v in gone.values()), gone
    assert not np.array_equal(draw_combined_frame(bg, ci, sk_alpha=1.0),
                              draw_combined_frame(bg, ci, sk_alpha=0.4)), "alpha does nothing"
    print(f"combined draw: caller's array unmutated, frame corner untouched ({far} px), and "
          f"suppressing each layer changes the frame, so none is silently absent: {gone}")

    # Label de-collision, three properties. The failing case is real: on DSC_0058 f262 the twelve
    # students sit in three tight rows and the back row's labels piled up unreadably. Note what the
    # pile actually was -- `_place` DOES avoid overlap here, but it only ever moves labels DOWN a
    # fixed x column, so twelve labels became a wall of text with no way to tell which student each
    # belonged to, and a later student's box painted over an earlier one's text. Hence: keep the
    # zero-overlap property, add x nudges, reserve the head boxes, mark displaced labels for a
    # leader line, and draw every label after every box.
    boxes = [(120 + 155 * (i % 7) + 30 * (i // 7), 150 + 120 * (i // 7), 0, 470 + 120 * (i // 7))
             for i in range(19)]                       # overlay.py's measured worst case: 19
    boxes = [(b[0], b[1], b[0] + 140, b[3]) for b in boxes]   # students at a ~155 px seat pitch
    heads = [(0, 0, 1290, 86)] + [(b[0] + 30, b[1] + 4, b[0] + 100, b[1] + 74) for b in boxes]
    taken, ov, nd, dx = list(heads), 0, 0, 0
    for b in boxes:
        r = _place_lbl(b, 330, 30, (1080, 1920), taken)       # 330 px: labels carry a long string
        ov += sum(_ovl_area(r[:4], q) for q in taken)
        nd += bool(r[4])
        dx += r[0] != min(max(b[0], 0), 1920 - 330)           # moved sideways, which _place cannot
        assert 0 <= r[0] and 0 <= r[1] and r[2] <= 1920 and r[3] <= 1080, r
        taken.append(r[:4])
    assert ov == 0, f"labels overlap by {ov} px"
    assert dx, "no label used a horizontal nudge, so _place_lbl adds nothing over _place"

    # A slot that only exists sideways: everything is covered except one label-sized gap up and to
    # the left of the box. _place pins x to the box's left edge, so for it every candidate collides
    # and it returns the last one it tried -- overlapping, by construction.
    box = (600, 300, 740, 700)
    blocked = [(0, 0, 1920, 270), (0, 300, 1920, 1080), (0, 270, 490, 300), (820, 270, 1920, 300)]
    got = _place_lbl(box, 330, 30, (1080, 1920), blocked)
    old = _place(box, 330, 30, (1080, 1920), blocked)
    assert sum(_ovl_area(got[:4], q) for q in blocked) == 0, got
    assert sum(_ovl_area(old, q) for q in blocked) > 0, old
    print(f"labels: 19 students at a 155px seat pitch -> 0 px of label covering another label or "
          f"head, {nd} displaced (leader-lined), {dx} nudged sideways; where the only free slot is "
          f"sideways _place_lbl finds it and _place returns an overlapping rect "
          f"({sum(_ovl_area(old, q) for q in blocked)} px); and the word is read off the ROUNDED "
          f"angles, so a printed y+30 always says {hp_dir(30, 0)}, never FWD")
    print("pose_overlay.py self-test OK")
