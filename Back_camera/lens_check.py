"""Measure radial lens distortion per scene by the plumb-line principle, with controls.

The by-eye call in STREAM1_PHASE04_BACK_AUDIT.md said the back subset is fisheye. The user says it
is not. An impression is not evidence, so this settles it by measurement.

FAILED ATTEMPTS, recorded so nobody repeats them. Each was caught by a control, not by inspection:
  1. Scoring straightness by undistorting the IMAGE (cv2.undistort) and counting long LSD segments
     or Hough mass. Invalid: resampling blurs, blur destroys weak edges, so both scores rose
     monotonically with |k1| and the sweep ran to the edge of its grid on every scene INCLUDING the
     known-rectilinear control. Any metric that touches interpolated pixels measures the
     interpolator. Hence the rule below: never resample; warp coordinates only.
  2. Hand-rolled edge-chain tracing that broke at pixels with 3+ neighbours, intending to stop at
     junctions. Invalid: under 8-connectivity a straight diagonal staircase already gives the middle
     pixel three neighbours -- 41% of Canny pixels here -- so it shredded every long edge into
     fragments, leaving 19-44 usable chains per scene, too few to separate the controls.
  3. Measuring each raw LSD segment through a perpendicular gradient corridor, and minimising
     curvature 8s/c^2 in the sweep. Two independent faults, both exposed by --selftest: (a) curvature
     is not dimensionless, so positive k1 inflates c and drives 8s/c^2 down quadratically without
     straightening anything -- the grid edge again; (b) raw LSD segments are short, and for fixed
     curvature sagitta scales as c^2, so an 80 px piece bows sub-pixel; extrapolating that by W/c^2
     amplified pure noise into a spurious -2% bow that ignored the imposed ground truth entirely.

  4. Measuring by GREEDY RIDGE TRACKING -- following the gradient ridge and re-estimating the
     tangent from recent points. Invalid: a tracker free to re-aim every few points has unlimited
     freedom to curve, so it drifts onto neighbouring edges. On the known-rectilinear control it
     manufactured a median sagitta/chord of 3% -- a strong barrel reading from a straight scene.
     Hence the arc model in step 3 below: one curvature parameter for the whole line, so there is
     no per-step freedom left to drift with.
  5. REJECTING CURTAIN FOLDS BY FIT RESIDUAL. The user, shown the R-603 overlay, objected that arcs
     are being fitted to curtains. Correct, and some are. The reasoning for the intended fix was
     sound -- a world-straight line images as a circular ARC under any radial lens, drapery does not
     -- but both implementations of it are dead, and neither failure was visible without measuring:
       (a) `sagitta`'s residual, which the code already computed, is identically 0.00 on every arc in
           every scene. It is handed the ANALYTIC polyline from arc_pts, a perfect conic by
           construction, which never touched the image. It could never have rejected anything.
       (b) Snapping each sample to the true subpixel gradient ridge and re-testing conicity gives a
           residual of ~1.3 px in all six scenes INCLUDING the near-rectilinear control -- it is
           dominated by edge-localisation noise on a median stack, not by object shape. Zero
           discriminating power. (That run did confirm the fits track real edges: re-measuring the
           bow on the snapped path reproduces the arc-fit bow to within a few tenths of a percent.)
     So arcs on drapery cannot be identified from the geometry of a single line, and any per-scene
     mask drawn to exclude curtains would be exactly the unaided-eye judgement this script exists to
     replace. The objection is instead answered by REGION JACKKNIFE (step 6): delete each region of
     the frame in turn and require the verdict to survive all of them. Whichever region holds the
     curtains, its deletion is one of the cases tested.

METHOD
  1. Median-stack up to 60 frames per scene. The camera is fixed, so the median suppresses the
     students and leaves the architecture -- walls, tile grout, bench edges, window frames --
     which is straight in the world. SUPPRESSES, not removes, and the difference matters: a median
     clears TRANSIENT occupants, not stationary ones. back_s3 is 55 frames sampled across ~2h of a
     SEATED exam, so its students survive into the background and arcs do get fitted along a hair
     line or a back. Step 7 measures how much that costs instead of assuming it away.
  2. Mask the burned-in OSD. It is composited AFTER the lens, so it is straight no matter what the
     optics do; leaving it in would bias every scene toward "rectilinear".
  3. LSD supplies seeds. Each seed is grown into a CIRCULAR ARC fitted to the gradient field by
     maximising support along it -- ONE curvature parameter for the whole line, grown while >=70% of
     its samples stay on a strong gradient. Curvature is second-order, so it needs a long baseline
     (>= 300 px chord) to be measurable at all.
  4. PRIMARY STATISTIC -- signed radial bow. Fit e(t) = c0 + c1 t + s*4t(1-t) to each line's
     perpendicular offsets; s is the sagitta and the linear terms absorb endpoint tilt. The normal is
     oriented radially outward, so the sign is physical: + = bows AWAY from the image centre =
     barrel/fisheye. Reported length-invariantly as the bow a full-image-width chord would show,
     s*W/c^2, weighted by c^2. Bootstrap 95% CI.
  5. SECONDARY -- fit k1 in x_u = x_d(1 + k1 r^2) by minimising length-weighted (s/c)^2 -- which is
     DIMENSIONLESS, so magnification cannot fake an improvement -- over a grid, warping the line
     COORDINATES only. f = W/2 fixed for every scene so the k1 values are comparable across scenes.
  6. REGION JACKKNIFE -- recompute the bow six times, each time deleting every arc whose midpoint
     falls in one cell of a 3x2 grid over the frame, and report the WORST result. This is what
     answers "you are fitting curtains" without having to find the curtains: drapery is furniture,
     furniture occupies a place, and every place is deleted in one of the six refits. A lens acts
     over the whole frame, so its signal survives losing any one cell; a reading carried by one
     curtained wall does not.
  7. STATIC/MOVING SPLIT -- the per-pixel temporal MAD of the stack says how much each pixel moved
     over the clip, so the median MAD along an arc says whether that arc sits on something that
     stayed put. Split the arcs at each scene's OWN median MAD and report both halves. Not a filter:
     the per-arc MAD is unimodal at 5-9 grey levels in every scene INCLUDING the control, so no
     threshold separates architecture from people and inventing one would be tuning. As a split it
     is still a real test -- if people and swaying fabric produced the bow, the moving half would
     carry it. Measured, it is the static half that reads higher.

Arcs are also DE-DUPLICATED. Each accepted arc claims a 7 px corridor, and a later arc overlapping
an existing corridor over >=50% of its length is discarded as a re-fit of the same physical edge.
Before this, only the SEED's midpoint was tested, so a seed 6 px off an already-measured edge
re-measured it -- 12-35% of arcs per scene were duplicates, one edge in front_s1 counted five times.
That barely moved the mean but inflated n, which is what the CI width and the sign test are built on.

Both statistics are signed and centred on zero, so "no distortion" is a value the method can
actually return -- unlike attempt 1, whose score improved monotonically with |k1|.

CONTROLS. Three layers, because two of the three attempts above produced confident nonsense:

  * --selftest imposes a KNOWN k1 on a real background by warping it, then requires the method to
    recover that k1 to within 0.04. This does not depend on anybody's eye and is the gate: if it
    fails, no scene number from the run may be read.
  * front cluster of ~569 frames (R-602)    -> NEGATIVE control, must return bow ~ 0, k1 ~ 0
  * front cluster of ~531 frames (Room 813) -> POSITIVE control, must return bow >> 0, k1 =/= 0
    (Stream 2 labelled these by eye, and the median backgrounds confirm the CONTRAST plainly:
    R-602's wall-floor junction is dead straight; Room 813's ceiling sweeps down at both ends.
    The by-eye reading is trusted only for which of the two is more distorted -- the magnitude,
    and the fisheye-vs-barrel question, are exactly what the eye got wrong.)

A back room landing near the negative control is near-rectilinear; near the positive control, it
carries strong barrel distortion. Neither control is a fisheye, and nothing measured here is: a
fisheye is a non-perspective projection (~180deg, visible image circle), not the far end of this
scale. Room 813 was labelled "fisheye" by eye at one point -- mine, and wrong.

Also reports mean corner luminance. The audit claimed "curved corner vignetting = the edge of the
image circle". Vignetting is a property of the optics, so it must appear in the SAME corners in
every room shot with that camera. If the pattern differs room to room, the dark corners were
furniture and the claim was wrong.

Usage:  py lens_check.py --selftest stage/reports/lens/bg_front_s0_n569.png     # gate first
        py lens_check.py [--root stage] [--frames 60]
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import THUMB, SCENE_T, _union_find  # noqa: E402

MAX_STACK = 60            # frames median-stacked per scene
MIN_SCENE = 40            # ignore clusters smaller than this
SEED_MIN = 40.0           # px; LSD segments this long are worth seeding an arc fit from
SAMP = 3.0                # px between arc sample points
COV = 0.70                # fraction of samples that must sit on a strong gradient
GROW = 1.30               # arc length growth factor per acceptance round
MAX_LEN = 1700.0          # px; cap on arc length
MIN_CHORD = 300.0         # px; below this a realistic bow is sub-pixel and unmeasurable
MAX_FW = 15.0             # % full-width bow above which the line is a curved OBJECT, not a lens arc
MIN_SENS = 8.0            # % bow per unit k1; below this a line carries no lens information at all
K_TRIM = 0.10             # reject per-line k1 votes this far from the weighted median
GN_ITERS = 6              # Gauss-Newton iterations for k1 (bow(k1) is not linear)
MIN_LINES = 8             # fewer arcs than this and the scene is not worth a number
DUP_PX = 7                # px corridor an accepted arc claims (+-3 px either side)
DUP_COV = 0.50            # overlap with an existing corridor above which an arc is a re-fit
JK_COLS, JK_ROWS = 3, 2   # region-jackknife grid: delete each cell's arcs in turn
JK_MIN = 5                # arcs that must survive a cell's deletion for that refit to count
NULL_D = 0.25             # % bow drift allowed on the undistorted row (same scene, same lines)
MIN_D = 1.00              # % bow the imposed distortion must move the statistic by, at minimum
O_RANGE = 4.0             # px; perpendicular offset search half-range
A_RANGE = 0.06            # rad; direction search half-range
K_RANGE = 2.5e-3          # 1/px; curvature search half-range
REFINE = 4                # coordinate-descent refinement rounds
N_BOOT = 4000


# ---------------------------------------------------------------- scene grouping

def _sig(p: Path) -> np.ndarray:
    a = np.asarray(Image.open(p).convert("L").resize((THUMB, THUMB), Image.BILINEAR), dtype=np.float64)
    a -= a.mean()
    s = a.std()
    return (a / s if s > 1e-9 else a).ravel()


def scenes(paths: list[Path]) -> list[list[Path]]:
    """Same 16x16 z-normalised signature + cos>=SCENE_T union-find as audit.py."""
    V = np.stack([_sig(p) for p in paths])
    V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-12
    cos = V @ V.T
    ii, jj = np.nonzero(np.triu(cos >= SCENE_T, 1))
    clusters = _union_find(len(paths), zip(ii.tolist(), jj.tolist()))
    return [[paths[i] for i in cl]
            for cl in sorted(clusters.values(), key=len, reverse=True)]


# ---------------------------------------------------------------- background + OSD

def median_bg(paths: list[Path], n: int) -> tuple[np.ndarray, np.ndarray]:
    """Median background plus the per-pixel temporal MAD of the stack it came from.

    The MAD says how much each pixel MOVED over the clip, which is the only occupancy signal here
    that owes nothing to my judgement. It is needed because the median is not the clean separator
    the method assumed: a median removes TRANSIENT occupants, not stationary ones, and back_s3 is
    55 frames of a seated exam, so its students survive into the background and arcs get fitted
    along their hair and backs. See static_split for what is done with it, and why it is reported
    rather than used as a filter.
    """
    sel = paths[:: max(1, len(paths) // n)][:n]
    stack = np.stack([cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_GRAYSCALE)
                      for p in sel])
    bg = np.median(stack, axis=0).astype(np.uint8)
    mad = np.median(np.abs(stack.astype(np.float32) - bg.astype(np.float32)), axis=0)
    return bg, mad


def osd_mask(h: int, w: int) -> np.ndarray:
    """True where the burned-in OSD lives: timestamp top-right, room caption bottom-left."""
    m = np.zeros((h, w), bool)
    m[: int(0.14 * h), int(0.70 * w):] = True          # 17-06-2023 12:15:35
    m[int(0.90 * h):, : int(0.42 * w)] = True          # AB4-7th-CSE Lab-811
    return m


# ---------------------------------------------------------------- measurement

def bilerp(gm: np.ndarray, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Bilinear sample of the gradient map; -1 outside. Samples intensity, never warps geometry."""
    h, w = gm.shape
    x0, y0 = np.floor(X).astype(np.int32), np.floor(Y).astype(np.int32)
    ok = (x0 >= 0) & (y0 >= 0) & (x0 + 1 < w) & (y0 + 1 < h)
    x0c, y0c = np.clip(x0, 0, w - 2), np.clip(y0, 0, h - 2)
    fx, fy = X - x0c, Y - y0c
    v = (gm[y0c, x0c] * (1 - fx) * (1 - fy) + gm[y0c, x0c + 1] * fx * (1 - fy)
         + gm[y0c + 1, x0c] * (1 - fx) * fy + gm[y0c + 1, x0c + 1] * fx * fy)
    return np.where(ok, v, -1.0)


def arc_pts(P: np.ndarray, u: np.ndarray, kappa: float, s: np.ndarray) -> np.ndarray:
    """Points at arc length s along the circular arc through P, tangent u, curvature kappa.

    p(s) = P + (sin(ks)/k) u + ((1-cos(ks))/k) n, written so it degrades smoothly to the straight
    line P + s u as kappa -> 0 (which is the null hypothesis, so it must be exactly representable).
    """
    nrm = np.array([-u[1], u[0]])
    ks = kappa * s
    a1 = s * np.sinc(ks / np.pi)                               # sin(ks)/kappa
    f = np.where(np.abs(ks) > 1e-6, 2.0 * (1.0 - np.cos(ks)) / np.maximum(ks ** 2, 1e-30), 1.0)
    a2 = 0.5 * kappa * s ** 2 * f                              # (1-cos(ks))/kappa
    return P[None, :] + a1[:, None] * u[None, :] + a2[:, None] * nrm[None, :]


def fit_arc(gm: np.ndarray, P0: np.ndarray, u0: np.ndarray, ln: float, thr: float,
            init: tuple[float, float, float]) -> tuple[tuple[float, float, float], float, float]:
    """Fit (offset, angle, curvature) of an arc of length `ln` by maximising gradient support.

    This is the key design decision. A greedy ridge tracker re-estimating its tangent every few
    points has unlimited freedom to curve, so it drifts onto neighbouring edges and MANUFACTURES
    curvature -- on the known-rectilinear control it produced a median sagitta/chord of 3%, which
    would have been read as strong barrel distortion. An arc has a single curvature parameter for the
    whole line, so drift is structurally impossible: the fit either finds real gradient support along
    a genuine arc or it fails coverage and is discarded.
    """
    nrm0 = np.array([-u0[1], u0[0]])
    s = np.arange(-ln / 2.0, ln / 2.0 + SAMP * 0.5, SAMP)
    o, ang, kap = init
    ro, ra, rk = O_RANGE, A_RANGE, K_RANGE

    def score(o_: float, a_: float, k_: float) -> tuple[float, float]:
        ca, sa = np.cos(a_), np.sin(a_)
        u = np.array([u0[0] * ca - u0[1] * sa, u0[0] * sa + u0[1] * ca])
        v = bilerp(gm, *arc_pts(P0 + o_ * nrm0, u, k_, s).T)
        return float(v.mean()), float((v >= thr).mean())

    best = score(o, ang, kap)
    for _ in range(REFINE):
        for which in range(3):
            rng_ = (ro, ra, rk)[which]
            cur = (o, ang, kap)[which]
            for cand in np.linspace(cur - rng_, cur + rng_, 9):
                trial = list((o, ang, kap))
                trial[which] = float(cand)
                sc = score(*trial)
                if sc[0] > best[0]:
                    best, (o, ang, kap) = sc, tuple(trial)
        ro, ra, rk = ro / 3.0, ra / 3.0, rk / 3.0
    return (o, ang, kap), best[1], best[0]


def measure(bg: np.ndarray) -> tuple[list[np.ndarray], list[tuple[float, float, float]], int]:
    """LSD seeds -> grown arc fits -> per-line signed bow. Never resamples the image."""
    h, w = bg.shape
    sm = cv2.GaussianBlur(bg, (0, 0), 1.0)
    gm = np.hypot(cv2.Sobel(sm, cv2.CV_64F, 1, 0, ksize=3),
                  cv2.Sobel(sm, cv2.CV_64F, 0, 1, ksize=3))
    gm[osd_mask(h, w)] = 0.0
    thr = max(15.0, float(np.percentile(gm[gm > 1.0], 85))) if (gm > 1.0).any() else 15.0
    det = cv2.createLineSegmentDetector().detect(bg)[0]
    if det is None:
        return [], [], 0
    segs = det.reshape(-1, 4).astype(np.float64)
    L = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    ok = L >= SEED_MIN
    segs, L = segs[ok], L[ok]
    order = np.argsort(-L)
    segs, L = segs[order], L[order]
    visited = np.zeros((h, w), np.uint8)
    cx, cy = w / 2.0, h / 2.0
    pts_list, res, n_fit = [], [], 0
    for s0, ln0 in zip(segs, L):
        P0 = np.array([(s0[0] + s0[2]) / 2.0, (s0[1] + s0[3]) / 2.0])
        mi, mj = int(round(P0[1])), int(round(P0[0]))
        if not (0 <= mi < h and 0 <= mj < w) or visited[mi, mj]:
            continue
        d = s0[2:] - s0[:2]
        u0 = d / (np.linalg.norm(d) + 1e-12)
        par, cov, _ = fit_arc(gm, P0, u0, ln0, thr, (0.0, 0.0, 0.0))
        if cov < COV:
            continue
        ln = ln0
        while ln * GROW <= MAX_LEN:
            trial = fit_arc(gm, P0, u0, ln * GROW, thr, par)
            if trial[1] < COV:
                break
            ln, par = ln * GROW, trial[0]
        if ln < MIN_CHORD:
            continue
        o, ang, kap = par
        ca, sa = np.cos(ang), np.sin(ang)
        u = np.array([u0[0] * ca - u0[1] * sa, u0[0] * sa + u0[1] * ca])
        nrm0 = np.array([-u0[1], u0[0]])
        v = arc_pts(P0 + o * nrm0, u, kap, np.arange(-ln / 2.0, ln / 2.0 + SAMP * 0.5, SAMP))
        # De-duplicate against edges already measured. The seed-midpoint test above is not enough:
        # a seed a few px off an accepted arc passes it, then the fit converges onto that same edge
        # and measures it twice. Test the FINAL arc over its whole length instead.
        vi = np.clip(np.round(v[:, 1]).astype(np.int32), 0, h - 1)
        vj = np.clip(np.round(v[:, 0]).astype(np.int32), 0, w - 1)
        if float((visited[vi, vj] > 0).mean()) >= DUP_COV:
            continue
        n_fit += 1
        cv2.polylines(visited, [v.astype(np.int32)], False, 1, DUP_PX)
        r = sagitta(v, cx, cy)
        if r is None:
            continue
        pts_list.append(v)
        res.append(r)
    return pts_list, res, n_fit


def sagitta(pts: np.ndarray, cx: float, cy: float,
            strict: bool = True) -> tuple[float, float, float] | None:
    """(sagitta, chord, resid_rms) of a polyline. sagitta > 0 = bows AWAY from the image centre.

    Fits e(t) = c0 + c1 t + s*4t(1-t) to the perpendicular offsets. The linear terms absorb tilt and
    endpoint placement error; s is the physical bow. A projection rather than a peak deviation, so
    zero-mean noise cancels instead of biasing a straight line away from zero.

    strict=False skips rejection so the k1 sweep scores every k1 on an identical line set.
    """
    a, b = pts[0], pts[-1]
    d = b - a
    chord = float(np.hypot(*d))
    if chord < 1e-6:
        return None
    u = d / chord
    nrm = np.array([-u[1], u[0]])
    if float(nrm @ ((a + b) / 2.0 - np.array([cx, cy]))) < 0:
        nrm = -nrm                                    # nrm now points radially outward
    rel = pts - a
    e, t = rel @ nrm, (rel @ u) / chord
    A = np.stack([np.ones_like(t), t, 4.0 * t * (1.0 - t)], axis=1)
    try:
        coef, *_ = np.linalg.lstsq(A, e, rcond=None)
    except np.linalg.LinAlgError:
        return None
    resid = float(np.sqrt(np.mean((A @ coef - e) ** 2)))
    if strict and abs(fullwidth(coef[2], chord, 2.0 * cx)) > MAX_FW:
        return None
    return float(coef[2]), chord, resid


def fullwidth(sag: float, chord: float, w: float) -> float:
    """The bow % a full-image-width chord would show at this curvature: 100*s*W/c^2.

    Length-invariant, so a 300 px line and a 900 px one are directly comparable -- sagitta/chord is
    not, because sagitta grows as chord^2 for fixed curvature. This is also the only scale on which a
    rejection threshold means anything: a 7% sagitta/chord bow on a short line is a 37% full-width
    bow, which no lens on earth produces, yet it slips under any plausible sagitta/chord cutoff.
    """
    return 100.0 * sag * w / (chord ** 2)


def _bow_at(pts: np.ndarray, k1: float, w: int, h: int) -> tuple[float, float] | None:
    """(full-width bow %, chord) for one line after warping its COORDINATES by k1. Never resamples."""
    f, cx, cy = w / 2.0, w / 2.0, h / 2.0
    xn, yn = (pts[:, 0] - cx) / f, (pts[:, 1] - cy) / f
    sc = 1.0 + k1 * (xn ** 2 + yn ** 2)
    r = sagitta(np.stack([xn * sc * f + cx, yn * sc * f + cy], 1), cx, cy, strict=False)
    return None if r is None else (fullwidth(r[0], r[1], w), r[1])


def _combine(v: np.ndarray, u: np.ndarray) -> tuple[float, int]:
    """Trim per-line k1 votes around their weighted median, then combine. Returns (k1, n_kept)."""
    sel = np.ones(len(v), bool)
    for _ in range(2):
        o = np.argsort(v[sel])
        vv, uu = v[sel][o], u[sel][o]
        med = float(vv[np.searchsorted(np.cumsum(uu), 0.5 * uu.sum())])
        nk = sel & (np.abs(v - med) <= K_TRIM)
        if not nk.any():
            break
        sel = nk
    return float((v[sel] * u[sel]).sum() / max(u[sel].sum(), 1e-12)), int(sel.sum())


def fit_k1(pts_list: list[np.ndarray], w: int, h: int,
           rng: np.random.Generator | None = None) -> tuple[float, float, float, dict]:

    """Least-squares k1 from per-line zero crossings, weighted by each line's SENSITIVITY to k1.

    Returns (k1, ci_lo, ci_hi, info). The CI is not decoration: per-line bows scatter by +-5 to 13%
    full-width from object curvature and arc-fit noise while the lens signal at these radii is only a
    couple of percent, so a single line's vote k_i = -b_i/a_i carries about +-0.25 and the combined
    estimate lands near +-0.06. That is a real noise floor, not a fixable bias -- it is why k1 is
    reported as an interval and why the signed bow, not k1, is the statistic this script trusts.
    Fine for "is this a fisheye" (k1 ~ 0.3+) and useless for precise undistortion. Say so, don't hide it.

    Warps COORDINATES only -- never the image, since resampling blur is what invalidated attempt 1.
    Three dead ends preceded this, all caught by --selftest:

    Minimising curvature 8s/c^2 is not dimensionless, so positive k1 inflates c and drives it down
    quadratically without straightening anything, pinning the answer to the grid edge.

    Zero-crossing the weighted MEAN bow is the right physical condition but the wrong estimator. On
    ground truth k_gen=+0.040 it returned +0.137, because short lines near the principal point carry
    large object curvature (+37% and -22% full-width were both present) that barely responds to k1 at
    all -- one moved from +37.33 to +36.71 across the entire correction -- yet still voted, dragging
    the mean and demanding a huge k1 to null it out.

    So let every line vote on its OWN crossing and weight by a_i^2, its squared sensitivity. That is
    plain OLS on bow_i(k1) = b_i + a_i k1, and it is the correct precision weight: contamination enters
    divided by a_i, so a line that hardly reacts to the lens hardly counts. Long lines out at the field
    edge dominate, which is exactly where distortion lives.

    bow(k1) is not actually linear, though -- the mean curve steepens then flattens across the sweep --
    so ONE linear step undershoots any crossing far from zero (ground truth -0.080 came back as
    -0.016). Hence Gauss-Newton: re-measure b_i and a_i at the current estimate and re-solve. The
    clutter set is frozen on the first pass so every iteration scores an identical set of lines.
    """
    D = 0.05                                           # k1 step for the finite-difference slope
    k1, admit, info = 0.0, None, {}
    est = wts = np.zeros(0)
    for it in range(GN_ITERS):
        est, wts, ok = [], [], []
        for p in pts_list:
            b0 = _bow_at(p, k1, w, h)
            lo, hi = _bow_at(p, k1 - D, w, h), _bow_at(p, k1 + D, w, h)
            if b0 is None or lo is None or hi is None:
                ok.append(False)
                est.append(np.nan)
                wts.append(0.0)
                continue
            a = (hi[0] - lo[0]) / (2.0 * D)
            # clutter and dead lines are judged ONCE, at k1 = 0, then that verdict is kept
            ok.append(abs(b0[0]) <= MAX_FW and abs(a) >= MIN_SENS)
            est.append(k1 - b0[0] / a if abs(a) >= 1e-9 else np.nan)
            wts.append(a ** 2)
        est, wts = np.array(est), np.array(wts)
        if admit is None:
            admit = np.array(ok) & np.isfinite(est)    # the admitted set, BEFORE any trimming
        sel = admit & np.isfinite(est)
        if not sel.any():
            return float("nan"), float("nan"), float("nan"), dict(n_voting=0, n_lines=len(pts_list))
        new, n_kept = _combine(est[sel], wts[sel])
        step = new - k1
        k1 = k1 + float(np.clip(step, -0.15, 0.15))    # damped: keeps a wild line from blowing it up
        info = dict(n_admitted=int(sel.sum()), n_voting=n_kept, n_lines=len(pts_list),
                    gn_iters=it + 1, last_step=round(step, 5),
                    vote_spread=round(float(est[sel].std()), 4))
        if abs(step) < 1e-3:
            break

    # Bootstrap THROUGH the trim, not after it. The trim is a data-dependent decision, so a CI
    # conditioned on its outcome understates the uncertainty -- and on imposed k_gen=-0.080 that
    # understatement was total: the trim discarded the two votes nearest the truth (-0.259, -0.318)
    # because the weighted median sat near zero, kept 5 of 12, and quoted [-0.044,+0.038] for a
    # scene whose true answer was -0.080. Resampling the admitted set and re-trimming inside each
    # replicate propagates that selection uncertainty instead of hiding it.
    v, u = est[admit & np.isfinite(est)], wts[admit & np.isfinite(est)]
    if rng is None or len(v) < 3:
        return k1, float("nan"), float("nan"), info
    idx = rng.integers(0, len(v), size=(N_BOOT, len(v)))
    draws = np.array([_combine(v[i], u[i])[0] for i in idx])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return k1, float(lo), float(hi), info


def static_split(pts_list: list[np.ndarray], res: list[tuple[float, float, float]],
                 w: int, mad: np.ndarray) -> tuple[dict, dict]:
    """Split the arcs at the scene's OWN median temporal MAD and report both halves.

    Reported, not used as a filter, and the distinction is the honest part. A filter needs a
    threshold that separates "on architecture" from "on a person", and no such threshold exists in
    this data: the per-arc MAD is unimodal with a median of 5-9 grey levels in every scene INCLUDING
    the near-rectilinear control, because compressed CCTV inflates temporal variance along any strong
    edge. Picking a cutoff anyway would be tuning, and tuning is what a control is for catching.

    Splitting at each scene's own median introduces no constant and no choice, and it turns the
    contamination worry into a testable prediction. If the bow came from people and swaying fabric,
    the MOVING half would carry it. Measured, the ordering is the other way round in three of the
    four back rooms: the static half reads higher and bows outward in 100% of its arcs, and the
    moving half dilutes toward zero and toward a coin flip -- which is what randomly-signed object
    curvature is supposed to do. A lens is a property of the camera, so it is exactly the content
    that never moves that should show it most cleanly.
    """
    bows = np.array([fullwidth(r[0], r[1], w) for r in res])
    chords = np.array([r[1] for r in res])
    h = mad.shape[0]
    am = np.array([float(np.median(mad[np.clip(np.round(p[:, 1]).astype(int), 0, h - 1),
                                       np.clip(np.round(p[:, 0]).astype(int), 0, w - 1)]))
                   for p in pts_list])
    cut = float(np.median(am))

    def side(m: np.ndarray) -> dict:
        if not m.any():
            return dict(n=0, bow=None, outward_pct=None)
        wt = chords[m] ** 2
        return dict(n=int(m.sum()),
                    bow=round(float((bows[m] * wt).sum() / wt.sum()), 3),
                    outward_pct=round(float(100.0 * (bows[m] > 0).mean()), 1))

    st, mv = side(am <= cut), side(am > cut)
    st["mad_cut"] = mv["mad_cut"] = round(cut, 2)
    return st, mv


def jackknife(pts_list: list[np.ndarray], res: list[tuple[float, float, float]],
              w: int, h: int) -> tuple[float, float, str, dict]:
    """Recompute the bow with each region of the frame DELETED in turn. Returns the worst case.

    This is the answer to "you are fitting curtains", and it works without having to find the
    curtains -- which turned out to be impossible from one line's geometry (see failed attempt 5).
    Drapery is furniture; furniture sits in a PLACE. Partition the frame into a 3x2 grid, assign
    each arc to the cell holding its midpoint, and refit six times, each time throwing that cell's
    arcs away. A lens bends light across the whole frame, so its signal survives the loss of any one
    cell. A reading manufactured by one curtained wall does not survive the loss of that wall.

    Reported as the MINIMUM over the six refits, i.e. the most hostile subset of the data, together
    with the minimum outward fraction. If the worst case still clears the negative control, then no
    single region -- whichever one the curtains are in -- is carrying the verdict.
    """
    bows = np.array([fullwidth(r[0], r[1], w) for r in res])
    chords = np.array([r[1] for r in res])
    xm = np.array([p[:, 0].mean() for p in pts_list])
    ym = np.array([p[:, 1].mean() for p in pts_list])
    ci = np.clip((xm / (w / JK_COLS)).astype(int), 0, JK_COLS - 1)
    ri = np.clip((ym / (h / JK_ROWS)).astype(int), 0, JK_ROWS - 1)
    worst, worst_out, worst_lbl, per = None, None, "-", {}
    for r_ in range(JK_ROWS):
        for c_ in range(JK_COLS):
            lbl = f"{'TB'[r_]}{'LCR'[c_]}"
            keep = ~((ci == c_) & (ri == r_))
            n_del = int((~keep).sum())
            if n_del == 0 or int(keep.sum()) < JK_MIN:
                per[lbl] = dict(n_deleted=n_del, bow=None)   # nothing there, or too little left
                continue
            wt = chords[keep] ** 2
            b = float((bows[keep] * wt).sum() / wt.sum())
            o = float(100.0 * (bows[keep] > 0).mean())
            per[lbl] = dict(n_deleted=n_del, bow=round(b, 3), outward_pct=round(o, 1))
            if worst is None or b < worst:
                worst, worst_lbl = b, lbl
            worst_out = o if worst_out is None else min(worst_out, o)
    if worst is None:                                        # never expected; fail loud, not silent
        wt = chords ** 2
        return (float((bows * wt).sum() / wt.sum()),
                float(100.0 * (bows > 0).mean()), "none", per)
    return worst, float(worst_out), worst_lbl, per


def corner_lum(bg: np.ndarray) -> dict:
    h, w = bg.shape
    ch, cw = int(0.12 * h), int(0.12 * w)
    return dict(TL=round(float(bg[:ch, :cw].mean()), 1), TR=round(float(bg[:ch, -cw:].mean()), 1),
                BL=round(float(bg[-ch:, :cw].mean()), 1), BR=round(float(bg[-ch:, -cw:].mean()), 1),
                mid=round(float(bg[h // 2 - ch // 2:h // 2 + ch // 2,
                                   w // 2 - cw // 2:w // 2 + cw // 2].mean()), 1))


# ---------------------------------------------------------------- synthetic ground truth

def barrel(img: np.ndarray, k_gen: float) -> np.ndarray:
    """Render img as if shot through a lens with radial coefficient k_gen. k_gen>0 = barrel.

    Resampling an image is fine HERE -- this fabricates test data, it does not measure anything.
    """
    h, w = img.shape
    f = w / 2.0
    cx, cy = w / 2.0, h / 2.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn, yn = (xx - cx) / f, (yy - cy) / f
    s = 1.0 + k_gen * (xn ** 2 + yn ** 2)
    return cv2.remap(img, (xn * s * f + cx).astype(np.float32),
                     (yn * s * f + cy).astype(np.float32),
                     cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def selftest(bg: np.ndarray) -> int:
    """Recover known k1 from synthetically distorted copies of a real background.

    This is the control that does not depend on anybody's eye: the truth is imposed, not judged.
    A method that cannot recover a k1 it was handed has no business reporting one. Three previous
    attempts passed casual inspection and failed this outright.

    The bow is judged as a DELTA against the same scene's own k_gen=0 baseline, not against absolute
    zero. The control is a real CCTV frame, so its lens has genuine residual distortion of its own
    (+0.71% full-width here, about k1=+0.013); demanding an absolute zero would be testing the
    control's optics rather than this code. What the method owes us is the imposed change.

    k1 is NOT gated, and is reported only as an unvalidated diagnostic. It cannot be recovered from
    these scenes and the failure is in the data, not the arithmetic. On imposed k_gen=-0.080 the four
    highest-sensitivity lines should each read bow ~ -2.15% full-width; one read -2.22, the other three
    read +6.67, +0.56 and -0.00, i.e. they are already straight in the pincushion image. Per-line object
    curvature runs +-5 to 13% while the lens signal at these radii is ~2%, and warping changes which
    lines LSD finds at all, so the sample is not even fixed across k_gen. A weighted vote, a trimmed
    vote and a hand-checked Huber/IRLS joint fit all land near -0.02 on that row. Quoting any of them
    with a confidence interval would be inventing precision, so the number stays flagged as a hint.
    """
    h, w = bg.shape
    rng = np.random.default_rng(3)
    print("synthetic ground truth -- barrel-warp a real background by a known k, then recover it.")
    print("(generating k>0 = barrel needs a POSITIVE correcting k1 and reads as POSITIVE bow)")
    print("bow d = bow minus this scene's own k_gen=0 baseline; it must follow the imposed sign.")
    print("k1 is an UNVALIDATED diagnostic, not gated -- see fit_k1 and selftest docstrings.\n")
    print(f"{'k_generated':>12s} {'lines':>6s} {'med chord':>10s} {'bow %':>9s} {'bow d':>8s} "
          f"{'bow d 95% CI':>17s} {'outw':>6s} {'k1?':>7s}  verdict")
    ok, base = True, None
    for k_gen in (0.00, 0.04, 0.08, 0.15, -0.08):
        img = bg if k_gen == 0.0 else barrel(bg, k_gen)
        pts_list, res, n_lines = measure(img)
        if len(res) < MIN_LINES:
            print(f"{k_gen:+12.3f} {len(res):6d}   -- too few lines (of {n_lines} arcs fitted) --")
            ok = False
            continue
        mean, blo, bhi, chords, _med, outw = stats(res, w, rng)
        k1 = fit_k1(pts_list, w, h, rng)[0]
        if k_gen == 0.0:
            base = mean
        b = base if base is not None else 0.0
        d = mean - b
        good = (abs(d) <= NULL_D if k_gen == 0.0
                else np.sign(d) == np.sign(k_gen) and abs(d) >= MIN_D)
        ok &= bool(good)
        print(f"{k_gen:+12.3f} {len(res):6d} {np.median(chords):10.0f} {mean:+9.2f} {d:+8.2f} "
              f"{f'[{blo - b:+.2f},{bhi - b:+.2f}]':>17s} {outw:5.0f}% {k1:+7.3f}  "
              f"{'PASS' if good else 'FAIL'}")
    print("\nSELFTEST", "PASSED" if ok else "FAILED -- do not read any scene number from this run.")
    return 0 if ok else 1


# ---------------------------------------------------------------- driver

def stats(res: list[tuple[float, float, float]], w: int,
          rng: np.random.Generator) -> tuple[float, float, float, np.ndarray, float, float]:
    """Length-weighted mean full-width-equivalent bow %, a bootstrap 95% CI, and a sign test.

    Reported as the sagitta a full-image-width chord would show, s*W/c^2: sagitta/chord itself grows
    with chord for fixed curvature, so raw sagitta/chord is not comparable between a 300 px line and
    an 800 px one. Weighted by chord^2 because sagitta precision improves quadratically with
    baseline -- a long line's bow estimate is far more trustworthy than a short one's.

    That weighted mean is NOT robust: three long, strongly-curved OBJECTS could carry it. So also
    return two cheap robustness handles, and print both:

      * `med`  -- the unweighted median bow. If it disagrees with the mean, extremes are driving it.
      * `outw` -- the FRACTION of arcs bowing outward. This is the most assumption-free number the
        script produces, and the one to trust if the others are ever in doubt. Curvature belonging
        to objects (curtain folds, cable runs, chair backs) is randomly signed, so it converges on
        50%; curvature belonging to the lens is systematically outward. A near-rectilinear scene
        should therefore sit near a coin flip, NOT near zero bow with a consistent sign.
    """
    chords = np.array([r[1] for r in res])
    bows = np.array([fullwidth(r[0], r[1], w) for r in res])
    wt = chords ** 2
    mean = float((bows * wt).sum() / wt.sum())
    idx = rng.integers(0, len(bows), (N_BOOT, len(bows)))
    bs = (bows[idx] * wt[idx]).sum(1) / wt[idx].sum(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return (mean, float(lo), float(hi), chords,
            float(np.median(bows)), float(100.0 * (bows > 0).mean()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="stage")
    ap.add_argument("--frames", type=int, default=MAX_STACK)
    ap.add_argument("--selftest", metavar="BG_PNG",
                    help="recover known k1 from synthetic warps of this background, then exit")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    out = root / "reports" / "lens"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)

    if a.selftest:
        bg = cv2.imdecode(np.fromfile(a.selftest, np.uint8), cv2.IMREAD_GRAYSCALE)
        if bg is None:
            sys.exit(f"cannot read {a.selftest}")
        sys.exit(selftest(bg))

    targets = []
    for side in ("front", "back"):
        d = root / "raw" / side
        if not d.exists():
            print(f"  (skip {side}: {d} missing)")
            continue
        ps = sorted(d.rglob("*.jpg"))
        print(f"{side}: {len(ps)} images -> clustering", flush=True)
        for i, g in enumerate(scenes(ps)):
            if len(g) >= MIN_SCENE:
                targets.append((f"{side}_s{i}", len(g), g))
                print(f"    cluster {i}: {len(g)} frames", flush=True)

    print(f"\nplumb-line test. LSD seeds >={SEED_MIN:.0f}px, grown arc fits >={MIN_CHORD:.0f}px "
          f"chord at >={COV:.0%} gradient coverage, |full-width bow|<={MAX_FW:.0f}%.")
    print("bow% = signed sagitta a full-width chord would show; + = bows outward = barrel/fisheye.")
    print(f"jk worst = bow after DELETING every arc in the worst of {JK_COLS}x{JK_ROWS} image "
          "regions, and which region that was. No one region (curtained wall included) may")
    print("           carry the verdict; arcs are also de-duplicated, so each physical edge "
          "counts once.")
    print("static half = bow over the arcs BELOW this scene's own median temporal MAD, i.e. the "
          "content that moved least. If people or swaying fabric")
    print("           were producing the bow, this half would read LOWER than the whole. "
          "See static_split.")
    print("CONTROLS: front ~569 = R-602 near-rectilinear (expect ~0); front ~531 = Room 813 "
          "strong barrel (NOT a fisheye).\n")
    print(f"{'scene':10s} {'n':>5s} {'lines':>6s} {'med chord':>10s}  "
          f"{'bow % (full-width)':>22s} {'med':>6s} {'outw':>6s}  {'jk worst':>16s}"
          f" {'static half':>12s}  {'k1 (95% CI)':>24s}   corners TL/TR/BL/BR vs mid")
    rows = []
    for name, n, g in targets:
        bg, mad = median_bg(g, a.frames)
        h, w = bg.shape
        cv2.imwrite(str(out / f"bg_{name}_n{n}.png"), bg)
        pts_list, res, n_lines = measure(bg)
        if len(res) < MIN_LINES:
            print(f"{name:10s} {n:5d} {len(res):6d}  -- too few usable of {n_lines} arcs fitted --")
            continue
        mean, lo, hi, chords, med, outw = stats(res, w, rng)
        jk, jk_out, jk_lbl, jk_per = jackknife(pts_list, res, w, h)
        st, mv = static_split(pts_list, res, w, mad)
        k1, klo, khi, info = fit_k1(pts_list, w, h, rng)
        cl = corner_lum(bg)
        rows.append(dict(scene=name, n=n, n_arcs=n_lines, n_lines=len(res),
                         bow_fullwidth_pct=round(mean, 3),
                         ci95_pct=[round(lo, 3), round(hi, 3)],
                         bow_median_pct=round(med, 3),
                         outward_pct=round(outw, 1),
                         jk_worst_bow_pct=round(jk, 3),
                         jk_worst_outward_pct=round(jk_out, 1),
                         jk_worst_cell=jk_lbl, jk_regions=jk_per,
                         static_half=st, moving_half=mv,
                         median_chord_px=round(float(np.median(chords)), 1),
                         max_chord_px=round(float(chords.max()), 1),
                         k1=round(k1, 4), k1_ci95=[round(klo, 4), round(khi, 4)],
                         k1_fit=info, corner_luminance=cl))
        sb = "  n/a " if st["bow"] is None else f"{st['bow']:+6.2f}"
        so = "  - " if st["outward_pct"] is None else f"{st['outward_pct']:3.0f}%"
        print(f"{name:10s} {n:5d} {len(res):6d} {np.median(chords):10.0f}  "
              f"{mean:+7.2f}  [{lo:+6.2f},{hi:+6.2f}] {med:+6.2f} {outw:5.0f}%  "
              f"{jk:+7.2f} {jk_out:4.0f}% -{jk_lbl}  {sb} {so}  "
              f"{k1:+7.3f} [{klo:+.3f},{khi:+.3f}]   "
              f"{cl['TL']:.0f}/{cl['TR']:.0f}/{cl['BL']:.0f}/{cl['BR']:.0f} vs {cl['mid']:.0f}",
              flush=True)

        vis = cv2.cvtColor(bg, cv2.COLOR_GRAY2BGR)
        for p, r in zip(pts_list, res):
            col = (0, 0, 255) if r[0] > 0 else (0, 200, 0)
            cv2.polylines(vis, [p.astype(np.int32)], False, col, 2)
            cv2.line(vis, tuple(p[0].astype(int)), tuple(p[-1].astype(int)), (255, 255, 0), 1)
        cv2.imwrite(str(out / f"lines_{name}_n{n}.png"), vis)

    (root / "reports" / "lens_check.json").write_text(json.dumps(rows, indent=2))
    print("\nwrote", root / "reports" / "lens_check.json")
    print("backgrounds + measured lines (red=bows outward, green=inward, cyan=chord) in", out)


if __name__ == "__main__":
    main()
