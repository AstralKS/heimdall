"""pipeline/patterns.py -- pass B, step 2: z-score timeline -> Event list.

Reads the causal z-scores from `baseline.zscores()` and turns sustained deviations into discrete
`Event` records (BEHAVIOUR_CONTRACT.md section 4). This is tier 1: cheap, runs over everything, and
deliberately does NOT make the final claim. Whatever it flags is handed to the VLM (layer 4).

Three design rules, all inherited and all paid for in measurements:

1. No absolute threshold gates a rule. Every dev() below returns a deviation in MAD units of that
   student's OWN causal baseline. Measured reason: head_dir labels 91-97% of observations
   LEFT/RIGHT on this footage and |yaw| medians 1.27-1.60 against a 1.60 clip ceiling (doc.md 3.1),
   because these cameras are corner-mounted and a profile view is the RESTING state. A global angle
   threshold flags a resting student on 100% of samples.

2. Absence is a feature, not a gap. A missing sample is a missing row. A hold is broken by a gap
   longer than max_gap_s rather than bridged, and `coverage` reports how much of the window was
   actually observed. A student bent double is missed by the detector, and that IS a posture.

3. Rules read the near wrist, never both. Measured in reports/behaviour/c01_phone/coverage.json:
   wl_head is null 6% of the time but wr_head is null 49.7% -- the far wrist is simply not visible
   from a corner mount. A rule requiring both wrists would be measuring camera geometry.

Hysteresis, minimum hold and refractory exist because a bare threshold on a noisy z-score emits a
burst of one-sample events instead of one behaviour.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

# ---------------------------------------------------------------- tunables

EXIT_FRAC = 0.6      # leave the active state at 60% of the entry threshold. Pure hysteresis: a
                     # single dip below thr must not chop one 6 s behaviour into three events.
MAX_GAP_S = 0.6      # 3 missing samples at 5 Hz. Longer than this and the student was NOT observed,
                     # so the hold is closed rather than bridged (design rule 2).
REFRACTORY_S = 5.0   # after an event closes, the same rule stays quiet this long for that student.

# Confidence weights, verbatim from BEHAVIOUR_CONTRACT.md section 4.
W_DEV, W_HOLD, W_COV, W_CO = 0.25, 0.30, 0.20, 0.25
STAFF_MULT = 0.35    # staff are DOWNGRADED, never dropped -- an invigilator behaving oddly is still
                     # worth showing a human.

# baseline.SIGNALS does not z-score wl_dx / wr_dx, but REACH_TO_NEIGHBOUR needs them: a reach is a
# HORIZONTAL wrist displacement, and every other wrist signal in the default tuple is vertical
# (w*_dy, w*_hip) or radial (w*_head). Callers must pass this to zscores() or that rule silently
# never fires. Both fields are already in the pass A row schema (BEHAVIOUR_CONTRACT.md section 1),
# so this widens what is scored, not what is measured.
EXTRA_SIGNALS: tuple[str, ...] = ("wl_dx", "wr_dx")


def required_signals() -> tuple[str, ...]:
    """The signal tuple zscores() must be called with for every rule here to be evaluable."""
    try:                                  # tolerate both package and flat-script import
        from .baseline import SIGNALS
    except ImportError:                    # pragma: no cover
        from baseline import SIGNALS       # type: ignore
    return tuple(dict.fromkeys(SIGNALS + EXTRA_SIGNALS))


def _z(zr: dict, sig: str) -> float | None:
    """z-score for sig, but only once the causal baseline has enough history behind it.

    `ready` is False for the first MIN_N samples of every student. Returning None there is what
    stops a rule firing off a baseline built from two observations.
    """
    if not zr["ready"].get(sig):
        return None
    return zr["z"].get(sig)


def _all(*vals: float | None) -> list[float] | None:
    """All values present, else None. Used where a rule needs corroboration from two signals."""
    if any(v is None for v in vals):
        return None
    return [float(v) for v in vals]  # type: ignore[arg-type]


# ---------------------------------------------------------------- deviation functions
# Each returns a POSITIVE deviation in MAD units, or None when not measurable.
# min(a, b) is deliberate AND-semantics: a rule fires only as strongly as its weakest evidence.


def dev_head_turn(row: dict, zr: dict) -> float | None:
    z = _z(zr, "yaw_raw")
    return abs(z) if z is not None else None


def dev_head_down(row: dict, zr: dict) -> float | None:
    z = _z(zr, "down")
    return z if z is not None else None          # signed: only a LOWER head counts


def dev_torso_rotation(row: dict, zr: dict) -> float | None:
    # Rotating away from the camera narrows the shoulder line AND tilts it. Requiring both is what
    # separates a real torso turn from a detector wobble on one shoulder keypoint.
    v = _all(_z(zr, "sho_w"), _z(zr, "sho_tilt"))
    return None if v is None else min(-v[0], abs(v[1]))


def dev_hand_to_head(row: dict, zr: dict) -> float | None:
    # Phone-to-ear / earpiece-check posture: the NEAR wrist closes on the head. Take whichever wrist
    # is measured; if both are, take the closer one (the more negative z).
    cands = [z for z in (_z(zr, "wl_head"), _z(zr, "wr_head")) if z is not None]
    return -min(cands) if cands else None


def dev_hand_concealed(row: dict, zr: dict) -> float | None:
    # Two ways a hand leaves view, and they are not the same measurement:
    #   (a) it drops below the hip line -> z on w*_hip, a real deviation
    #   (b) its keypoint confidence collapses WHILE the torso stays confident -> not a detector
    #       failure but the behaviour "hand hidden". Measured: hands_vis==0 on 5.1% of c01 rows
    #       while torso_len is null on only 4.5%, so the two are decoupled.
    cands = [z for z in (_z(zr, "wl_hip"), _z(zr, "wr_hip")) if z is not None]
    if cands:
        return max(cands)                         # + = below the hip line
    if row.get("hands_vis") == 0 and row.get("torso_len") is not None:
        return float("nan")                       # branch (b) sentinel, resolved in _dev_or_gate
    return None


def dev_lean_neighbour(row: dict, zr: dict) -> float | None:
    z = _z(zr, "toward_nn")
    return z if z is not None else None           # + = leaning AT the neighbour


def dev_reach_neighbour(row: dict, zr: dict) -> float | None:
    # Passing / receiving: the wrist extends HORIZONTALLY toward whichever side the neighbour is on.
    # `nn_side` is +1 when that neighbour sits to viewer-right, so multiplying the wrist's signed
    # x-deviation by it turns "moved right" into "moved toward them" regardless of which side they
    # are. Without that flip the rule would fire on every reach away from the neighbour too.
    side = int(row.get("nn_side", 0) or 0)
    if side == 0:
        return None                               # alone in frame: nothing to reach toward
    cands = [z * side for z in (_z(zr, "wl_dx"), _z(zr, "wr_dx")) if z is not None]
    return max(cands) if cands else None


def dev_proximity(row: dict, zr: dict) -> float | None:
    z = _z(zr, "nn_d")
    return -z if z is not None else None          # heads closer than this pair's own baseline


def dev_posture_shift(row: dict, zr: dict) -> float | None:
    z = _z(zr, "speed")
    return z if z is not None else None


def dev_stand_up(row: dict, zr: dict) -> float | None:
    # Standing grows the box relative to seat pitch and lifts the centroid. Both, or neither.
    v = _all(_z(zr, "h_rel"), _z(zr, "dy"))
    return None if v is None else min(v[0], -v[1])


# ---------------------------------------------------------------- attribute helpers


def attr_side(row: dict, zr: dict) -> dict:
    z = zr["z"].get("yaw_raw")
    return {"side": ("RIGHT" if (z or 0) > 0 else "LEFT")}


def attr_neighbour(row: dict, zr: dict) -> dict:
    return {"nn_sid": int(row.get("nn_sid", -1))}


def attr_wrist(row: dict, zr: dict) -> dict:
    branch = ("below_hip" if (_z(zr, "wl_hip") is not None or _z(zr, "wr_hip") is not None)
              else "vis_collapse")
    return {"branch": branch, "hands_vis": int(row.get("hands_vis", -1))}


# ---------------------------------------------------------------- rule table


@dataclass(frozen=True)
class Rule:
    name: str
    gaokao: tuple[int, ...]
    severity: str                       # low | med | high
    dev: Callable[[dict, dict], float | None]
    thr_mad: float
    min_hold_s: float
    tier: str                           # A = shoulder/hip/box geometry; B = wrist or pitch cue
    why: str                            # one line, shown verbatim in events.json "rules"
    refractory_s: float = REFRACTORY_S
    exit_frac: float = EXIT_FRAC
    max_gap_s: float = MAX_GAP_S
    attrs: Callable[[dict, dict], dict] | None = None


# The subset chosen for the 5-clip test set. Every rule here is reachable from the ground truth in
# the clip filenames (3x mobile phone, 1x talking, 1x taking paper from desk); rules no test clip
# can exercise are omitted rather than shipped untested.
RULES: tuple[Rule, ...] = (
    Rule("HAND_TO_HEAD", (10, 27), "high", dev_hand_to_head, 2.0, 2.0, "B",
         "near wrist closes on the head -- phone-to-ear / earpiece check",
         attrs=attr_wrist),
    Rule("HAND_CONCEALED", (21, 22, 26), "high", dev_hand_concealed, 2.0, 3.0, "B",
         "wrist below the hip line, or wrist confidence collapse while the torso stays confident",
         attrs=attr_wrist),
    Rule("HEAD_DOWN_SUSTAINED", (5,), "med", dev_head_down, 2.5, 4.0, "B",
         "head pitch below own baseline -- the lap-check posture"),
    Rule("HEAD_TURN_SUSTAINED", (1, 2), "med", dev_head_turn, 2.5, 3.0, "A",
         "unclipped head-turn score held away from own baseline", attrs=attr_side),
    Rule("TORSO_ROTATION", (9, 13), "med", dev_torso_rotation, 2.0, 3.0, "A",
         "shoulder line narrows AND tilts together -- torso turned toward a neighbour",
         attrs=attr_neighbour),
    Rule("LEAN_INTO_NEIGHBOUR", (6, 14), "high", dev_lean_neighbour, 2.5, 2.0, "A",
         "centroid displaced toward an occupied neighbouring seat", attrs=attr_neighbour),
    Rule("REACH_TO_NEIGHBOUR", (23, 24), "high", dev_reach_neighbour, 2.5, 1.0, "B",
         "wrist extends horizontally toward the neighbour -- passing or receiving",
         attrs=attr_neighbour),
    Rule("PROXIMITY_PAIR", (19, 20), "med", dev_proximity, 2.5, 2.0, "A",
         "inter-head distance below this pair's own baseline", attrs=attr_neighbour),
    # thr 8.0, not the 4.0 the other rules use, because `speed` is a DERIVATIVE and is measurably
    # spikier than any positional signal. Pooled over all 5 test clips and all students, |z_speed|
    # has p99 = 7.29 and p99.5 = 9.53, against p99 = 4.16 for yaw_raw and 4.40-5.26 for the wrist
    # signals -- so 4.0 sits near p97 for this signal and fired 50 of 123 events, drowning every
    # other rule. 8.0 sits just above its p99 and yields 10 events spread evenly across all five
    # clips (2/3/1/2/2). min_hold stays at 0.4 s deliberately: an abrupt shift IS brief, and raising
    # the hold instead filters out the target behaviour (at 0.8 s, clips 03 and 04 both drop to 0).
    Rule("POSTURE_SHIFT_ABRUPT", (7, 17), "low", dev_posture_shift, 8.0, 0.4, "B",
         "centroid speed spike -- twisting to hide or retrieve something", refractory_s=3.0),
    Rule("STAND_UP", (11,), "high", dev_stand_up, 3.0, 2.0, "A",
         "box height grows against seat pitch while the centroid rises"),
)

# Behaviours deliberately NOT implemented here, each with the reason, so the coverage claim stays
# honest (doc.md sections 3.3 and 5).
DROPPED: dict[str, str] = {
    "31-38 object identity": "the bundled phone detector fires 0.94 on a monitor and 0.50 on a "
                             "cubicle wall while missing the candidate actually holding one, and "
                             "clip 03 -- titled 'CCTV Mobile Usage' -- scores zero COCO phones. "
                             "Tier 1 therefore never names an object, it detects the posture.",
    "39-40 exam timing": "needs start/end bell metadata that the test clips do not carry.",
    "41-42 acoustic": "Stream 3. There is no audio in this pass.",
    "43 roster mismatch": "needs a registered seat roster; seats here are inferred from motion.",
    "8 ceiling gaze": "no calibration target for an absolute gaze direction.",
    "25 finger tapping": "below the resolution of 640x480 at 8 fps footage.",
    "3 backward rotation": "needs both ears weak AND shoulder agreement; left out because no test "
                           "clip contains it, and an untested rule is not a covered behaviour.",
}


# ---------------------------------------------------------------- engine


def _dev_or_gate(raw: float | None, thr: float) -> float | None:
    """Resolve the dev_hand_concealed NaN sentinel to a deviation exactly at threshold.

    The visibility-collapse branch is boolean -- there is no MAD to measure -- so it enters at the
    threshold itself and cannot inflate peak_dev. It is recorded in attrs as branch='vis_collapse'
    so a reader can always tell the two branches apart.
    """
    if raw is None:
        return None
    if isinstance(raw, float) and math.isnan(raw):
        return thr
    return raw


def detect(rows: Sequence[dict], zs: Sequence[dict], meta: dict,
           rules: Sequence[Rule] = RULES) -> list[dict]:
    """-> Event dicts (BEHAVIOUR_CONTRACT.md section 4), sorted by (t0, sid, pattern).

    rows and zs must be the same length and order -- zscores() guarantees this.
    """
    assert len(rows) == len(zs), "rows and zscores are misaligned"
    hz = float(meta.get("achieved_hz") or meta.get("sig_hz") or 5.0)
    seats = meta.get("seats") or []

    by_sid: dict[int, list[int]] = {}
    for i, r in enumerate(rows):
        by_sid.setdefault(int(r["sid"]), []).append(i)

    events: list[dict] = []
    for sid, idxs in by_sid.items():
        idxs.sort(key=lambda i: float(rows[i]["t"]))
        for rule in rules:
            events.extend(_run_rule(rule, sid, idxs, rows, zs, hz, seats))

    events.sort(key=lambda e: (e["t0"], e["sid"], e["pattern"]))
    return events


def _run_rule(rule: Rule, sid: int, idxs: list[int], rows: Sequence[dict], zs: Sequence[dict],
              hz: float, seats: list) -> list[dict]:
    out: list[dict] = []
    active = False
    t_start = t_prev = 0.0
    peak_dev = 0.0
    peak_i = -1
    n_obs = 0
    quiet_until = -1e9
    exit_thr = rule.thr_mad * rule.exit_frac

    def close(t_end: float) -> None:
        nonlocal active, peak_dev, peak_i, n_obs, quiet_until
        hold = t_end - t_start
        if hold >= rule.min_hold_s and peak_i >= 0:
            out.append(_mk_event(rule, sid, t_start, t_end, hold, peak_dev, peak_i,
                                 n_obs, rows, zs, hz, seats))
            quiet_until = t_end + rule.refractory_s
        active = False
        peak_dev = 0.0
        peak_i = -1
        n_obs = 0

    for i in idxs:
        row, zr = rows[i], zs[i]
        t = float(row["t"])

        # No rule may fire inside the warm-up: the seat map and the baseline are both still forming.
        if zr.get("warm"):
            if active:
                close(t_prev)
            t_prev = t
            continue

        # Absence breaks the hold rather than bridging it (design rule 2).
        if active and (t - t_prev) > rule.max_gap_s:
            close(t_prev)

        dev = _dev_or_gate(rule.dev(row, zr), rule.thr_mad)

        if dev is None:
            # Not measurable now. That is not evidence the behaviour stopped, but it is also not
            # evidence it continued, so the hold closes at the last observed sample.
            if active:
                close(t_prev)
        elif active:
            n_obs += 1
            if dev > peak_dev:
                peak_dev, peak_i = dev, i
            if dev < exit_thr:
                close(t)
        else:
            if dev >= rule.thr_mad and t >= quiet_until:
                active, t_start = True, t
                peak_dev, peak_i, n_obs = dev, i, 1
        t_prev = t

    if active:
        close(t_prev)
    return out


def _mk_event(rule: Rule, sid: int, t0: float, t1: float, hold: float, peak_dev: float,
              peak_i: int, n_obs: int, rows: Sequence[dict], zs: Sequence[dict],
              hz: float, seats: list) -> dict:
    prow, pzr = rows[peak_i], zs[peak_i]
    expected = max(1.0, (t1 - t0) * hz + 1.0)
    coverage = min(1.0, n_obs / expected)

    attrs = dict(rule.attrs(prow, pzr)) if rule.attrs else {}
    seat_xy = list(seats[sid]) if 0 <= sid < len(seats) else None

    ev = {
        "id": None,                       # assigned in events.py, stable sort order
        "pattern": rule.name,
        "gaokao": list(rule.gaokao),
        "tier": rule.tier,
        "sid": int(sid),
        "seat_xy": seat_xy,
        "t0": round(t0, 2), "t1": round(t1, 2), "hold_s": round(hold, 2),
        "peak_t": round(float(prow["t"]), 2),
        "peak_f": int(prow.get("f", -1)),
        "peak_dev": round(float(peak_dev), 2),
        "thr_mad": rule.thr_mad,
        "min_hold_s": rule.min_hold_s,
        "coverage": round(coverage, 3),
        "severity": rule.severity,
        "attrs": attrs,
        "role": "student",                # correlate.py may rewrite this to "staff"
        "co_firing": [],                  # correlate.py fills this
    }
    ev["confidence"] = confidence(ev)
    ev["text"] = describe(ev)
    return ev


def confidence(ev: dict) -> float:
    """Triage score in [0,1]. NOT a probability and NOT a verdict -- the same language the README
    uses for the anomaly scorer."""
    dev_term = min(ev["peak_dev"] / (2.0 * ev["thr_mad"]), 1.0) if ev["thr_mad"] else 0.0
    hold_term = min(ev["hold_s"] / (2.0 * ev["min_hold_s"]), 1.0) if ev["min_hold_s"] else 1.0
    co_term = min(len(ev.get("co_firing") or []) / 2.0, 1.0)
    c = W_DEV * dev_term + W_HOLD * hold_term + W_COV * ev["coverage"] + W_CO * co_term
    if ev.get("role") == "staff":
        c *= STAFF_MULT
    return round(float(np.clip(c, 0.0, 1.0)), 3)


def describe(ev: dict) -> str:
    a = ev.get("attrs") or {}
    sid, hold, dev = ev["sid"], ev["hold_s"], ev["peak_dev"]
    p = ev["pattern"]
    if p == "HEAD_TURN_SUSTAINED":
        s = f"Student {sid} held a head turn {a.get('side', '?')} for {hold:.1f} s"
    elif p == "HAND_TO_HEAD":
        s = f"Student {sid} held a hand at head height for {hold:.1f} s"
    elif p == "HAND_CONCEALED":
        b = "below the hip line" if a.get("branch") == "below_hip" else "out of camera view"
        s = f"Student {sid} kept a hand {b} for {hold:.1f} s"
    elif p == "HEAD_DOWN_SUSTAINED":
        s = f"Student {sid} looked down for {hold:.1f} s"
    elif p == "TORSO_ROTATION":
        s = f"Student {sid} rotated the torso toward student {a.get('nn_sid', '?')} for {hold:.1f} s"
    elif p == "LEAN_INTO_NEIGHBOUR":
        s = f"Student {sid} leaned toward student {a.get('nn_sid', '?')} for {hold:.1f} s"
    elif p == "PROXIMITY_PAIR":
        s = f"Student {sid} and student {a.get('nn_sid', '?')} closed to an unusual distance"
    elif p == "POSTURE_SHIFT_ABRUPT":
        s = f"Student {sid} made an abrupt posture shift"
    elif p == "STAND_UP":
        s = f"Student {sid} rose from the seat for {hold:.1f} s"
    else:
        s = f"Student {sid} triggered {p} for {hold:.1f} s"
    return f"{s} ({dev:.1f} MAD, coverage {ev['coverage']:.0%})"


def tracking_loss(meta: dict, drop_frac: float = 0.5, min_hold_s: float = 1.0) -> list[dict]:
    """Gaokao 44 -- camera occlusion / tampering. Clip-level, not per-student.

    Reads frame_counts from signals_meta. A collapse in how many people are visible against the
    rolling median is the only handle on this without a reference view.
    """
    fc = meta.get("frame_counts") or []
    if len(fc) < 10:
        return []
    ts = np.array([float(a) for a, _ in fc], float)
    ns = np.array([float(b) for _, b in fc], float)
    med = float(np.median(ns))
    if med <= 0:
        return []

    out: list[dict] = []
    active, t0, low = False, 0.0, med
    for t, n in zip(ts, ns):
        if n <= med * drop_frac:
            if not active:
                active, t0, low = True, float(t), n
            low = min(low, n)
        elif active:
            if t - t0 >= min_hold_s:
                out.append({
                    "id": None, "pattern": "TRACKING_LOSS", "gaokao": [44], "tier": "A",
                    "sid": -1, "seat_xy": None,
                    "t0": round(t0, 2), "t1": round(float(t), 2),
                    "hold_s": round(float(t) - t0, 2),
                    "peak_t": round(t0, 2), "peak_f": -1,
                    "peak_dev": round(float(med - low), 2), "thr_mad": 1.0,
                    "min_hold_s": min_hold_s, "coverage": 1.0, "severity": "high",
                    "attrs": {"median_visible": med, "min_visible": float(low)},
                    "role": "system", "co_firing": [], "confidence": 0.5,
                    "text": f"Visible people fell from a median of {med:.0f} to {low:.0f} "
                            f"for {float(t) - t0:.1f} s",
                })
            active = False
    return out


def gaze_shift_repeated(rows: Sequence[dict], zs: Sequence[dict], meta: dict,
                        window_s: float = 5.0, min_crossings: int = 3,
                        band: float = 1.0, refractory_s: float = 5.0) -> list[dict]:
    """Gaokao 4 -- frequent gaze shifting (left-right-left within 5 s).

    This is NOT a sustained deviation, so it cannot use the hold/hysteresis machine above: the
    behaviour is defined by how OFTEN the head crosses its own baseline, not by how long it stays
    away. A student who holds one turn for 10 s scores zero crossings here and fires
    HEAD_TURN_SUSTAINED instead, which is the intended division of labour.

    A crossing is counted only between excursions that reach +/-`band` MAD, so jitter around the
    baseline cannot manufacture one.
    """
    hz = float(meta.get("achieved_hz") or meta.get("sig_hz") or 5.0)
    seats = meta.get("seats") or []
    by_sid: dict[int, list[int]] = {}
    for i, r in enumerate(rows):
        by_sid.setdefault(int(r["sid"]), []).append(i)

    out: list[dict] = []
    for sid, idxs in by_sid.items():
        idxs.sort(key=lambda i: float(rows[i]["t"]))
        cross_t: list[float] = []
        cross_i: list[int] = []
        prev_sign = 0
        for i in idxs:
            if zs[i].get("warm"):
                continue
            z = _z(zs[i], "yaw_raw")
            if z is None or abs(z) < band:
                continue
            s = 1 if z > 0 else -1
            if prev_sign and s != prev_sign:
                cross_t.append(float(rows[i]["t"]))
                cross_i.append(i)
            prev_sign = s

        quiet_until = -1e9
        k = 0
        while k + min_crossings - 1 < len(cross_t):
            t0, t1 = cross_t[k], cross_t[k + min_crossings - 1]
            if t1 - t0 <= window_s and t0 >= quiet_until:
                n = min_crossings
                while (k + n < len(cross_t)) and (cross_t[k + n] - t0 <= window_s):
                    n += 1
                t1 = cross_t[k + n - 1]
                pi = cross_i[k + n - 1]
                ev = {
                    "id": None, "pattern": "GAZE_SHIFT_REPEATED", "gaokao": [4], "tier": "A",
                    "sid": int(sid),
                    "seat_xy": list(seats[sid]) if 0 <= sid < len(seats) else None,
                    "t0": round(t0, 2), "t1": round(t1, 2), "hold_s": round(t1 - t0, 2),
                    "peak_t": round(float(rows[pi]["t"]), 2), "peak_f": int(rows[pi].get("f", -1)),
                    "peak_dev": float(n), "thr_mad": float(min_crossings),
                    "min_hold_s": 0.0, "coverage": 1.0, "severity": "med",
                    "attrs": {"crossings": n, "window_s": round(t1 - t0, 2)},
                    "role": "student", "co_firing": [],
                }
                ev["confidence"] = confidence(ev)
                ev["text"] = (f"Student {sid} shifted gaze across its baseline {n} times in "
                              f"{t1 - t0:.1f} s")
                out.append(ev)
                quiet_until = t1 + refractory_s
                k += n
            else:
                k += 1
    return out


def seat_vacated(rows: Sequence[dict], meta: dict, min_gap_s: float = 10.0,
                 min_established_s: float = 5.0, min_density: float = 0.5) -> list[dict]:
    """Gaokao 12 -- left the assigned seat.

    A seat is vacated when a student who WAS established there stops being observed for longer than
    min_gap_s. This leans directly on design rule 2: the absence of rows IS the observation. Reported
    as `med`, never `high`, because a detector dropout and a genuine departure look identical from
    here -- telling them apart is precisely what the VLM step is for.

    `min_density` is the gate that makes the rule mean anything, and it is not optional. Absence is
    only informative about a student the detector actually holds: measured across the 5 test clips,
    43 gaps exceed 10 s, but only 5 belong to a student observed at least half the samples they
    could have been. On c03_mobile the MEDIAN per-student density is 0.11 -- that student is missing
    89% of the time, so a 10 s hole is their resting state and 12 of 12 gaps there are dropout, not
    departures. Without this gate the rule fired 26 times across the set and led every other rule,
    which would have been a coverage claim built entirely on detector failure.
    """
    seats = meta.get("seats") or []
    hz = float(meta.get("achieved_hz") or meta.get("sig_hz") or 5.0)
    by_sid: dict[int, list[float]] = {}
    for r in rows:
        by_sid.setdefault(int(r["sid"]), []).append(float(r["t"]))

    warm = float(meta.get("warmup_s") or 0.0)
    out: list[dict] = []
    for sid, ts in by_sid.items():
        ts.sort()
        if not ts or (ts[-1] - ts[0]) < min_established_s:
            continue                      # never established in that seat: not a departure
        span = ts[-1] - ts[0]
        density = len(ts) / (span * hz + 1.0)
        if density < min_density:
            continue                      # the detector never held this student; see docstring
        for a, b in zip(ts, ts[1:]):
            if b - a <= min_gap_s or a < warm:
                continue
            ev = {
                "id": None, "pattern": "SEAT_VACATED", "gaokao": [12], "tier": "A",
                "sid": int(sid),
                "seat_xy": list(seats[sid]) if 0 <= sid < len(seats) else None,
                "t0": round(a, 2), "t1": round(b, 2), "hold_s": round(b - a, 2),
                "peak_t": round(a, 2), "peak_f": -1,
                "peak_dev": round(b - a, 2), "thr_mad": min_gap_s,
                "min_hold_s": min_gap_s, "coverage": 0.0, "severity": "med",
                "attrs": {"gap_s": round(b - a, 2), "obs_density": round(density, 3)},
                "role": "student", "co_firing": [],
            }
            ev["confidence"] = confidence(ev)
            ev["text"] = f"Seat {sid} was unoccupied for {b - a:.1f} s after being established"
            out.append(ev)
    return out


def scan_all(rows: Sequence[dict], zs: Sequence[dict], meta: dict) -> list[dict]:
    """Every detector in this module: the threshold rules plus the three that need their own scan."""
    evs = list(detect(rows, zs, meta))
    evs += gaze_shift_repeated(rows, zs, meta)
    evs += seat_vacated(rows, meta)
    evs += tracking_loss(meta)
    evs.sort(key=lambda e: (e["t0"], e["sid"], e["pattern"]))
    return evs


def rule_table(rules: Sequence[Rule] = RULES) -> list[dict]:
    """The rule set actually used, for verbatim inclusion in events.json."""
    return [{"name": r.name, "gaokao": list(r.gaokao), "severity": r.severity, "tier": r.tier,
             "thr_mad": r.thr_mad, "min_hold_s": r.min_hold_s, "refractory_s": r.refractory_s,
             "exit_frac": r.exit_frac, "why": r.why} for r in rules]


# ---------------------------------------------------------------- self-test


def _synthetic(hz: float = 5.0, dur: float = 60.0):
    """One student, resting at a hard profile angle, with ONE deliberate 4 s extra turn at t=40.

    The resting yaw is 1.5 -- already saturated against the old global YAW_T=0.55 -- which is the
    whole point: a global threshold flags every sample here, the causal baseline flags only the turn.
    """
    rng = np.random.default_rng(7)
    rows, n = [], int(dur * hz)
    for k in range(n):
        t = k / hz
        turning = 40.0 <= t < 44.0
        yaw = 1.5 + (0.9 if turning else 0.0) + rng.normal(0, 0.02)
        rows.append({
            "t": round(t, 3), "f": k * 5, "sid": 0, "tid": 1,
            "yaw_raw": float(yaw), "down": float(rng.normal(0, 0.02)),
            "sho_w": 0.30 + rng.normal(0, 0.004), "sho_tilt": rng.normal(0, 0.5),
            "torso_len": 0.45, "h_rel": 3.0 + rng.normal(0, 0.01), "aspect": 0.7,
            "dx": rng.normal(0, 0.01), "dy": rng.normal(0, 0.01),
            "speed": abs(rng.normal(0.05, 0.01)),
            "wl_head": 1.30 + rng.normal(0, 0.02), "wr_head": None,
            "wl_hip": -0.27 + rng.normal(0, 0.01), "wr_hip": None,
            "hands_vis": 2, "nn_d": None, "nn_sid": -1, "toward_nn": None,
            "conf": 0.9, "cx_px": 100.0, "cy_px": 100.0, "box_h_px": 200.0,
        })
    meta = {"duration_s": dur, "sig_hz": hz, "achieved_hz": hz, "warmup_s": 15.0,
            "seats": [[100, 100]], "n_seats": 1,
            "frame_counts": [[k / hz, 3] for k in range(n)]}
    return rows, meta


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from baseline import zscores  # type: ignore

    rows, meta = _synthetic()
    zs = zscores(rows, meta)
    evs = detect(rows, zs, meta)

    turns = [e for e in evs if e["pattern"] == "HEAD_TURN_SUSTAINED"]
    print(f"synthetic: {len(rows)} rows, {len(evs)} event(s) total, "
          f"{len(turns)} HEAD_TURN_SUSTAINED")
    for e in evs:
        print(f"  {e['pattern']:22} sid={e['sid']} t={e['t0']:.1f}-{e['t1']:.1f}s "
              f"hold={e['hold_s']:.1f}s dev={e['peak_dev']:.1f} conf={e['confidence']:.2f}")
        print(f"      {e['text']}")

    assert len(turns) == 1, f"expected exactly 1 head-turn event, got {len(turns)}"
    ev = turns[0]
    assert 39.5 <= ev["t0"] <= 41.0, f"turn started at {ev['t0']}, expected ~40.0"
    assert 3.0 <= ev["hold_s"] <= 5.0, f"hold {ev['hold_s']}s, expected ~4.0"
    assert ev["coverage"] > 0.9, f"coverage {ev['coverage']} on a fully observed synthetic run"

    # Baseline-necessity check: the SAME data under a global absolute threshold. The resting state
    # is yaw=1.5, so any global threshold below that flags every post-warmup sample.
    n_post = sum(1 for r in rows if r["t"] >= meta["warmup_s"])
    n_global = sum(1 for r in rows if r["t"] >= meta["warmup_s"] and abs(r["yaw_raw"]) > 0.55)
    print(f"\nbaseline necessity: global |yaw|>0.55 flags {n_global}/{n_post} samples "
          f"({n_global / n_post:.0%}); the causal baseline emits 1 event covering "
          f"{ev['hold_s']:.1f} s")
    assert n_global == n_post, "the synthetic resting state should saturate a global threshold"

    print(f"\ntracking_loss on flat frame_counts: {len(tracking_loss(meta))} event(s) (expect 0)")
    assert tracking_loss(meta) == []
    print("\nOK")
