"""Per-student causal baseline: turns raw signals into deviations from that student's own normal.

WHY THIS MODULE EXISTS, in one measurement. On the hero clip, `head_dir`'s |yaw| has p5/p50/p95 of
1.600/1.600/1.600 against pose_overlay.SCORE_CLIP = 1.60, and 91.9% of all observations exceed
YAW_T = 0.55. These cameras are corner-mounted while candidates face a monitor, so a profile view is
the RESTING STATE. Any global head threshold flags essentially everyone, forever. The only usable
question is therefore not "is this student turned" but "is this student turned *for them*" -- which
is what this module answers, per student, in MAD units.

That is the same normalisation windows.py already applies to position (seat-relative, divided by the
student's own median box height), extended to angle and to hands. It is also what makes a threshold
portable to a camera we have never seen, since nothing in it is measured in pixels or degrees.

CAUSAL, ON PURPOSE. The baseline for a sample at time t uses only that student's samples strictly
BEFORE t: an expanding window while t < warmup_s, a trailing `trail_s` window after. A whole-clip
median would be cheaper and slightly better here, and would not exist in the live dashboard this
feeds, so it is not used. orchestrator.py makes the same trade and documents the same reason.

THE HONEST LIMITATION, stated because the self-test measures it: a trailing baseline ADAPTS. A
student who slumps gradually over a minute is absorbed into their own normal and does not fire; the
same total movement delivered in two seconds does. That is the correct bias for catching events and
the wrong bias for catching slow drifts, and it is why HEAD_DOWN_SUSTAINED cannot be the only
posture rule.

Output schema: BEHAVIOUR_CONTRACT.md section 3.
"""
from __future__ import annotations

import numpy as np

# The numeric signals a rule may threshold. Ordered head -> torso -> box -> hands -> neighbours.
# `yaw_raw` and the cue_* fields are here rather than `yaw` because `yaw` is clipped at 1.6 and is
# saturated for the median student on this footage: a saturated signal has no gradation for a
# deviation to be measured against. See signals.yaw_raw().
SIGNALS: tuple[str, ...] = (
    "yaw_raw", "cue_sho", "cue_ear", "cue_up", "down",
    "sho_w", "sho_dx", "sho_tilt", "torso_len", "sho_hip_dx",
    "h_rel", "aspect", "dx", "dy", "speed",
    "wl_dy", "wr_dy", "wl_head", "wr_head", "wl_hip", "wr_hip",
    "nn_d", "toward_nn",
)

MIN_N = 8               # 8 samples at 5 Hz = 1.6 s of history. Below this a median is not robust,
                        # and a rule that fires on a 3-sample baseline fires on noise.
MIN_CAL = 30            # samples the CALIBRATION window must hold before its pooled scale is
                        # trusted. Measured: c02_phone's occupancy is 0.18 and its candidates arrive
                        # late, so only 16 of 2485 rows fall inside warmup_s = 20 s. Sixteen samples
                        # of `down` were all exactly 0, the pooled scale came out 0.00000, the floor
                        # fell to EPS and |z| reached 56600. The old guard (len(v) <= 2) only caught
                        # an EMPTY window, not a present-but-unrepresentative one.
FLOOR_FRAC = 0.15       # MAD floor as a fraction of the signal's POOLED cross-student scale
REL_FRAC = 0.05         # ...and as a fraction of its typical MAGNITUDE, for when the pooled scale
                        # is also ~0 (one student, or a signal nobody varied). Both terms are needed:
                        # the self-test's constant-series case produced |z| = 10000 with only the
                        # first. Signals that legitimately centre on zero (dx, sho_dx, toward_nn)
                        # have ~0 median magnitude, so this term contributes nothing to them and the
                        # pooled term governs -- which is the correct behaviour for a signed offset.
EPS = 1e-4              # absolute floor, so an all-constant clip cannot divide by zero
SCALE = 1.4826          # MAD -> sigma for a normal distribution
P90_SIGMA = 1.6449      # p90 of |N(0,1)| -> the p90 spread term below is in sigma units too, so the
                        # two estimators are directly comparable and agree on a normal sample


def _num(v) -> float:
    """Missing, None and NaN all collapse to NaN here -- one representation of 'not measured'."""
    if v is None:
        return np.nan
    try:
        f = float(v)
    except (TypeError, ValueError):
        return np.nan
    return f if np.isfinite(f) else np.nan


def _robust(v: np.ndarray) -> tuple[float, float]:
    """-> (median, robust sigma). The sigma is max(MAD-based, p90-based), both normalised to sigma.

    WHY TWO ESTIMATORS. MAD is exactly 0 whenever more than half a window sits on one value, and
    several signals here do that by construction: `down` is a head-pitch cue that is 0 unless a cue
    fires, and it is exactly 0 on 22-47% of rows (c01_phone: 47%). Median 0, MAD 0, and REL_FRAC's
    term is 0 too because the median it scales is 0 -- so every floor term vanished for precisely the
    signals that needed one, and |z| reached 56600 on c02_phone and 753 on c01_phone. Those are not
    events; they are a divisor collapsing.

    p90(|v - med|) / 1.6449 is the same quantity as MAD/0.6745 for a normal sample -- measured on
    N(0,1): 1.006 vs 1.003, a 0.3% disagreement -- so taking the larger costs nothing on a
    well-behaved signal and rescues one with a mass point at its median: on a series that is 0 for
    75% of samples and ~1.0 for the rest, MAD-sigma is 0.000 while p90-sigma is 0.640.

    Like the floor, this only ever RAISES the denominator, so it can suppress an event but never
    invent one.

    Written against a sorted deviation array rather than np.median + np.percentile because this runs
    once per (row, signal) -- 87k times on the hero clip. The two-library-call version cost 10 s per
    clip, which contradicts the whole reason pass A and pass B are split. Values are identical:
    np.percentile's default interpolation is linear, reproduced here.
    """
    n = v.size
    s = np.sort(v)
    m = float(s[n // 2]) if n % 2 else float(0.5 * (s[n // 2 - 1] + s[n // 2]))
    dev = np.abs(v - m)
    dev.sort()
    mad = SCALE * (float(dev[n // 2]) if n % 2 else float(0.5 * (dev[n // 2 - 1] + dev[n // 2])))
    idx = 0.9 * (n - 1)
    lo = int(idx)
    hi = min(lo + 1, n - 1)
    p90 = (float(dev[lo]) + (float(dev[hi]) - float(dev[lo])) * (idx - lo)) / P90_SIGMA
    return m, max(mad, p90)


def pooled_floors(rows: list[dict], signals, upto: float | None = None,
                  notes: dict | None = None) -> dict[str, float]:
    """Per-signal MAD floor from the cross-student spread during the CALIBRATION window.

    A student who sat perfectly still has MAD ~ 0, and dividing by that manufactures a 500-sigma
    event out of one pixel of detector jitter -- the single most likely way this pipeline could
    produce confident nonsense. Flooring at a fraction of the spread ACROSS students keeps the floor
    in the signal's own natural units (so it needs no per-signal magic number) while still letting a
    genuinely steady student be more sensitive than a fidgety one.

    `upto` bounds it to `t < upto` (the warm-up). That bound is not cosmetic: the self-test's
    causality check FAILED without it, because a floor drawn from the whole clip means a student
    turning at t=60 silently rescales every z-score at t=10. Calibrating on warm-up only is the same
    trade `seats.build_seats` makes -- one non-causal calibration pass over a window during which no
    rule is permitted to fire -- and it is what a live deployment would do with its first 20 s.

    Note this is the only place a cross-student quantity is touched, and it only ever RAISES the
    denominator, i.e. it can suppress an event but never invent one.

    `notes`, if given, is filled per signal with the calibration count and whether the warm-up window
    was too thin to trust -- a fallback leaks the future, so it must be reportable, not silent.
    """
    out: dict[str, float] = {}
    for s in signals:
        cal = [r for r in rows if upto is None or float(r["t"]) < upto]
        v = np.array([_num(r.get(s)) for r in cal], float)
        v = v[~np.isnan(v)]
        n_cal, fell_back = len(v), False
        if len(v) < MIN_CAL:               # thin warm-up (few students, or a late-starting clip):
            v = np.array([_num(r.get(s)) for r in rows], float)   # fall back to the whole clip and
            v = v[~np.isnan(v)]                                   # accept the leak over a zero floor
            fell_back = True
        if len(v) <= 2:
            out[s] = EPS
            if notes is not None:
                notes[s] = {"n_cal": n_cal, "n_used": len(v), "fell_back": fell_back,
                            "pooled_scale": None, "floor": EPS}
            continue
        med, mad = _robust(v)
        out[s] = max(FLOOR_FRAC * mad, REL_FRAC * abs(med), EPS)
        if notes is not None:
            notes[s] = {"n_cal": n_cal, "n_used": len(v), "fell_back": fell_back,
                        "pooled_scale": round(mad, 5), "floor": round(out[s], 5)}
    return out


def floor_report(rows: list[dict], meta: dict, signals: tuple[str, ...] = ()) -> dict:
    """The floors and their calibration provenance, for SUMMARY reporting. Separate from zscores()
    so the frozen per-row record schema (BEHAVIOUR_CONTRACT.md section 3) does not have to carry it.
    """
    sigs = signals or SIGNALS
    warmup = float(meta.get("warmup_s")
                   or min(20.0, 0.25 * float(meta.get("duration_s", 80.0))))
    present = [s for s in sigs if any(r.get(s) is not None for r in rows)]
    notes: dict = {}
    pooled_floors(rows, present, upto=warmup, notes=notes)
    n_fb = sum(1 for d in notes.values() if d["fell_back"])
    return {"warmup_s": warmup, "min_cal": MIN_CAL, "n_signals": len(present),
            "n_fell_back": n_fb, "signals": notes}


def zscores(rows: list[dict], meta: dict, signals: tuple[str, ...] = SIGNALS,
            warmup_s: float | None = None, trail_s: float = 30.0,
            min_n: int = MIN_N) -> list[dict]:
    """-> one record per input row, same order. See BEHAVIOUR_CONTRACT.md section 3.

    `mad` in the output is the robust sigma ACTUALLY USED, i.e. 1.4826 * MAD after flooring, because
    that is the divisor a reader needs to reproduce the z-score.
    """
    if warmup_s is None:
        warmup_s = float(meta.get("warmup_s")
                         or min(20.0, 0.25 * float(meta.get("duration_s", 80.0))))
    present = [s for s in signals if any(r.get(s) is not None for r in rows)]
    floors = pooled_floors(rows, present, upto=warmup_s)

    out: list[dict | None] = [None] * len(rows)
    by_sid: dict[int, list[int]] = {}
    for i, r in enumerate(rows):
        by_sid.setdefault(int(r["sid"]), []).append(i)

    for sid, idxs in by_sid.items():
        idxs.sort(key=lambda i: rows[i]["t"])
        ts = np.array([float(rows[i]["t"]) for i in idxs], float)
        vals = {s: np.array([_num(rows[i].get(s)) for i in idxs], float) for s in present}
        for k, i in enumerate(idxs):
            t = float(ts[k])
            # expanding while warm, trailing after. `hi` is strictly-before-t, so the sample being
            # scored can never be part of its own baseline -- that would shrink every deviation.
            hi = int(np.searchsorted(ts, t, side="left"))
            lo = 0 if t < warmup_s else int(np.searchsorted(ts, t - trail_s, side="left"))
            z: dict[str, float | None] = {}
            med: dict[str, float | None] = {}
            mad: dict[str, float | None] = {}
            ready: dict[str, bool] = {}
            for s in present:
                w = vals[s][lo:hi]
                w = w[~np.isnan(w)]
                ready[s] = len(w) >= min_n
                if not len(w):
                    z[s] = med[s] = mad[s] = None
                    continue
                m, sd = _robust(w)
                sd = max(sd, floors[s])
                x = vals[s][k]
                med[s], mad[s] = round(m, 4), round(sd, 4)
                z[s] = None if np.isnan(x) else round(float((x - m) / sd), 3)
            out[i] = {"t": round(t, 3), "sid": sid, "z": z, "med": med, "mad": mad,
                      "ready": ready, "warm": bool(t < warmup_s)}
    assert None not in out, "a row was not scored -- sid grouping lost an index"
    return out  # type: ignore[return-value]


def baseline_report(rows: list[dict], zs: list[dict],
                    signals: tuple[str, ...] = SIGNALS) -> dict:
    """Per-signal diagnostics, label-free. This is how a human decides whether a signal can carry a
    rule at all: a signal that is null 70% of the time, or never ready, or whose |z| never leaves
    the noise floor, is not a rule -- it is a field in a JSON file."""
    n = max(len(rows), 1)
    present = [s for s in signals if any(r.get(s) is not None for r in rows)]
    rep: dict = {"n_rows": len(rows), "n_sids": len({r["sid"] for r in rows}),
                 "n_warm_rows": sum(1 for q in zs if q["warm"]), "signals": {}}
    for s in present:
        nul = sum(1 for r in rows if r.get(s) is None)
        rdy = sum(1 for q in zs if q["ready"].get(s))
        zv = np.array([abs(q["z"][s]) for q in zs if q["z"].get(s) is not None], float)
        mv = np.array([q["mad"][s] for q in zs if q["mad"].get(s) is not None], float)
        rep["signals"][s] = {
            "null_frac": round(nul / n, 3),
            "ready_frac": round(rdy / n, 3),
            "mad_median": round(float(np.median(mv)), 4) if len(mv) else None,
            "abs_z": {p: round(float(np.percentile(zv, q)), 2)
                      for p, q in (("p50", 50), ("p95", 95), ("p99", 99), ("max", 100))}
            if len(zv) else {},
            "frac_abs_z_over_3": round(float((zv > 3).mean()), 4) if len(zv) else None,
            "frac_abs_z_over_5": round(float((zv > 5).mean()), 4) if len(zv) else None,
        }
    return rep


if __name__ == "__main__":
    import time

    HZ, DUR = 5.0, 80.0

    def synth(n_sid=2, dur=DUR, event=(40.0, 44.0), seed=0, drift=False, gap=None):
        """Two students at 5 Hz. Student 0 sits at yaw_raw +1.5 forever -- the resting profile view
        of a corner-mounted camera. Student 1 sits at +0.1 and turns to +1.5 during `event`."""
        rng = np.random.default_rng(seed)
        rows = []
        for t in np.arange(0.0, dur, 1.0 / HZ):
            for sid in range(n_sid):
                base = 1.5 if sid == 0 else 0.1
                y = base + rng.normal(0, 0.03)
                if sid == 1 and event[0] <= t < event[1]:
                    y = 1.5 + rng.normal(0, 0.03)
                slump = (0.5 * t / dur) if (drift and sid == 1) else 0.0
                dn = 0.2 + slump + rng.normal(0, 0.01)
                wh = None if (gap and sid == 1 and gap[0] <= t < gap[1]) else \
                    3.0 + rng.normal(0, 0.05)
                rows.append({"t": round(float(t), 3), "f": int(t * 25), "sid": sid,
                             "yaw_raw": float(y), "down": float(dn), "wr_head": wh,
                             "h_rel": 1.0 + rng.normal(0, 0.01)})
        rows.sort(key=lambda r: (r["t"], r["sid"]))
        return rows, {"duration_s": dur, "warmup_s": 20.0}

    SIG = ("yaw_raw", "down", "wr_head", "h_rel")

    # (a) schema
    rows, meta = synth()
    zs = zscores(rows, meta, signals=SIG)
    assert len(zs) == len(rows)
    assert set(zs[0]) == {"t", "sid", "z", "med", "mad", "ready", "warm"}
    assert set(zs[-1]["z"]) <= set(SIG)
    print(f"(a) schema OK: {len(zs)} records, keys {sorted(zs[0])}")
    print(f"    warm rows (t < {meta['warmup_s']}s, no rule may fire): "
          f"{sum(1 for q in zs if q['warm'])}/{len(zs)}")

    # (b) THE measurement. A global threshold vs a per-student baseline, same data.
    YAW_T = 0.55                     # pose_overlay.YAW_T
    g0 = sum(1 for r in rows if r["sid"] == 0 and abs(r["yaw_raw"]) > YAW_T)
    g1 = sum(1 for r in rows if r["sid"] == 1 and abs(r["yaw_raw"]) > YAW_T)
    n0 = sum(1 for r in rows if r["sid"] == 0)
    n1 = sum(1 for r in rows if r["sid"] == 1)
    b0 = sum(1 for q in zs if q["sid"] == 0 and not q["warm"] and q["ready"]["yaw_raw"]
             and abs(q["z"]["yaw_raw"] or 0) > 4)
    b1 = sum(1 for q in zs if q["sid"] == 1 and not q["warm"] and q["ready"]["yaw_raw"]
             and abs(q["z"]["yaw_raw"] or 0) > 4)
    print("\n(b) global threshold vs per-student baseline (the design claim)")
    print(f"    student 0 (resting profile view, never moves):")
    print(f"      |yaw| > {YAW_T} global : {g0}/{n0} samples flagged  = {g0 / n0:.0%}")
    print(f"      |z| > 4 own baseline   : {b0}/{n0} samples flagged  = {b0 / n0:.0%}")
    print(f"    student 1 (turns for 4 s at t=40):")
    print(f"      |yaw| > {YAW_T} global : {g1}/{n1} samples flagged  = {g1 / n1:.0%}")
    print(f"      |z| > 4 own baseline   : {b1}/{n1} samples flagged  = {b1 / n1:.0%}")
    assert g0 / n0 > 0.99, "the global threshold must flag the resting student constantly"
    assert b0 / n0 < 0.02, "the baseline must NOT flag a student who never changed"
    assert b1 >= 10, "the baseline must flag the 4 s turn (20 samples at 5 Hz)"
    peak1 = max(abs(q["z"]["yaw_raw"] or 0) for q in zs if q["sid"] == 1)
    print(f"    student 1 peak |z| = {peak1:.1f} MAD  <- the event, visible only after "
          f"normalising each student against themselves")

    # (c) causality: a late event cannot reach back in time. This assert has already earned its
    # keep -- it failed on the first run, because pooled_floors was calibrating on the whole clip,
    # so student 1's turn at t=40 was rescaling every z-score at t=10.
    cut = 35.0
    rows_tr = [r for r in rows if r["t"] < cut]
    zs_tr = zscores(rows_tr, meta, signals=SIG)
    a = [q["z"]["yaw_raw"] for q in zs if q["t"] < cut]
    b = [q["z"]["yaw_raw"] for q in zs_tr]
    assert a == b, "baseline is not causal: truncating the future changed the past"
    print(f"\n(c) causality OK: {len(b)} z-scores before t={cut}s bit-identical with and without "
          f"the later event")

    # (d) absence
    rows_g, meta_g = synth(gap=(50.0, 60.0))
    zs_g = zscores(rows_g, meta_g, signals=SIG)
    ing = [q for q in zs_g if q["sid"] == 1 and 50.0 <= q["t"] < 60.0]
    after = [q for q in zs_g if q["sid"] == 1 and 60.0 <= q["t"] < 62.0]
    assert all(q["z"]["wr_head"] is None for q in ing), "absent input must yield z=None"
    assert all(q["z"]["yaw_raw"] is not None for q in ing), "other signals must be unaffected"
    late = [q for q in zs_g if q["sid"] == 1 and q["t"] > 79.0][0]
    print(f"(d) absence: 10 s wr_head gap -> z None for {len(ing)} samples, "
          f"other signals unaffected; ready went False for "
          f"{sum(1 for q in ing if not q['ready']['wr_head'])}/{len(ing)} of them; "
          f"after the gap med={after[0]['med']['wr_head']} (unshifted, ~3.0); "
          f"end-of-clip wr_head ready={late['ready']['wr_head']}")
    assert abs((after[0]["med"]["wr_head"] or 0) - 3.0) < 0.2, "the gap shifted the median"

    # (e) MAD floor
    flat = [{"t": i / HZ, "sid": 0, "h_rel": 1.0} for i in range(200)]
    flat[150]["h_rel"] = 2.0                                  # one 1-unit outlier
    zf = zscores(flat, {"duration_s": 40.0, "warmup_s": 10.0}, signals=("h_rel",))
    zmax = max(abs(q["z"]["h_rel"] or 0) for q in zf)
    fl = pooled_floors(flat, ("h_rel",), upto=10.0)["h_rel"]
    # Unfloored, MAD of a constant series is exactly 0 -> sigma 0 -> z = inf, and the pooled MAD is
    # 0 too, so FLOOR_FRAC alone leaves it at EPS and z reaches 10000 (measured). REL_FRAC turns
    # that into a large-but-bounded number, which is what stops one jittery pixel becoming an alert.
    print(f"(e) MAD floor: constant signal + one outlier -> max |z| {zmax:.1f} "
          f"(floor {fl:.4f} = {REL_FRAC:.0%} of the signal's magnitude, since its pooled MAD is "
          f"also exactly 0)")
    assert np.isfinite(zmax) and zmax < 50

    # (f) the honest limitation: a trailing baseline adapts to slow drift
    rd, md = synth(drift=True)
    zd = zscores(rd, md, signals=SIG)
    slow = max(abs(q["z"]["down"] or 0) for q in zd if q["sid"] == 1)
    rf = [dict(r) for r in rd]
    for r in rf:                          # same 0.5 total change, delivered in 2 s instead of 80
        if r["sid"] == 1:
            r["down"] = 0.2 + (0.5 if 60.0 <= r["t"] < 62.0 else 0.0)
    zfst = zscores(rf, md, signals=SIG)
    fast = max(abs(q["z"]["down"] or 0) for q in zfst if q["sid"] == 1)
    print(f"(f) trailing baseline, stated limitation: the SAME 0.5 total change in `down` gives\n"
          f"    peak |z| {slow:5.1f} spread over 80 s (absorbed -- does NOT fire)\n"
          f"    peak |z| {fast:5.1f} delivered in 2 s (fires)\n"
          f"    This is the right bias for events and the wrong one for slow drifts.")
    assert fast > 3 * slow

    # (g) runtime
    big, bmeta = synth(n_sid=25, dur=400.0, seed=1)
    t0 = time.perf_counter()
    zb = zscores(big, bmeta, signals=SIG)
    el = time.perf_counter() - t0
    print(f"(g) runtime: {len(zb)} rows x {len(SIG)} signals in {el:.2f}s "
          f"({len(zb) / max(el, 1e-9):,.0f} rows/s) -- pass B stays interactive")

    print("\n(h) baseline_report on the (b) data:")
    rep = baseline_report(rows, zs, signals=SIG)
    for s, d in rep["signals"].items():
        print(f"    {s:<9} null {d['null_frac']:.2f} ready {d['ready_frac']:.2f} "
              f"mad {d['mad_median']} |z| p50/p95/p99/max "
              f"{d['abs_z'].get('p50')}/{d['abs_z'].get('p95')}/{d['abs_z'].get('p99')}/"
              f"{d['abs_z'].get('max')} frac>3 {d['frac_abs_z_over_3']}")

    # (i) A MASS POINT AT THE MEDIAN -- the divisor collapse case (e) does not catch, found on real
    # footage rather than in synthesis. `down` is a head-pitch cue that is exactly 0 unless a cue
    # fires, which is 22% of rows on c02_phone and 47% on c01_phone. More than half the window on one
    # value means MAD is exactly 0, and REL_FRAC's term is 0 too because the median it scales IS 0.
    # Measured before this fix: |z| max 56600 (c02_phone), 753 (c01_phone). Not events -- arithmetic.
    rng2 = np.random.default_rng(7)
    mass = [{"t": i / HZ, "sid": 0,
             "down": 0.0 if rng2.random() < 0.75 else float(abs(rng2.normal(1.0, 0.2)))}
            for i in range(600)]
    mv = np.array([r["down"] for r in mass], float)
    mad_only = SCALE * float(np.median(np.abs(mv - np.median(mv))))
    _, dual = _robust(mv)
    zi = zscores(mass, {"duration_s": 120.0, "warmup_s": 24.0}, signals=("down",))
    zmax_i = max(abs(q["z"]["down"] or 0) for q in zi)
    print(f"\n(i) mass point (75% of samples exactly 0, the shape of real `down`):")
    print(f"    MAD-only sigma {mad_only:.3f}  <- blind, and it is what divided before")
    print(f"    dual  sigma    {dual:.3f}  <- p90 term sees the range -> max |z| {zmax_i:.1f}")
    assert mad_only == 0.0, "the case is only meaningful if MAD really is 0 here"
    assert dual > 0.3, "the p90 term must recover a usable scale"
    assert zmax_i < 20, f"a mass-point signal still explodes: max |z| {zmax_i}"

    # (j) A WARM-UP TOO THIN TO CALIBRATE ON. c02_phone's candidates arrive late (occupancy 0.18), so
    # only 16 of its 2485 rows precede warmup_s = 20 s. The old guard (len(v) <= 2) accepted those 16
    # samples, all of them exactly 0, and handed back a floor of EPS.
    thin = [{"t": 16.8 + i / HZ, "sid": 0, "down": 0.0} for i in range(16)]
    thin += [{"t": 20.0 + i / HZ, "sid": 0, "down": (0.0 if i % 4 else 1.0)} for i in range(400)]
    nt: dict = {}
    fl_j = pooled_floors(thin, ("down",), upto=20.0, notes=nt)["down"]
    zj = zscores(thin, {"duration_s": 100.0, "warmup_s": 20.0}, signals=("down",))
    zmax_j = max(abs(q["z"]["down"] or 0) for q in zj)
    print(f"(j) thin warm-up: {nt['down']['n_cal']} calibration samples < MIN_CAL {MIN_CAL} -> "
          f"fell back to the whole clip ({nt['down']['n_used']} samples), floor {fl_j:.4f} "
          f"(was EPS {EPS}) -> max |z| {zmax_j:.1f}")
    assert nt["down"]["fell_back"], "16 samples must not be trusted as a calibration window"
    assert fl_j > 10 * EPS, "the floor collapsed to EPS again"
    assert zmax_j < 50, f"thin warm-up still explodes: max |z| {zmax_j}"

    print("\nbaseline.py self-test OK")
