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
FLOOR_FRAC = 0.15       # MAD floor as a fraction of the signal's POOLED cross-student scale
REL_FRAC = 0.05         # ...and as a fraction of its typical MAGNITUDE, for when the pooled scale
                        # is also ~0 (one student, or a signal nobody varied). Both terms are needed:
                        # the self-test's constant-series case produced |z| = 10000 with only the
                        # first. Signals that legitimately centre on zero (dx, sho_dx, toward_nn)
                        # have ~0 median magnitude, so this term contributes nothing to them and the
                        # pooled term governs -- which is the correct behaviour for a signed offset.
EPS = 1e-4              # absolute floor, so an all-constant clip cannot divide by zero
SCALE = 1.4826          # MAD -> sigma for a normal distribution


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
    m = float(np.median(v))
    return m, SCALE * float(np.median(np.abs(v - m)))


def pooled_floors(rows: list[dict], signals, upto: float | None = None) -> dict[str, float]:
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
    """
    out: dict[str, float] = {}
    for s in signals:
        cal = [r for r in rows if upto is None or float(r["t"]) < upto]
        v = np.array([_num(r.get(s)) for r in cal], float)
        v = v[~np.isnan(v)]
        if len(v) <= 2:                    # sparse warm-up (few students, or a late-starting clip):
            v = np.array([_num(r.get(s)) for r in rows], float)   # fall back to the whole clip and
            v = v[~np.isnan(v)]                                   # accept the leak over a zero floor
        if len(v) <= 2:
            out[s] = EPS
            continue
        med, mad = _robust(v)
        out[s] = max(FLOOR_FRAC * mad, REL_FRAC * abs(med), EPS)
    return out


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

    print("\nbaseline.py self-test OK")
