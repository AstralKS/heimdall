"""pipeline/correlate.py -- pass B, step 3: Event list -> Event list.

`patterns.py` scores each rule against each student in isolation. That is deliberately naive, and
doc.md section 6 names the consequence: a single glance is a false positive, a glance AND a lean at
the same moment is a behaviour. This module is where an event stops being a threshold crossing and
starts being corroborated, in four passes over the same list:

1. MERGE. Two events of the same rule and the same student that overlap, or that sit closer together
   than that rule's own refractory, are one behaviour reported twice.
2. CO-FIRING. Every event learns which OTHER patterns were live on the same student at the same
   moment. This is the highest-value pass: `confidence` weights co-firing at 0.25
   (BEHAVIOUR_CONTRACT.md section 4), so it is the only term a second independent rule can move.
3. STAFF. An invigilator is not a candidate. Measured motivation (doc.md section 6): clips 01 and 02
   each contain a walking invigilator leaning over a candidate, and that person fires
   PROXIMITY_PAIR and LEAN_INTO_NEIGHBOUR on sight. Staff are DOWNGRADED (x0.35), NEVER DROPPED --
   an invigilator behaving oddly is still worth showing a human.
4. RESCORE. `patterns.confidence()` is called again, because passes 2 and 3 both feed it. The
   formula lives in patterns.py and is not restated here; there must be exactly one copy of it.

Nothing here re-opens the video and nothing here reads an absolute pixel or angle. The two staff
thresholds are in seat pitches and in multiples of the clip's OWN median person height, so they
carry to a camera this code has never seen -- the same rule the rest of pass B obeys.

Two fields are added beyond BEHAVIOUR_CONTRACT.md section 4, for audit rather than for scoring:
`merged_n` (how many raw events this one absorbed, 1 if none) and `role_why` (the measurement that
set `role`, "" when it was left alone). doc.md section 8 lists a staff-suppression check as a
verification step, and a check needs the reason, not just the verdict.
"""

from __future__ import annotations

import bisect
from typing import Sequence

import numpy as np

try:                                                        # package vs flat import, as elsewhere
    from . import patterns
except ImportError:                                         # pragma: no cover - script execution
    import patterns                                         # type: ignore[no-redef]

# ---------------------------------------------------------------- tunables

CO_SLOP_S = 1.0
# One second = 5 samples at sig_hz 5. Two rules that fire on the same behaviour do NOT close on the
# same sample: each leaves its active state at 60% of its OWN thr_mad (patterns.EXIT_FRAC) and each
# carries its own min_hold_s, so their intervals routinely end a few samples apart. Measured over
# the 5 test clips (83 events): slop 0.0 s links 45 events / 74 pattern pairs, 1.0 s links 46 / 76,
# 3.0 s links 48 / 96. The result is insensitive across that range, so this is one second of a 5 Hz
# signal rather than a tuned number.

STAFF_SPAN_PITCH = 2.0
# "Crossing two or more seat pitches" (doc.md section 6). Scale-free by construction: `dx`/`dy` are
# already divided by the clip's measured seat pitch. Measured over the 5 test clips: the two seated
# halls top out at 1.37 (c03_mobile) and 0.69 (c04_talking) track span, while the walking tracks in
# c01/c02/hero reach 4.2-8.0. There is no seated track anywhere near 2.

STAFF_TALL_RATIO = 1.15
# ...AND standing tall, as a multiple of the clip's own median observed `h_rel` (box height / seat
# pitch). This term is a veto on ID-BREAK ARTEFACTS, not the discriminator: a track that teleports
# across the hall because ByteTrack reassigned it inflates `span_pitch` while keeping a seated
# person's height. c01_phone tid 86 is exactly that -- span 8.98 pitches over 13 samples at 1.06x
# the clip height. Measured: of the 9 tracks that clear the span gate, the height ratios are
# 0.95, 0.99, 1.06, 1.06 | 1.21, 1.23, 1.37, 1.38, 2.11 -- an empty gap between 1.06 and 1.21, and
# 1.15 sits in it. A ratio alone would NOT separate (seated tracks reach 1.74); the AND does.

STAFF_MIN_OBS = 10
# 2 s at 5 Hz. A track seen for under 2 s has a median height drawn from too few samples to compare
# against a clip, and its p95 radius is one detector wobble.

STAFF_WINDOW_FRAC = 0.5
# An event is staff when the MAJORITY of the tracked samples inside its own [t0, t1] belong to a
# staff track. Per event, not per seat: `sid` is seat-anchored, so a passing invigilator borrows the
# nearest candidate's sid for a few seconds (c02_phone alone logs 589 student_id switches). Judging
# the window is what keeps that candidate's other events at role "student".


# ---------------------------------------------------------------- 1. merge duplicates

_REFRACTORY_BY_PATTERN: dict[str, float] = {r.name: r.refractory_s for r in patterns.RULES}


def _refractory_s(pattern: str) -> float:
    """That rule's own refractory, from the live rule table -- never a second copy of the number."""
    return _REFRACTORY_BY_PATTERN.get(pattern, patterns.REFRACTORY_S)


def _hz(meta: dict) -> float:
    return float(meta.get("achieved_hz") or meta.get("sig_hz") or 5.0)


def _expected(t0: float, t1: float, hz: float) -> float:
    """Samples a fully observed [t0, t1] would hold. Same arithmetic as patterns._mk_event, so
    coverage keeps meaning the same thing before and after a merge."""
    return max(1.0, (t1 - t0) * hz + 1.0)


def _observed(ev: dict, hz: float) -> float:
    """Recover the sample count patterns.py divided by. coverage is stored rounded to 3 dp, so this
    is accurate to ~0.05 samples on a 5 s window -- well inside one sample."""
    return float(ev["coverage"]) * _expected(float(ev["t0"]), float(ev["t1"]), hz)


def _absorb(a: dict, b: dict, hz: float) -> dict:
    """Fold b into a. Both are the same pattern and the same sid, so every rule-derived field
    (severity, thr_mad, min_hold_s, gaokao, tier, seat_xy) is already identical."""
    t0, t1 = min(a["t0"], b["t0"]), max(a["t1"], b["t1"])
    # The stronger peak wins outright and brings its own peak_t / peak_f / attrs, because attrs are
    # read off the peak sample in patterns._mk_event and must keep describing the same sample.
    out = dict(a if a["peak_dev"] >= b["peak_dev"] else b)
    n_obs = _observed(a, hz) + _observed(b, hz)
    out["t0"], out["t1"] = round(t0, 2), round(t1, 2)
    out["hold_s"] = round(t1 - t0, 2)
    # min(..., 1.0) also absorbs the double count when the two windows genuinely overlapped. It is
    # the honest direction: a merged window that spans an unobserved gap gets a LOWER coverage,
    # which is exactly what coverage is for.
    out["coverage"] = round(min(1.0, n_obs / _expected(t0, t1, hz)), 3)
    out["merged_n"] = int(a.get("merged_n", 1)) + int(b.get("merged_n", 1))
    return out


def merge_duplicates(events: Sequence[dict], meta: dict) -> list[dict]:
    """Same pattern + same sid, overlapping or closer than that rule's refractory -> one event.

    NOTE, measured: on the output of a single patterns.detect() call this pass is a NO-OP by
    construction, because _run_rule sets quiet_until = t_end + refractory_s, so two events of one
    rule for one student can never be closer than the refractory. Across the 5 test clips the
    smallest such gap is 9.2 s against a largest refractory of 5.0 s. It is implemented anyway
    because correlate() is also handed lists that were concatenated -- two rule tables, a re-run
    stitched to a cached one, patterns.tracking_loss() appended -- where the guarantee does not hold,
    and because t0/t1 are stored rounded to 2 dp, which can put a boundary case just under.
    """
    hz = _hz(meta)
    groups: dict[tuple[str, int], list[dict]] = {}
    for ev in events:
        e = dict(ev)
        e.setdefault("merged_n", 1)      # preserve an earlier merge: correlate() must be idempotent
        groups.setdefault((str(e["pattern"]), int(e["sid"])), []).append(e)

    out: list[dict] = []
    for (pattern, _sid), evs in groups.items():
        evs.sort(key=lambda e: (float(e["t0"]), float(e["t1"])))
        gap_s = _refractory_s(pattern)
        cur = evs[0]
        for nxt in evs[1:]:
            if float(nxt["t0"]) - float(cur["t1"]) < gap_s:   # overlap gives a negative gap
                cur = _absorb(cur, nxt, hz)
            else:
                out.append(cur)
                cur = nxt
        out.append(cur)
    return out


# ---------------------------------------------------------------- 2. co-firing


def annotate_co_firing(events: Sequence[dict], slop_s: float = CO_SLOP_S) -> None:
    """In place: ev["co_firing"] <- the OTHER patterns live on this student at this moment.

    Distinct pattern names only, and never the event's own pattern. A rule agreeing with itself is
    not corroboration, and after merge_duplicates two same-pattern events for one student are
    separated by at least a refractory, i.e. by far more than the slop.
    """
    by_sid: dict[int, list[dict]] = {}
    for ev in events:
        by_sid.setdefault(int(ev["sid"]), []).append(ev)

    for evs in by_sid.values():
        for ev in evs:
            a0, a1, pat = float(ev["t0"]), float(ev["t1"]), str(ev["pattern"])
            names = {str(o["pattern"]) for o in evs
                     if str(o["pattern"]) != pat
                     and a0 - slop_s <= float(o["t1"]) and float(o["t0"]) - slop_s <= a1}
            ev["co_firing"] = sorted(names)


# ---------------------------------------------------------------- 3. staff suppression


def _median(vals) -> float | None:
    v = np.array([float(x) for x in vals if x is not None], float)
    v = v[np.isfinite(v)]
    return float(np.median(v)) if v.size else None


def _span_pitch(pts: np.ndarray) -> float:
    """2 x p95 radius about the median position, in seat pitches. Identical definition to the
    per-track `span_pitch` signals.py writes into meta, so the two routes below are commensurable:
    an aisle-walking invigilator spans several pitches, a seated candidate spans well under one.
    """
    anchor = np.median(pts, axis=0)
    return float(2.0 * np.percentile(np.linalg.norm(pts - anchor, axis=1), 95))


def staff_profile(rows: Sequence[dict], meta: dict) -> dict:
    """Which tracks and which seats look like an invigilator rather than a candidate.

    Two independent routes, because neither is reliable alone:

    (a) TRACK route, from meta. `unanchored_tids` (a track whose anchor never matched a seat) plus
        any track that clears both the span and the height gate. This is the precise one -- it names
        a ByteTrack id, so it can be tested against one event's own time window.
    (b) SEAT route, from rows. The same two gates recomputed per sid over `dx`/`dy` and `h_rel`.
        Needed because tracks BREAK: the test clips log 9-16 track_id_breaks each, and an
        invigilator shattered into five short tracks passes no per-track span gate while the sid
        that absorbed all five still does. Also the only route left when tid is -1 (untracked).

    The clip's own median `h_rel` over rows is the height reference. Not a constant: h_rel is box
    height / seat pitch, and its median runs 0.54 (c03_mobile, pitch 210 px) to 3.04 (c01_phone,
    pitch 85 px) across the test set purely from camera geometry. Any fixed number here would be a
    pixel threshold wearing a disguise.
    """
    h_ref = _median([r.get("h_rel") for r in rows]) or 0.0
    tall = STAFF_TALL_RATIO * h_ref

    tids: dict[int, str] = {}
    for tid in (meta.get("unanchored_tids") or []):
        tids[int(tid)] = f"track {int(tid)} never anchored to a seat"
    for key, tr in (meta.get("tracks") or {}).items():
        tid = int(key)
        if int(tr.get("seat", -1)) < 0:      # the same signal, as signals.py actually writes it
            tids.setdefault(tid, f"track {tid} never anchored to a seat")
            continue
        span, h = float(tr.get("span_pitch", 0.0)), float(tr.get("h_rel_median", 0.0))
        if int(tr.get("n_obs", 0)) >= STAFF_MIN_OBS and span >= STAFF_SPAN_PITCH and h >= tall > 0:
            tids.setdefault(tid, f"track {tid} spans {span:.1f} pitches at "
                                 f"{h / h_ref:.2f}x clip height")

    by_sid: dict[int, list[dict]] = {}
    for r in rows:
        by_sid.setdefault(int(r["sid"]), []).append(r)

    sids: dict[int, str] = {}
    for sid, rs in by_sid.items():
        pts = np.array([[float(r["dx"]), float(r["dy"])] for r in rs
                        if r.get("dx") is not None and r.get("dy") is not None], float)
        h = _median([r.get("h_rel") for r in rs])
        if len(pts) < STAFF_MIN_OBS or h is None or h_ref <= 0:
            continue
        span = _span_pitch(pts)
        if span >= STAFF_SPAN_PITCH and h >= tall:
            sids[sid] = f"seat {sid} spans {span:.1f} pitches at {h / h_ref:.2f}x clip height"

    return {"h_rel_ref": round(h_ref, 3), "tall_h_rel": round(tall, 3),
            "tids": tids, "sids": sids}


def _sid_windows(rows: Sequence[dict]) -> dict[int, tuple[list[float], list[dict]]]:
    """Per sid, its rows sorted by t plus the parallel t list, so an event window is a bisect."""
    by_sid: dict[int, list[dict]] = {}
    for r in rows:
        by_sid.setdefault(int(r["sid"]), []).append(r)
    out: dict[int, tuple[list[float], list[dict]]] = {}
    for sid, rs in by_sid.items():
        rs.sort(key=lambda r: float(r["t"]))
        out[sid] = ([float(r["t"]) for r in rs], rs)
    return out


def annotate_roles(events: Sequence[dict], rows: Sequence[dict], meta: dict) -> dict:
    """In place: ev["role"] <- "staff" for an invigilator's events. -> the staff_profile used.

    Only an event still at role "student" is ever rewritten. patterns.tracking_loss() emits
    role "system" for a clip-level event that belongs to no person, and that is not a claim this
    function is entitled to overturn.
    """
    prof = staff_profile(rows, meta)
    staff_tids, staff_sids = prof["tids"], prof["sids"]
    windows = _sid_windows(rows)

    for ev in events:
        ev.setdefault("role", "student")
        ev.setdefault("role_why", "")
        if ev["role"] != "student":
            continue
        sid = int(ev["sid"])
        ts, rs = windows.get(sid, ([], []))
        lo = bisect.bisect_left(ts, float(ev["t0"]) - 1e-6)
        hi = bisect.bisect_right(ts, float(ev["t1"]) + 1e-6)
        win = rs[lo:hi]

        tracked = [int(r["tid"]) for r in win if int(r.get("tid", -1)) >= 0]
        hits = [t for t in tracked if t in staff_tids]
        if tracked and len(hits) >= STAFF_WINDOW_FRAC * len(tracked):
            ev["role"] = "staff"
            ev["role_why"] = staff_tids[max(set(hits), key=hits.count)]
        elif sid in staff_sids:
            # Fallback, and on this footage almost never the deciding route: untracked rows are
            # 1.0% of c01_phone, 0.3% of c02_phone and 0% of the other three. It exists for the
            # broken-track case above, which no cached clip happens to exhibit.
            ev["role"] = "staff"
            ev["role_why"] = staff_sids[sid]
    return prof


# ---------------------------------------------------------------- 4. the pass


def correlate(events: list[dict], meta: dict, rows: list[dict]) -> list[dict]:
    """-> a new Event list (BEHAVIOUR_CONTRACT.md section 4), sorted by (t0, sid, pattern).

    Merge, then co-fire, then role, then rescore -- the order matters: `confidence` reads both
    `co_firing` and `role`, and both read the merged intervals rather than the raw ones.

    The input list is not mutated; every returned event is a fresh dict.
    """
    out = merge_duplicates(events, meta)
    annotate_co_firing(out)
    annotate_roles(out, rows, meta)

    for ev in out:
        # role "system" (TRACKING_LOSS) is skipped on purpose. It is clip-level: patterns.py gives
        # it thr_mad = min_hold_s = 1.0 as placeholders because there is no per-student MAD behind
        # it, so running it through a MAD-shaped formula would manufacture a precision that does not
        # exist. Its flat 0.5 and its hand-written text stand.
        if ev.get("role") == "system":
            continue
        ev["confidence"] = patterns.confidence(ev)
        if int(ev.get("merged_n", 1)) > 1:
            # Only a merged event's text is stale (hold_s, peak_dev and coverage all moved).
            # Rewriting every text would push a pattern with no describe() branch through the
            # generic fallback and lose whatever its producer wrote.
            ev["text"] = patterns.describe(ev)

    out.sort(key=lambda e: (e["t0"], e["sid"], e["pattern"]))
    return out


def correlate_report(before: Sequence[dict], after: Sequence[dict]) -> dict:
    """Label-free counts for events.json "quality" / SUMMARY.md. No ground truth is involved."""
    n_co = sum(1 for e in after if e.get("co_firing"))
    n_staff = sum(1 for e in after if e.get("role") == "staff")
    links = sum(len(e.get("co_firing") or []) for e in after)
    return {
        "n_in": len(before), "n_out": len(after), "n_merged_away": len(before) - len(after),
        "n_with_co_firing": n_co, "n_co_firing_links": links,
        "n_staff": n_staff, "n_student": sum(1 for e in after if e.get("role") == "student"),
        "co_slop_s": CO_SLOP_S, "staff_span_pitch": STAFF_SPAN_PITCH,
        "staff_tall_ratio": STAFF_TALL_RATIO,
    }


# ---------------------------------------------------------------- self-test


def _ev(pattern: str, sid: int, t0: float, t1: float, dev: float = 4.0,
        cov: float = 1.0, thr: float = 2.0, hold_min: float = 2.0, f: int = 0) -> dict:
    """A minimal Event with the fields confidence() and describe() read, shaped like _mk_event's."""
    return {"id": None, "pattern": pattern, "gaokao": [1], "tier": "A", "sid": sid,
            "seat_xy": [0.0, 0.0], "t0": round(t0, 2), "t1": round(t1, 2),
            "hold_s": round(t1 - t0, 2), "peak_t": round(t0, 2), "peak_f": f,
            "peak_dev": dev, "thr_mad": thr, "min_hold_s": hold_min, "coverage": cov,
            "severity": "med", "attrs": {}, "role": "student", "co_firing": [],
            "confidence": 0.0, "text": ""}


def _synthetic_rows(hz: float = 5.0, dur: float = 60.0):
    """Three seats, one pitch apart, with a known answer for every staff route.

      sid 3  tid 3   seated candidate, jitter well under a tenth of a pitch, h_rel 1.0
      sid 9  tid 9   walks +-1.5 pitches along the aisle at h_rel 1.5 -> staff by SPAN + HEIGHT
      sid 5  tid 5   sits perfectly still at h_rel 1.0, but tid 5 never anchored to a seat
                     -> staff by meta["unanchored_tids"] alone, which is the point: the two routes
                        must be independent, so neither is allowed to cover for the other here.

    meta carries NO "tracks" block, so sid 9 can only be caught by the rows/seat route.
    """
    rng = np.random.default_rng(11)
    rows, n = [], int(dur * hz)
    for k in range(n):
        t = round(k / hz, 3)
        rows.append({"t": t, "f": k * 5, "sid": 3, "tid": 3, "h_rel": 1.0 + rng.normal(0, 0.01),
                     "dx": rng.normal(0, 0.02), "dy": rng.normal(0, 0.02)})
        rows.append({"t": t, "f": k * 5, "sid": 9, "tid": 9, "h_rel": 1.5 + rng.normal(0, 0.01),
                     "dx": 1.5 * np.sin(2 * np.pi * t / 20.0), "dy": rng.normal(0, 0.02)})
        rows.append({"t": t, "f": k * 5, "sid": 5, "tid": 5, "h_rel": 1.0 + rng.normal(0, 0.01),
                     "dx": rng.normal(0, 0.02), "dy": rng.normal(0, 0.02)})
    meta = {"duration_s": dur, "sig_hz": hz, "achieved_hz": hz, "warmup_s": 15.0,
            "seats": [[0, 0]] * 10, "n_seats": 10, "unanchored_tids": [5]}
    return rows, meta


if __name__ == "__main__":
    import json
    from pathlib import Path

    rows, meta = _synthetic_rows()
    HZ = _hz(meta)

    # (a) MERGE. HAND_TO_HEAD refractory is 5.0 s, so the 1.0 s gap closes and the 13.0 s gap does
    #     not. Coverage is hand-computable: two fully observed 3 s windows hold 16 samples each at
    #     5 Hz, the merged 7 s window expects 36, so 32/36 = 0.889 -- the 1 s nobody was observed is
    #     supposed to show up as missing coverage, not to be papered over.
    raw = [
        _ev("HAND_TO_HEAD", 3, 10.0, 13.0, dev=3.0, f=500),
        _ev("HAND_TO_HEAD", 3, 14.0, 17.0, dev=5.0, f=700),      # stronger peak -> wins
        _ev("HAND_TO_HEAD", 3, 30.0, 33.0, dev=3.5, f=1500),     # 13 s later -> separate
        _ev("HAND_TO_HEAD", 9, 14.0, 17.0, dev=9.0, f=700),      # different sid -> separate
        _ev("LEAN_INTO_NEIGHBOUR", 3, 16.5, 19.0, dev=4.0, f=830),
        _ev("TORSO_ROTATION", 3, 18.5, 20.0, dev=4.0, f=925),
        _ev("HEAD_DOWN_SUSTAINED", 5, 40.0, 45.0, dev=5.0, thr=2.5, hold_min=4.0, f=2100),
    ]
    merged = merge_duplicates(raw, meta)
    h2h3 = [e for e in merged if e["pattern"] == "HAND_TO_HEAD" and e["sid"] == 3]
    h2h3.sort(key=lambda e: e["t0"])
    print(f"(a) merge: {len(raw)} raw -> {len(merged)} events "
          f"(refractory HAND_TO_HEAD = {_refractory_s('HAND_TO_HEAD')}s)")
    for e in h2h3:
        print(f"    HAND_TO_HEAD sid=3 t={e['t0']:.1f}-{e['t1']:.1f}s hold={e['hold_s']:.1f}s "
              f"dev={e['peak_dev']:.1f} peak_f={e['peak_f']} cov={e['coverage']:.3f} "
              f"merged_n={e['merged_n']}")
    assert len(merged) == len(raw) - 1, "exactly one pair should have merged"
    assert len(h2h3) == 2, f"sid 3 should keep 2 HAND_TO_HEAD events, got {len(h2h3)}"
    a = h2h3[0]
    assert (a["t0"], a["t1"], a["hold_s"]) == (10.0, 17.0, 7.0), f"bad merged span {a}"
    assert a["peak_dev"] == 5.0 and a["peak_f"] == 700, "the stronger peak must survive the merge"
    assert abs(a["coverage"] - 32.0 / 36.0) < 0.002, f"coverage {a['coverage']}, expected 0.889"
    assert a["merged_n"] == 2 and h2h3[1]["merged_n"] == 1

    # (b) CO-FIRING, including both sides of the slop boundary. On sid 3 after the merge:
    #       HAND_TO_HEAD       10.0-17.0
    #       LEAN_INTO_NEIGHBOUR 16.5-19.0   overlaps outright
    #       TORSO_ROTATION      18.5-20.0   1.5 s after HAND_TO_HEAD ends -> OUT at slop 1.0 s,
    #                                       but overlaps LEAN outright -> IN there
    annotate_co_firing(merged)
    got = {(e["pattern"], e["sid"], e["t0"]): e["co_firing"] for e in merged}
    for k in sorted(got, key=lambda k: (k[2], k[1], k[0])):
        print(f"(b) co_firing {k[0]:<20} sid={k[1]} t0={k[2]:>5.1f} -> {got[k]}")
    assert got[("HAND_TO_HEAD", 3, 10.0)] == ["LEAN_INTO_NEIGHBOUR"]
    assert got[("LEAN_INTO_NEIGHBOUR", 3, 16.5)] == ["HAND_TO_HEAD", "TORSO_ROTATION"]
    assert got[("TORSO_ROTATION", 3, 18.5)] == ["LEAN_INTO_NEIGHBOUR"], "slop is not one-sided"
    assert got[("HAND_TO_HEAD", 3, 30.0)] == [], "the 30 s event is alone and must stay alone"
    assert got[("HAND_TO_HEAD", 9, 14.0)] == [], "co-firing must never cross sids"
    assert all(e["pattern"] not in e["co_firing"] for e in merged), "an event listed itself"

    # (c) STAFF, one route each. sid 9 walks (seat route, no meta["tracks"] to help it); sid 5 sits
    #     still but its track never anchored (track route); sid 3 is a candidate and must survive.
    prof = annotate_roles(merged, rows, meta)
    print(f"\n(c) staff profile: clip median h_rel {prof['h_rel_ref']:.2f}, "
          f"tall >= {prof['tall_h_rel']:.2f} ({STAFF_TALL_RATIO}x), "
          f"span >= {STAFF_SPAN_PITCH} pitches")
    print(f"    staff tracks {sorted(prof['tids'])}  staff seats {sorted(prof['sids'])}")
    for e in sorted(merged, key=lambda e: (e["sid"], e["t0"])):
        print(f"    {e['pattern']:<20} sid={e['sid']} role={e['role']:<7} {e['role_why']}")
    assert prof["sids"].keys() == {9}, f"seat route should catch only sid 9, got {prof['sids']}"
    assert 5 in prof["tids"], "meta['unanchored_tids'] was ignored"
    roles = {(e["pattern"], e["sid"]): e["role"] for e in merged}
    assert roles[("HAND_TO_HEAD", 9)] == "staff"
    assert roles[("HEAD_DOWN_SUSTAINED", 5)] == "staff"
    assert all(v == "student" for k, v in roles.items() if k[1] == 3), "a candidate was suppressed"

    # (d) THE DOWNGRADE IS EXACTLY x0.35 AND NEVER A DROP. Two events identical in every scoring
    #     field, on a staff seat and on a candidate seat.
    twin = [_ev("PROXIMITY_PAIR", 3, 50.0, 53.0, dev=5.0, thr=2.5, f=2600),
            _ev("PROXIMITY_PAIR", 9, 50.0, 53.0, dev=5.0, thr=2.5, f=2600)]
    twin = correlate(twin, meta, rows)
    stu = next(e for e in twin if e["sid"] == 3)
    sta = next(e for e in twin if e["sid"] == 9)
    print(f"\n(d) identical events, different roles: candidate conf {stu['confidence']:.3f} -> "
          f"invigilator conf {sta['confidence']:.3f} "
          f"(x{sta['confidence'] / stu['confidence']:.2f}, patterns.STAFF_MULT = "
          f"{patterns.STAFF_MULT})")
    assert len(twin) == 2, "staff events must be DOWNGRADED, never dropped"
    assert abs(sta["confidence"] - round(patterns.STAFF_MULT * stu["confidence"], 3)) < 0.002
    assert sta["confidence"] > 0.0

    # (e) CO-FIRING IS THE ONLY TERM A SECOND RULE CAN MOVE -- the reason this module exists.
    lone = correlate([_ev("HEAD_TURN_SUSTAINED", 3, 60.0, 64.0, dev=5.0, thr=2.5, hold_min=3.0)],
                     meta, rows)[0]
    pair = correlate([_ev("HEAD_TURN_SUSTAINED", 3, 60.0, 64.0, dev=5.0, thr=2.5, hold_min=3.0),
                      _ev("LEAN_INTO_NEIGHBOUR", 3, 61.0, 63.5, dev=5.0, thr=2.5)], meta, rows)
    turn = next(e for e in pair if e["pattern"] == "HEAD_TURN_SUSTAINED")
    print(f"(e) one glance alone: conf {lone['confidence']:.3f} co_firing {lone['co_firing']}\n"
          f"    glance + lean    : conf {turn['confidence']:.3f} co_firing {turn['co_firing']}  "
          f"(+{turn['confidence'] - lone['confidence']:.3f} = "
          f"{patterns.W_CO} x 1/2, doc.md section 6)")
    assert turn["confidence"] > lone["confidence"], "a corroborating rule must raise confidence"
    assert abs((turn["confidence"] - lone["confidence"]) - patterns.W_CO * 0.5) < 0.002

    # (f) IDEMPOTENCE. correlate() rewrites the same schema it reads, so events.py or a notebook
    #     re-running it must not double-count a merge or re-derive a different role.
    once = correlate(raw, meta, rows)
    twice = correlate(once, meta, rows)
    assert json.dumps(once, sort_keys=True) == json.dumps(twice, sort_keys=True), \
        "correlate() is not idempotent"
    assert [(e["t0"], e["sid"], e["pattern"]) for e in once] == \
           sorted((e["t0"], e["sid"], e["pattern"]) for e in once), "output is not sorted"
    print(f"(f) idempotent: correlate(correlate(x)) == correlate(x) over {len(once)} events; "
          f"sorted by (t0, sid, pattern)")
    print(f"    report: {correlate_report(raw, once)}")
    print("\nsynthetic self-test OK\n")

    # ---------------------------------------------------------- real data, only now
    try:
        from .baseline import zscores
    except ImportError:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from baseline import zscores                                  # type: ignore

    root = Path(__file__).resolve().parent.parent / "reports" / "behaviour"
    clips = ["c01_phone", "c02_phone", "c03_mobile", "c04_talking", "hero_seat12"]
    tot_in = tot_out = tot_co = tot_staff = 0
    for tag in clips:
        d = root / tag
        if not (d / "signals.jsonl").exists():
            print(f"{tag}: no cached signals, skipped")
            continue
        rrows = [json.loads(ln) for ln in (d / "signals.jsonl").read_text().splitlines() if ln]
        rmeta = json.loads((d / "signals_meta.json").read_text())
        raw_evs = patterns.detect(rrows, zscores(rrows, rmeta), rmeta)
        evs = correlate(raw_evs, rmeta, rrows)
        rep = correlate_report(raw_evs, evs)
        prof = staff_profile(rrows, rmeta)
        tot_in += rep["n_in"]; tot_out += rep["n_out"]
        tot_co += rep["n_with_co_firing"]; tot_staff += rep["n_staff"]
        print(f"{tag:<12} {rep['n_in']:>3} raw -> {rep['n_out']:>3} events "
              f"(merged away {rep['n_merged_away']}), "
              f"co_firing on {rep['n_with_co_firing']:>3} ({rep['n_co_firing_links']} links), "
              f"staff {rep['n_staff']}")
        print(f"             staff tracks {sorted(prof['tids'])} seats {sorted(prof['sids'])} "
              f"| clip median h_rel {prof['h_rel_ref']:.2f}")
        for e in evs:
            if e["role"] == "staff":
                print(f"             STAFF {e['pattern']:<20} sid={e['sid']} "
                      f"t={e['t0']:.1f}-{e['t1']:.1f}s conf={e['confidence']:.2f} "
                      f"<- {e['role_why']}")
    print(f"\ntotal: {tot_in} raw -> {tot_out} events, {tot_co} carry co_firing, "
          f"{tot_staff} tagged staff")
