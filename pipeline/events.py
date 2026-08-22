"""pipeline/events.py -- pass B, final step: Event list -> events.json + evidence.

Emits the alert record that layer 4 (VLM) and layer 6 (dashboard) consume, per
BEHAVIOUR_CONTRACT.md section 5. Three jobs, in order:

    assign_ids          stable ev0001.. so a rerun on the same input names the same event
    write_events_json   the log, plus a LABEL-FREE quality block
    cut_evidence /      a 20 s clip and a marked still per event -- the only pass B step
    mark_still          allowed to reopen the video

`cv2` is imported LAZILY, inside the two functions that touch video. Everything else -- the log, the
quality block, the self-test -- runs without it. That is not defensive coding for its own sake: the
whole point of the pass A / pass B split is that rule work proceeds while the heavy perception
dependencies are unavailable, and on this machine `torch`/`cv2` were still installing when the rule
engine was being tuned.

The quality block carries NO precision or recall. The test clip filenames name the violation but not
the second it happens, so there is no frame-level ground truth to score against (doc.md section 9).
Reporting a made-up accuracy number would be the one thing this pipeline is built not to do.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np

try:                                    # tolerate both package and flat-script import
    from .patterns import DROPPED, rule_table
except ImportError:                     # pragma: no cover
    from patterns import DROPPED, rule_table  # type: ignore

EVIDENCE_PRE_S = 10.0
EVIDENCE_POST_S = 10.0                  # 20 s centred on peak_t, per the contract


def cv2_available() -> bool:
    """Whether evidence rendering is possible at all. Recorded in the quality block so a reader can
    tell 'no clips because cv2 was missing' from 'no clips because there were no events'."""
    try:
        import cv2  # noqa: F401
        return True
    except Exception:
        return False


# ---------------------------------------------------------------- ids


def assign_ids(events: list[dict]) -> list[dict]:
    """Sort by (t0, sid, pattern) and stamp ev0001.. in that order.

    Deterministic on purpose: the same signals.jsonl must produce the same event ids on every run,
    or an id in a VLM transcript or a dashboard screenshot stops meaning anything.
    """
    events.sort(key=lambda e: (e["t0"], e["sid"], e["pattern"]))
    for i, ev in enumerate(events, start=1):
        ev["id"] = f"ev{i:04d}"
    return events


# ---------------------------------------------------------------- quality


def quality_block(events: Sequence[dict], meta: dict, rows: Sequence[dict] | None = None) -> dict:
    """Label-free numbers only. See the module docstring for why there is no accuracy figure."""
    dur = float(meta.get("duration_s") or 0.0)
    n_sid = len({int(r["sid"]) for r in rows}) if rows else len(meta.get("sid_n_obs") or {})
    student_min = (n_sid * dur / 60.0) or 1.0

    confs = [float(e["confidence"]) for e in events]
    covs = [float(e["coverage"]) for e in events]

    by_pattern: dict[str, int] = {}
    by_severity: dict[str, int] = {}
    for e in events:
        by_pattern[e["pattern"]] = by_pattern.get(e["pattern"], 0) + 1
        by_severity[e["severity"]] = by_severity.get(e["severity"], 0) + 1

    return {
        "n_events": len(events),
        "n_students": n_sid,
        "duration_s": round(dur, 2),
        "events_per_student_minute": round(len(events) / student_min, 3),
        "by_pattern": dict(sorted(by_pattern.items(), key=lambda kv: -kv[1])),
        "by_severity": by_severity,
        "confidence": {
            "median": round(float(np.median(confs)), 3) if confs else None,
            "p90": round(float(np.percentile(confs, 90)), 3) if confs else None,
            "max": round(max(confs), 3) if confs else None,
        },
        "coverage_mean": round(float(np.mean(covs)), 3) if covs else None,
        "n_with_co_firing": sum(1 for e in events if e.get("co_firing")),
        "n_staff_downgraded": sum(1 for e in events if e.get("role") == "staff"),
        "warmup_s": meta.get("warmup_s"),
        "sig_hz": meta.get("achieved_hz") or meta.get("sig_hz"),
        "cv2_available": cv2_available(),
        "accuracy": "not measured -- no frame-level ground truth exists for these clips",
    }


# ---------------------------------------------------------------- log


def write_events_json(events: list[dict], meta: dict, out_dir: str | Path,
                      clip_name: str | None = None,
                      rows: Sequence[dict] | None = None) -> Path:
    """-> path to the written events.json (BEHAVIOUR_CONTRACT.md section 5)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    doc = {
        "clip": clip_name or meta.get("file"),
        "duration_s": meta.get("duration_s"),
        "n_seats": meta.get("n_seats"),
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rules": rule_table(),          # the rule set actually used, verbatim
        "dropped": DROPPED,             # and what it deliberately does not cover, with reasons
        "quality": quality_block(events, meta, rows),
        "events": events,
    }
    p = out / "events.json"
    p.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return p


# ---------------------------------------------------------------- evidence


def cut_evidence(events: Sequence[dict], video_path: str | Path, out_dir: str | Path,
                 pre_s: float = EVIDENCE_PRE_S, post_s: float = EVIDENCE_POST_S) -> int:
    """A 20 s mp4v clip per event, centred on peak_t and clamped to the clip. -> n written.

    Sets clip_path / clip_t0 / clip_t1 on each event. A no-op returning 0 when cv2 is unavailable,
    leaving clip_path None -- the quality block records which of the two happened.
    """
    try:
        import cv2
    except Exception:
        for ev in events:
            ev.setdefault("clip_path", None)
        return 0

    src = str(video_path)
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        for ev in events:
            ev.setdefault("clip_path", None)
        return 0

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    dur = n_frames / fps if fps else 0.0

    alerts = Path(out_dir) / "alerts"
    alerts.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    written = 0
    for ev in events:
        peak = float(ev.get("peak_t") or ev["t0"])
        t0 = max(0.0, peak - pre_s)
        t1 = min(dur, peak + post_s) if dur else peak + post_s
        f0, f1 = int(t0 * fps), int(t1 * fps)

        dst = alerts / f"{ev['id']}.mp4"
        vw = cv2.VideoWriter(str(dst), fourcc, fps, (w, h))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        for _ in range(max(0, f1 - f0)):
            ok, frame = cap.read()
            if not ok:
                break
            vw.write(frame)
        vw.release()

        ev["clip_path"] = str(Path("alerts") / f"{ev['id']}.mp4")
        ev["clip_t0"] = round(t0, 2)
        ev["clip_t1"] = round(t1, 2)
        written += 1

    cap.release()
    return written


def mark_still(events: Sequence[dict], rows: Sequence[dict], video_path: str | Path,
               out_dir: str | Path) -> int:
    """The peak_f frame with that student's box, id and firing pattern drawn. -> n written.

    Drawing is the one legitimate consumer of the absolute `cx_px`/`cy_px`/`box_h_px` fields, which
    the contract marks audit-only precisely because no rule may read them.
    """
    try:
        import cv2
    except Exception:
        for ev in events:
            ev.setdefault("still_path", None)
        return 0

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        for ev in events:
            ev.setdefault("still_path", None)
        return 0

    # (frame, sid) -> row, so a still can find the box it needs to draw.
    idx: dict[tuple[int, int], dict] = {}
    for r in rows:
        idx[(int(r.get("f", -1)), int(r["sid"]))] = r

    alerts = Path(out_dir) / "alerts"
    alerts.mkdir(parents=True, exist_ok=True)

    written = 0
    for ev in events:
        f = int(ev.get("peak_f", -1))
        if f < 0:
            ev["still_path"] = None
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, frame = cap.read()
        if not ok:
            ev["still_path"] = None
            continue

        r = idx.get((f, int(ev["sid"])))
        if r and r.get("cx_px") is not None and r.get("box_h_px"):
            cx, cy = float(r["cx_px"]), float(r["cy_px"])
            bh = float(r["box_h_px"])
            bw = bh * float(r.get("aspect") or 0.6)
            p0 = (int(cx - bw / 2), int(cy - bh / 2))
            p1 = (int(cx + bw / 2), int(cy + bh / 2))
            colour = {"high": (0, 0, 255), "med": (0, 165, 255)}.get(ev["severity"], (0, 255, 255))
            cv2.rectangle(frame, p0, p1, colour, 2)
            cv2.putText(frame, f"ID {ev['sid']}", (p0[0], max(14, p0[1] - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)

        chips = " | ".join([ev["pattern"], *ev.get("co_firing", [])])
        cv2.putText(frame, f"{ev['id']}  {chips}", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"conf {ev['confidence']:.2f}  {ev['peak_dev']:.1f} MAD",
                    (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        dst = alerts / f"{ev['id']}.jpg"
        cv2.imwrite(str(dst), frame)
        ev["still_path"] = str(Path("alerts") / f"{ev['id']}.jpg")
        written += 1

    cap.release()
    return written


# ---------------------------------------------------------------- self-test


def _fake_events() -> tuple[list[dict], dict]:
    """Three events, deliberately out of time order, so assign_ids has something to sort."""
    mk = lambda sid, p, t0, t1, sev, conf, cov, co: {          # noqa: E731
        "id": None, "pattern": p, "gaokao": [1], "tier": "A", "sid": sid, "seat_xy": [10, 10],
        "t0": t0, "t1": t1, "hold_s": round(t1 - t0, 2), "peak_t": round((t0 + t1) / 2, 2),
        "peak_f": int(((t0 + t1) / 2) * 25), "peak_dev": 4.0, "thr_mad": 2.5, "min_hold_s": 2.0,
        "coverage": cov, "severity": sev, "attrs": {}, "role": "student", "co_firing": co,
        "confidence": conf, "text": f"student {sid} {p}",
    }
    evs = [
        mk(3, "HAND_TO_HEAD", 40.0, 44.0, "high", 0.71, 1.0, ["HEAD_TURN_SUSTAINED"]),
        mk(1, "HEAD_TURN_SUSTAINED", 10.0, 14.0, "med", 0.55, 0.9, []),
        mk(3, "HEAD_TURN_SUSTAINED", 40.0, 43.0, "med", 0.60, 0.95, ["HAND_TO_HEAD"]),
    ]
    meta = {"file": "synthetic.mkv", "duration_s": 60.0, "n_seats": 4, "warmup_s": 15.0,
            "sig_hz": 5.0, "achieved_hz": 5.0, "sid_n_obs": {"1": 100, "3": 100}}
    return evs, meta


if __name__ == "__main__":
    import sys
    import tempfile

    sys.path.insert(0, str(Path(__file__).resolve().parent))

    evs, meta = _fake_events()
    assign_ids(evs)

    order = [(e["id"], e["t0"], e["sid"], e["pattern"]) for e in evs]
    print("assign_ids ->")
    for o in order:
        print(f"   {o[0]}  t0={o[1]:5.1f}  sid={o[2]}  {o[3]}")

    assert [e["id"] for e in evs] == ["ev0001", "ev0002", "ev0003"]
    assert evs[0]["t0"] == 10.0, "ev0001 must be the earliest event"
    # ties on t0 break by sid then pattern: HAND_TO_HEAD sorts before HEAD_TURN_SUSTAINED
    assert evs[1]["pattern"] == "HAND_TO_HEAD" and evs[2]["pattern"] == "HEAD_TURN_SUSTAINED"

    # determinism: re-sorting an already-stamped list must not renumber it
    before = [e["id"] for e in evs]
    assign_ids(evs)
    assert before == [e["id"] for e in evs], "assign_ids is not deterministic"

    with tempfile.TemporaryDirectory() as td:
        p = write_events_json(evs, meta, td, clip_name="synthetic.mkv")
        doc = json.loads(p.read_text(encoding="utf-8"))
        q = doc["quality"]
        print("\nquality ->")
        for k in ("n_events", "n_students", "events_per_student_minute", "by_pattern",
                  "by_severity", "n_with_co_firing", "n_staff_downgraded", "cv2_available"):
            print(f"   {k:26} {q[k]}")
        print(f"   {'accuracy':26} {q['accuracy']}")

        assert q["n_events"] == 3
        assert q["n_with_co_firing"] == 2
        assert q["n_staff_downgraded"] == 0
        assert "precision" not in q and "recall" not in q, "no accuracy claim may appear here"
        assert doc["rules"] and doc["dropped"], "rules and dropped reasons must be embedded"

        # cv2 may legitimately be absent; both paths must be non-crashing and honest.
        n_clips = cut_evidence(evs, "does_not_exist.mkv", td)
        n_stills = mark_still(evs, [], "does_not_exist.mkv", td)
        print(f"\ncv2_available={cv2_available()}  clips={n_clips}  stills={n_stills} "
              f"(0/0 expected here: the video does not exist)")
        assert n_clips == 0 and n_stills == 0
        assert all(e["clip_path"] is None and e["still_path"] is None for e in evs)

    print("\nOK")
