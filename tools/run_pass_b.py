"""tools/run_pass_b.py -- drive pass B over the cached signal timelines.

    python tools/run_pass_b.py                       # every clip under reports/behaviour
    python tools/run_pass_b.py --tag c04_talking     # just one
    python tools/run_pass_b.py --evidence            # also cut clips + stills (needs cv2)

Pass B never re-opens the video except for evidence, so this runs in about a second per clip. That
is the entire point of the split: a threshold change costs a second here, not the ~19 minutes a
pass A re-scan would cost.

Chain:  signals.jsonl -> baseline.zscores -> patterns.detect -> correlate -> events.write_events_json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from pipeline.baseline import zscores                      # noqa: E402
from pipeline.events import (assign_ids, cut_evidence,     # noqa: E402
                             cv2_available, mark_still, write_events_json)
from pipeline.patterns import required_signals, scan_all   # noqa: E402

BEHAVIOUR = REPO / "reports" / "behaviour"

# The five test clips live here after the 2026-08-23 machine move. signals_meta.json still records
# the ORIGINAL absolute path from the old laptop (C:\Users\kaush\...\Testdataset\...), which is
# correct as provenance and must not be rewritten -- so evidence cutting resolves the video by
# FILENAME against this directory instead of trusting the recorded path.
TEST_DATASET = REPO.parent / "Test_dataset"


def resolve_video(meta: dict) -> Path | None:
    """Find the source video on THIS machine, or None. Provenance in meta is left untouched."""
    name = meta.get("file")
    if not name:
        return None
    local = TEST_DATASET / name
    if local.exists():
        return local
    recorded = meta.get("path")
    if recorded and Path(recorded).exists():
        return Path(recorded)
    return None


def run_clip(tag: str, evidence: bool = False, out_root: Path | None = None) -> dict:
    d = BEHAVIOUR / tag
    rows = [json.loads(ln) for ln in (d / "signals.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()]
    meta = json.loads((d / "signals_meta.json").read_text(encoding="utf-8"))

    t0 = time.time()
    # required_signals() widens the default tuple with wl_dx/wr_dx; without it REACH_TO_NEIGHBOUR
    # has no z-score to read and would silently never fire.
    zs = zscores(rows, meta, signals=required_signals())
    events = scan_all(rows, zs, meta)

    # correlate.py merges duplicates, fills co_firing and tags staff. Import late so pass B still
    # runs (uncorrelated) if it is mid-edit.
    try:
        from pipeline.correlate import correlate
        events = correlate(events, meta, rows)
        correlated = True
    except ImportError:
        correlated = False

    assign_ids(events)
    out_dir = (out_root or (BEHAVIOUR / tag)) / "passb"
    path = write_events_json(events, meta, out_dir, clip_name=meta.get("file"), rows=rows)
    dt = time.time() - t0

    n_clips = n_stills = 0
    if evidence:
        vid = resolve_video(meta)
        if vid is None:
            print(f"    evidence skipped: source video not found for {meta.get('file')!r}")
        elif not cv2_available():
            print("    evidence skipped: cv2 not installed yet")
        else:
            n_clips = cut_evidence(events, vid, out_dir)
            n_stills = mark_still(events, rows, vid, out_dir)
            write_events_json(events, meta, out_dir, clip_name=meta.get("file"), rows=rows)

    q = json.loads(path.read_text(encoding="utf-8"))["quality"]
    print(f"  {tag:14} {len(events):4d} events  {dt:5.2f}s  "
          f"{q['events_per_student_minute']:.2f}/student-min  "
          f"co_firing={q['n_with_co_firing']:3d}  staff={q['n_staff_downgraded']:3d}"
          f"{'' if correlated else '   [UNCORRELATED]'}")
    if evidence and (n_clips or n_stills):
        print(f"    evidence: {n_clips} clips, {n_stills} stills -> {out_dir / 'alerts'}")
    return {"tag": tag, "n_events": len(events), "quality": q, "path": str(path)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", action="append", help="clip tag; repeatable. Default: all.")
    ap.add_argument("--evidence", action="store_true", help="cut 20 s clips and marked stills")
    ap.add_argument("--out", type=Path, default=None, help="output root (default: in-place)")
    a = ap.parse_args()

    # Leading underscore marks a diagnostic directory (_signals_selftest), not a real clip.
    tags = a.tag or sorted(p.name for p in BEHAVIOUR.iterdir()
                           if p.is_dir() and not p.name.startswith("_")
                           and (p / "signals.jsonl").exists())
    if not tags:
        raise SystemExit(f"no cached pass A output under {BEHAVIOUR}")

    print(f"pass B over {len(tags)} clip(s)   cv2={'yes' if cv2_available() else 'no'}")
    results = [run_clip(t, evidence=a.evidence, out_root=a.out) for t in tags]

    total = sum(r["n_events"] for r in results)
    mix: dict[str, int] = {}
    for r in results:
        for k, v in r["quality"]["by_pattern"].items():
            mix[k] = mix.get(k, 0) + v
    print(f"\ntotal {total} events")
    for k, v in sorted(mix.items(), key=lambda kv: -kv[1]):
        print(f"   {k:24} {v}")


if __name__ == "__main__":
    main()
