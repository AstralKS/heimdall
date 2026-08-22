"""Reproduce the scored annotated overlay for DSC_0098 into reports/demo35_scored_repro.

Params are copied verbatim from reports/demo35_scored/V4_DSC_0098_demo.json["params"].
Writes nothing to reports/demo35, reports/demo35_scored, or the *_ORIG backup dirs.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")

from models.fit_all import load_scorer          # noqa: E402
from pipeline.demo import run_demo              # noqa: E402

OUT_DIR = "reports/demo35_scored_repro"

t0 = time.time()
print("[repro] loading scorer from models/anomaly ...", flush=True)
scorer = load_scorer()
print(f"[repro] scorer loaded in {time.time() - t0:.1f}s -> {scorer!r}", flush=True)

t1 = time.time()
print("[repro] starting run_demo (expect several minutes of CPU) ...", flush=True)
res = run_demo(
    "samples/speedtest/DSC_0098.MOV",
    out_dir=OUT_DIR,
    phase="V4",
    scorer=scorer,
    alert_thr=0.5,
    warmup_s=2.0,
    win_s=4.0,
    hop_s=2.0,
    feat_hz=5.0,
    merge_frac=0.4,
    stride=2,
    max_frames=254,
    imgsz=1280,
    conf=0.25,
    weights="yolo11n.pt",
    device="cpu",
    sample_jpgs=6,
    note="repro",
)
print(f"[repro] run_demo returned in {time.time() - t1:.1f}s", flush=True)

# --- the success criteria, printed explicitly ---------------------------------
print("\n" + "=" * 70)
print("CATEGORIES:", json.dumps(res.get("categories")))
print("LIVE:", json.dumps(res.get("live")))
print("SCORED FLAG:", res.get("scored"))
run = res.get("run", {}) or {}
print("N_SEATS:", run.get("n_seats"))
print("FIRST_SCORE_S:", run.get("first_score_s"))
print("N_EVENTS:", run.get("n_events"))
print("LIVE_COLLISIONS:", json.dumps(run.get("live_collisions")))
sm = run.get("seat_metrics", {}) or {}
print("SEAT_METRICS sid_collisions:", sm.get("sid_collisions"),
      "| collision_frame_frac:", sm.get("collision_frame_frac"),
      "| student_id_switches:", sm.get("student_id_switches"),
      "| n_tracks:", sm.get("n_tracks"),
      "| track_id_breaks:", sm.get("track_id_breaks"))
print("OVERLAY:", json.dumps(res.get("overlay")))
print("FEATURES:", json.dumps(res.get("features")))

evs = res.get("events") or []
print(f"\nN_EVENT_RECORDS: {len(evs)}")
nonnull = [e for e in evs if isinstance(e.get("fused"), (int, float))]
print(f"EVENTS WITH NUMERIC fused: {len(nonnull)} / {len(evs)}")
if nonnull:
    fs = [e["fused"] for e in nonnull]
    print(f"fused range: min={min(fs):.4f} max={max(fs):.4f} distinct={len(set(fs))}")
    print("first 3 events:")
    for e in evs[:3]:
        print("  ", json.dumps(e))
print("=" * 70)

Path(OUT_DIR, "_repro_return.json").write_text(
    json.dumps(res, indent=1, default=str), encoding="utf-8")
print(f"[repro] wrote {OUT_DIR}/_repro_return.json")
print(f"[repro] TOTAL WALL {time.time() - t0:.1f}s")
