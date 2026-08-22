"""Pass A driver: sweep every test clip once, cache the signal timelines, print what was measured.

Run this once. Everything downstream (baseline, rules, correlation, render) reads the cached
signals.jsonl and takes seconds, which is the entire reason pass A and pass B are separate.

The hero clip runs FIRST on purpose: it is the deliverable render and the clip thresholds get tuned
against, so it must be available to iterate on while the longer clips are still scanning.

Usage:
  python tools/run_pass_a.py                       # all clips, hero first
  python tools/run_pass_a.py --only hero
  python tools/run_pass_a.py --imgsz 1280 --sig-hz 5
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.signals import coverage_report, scan, write_signals  # noqa: E402

TD = Path(__file__).resolve().parents[2] / "Testdataset"
OUT = Path("reports/behaviour")

# (tag, glob). Hero first. The 2.2 h clip is deliberately absent -- excluded by scope.
CLIPS = [
    ("hero_seat12", "**/Seat No. 12*.mkv"),
    ("c04_talking", "**/04.CCTV Candidate Talking*.mkv"),
    ("c01_phone", "**/01.Candidate was found*.mkv"),
    ("c02_phone", "**/02.Candidate was found*.mkv"),
    ("c03_mobile", "**/03.CCTV Mobile Usage*.mkv"),
]


def resolve(pat: str) -> Path | None:
    return next(iter(sorted(TD.glob(pat))), None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--sig-hz", type=float, default=5.0)
    ap.add_argument("--only", default="")
    ap.add_argument("--max-s", type=float, default=None)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")

    todo = [(t, p) for t, p in CLIPS if not a.only or a.only in t]
    print(f"pass A: {len(todo)} clip(s) at imgsz={a.imgsz} sig_hz={a.sig_hz}\n", flush=True)
    summary = []
    for tag, pat in todo:
        vid = resolve(pat)
        if vid is None:
            print(f"!! {tag}: no file matching {pat} under {TD}", flush=True)
            continue
        d = Path(a.out) / tag
        print(f"=== {tag}  {vid.name}", flush=True)
        t0 = time.perf_counter()
        try:
            rows, meta = scan(str(vid), sig_hz=a.sig_hz, imgsz=a.imgsz, max_s=a.max_s,
                              progress=40)
        except Exception as e:                            # one bad clip must not lose the others
            print(f"!! {tag} FAILED: {type(e).__name__}: {e}", flush=True)
            summary.append({"tag": tag, "error": f"{type(e).__name__}: {e}"})
            continue
        el = time.perf_counter() - t0
        meta["tag"] = tag
        meta["pass_a_wall_s"] = round(el, 1)
        write_signals(rows, meta, str(d))
        cov = coverage_report(rows, meta)
        (d / "coverage.json").write_text(json.dumps(cov, indent=1), encoding="utf-8")
        im = meta["id_metrics"]
        print(f"    {meta['duration_s']}s {meta['size']} @{meta['fps']}fps -> "
              f"{meta['n_scanned']} frames / {len(rows)} rows in {el / 60:.1f} min "
              f"({meta['latency_s']['median']:.2f}s/frame)", flush=True)
        print(f"    seats {meta['n_seats']} peak {meta['peak_concurrent']} "
              f"pitch {meta['seat_pitch_px']}px | switch_rate {im['switch_rate']} "
              f"collisions {im['sid_collisions']} seats/peak {im['seats_per_peak']} | "
              f"lead_bad {meta['leading_bad_frames']} | warmup {meta['warmup_s']}s", flush=True)
        print(f"    occupancy {cov['occupancy']} | head_dir {cov['head_dir_frac']} | "
              f"hands {cov['hands_vis_frac']}", flush=True)
        nn = cov["null_frac"]
        print(f"    null: sho_w {nn.get('sho_w')} torso {nn.get('torso_len')} "
              f"wr_head {nn.get('wr_head')} wl_head {nn.get('wl_head')} "
              f"yaw_raw {nn.get('yaw_raw')}\n", flush=True)
        summary.append({"tag": tag, "file": meta["file"], "duration_s": meta["duration_s"],
                        "n_rows": len(rows), "n_seats": meta["n_seats"],
                        "peak": meta["peak_concurrent"], "wall_min": round(el / 60, 2),
                        "s_per_frame": meta["latency_s"]["median"],
                        "occupancy": cov["occupancy"],
                        "lead_bad": meta["leading_bad_frames"]})
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "pass_a_summary.json").write_text(
        json.dumps({"imgsz": a.imgsz, "sig_hz": a.sig_hz, "clips": summary}, indent=1),
        encoding="utf-8")
    print(f"pass A done -> {Path(a.out) / 'pass_a_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
