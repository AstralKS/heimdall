"""tools/latency_bench.py -- measured per-stage latency, for the real-time question only.

    python tools/latency_bench.py <video> --frames 120
    python tools/latency_bench.py <video> --imgsz 960 1280 --device 0

Answers one question: if this pipeline ran on a live camera instead of a recorded file, would it
keep up? Nothing here optimises anything -- it measures, and prints the numbers that decide it.

WHY THE NUMBERS IN doc.md CANNOT ANSWER THIS. That table (0.136-0.296 s/frame) was measured
CPU-only on an ARM64 laptop with no GPU. This machine has a GPU, so those figures describe a
different computer. Nothing downstream should quote them for a real-time claim.

THREE MEASUREMENT TRAPS, ALL AVOIDED HERE, because getting any of them wrong inflates the verdict:

1. CUDA is ASYNCHRONOUS. `model.track(...)` returns as soon as the kernels are QUEUED, not when the
   GPU finishes. Timing it without `torch.cuda.synchronize()` measures queueing, not compute, and
   reports a latency several times lower than reality. Every GPU timer here syncs first.
2. The FIRST inference is not representative -- it pays model load, CUDA context creation and cuDNN
   autotune, and can be 10-50x the steady-state cost. Warmup frames are discarded, not averaged in.
3. A MEAN hides the frame that misses the deadline. Real-time is decided by the tail, so p95 and max
   are reported and the verdict is taken against p95, never the median.

Decode is timed SEPARATELY from inference. In this benchmark frames come from a file, which is not
what a live deployment does (an RTSP camera delivers frames on its own clock and decode overlaps
inference), so folding the two together would misrepresent both. The real-time verdict is taken
against inference + row-building, with decode reported alongside as a known-different cost.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import cv2                                                             # noqa: E402
import numpy as np                                                     # noqa: E402


def _sync(device: str) -> None:
    """Block until the GPU has actually finished. See trap 1 in the module docstring."""
    if device != "cpu":
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception:
            pass


def pct(xs: list[float], p: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = min(len(xs) - 1, max(0, int(round((p / 100.0) * (len(xs) - 1)))))
    return xs[k]


def summarise(name: str, xs_ms: list[float]) -> dict:
    return {
        "stage": name, "n": len(xs_ms),
        "p50_ms": round(st.median(xs_ms), 1) if xs_ms else None,
        "p95_ms": round(pct(xs_ms, 95), 1) if xs_ms else None,
        "max_ms": round(max(xs_ms), 1) if xs_ms else None,
        "mean_ms": round(st.fmean(xs_ms), 1) if xs_ms else None,
    }


def bench_pass_a(video: str, *, imgsz: int, device: str, frames: int = 120, warmup: int = 12,
                 start_frac: float = 0.25, weights: str = "yolo11n-pose.pt") -> dict:
    """Per-frame decode / pose+track / row-build latency for pass A. -> dict of stage summaries.

    Starts a quarter into the clip rather than at frame 0 deliberately: the first frames of these
    CCTV files are the degenerate ones (signals.py documents leading near-black frames), and an
    empty frame is the CHEAPEST possible input. Benchmarking it would flatter the result.
    """
    from ultralytics import YOLO
    from pipeline.signals import PERSON, body_signals

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(n_total * start_frac))

    model = YOLO(str(REPO / weights))

    t_dec: list[float] = []
    t_inf: list[float] = []
    t_row: list[float] = []
    n_det: list[int] = []
    load_ms = None

    total = warmup + frames
    for i in range(total):
        t = time.perf_counter()
        ok, frame = cap.read()
        dec_ms = (time.perf_counter() - t) * 1e3
        if not ok:
            break

        t = time.perf_counter()
        r = model.track(frame, persist=True, tracker="bytetrack.yaml", classes=[PERSON],
                        imgsz=imgsz, conf=0.25, device=device, verbose=False)[0]
        _sync(device)
        inf_ms = (time.perf_counter() - t) * 1e3

        # row building: the CPU-side geometry that turns a detection into a contract row.
        t = time.perf_counter()
        nb = 0
        if r.boxes is not None and len(r.boxes):
            xy = r.boxes.xyxy.cpu().numpy()
            kp = r.keypoints.xy.cpu().numpy() if r.keypoints is not None else None
            sc = (r.keypoints.conf.cpu().numpy()
                  if (r.keypoints is not None and r.keypoints.conf is not None) else None)
            nb = len(xy)
            for j in range(nb):
                if kp is not None:
                    body_signals(xy[j], kp[j],
                                 sc[j] if sc is not None else np.ones(len(kp[j]), np.float32))
        row_ms = (time.perf_counter() - t) * 1e3

        if i == 0:
            load_ms = round(inf_ms, 1)          # first call = load + context + autotune
        if i >= warmup:                          # trap 2: discard warmup, never average it in
            t_dec.append(dec_ms)
            t_inf.append(inf_ms)
            t_row.append(row_ms)
            n_det.append(nb)
    cap.release()

    per_frame = [a + b for a, b in zip(t_inf, t_row)]
    return {
        "imgsz": imgsz, "device": device, "weights": weights,
        "source": {"w": W, "h": H, "src_fps": round(src_fps, 2), "n_frames": n_total},
        "first_call_ms": load_ms,
        "people_per_frame": {"median": float(np.median(n_det)) if n_det else 0,
                             "max": int(max(n_det)) if n_det else 0},
        "stages": [summarise("decode", t_dec), summarise("pose+track", t_inf),
                   summarise("row_build", t_row), summarise("pass_a_per_frame", per_frame)],
        "throughput_fps": round(1000.0 / st.median(per_frame), 1) if per_frame else None,
    }


def bench_pass_b(out_dir: str, reps: int = 5) -> dict:
    """Whole-clip pass B (baseline -> patterns -> correlate) from cached signals. -> summary."""
    from pipeline.baseline import zscores
    from pipeline.correlate import correlate
    from pipeline.events import assign_ids
    from pipeline.patterns import required_signals, scan_all
    from pipeline.signals import read_signals

    rows, meta = read_signals(out_dir)
    ts: list[float] = []
    n_ev = 0
    for _ in range(reps):
        t = time.perf_counter()
        zs = zscores(rows, meta, signals=required_signals())
        evs = scan_all(rows, zs, meta)
        evs = correlate(evs, meta, rows)
        assign_ids(evs)
        ts.append((time.perf_counter() - t) * 1e3)
        n_ev = len(evs)
    dur = float(meta.get("duration_s") or 0.0)
    s = summarise("pass_b_whole_clip", ts)
    s.update({"n_rows": len(rows), "n_events": n_ev, "clip_duration_s": round(dur, 1),
              "ms_per_clip_second": round(st.median(ts) / dur, 2) if dur else None})
    return s


def verdict(pass_a: dict, sig_hz: float) -> dict:
    """Real-time verdict against the sig_hz sampling budget. Taken on p95, never the median."""
    budget_ms = 1000.0 / sig_hz
    pf = next(s for s in pass_a["stages"] if s["stage"] == "pass_a_per_frame")
    p50, p95 = pf["p50_ms"], pf["p95_ms"]
    return {
        "sig_hz": sig_hz,
        "budget_ms_per_sampled_frame": round(budget_ms, 1),
        "p50_ms": p50, "p95_ms": p95,
        "headroom_x_p50": round(budget_ms / p50, 1) if p50 else None,
        "headroom_x_p95": round(budget_ms / p95, 1) if p95 else None,
        "realtime_1_camera": bool(p95 and p95 < budget_ms),
        "max_concurrent_cameras_p95": int(budget_ms // p95) if p95 else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("video", type=Path)
    ap.add_argument("--imgsz", type=int, nargs="+", default=[960])
    ap.add_argument("--device", default=None, help="'0' GPU, 'cpu'. Default: auto.")
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--warmup", type=int, default=12)
    ap.add_argument("--sig-hz", type=float, default=5.0)
    ap.add_argument("--pass-b-dir", default=None, help="cached signals dir to time pass B against")
    ap.add_argument("--json-out", type=Path, default=None)
    a = ap.parse_args()

    dev = a.device
    if dev is None:
        try:
            import torch
            dev = "0" if torch.cuda.is_available() else "cpu"
        except Exception:
            dev = "cpu"

    gpu_name = None
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
            gpu_name = f"{gpu_name} ({vram:.1f} GB)"
    except Exception:
        pass

    out: dict = {"video": a.video.name, "device": dev, "gpu": gpu_name, "runs": []}
    print(f"device={dev}  gpu={gpu_name}")

    for imgsz in a.imgsz:
        print(f"\n--- pass A  imgsz={imgsz}  ({a.warmup} warmup + {a.frames} timed) ---")
        r = bench_pass_a(str(a.video), imgsz=imgsz, device=dev,
                         frames=a.frames, warmup=a.warmup)
        r["verdict"] = verdict(r, a.sig_hz)
        out["runs"].append(r)
        print(f"first call (load+autotune, discarded): {r['first_call_ms']} ms")
        print(f"people/frame: median {r['people_per_frame']['median']:.0f} "
              f"max {r['people_per_frame']['max']}")
        for s in r["stages"]:
            print(f"  {s['stage']:20} p50 {s['p50_ms']:8.1f}  p95 {s['p95_ms']:8.1f}  "
                  f"max {s['max_ms']:8.1f} ms")
        v = r["verdict"]
        print(f"  -> {r['throughput_fps']} fps sustained; budget {v['budget_ms_per_sampled_frame']}"
              f" ms at {v['sig_hz']} Hz; headroom {v['headroom_x_p95']}x on p95; "
              f"realtime={v['realtime_1_camera']}; cameras={v['max_concurrent_cameras_p95']}")

    if a.pass_b_dir:
        print("\n--- pass B (cached signals, CPU) ---")
        b = bench_pass_b(a.pass_b_dir)
        out["pass_b"] = b
        print(f"  {b['n_rows']} rows, {b['n_events']} events, {b['clip_duration_s']}s clip")
        print(f"  p50 {b['p50_ms']} ms  p95 {b['p95_ms']} ms  "
              f"({b['ms_per_clip_second']} ms per second of video)")

    if a.json_out:
        a.json_out.parent.mkdir(parents=True, exist_ok=True)
        a.json_out.write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(f"\nwrote {a.json_out}")


if __name__ == "__main__":
    main()
