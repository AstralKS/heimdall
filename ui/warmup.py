"""ui/warmup.py -- pay every one-time GPU cost before anyone is watching.

    .venv/Scripts/python.exe ui/warmup.py              # warm, report, exit (a self-test)
    from ui.warmup import warm_all; state = warm_all() # what ui/serve.py --warm calls

LOADING IS NOT WARMING, AND THAT IS THE WHOLE POINT OF THIS FILE.

`VlmReviewer.load()` moves 2.21B bf16 parameters onto the card and returns. It does not run the
model. CUDA picks its kernels, cuDNN picks its convolution algorithms, and the vision tower builds
its graph on the FIRST REAL CALL -- so a server that has "loaded" both models still charges the
first visitor for all of it. Measured on this box, cold-vs-warm on the same 35 s clip with the same
resident reviewer:

    tier 2, 3 events, first call in the process   129.6 s
    tier 2, 3 events, model already exercised      29.6 s

That is ~100 s of one-time cost with a live audience watching a progress bar, and it is why the
Demo tab should never be the thing that pays it. (Those two figures were taken while the box was
contended, so treat the *gap* as the finding and not the absolutes; `--report` here prints the
uncontended numbers for whatever machine you run it on.)

WHAT THIS CANNOT DO. `pipeline.signals.scan` constructs its own `YOLO(weights)` per call and there
is no module-level cache, so pass A always re-reads the 6 MB pose checkpoint. Warming here does not
skip that; what it skips is the process-wide part -- the ~2 s ultralytics import, CUDA context
creation, and the autotune on the first inference at this exact `imgsz`. Those are the expensive
ones. Changing `scan()` to accept a pre-built model would remove the rest, and is deliberately not
done here: pass A is the part of the pipeline every published number depends on, and it is not
worth touching for a UI convenience.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np                                                       # noqa: E402

POSE_WEIGHTS = "yolo11n-pose.pt"
WARM_IMGSZ = 960                    # what ui/job.py runs pass A at; autotune is per-shape
WARM_FRAMES = 3                     # enough to get past first-call autotune, cheap enough to wait
DEMO_VIDEO = HERE / "media" / "demo" / "annotated_h264.mp4"


# ----------------------------------------------------------------------------------------- reporting

def gpu_info() -> dict:
    """-> {name, total_gb, free_gb, alloc_gb, reserved_gb} or {'cuda': False}."""
    try:
        import torch
        if not torch.cuda.is_available():
            return {"cuda": False}
        free, total = torch.cuda.mem_get_info()
        return {"cuda": True,
                "name": torch.cuda.get_device_name(0),
                "total_gb": round(total / 1024**3, 2),
                "free_gb": round(free / 1024**3, 2),
                "alloc_gb": round(torch.cuda.memory_allocated() / 1024**3, 2),
                "peak_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
                "reserved_gb": round(torch.cuda.memory_reserved() / 1024**3, 2)}
    except Exception as e:                                   # a warm-up must never break the server
        return {"cuda": False, "error": f"{type(e).__name__}: {e}"}


def _real_frames(n: int, imgsz_hint: tuple[int, int] = (1280, 720)) -> list[np.ndarray]:
    """`n` frames to warm on. Real pixels from the demo render if it is built, else noise.

    Real frames are preferred because they produce actual detections, which exercises the NMS and
    keypoint-decode path that an empty frame skips. Noise is a fine fallback -- the convolutions
    being autotuned do not care what they are looking at.
    """
    frames: list[np.ndarray] = []
    if DEMO_VIDEO.is_file():
        try:
            import cv2
            cap = cv2.VideoCapture(str(DEMO_VIDEO))
            for _ in range(n):
                ok, f = cap.read()
                if not ok:
                    break
                frames.append(f)
            cap.release()
        except Exception:
            frames = []
    while len(frames) < n:
        rng = np.random.default_rng(1234 + len(frames))
        frames.append(rng.integers(0, 255, (imgsz_hint[1], imgsz_hint[0], 3), dtype=np.uint8))
    return frames[:n]


# --------------------------------------------------------------------------------------------- pose

def warm_pose(imgsz: int = WARM_IMGSZ, weights: str = POSE_WEIGHTS, n: int = WARM_FRAMES,
              log=print) -> dict:
    """Run pass A's exact inference call `n` times on throwaway frames. -> timing dict.

    The call has to match `pipeline.signals.scan` line for line -- same tracker, same `classes`,
    same `imgsz`, same `persist` -- because cuDNN's chosen algorithm is keyed on the input shape.
    Warming at 1280 and then serving at 960 would autotune twice and warm nothing.
    """
    out: dict = {"ok": False, "imgsz": imgsz, "weights": weights}
    t = time.perf_counter()
    try:
        from ultralytics import YOLO
        from pipeline.signals import PERSON
        out["import_s"] = round(time.perf_counter() - t, 2)

        t = time.perf_counter()
        model = YOLO(weights)
        out["load_s"] = round(time.perf_counter() - t, 2)

        dev = "0"
        try:
            import torch
            dev = "0" if torch.cuda.is_available() else "cpu"
        except Exception:
            dev = "cpu"
        out["device"] = dev

        per = []
        for f in _real_frames(n):
            t = time.perf_counter()
            model.track(f, persist=True, tracker="bytetrack.yaml", classes=[PERSON],
                        imgsz=imgsz, conf=0.25, verbose=False, device=dev)
            per.append(round(time.perf_counter() - t, 3))
        out["per_call_s"] = per
        # The gap between these two IS the thing being bought. If they are equal, warming this
        # model achieved nothing and the report should say so rather than claim a win.
        out["first_s"], out["last_s"] = per[0], per[-1]
        out["saved_s"] = round(per[0] - per[-1], 2)
        out["ok"] = True
        log(f"  pose  {weights} @ imgsz={imgsz} on {dev}: first call {per[0]:.2f}s, "
            f"warm {per[-1]:.2f}s  (one-time cost paid: {out['saved_s']:.2f}s)")
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
        log(f"  pose  WARM FAILED: {out['error']}  -- the server still works, "
            f"the first upload just pays for it")
    return out


# ---------------------------------------------------------------------------------------------- vlm

def warm_vlm(reviewer=None, batches=(None, 1), log=print) -> tuple[object | None, dict]:
    """Load Qwen3.5-2B and actually generate, once per batch shape tier 2 will use.

    `review_events` groups events into `BATCH`-sized `generate` calls and the last group is whatever
    is left over, so a clip with 5 events issues one batch of 4 and one of 1. Those are two distinct
    input shapes and each autotunes separately -- warming only the full batch leaves the tail call
    cold. `batches=(None, 1)` means "the production batch size, then a single".
    """
    from pipeline.vlm_review import BATCH, MIN_CROP_PX, N_FRAMES, VlmReviewer, _build_prompt
    out: dict = {"ok": False, "batches": []}
    reviewer = reviewer or VlmReviewer()
    try:
        t = time.perf_counter()
        reviewer.load()
        out["load_s"] = round(time.perf_counter() - t, 2)
        log(f"  vlm   {reviewer.model_id} weights resident in {out['load_s']:.1f}s")

        # A crop the size of a real one. Below MIN_CROP_PX the production path would have skipped
        # the model entirely, so warming on a smaller image would warm a shape that never occurs.
        rng = np.random.default_rng(7)
        h, w = max(MIN_CROP_PX * 3, 160), max(MIN_CROP_PX * 2, 112)
        crops = [rng.integers(0, 255, (h, w, 3), dtype=np.uint8) for _ in range(N_FRAMES)]
        # A real pattern key, not a made-up one: `_build_prompt` looks the question up in
        # PATTERN_QUESTION and silently falls back to the generic one on a miss, which is a
        # different token count and therefore a different shape to autotune.
        fake_ev = {"id": "warmup", "pattern": "PHONE_SUSPECTED", "sid": 0,
                   "t0": 0.0, "t1": 1.0, "peak_t": 0.5, "severity": "med", "confidence": 0.5,
                   "text": "warm-up call, no clip attached"}
        prompt = _build_prompt(fake_ev, len(crops))

        for b in batches:
            n = BATCH if b is None else int(b)
            t = time.perf_counter()
            reviewer.ask_batch([(crops, prompt)] * n)
            el = round(time.perf_counter() - t, 2)
            out["batches"].append({"batch": n, "s": el, "per_item_s": round(el / n, 2)})
            log(f"  vlm   generate at batch={n}: {el:.2f}s ({el / n:.2f}s per event)")

        out["ok"] = True
        out["steady_per_event_s"] = out["batches"][0]["per_item_s"] if out["batches"] else None
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
        log(f"  vlm   WARM FAILED: {out['error']}  -- tier 2 will still run, "
            f"the first event just pays for it")
    return reviewer, out


# ---------------------------------------------------------------------------------------------- all

def warm_all(imgsz: int = WARM_IMGSZ, pose: bool = True, vlm: bool = True,
             reviewer=None, log=print) -> dict:
    """Warm everything the UI touches. -> {reviewer, pose, vlm, gpu, total_s}.

    Order matters: pose first, VLM second. Both fit at once (4.2 GB of 6.0 measured, docs/LATENCY.md
    section 4), but the VLM is the one that would fail on a fragmented heap, so it gets the card in
    its cleanest state. Neither failure is fatal -- a warm-up that crashes the server it exists to
    speed up is worse than a cold start.
    """
    t0 = time.perf_counter()
    log("warming up — paying one-time GPU costs now so the demo does not")
    res: dict = {"pose": None, "vlm": None, "reviewer": reviewer}
    if pose:
        res["pose"] = warm_pose(imgsz=imgsz, log=log)
    if vlm:
        rev, info = warm_vlm(reviewer=reviewer, log=log)
        res["reviewer"], res["vlm"] = rev, info
    res["gpu"] = gpu_info()
    res["total_s"] = round(time.perf_counter() - t0, 2)
    g = res["gpu"]
    if g.get("cuda"):
        log(f"  gpu   {g['name']}: peak {g['peak_gb']} GB of {g['total_gb']} GB, "
            f"{g['free_gb']} GB free with both models resident")
    else:
        log(f"  gpu   no CUDA device — everything below runs on the CPU and will be much slower")
    log(f"warm in {res['total_s']:.1f}s")
    return res


def status_line(state: dict | None) -> str:
    """The one-line state the page header shows. Says 'cold' when it is cold."""
    if not state:
        return "cold start — the first upload pays the one-time model load"
    g = state.get("gpu") or {}
    bits = []
    if g.get("cuda"):
        bits.append(g["name"].replace("NVIDIA GeForce ", ""))
        # Peak-of-total, not free: torch's caching allocator keeps reserved blocks, so `free` reads
        # as ~0.4 GB on a healthy warm server and looks like a warning when it is not one.
        bits.append(f"{g.get('peak_gb', '?')} of {g.get('total_gb', '?')} GB")
    else:
        bits.append("CPU only")
    warm = [k for k in ("pose", "vlm") if (state.get(k) or {}).get("ok")]
    bits.append("warm: " + ("+".join(warm) if warm else "nothing"))
    per = (state.get("vlm") or {}).get("steady_per_event_s")
    if per:
        bits.append(f"tier 2 {per:.1f}s/event")
    return " · ".join(bits)


def main() -> None:
    ap = argparse.ArgumentParser(description="Warm the GPU models, report, exit.")
    ap.add_argument("--imgsz", type=int, default=WARM_IMGSZ)
    ap.add_argument("--no-pose", action="store_true")
    ap.add_argument("--no-vlm", action="store_true")
    a = ap.parse_args()
    st = warm_all(imgsz=a.imgsz, pose=not a.no_pose, vlm=not a.no_vlm)
    print("\nstatus line the UI would show:")
    print("  " + status_line(st))


if __name__ == "__main__":
    main()
