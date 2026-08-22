"""GPU probe: is the blanket `CUDA_VISIBLE_DEVICES=""` in every kernel here costing us 15x?

Every kernel in this repo disables CUDA on line 1 because Kaggle hands out a T4 (sm_75) or a P100
(sm_60) nondeterministically and the preinstalled torch is built sm_70+, so on a P100 every launch
dies with `cudaErrorNoKernelImageForDevice` **while `torch.cuda.is_available()` stays True**. Two
runs died that way. This kernel deliberately does NOT disable CUDA. It measures, on whatever card
this run was allocated:

  1. what the card actually is (name / capability / torch build);
  2. whether a bare 64x64 matmul on it survives a real device->host read (async errors mean an
     unsynchronised matmul "succeeds" on exactly the machine we are trying to catch);
  3. YOLO11n @1280 s/frame GPU vs CPU on the SAME decoded frames of a real dataset video;
  4. whether the `pick_device()` gate in pipeline/device.py returns the right answer here.

Self-contained on purpose: the Kaggle filesystem has no repo, so device.py's logic is INLINED
below. If that copy and pipeline/device.py ever disagree, this probe is the one that is wrong.
Output: /kaggle/working/gpu_probe.json
"""
import json, os, platform, subprocess, sys, time
from pathlib import Path

# NOTE: no CUDA_VISIBLE_DEVICES="" here. That is the entire point of this kernel.
VID_EXT = {".mov", ".mp4"}
# Keyed on PHASE/FILENAME, never on filename alone. Phases reuse filenames, and the bare-filename
# version of this set was measured to discard a healthy video: V3/DSC_0163.MOV decodes 342/342
# frames at 59.94 fps (26.3 MB), while only V5/DSC_0163.MOV is dead (isOpened() false, 0 frames).
CORRUPT = {"V5/DSC_0163.MOV"}
N_FRAMES = 12                   # x2 passes; CPU pass is ~0.3 s/frame measured, so ~4 s of CPU work
IMGSZ = 1280                    # the Phase 1.1 configuration, so numbers compare to prior runs


def bootstrap() -> None:
    try:
        import ultralytics                                          # noqa: F401
    except ImportError:
        print("installing ultralytics ...", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics"], check=False)


# ------------------------------------------------------- inlined pipeline/device.py logic
def diagnose(min_capability=(7, 0)) -> dict:
    d = {"device": "cpu", "reason": "", "detail": "", "min_capability": list(min_capability),
         "torch_version": None, "torch_cuda_build": None, "device_count": 0,
         "device_name": None, "capability": None, "matmul_ok": None}
    try:
        import torch                                                # lazy by design
    except Exception as e:                                          # noqa: BLE001
        d["reason"], d["detail"] = "no_torch", f"{type(e).__name__}: {e}"
        return d
    d["torch_version"] = torch.__version__
    d["torch_cuda_build"] = getattr(torch.version, "cuda", None)
    try:
        avail = bool(torch.cuda.is_available())
        d["device_count"] = int(torch.cuda.device_count()) if avail else 0
    except Exception as e:                                          # noqa: BLE001
        d["reason"] = "cuda_unavailable"
        d["detail"] = f"is_available() raised {type(e).__name__}: {e}"
        return d
    if not avail or d["device_count"] < 1:
        d["reason"], d["detail"] = "cuda_unavailable", "is_available() False or 0 devices"
        return d
    try:
        d["device_name"] = torch.cuda.get_device_name(0)
        cap = tuple(torch.cuda.get_device_capability(0))
        d["capability"] = list(cap)
    except Exception as e:                                          # noqa: BLE001
        d["reason"], d["detail"] = "capability_query_failed", f"{type(e).__name__}: {e}"
        return d
    if cap < tuple(min_capability):
        d["reason"] = "capability_too_low"
        d["detail"] = f"sm_{cap[0]}{cap[1]} < sm_{min_capability[0]}{min_capability[1]}"
        return d
    try:
        a = torch.randn(64, 64, device="cuda:0")
        s = float(a.matmul(a).sum().item())               # .item() forces the sync that reveals it
        torch.cuda.synchronize()
        d["matmul_ok"] = True
        if s != s:
            d["reason"], d["detail"] = "matmul_returned_nan", "launched but produced NaN"
            return d
    except Exception as e:                                          # noqa: BLE001
        d["matmul_ok"] = False
        d["reason"], d["detail"] = "matmul_failed", f"{type(e).__name__}: {e}"
        return d
    d["device"], d["reason"] = "cuda:0", "ok"
    d["detail"] = f"{d['device_name']} sm_{cap[0]}{cap[1]} matmul verified"
    return d


# ------------------------------------------------------- independent bare-metal probes
def bare_matmul() -> dict:
    """Deliberately NOT reusing diagnose(): this is the independent witness its verdict is
    checked against. Both the unsynchronised and the synchronised result are recorded, because
    the gap between them IS the P100 failure mode."""
    out = {"launched": None, "synced": None, "exception": None, "value": None}
    try:
        import torch
        a = torch.randn(64, 64, device="cuda")
        b = a.matmul(a)
        out["launched"] = True                    # async: may be True even on a doomed launch
        out["value"] = float(b.sum().item())
        torch.cuda.synchronize()
        out["synced"] = True
    except Exception as e:                                          # noqa: BLE001
        out["synced"] = False
        out["exception"] = f"{type(e).__name__}: {e}"
    return out


def find_root():
    """The mount nests (.../<slug>/V3/V3/...), so rglob for a V3 holding videos; parent is root."""
    if not Path("/kaggle/working").exists():
        return None
    for p in Path("/kaggle/input").rglob("V3"):
        if p.is_dir() and any(q.suffix.lower() in VID_EXT for q in p.rglob("*")):
            return p.parent
    sys.exit("could not locate dataset root")


def is_corrupt(path) -> bool:
    """True if `path` is a known-unopenable file. Matches filename plus phase appearing anywhere in
    the path, because this mount nests (.../<slug>/V5/V5/DSC_0163.MOV) while a Modal volume does
    not (/data/examcheat/V5/DSC_0163.MOV)."""
    p = Path(path)
    parts = {q.upper() for q in p.parts}
    return any(p.name == name and ph in parts
               for ph, name in (k.split("/", 1) for k in CORRUPT))


def pick_video(root: Path):
    seen = set()
    for p in sorted((root / "V3").rglob("*")):                      # dedupe: nesting doubles files
        if p.suffix.lower() in VID_EXT and not is_corrupt(p) and p.name not in seen:
            seen.add(p.name)
            return p
    return None


def yolo_pass(frames, device: str) -> dict:
    """Same weights, same frames, same imgsz -- only `device` differs, so the ratio is honest.

    Frame 0 is reported separately: it carries weight load, .to(device), cudnn autotune and (on
    GPU) context creation. Measured locally as 19.4 s vs a ~2 s steady state, i.e. treating it as
    a per-frame cost would understate a GPU speedup by an order of magnitude.
    """
    from ultralytics import YOLO
    r = {"device": device, "per_frame_s": [], "n_boxes": [], "error": None}
    try:
        m = YOLO("yolo11n.pt")
        for fr in frames:
            t = time.time()
            res = m.predict(fr, imgsz=IMGSZ, classes=[0], conf=0.25, device=device,
                            verbose=False)[0]
            if device != "cpu":
                import torch
                torch.cuda.synchronize()                            # else we time the enqueue
            r["per_frame_s"].append(round(time.time() - t, 4))
            r["n_boxes"].append(0 if res.boxes is None else len(res.boxes))
    except Exception as e:                                          # noqa: BLE001
        r["error"] = f"{type(e).__name__}: {e}"
    v = r["per_frame_s"]
    if len(v) > 1:
        s = sorted(v[1:])
        r["warmup_first_frame_s"] = v[0]
        r["median_s"] = s[len(s) // 2]
        r["mean_s"] = round(sum(s) / len(s), 4)
        r["n_timed"] = len(s)
    return r


def main() -> None:
    t0 = time.time()
    bootstrap()
    import cv2
    cv2.setNumThreads(4)

    rep = {"host": {"python": sys.version.split()[0], "platform": platform.platform(),
                    "cpu_count": os.cpu_count()},
           "nvidia_smi": None, "torch": {}, "bare_matmul": None,
           "device_py_verdict": None, "yolo": {}, "speedup": None, "imgsz": IMGSZ}

    try:
        rep["nvidia_smi"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,compute_cap,memory.total,driver_version",
             "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:                                          # noqa: BLE001
        rep["nvidia_smi"] = f"{type(e).__name__}: {e}"
    print(f"nvidia-smi: {rep['nvidia_smi']}", flush=True)

    # ---- 1. what is this card, really
    import torch
    t = {"version": torch.__version__, "cuda_build": getattr(torch.version, "cuda", None),
         "cudnn": None, "is_available": None, "device_count": 0,
         "device_name": None, "capability": None, "arch_list": None}
    try:
        t["cudnn"] = torch.backends.cudnn.version()
        t["arch_list"] = torch.cuda.get_arch_list()     # the cubins this build actually contains
        t["is_available"] = bool(torch.cuda.is_available())
        if t["is_available"]:
            t["device_count"] = torch.cuda.device_count()
            t["device_name"] = torch.cuda.get_device_name(0)
            t["capability"] = list(torch.cuda.get_device_capability(0))
    except Exception as e:                                          # noqa: BLE001
        t["error"] = f"{type(e).__name__}: {e}"
    rep["torch"] = t
    print(f"torch {t['version']} cuda_build={t['cuda_build']} available={t['is_available']} "
          f"name={t['device_name']} cap={t['capability']}\n  arch_list={t['arch_list']}", flush=True)

    # ---- 2. bare matmul, launched and synchronised
    rep["bare_matmul"] = bare_matmul() if t["is_available"] else {
        "launched": None, "synced": None, "exception": "cuda not available", "value": None}
    print(f"bare matmul: {rep['bare_matmul']}", flush=True)

    # ---- 3. the gate
    rep["device_py_verdict"] = diagnose()
    print(f"pick_device() -> {rep['device_py_verdict']['device']} "
          f"[{rep['device_py_verdict']['reason']}] {rep['device_py_verdict']['detail']}", flush=True)

    # ---- 4. YOLO11n @1280 GPU vs CPU on identical real frames
    root = find_root()
    vid = pick_video(root) if root else None
    if vid is None:
        rep["yolo"] = {"error": "no video found"}
    else:
        cap = cv2.VideoCapture(str(vid))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n // 3))            # mid-video, not the slate
        frames = []
        while len(frames) < N_FRAMES:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
        cap.release()
        rep["video"] = {"file": vid.name, "n_frames_total": n, "n_frames_used": len(frames),
                        "shape": list(frames[0].shape) if frames else None}
        print(f"video {vid.name} {rep['video']['shape']} n={len(frames)}", flush=True)

        # GPU first, then CPU: if the GPU pass poisons the process (a sticky CUDA error can), the
        # CPU number is still wanted, so it is measured in a fresh subprocess-free but independent
        # YOLO instance afterwards and its own try/except.
        if rep["device_py_verdict"]["device"] == "cuda:0":
            rep["yolo"]["gpu"] = yolo_pass(frames, "cuda:0")
        else:
            rep["yolo"]["gpu"] = {"skipped": True,
                                  "why": rep["device_py_verdict"]["reason"]}
        # Attempted regardless, to record what WOULD have happened -- if the gate says cpu but a
        # forced GPU run works, the gate is too conservative and that must show up in the report.
        if rep["device_py_verdict"]["device"] != "cuda:0" and t["is_available"]:
            rep["yolo"]["gpu_forced_anyway"] = yolo_pass(frames[:3], "cuda:0")
        rep["yolo"]["cpu"] = yolo_pass(frames, "cpu")

        for k, v in rep["yolo"].items():
            if isinstance(v, dict) and "median_s" in v:
                print(f"  {k}: median {v['median_s']}s/frame  mean {v['mean_s']}  "
                      f"warmup {v['warmup_first_frame_s']}s  n={v['n_timed']}  "
                      f"boxes={v['n_boxes']}", flush=True)
            else:
                print(f"  {k}: {v}", flush=True)

        g, c = rep["yolo"].get("gpu", {}), rep["yolo"].get("cpu", {})
        if "median_s" in g and "median_s" in c and g["median_s"] > 0:
            rep["speedup"] = {"cpu_median_s": c["median_s"], "gpu_median_s": g["median_s"],
                              "ratio_cpu_over_gpu": round(c["median_s"] / g["median_s"], 2),
                              # same frames, same weights -> box counts must agree or the speedup
                              # is being bought with a different answer
                              "same_box_counts": g["n_boxes"] == c["n_boxes"],
                              "gpu_boxes": g["n_boxes"], "cpu_boxes": c["n_boxes"]}
        else:
            rep["speedup"] = {"measured": False,
                              "why": g.get("error") or g.get("why") or "no gpu timing"}
        print(f"SPEEDUP: {rep['speedup']}", flush=True)

    # ---- 5. does the gate agree with the independent witness?
    bm = rep["bare_matmul"]
    cap_ok = bool(t["capability"]) and tuple(t["capability"]) >= (7, 0)
    expect = "cuda:0" if (t["is_available"] and cap_ok and bm.get("synced") is True) else "cpu"
    yolo_gpu_worked = rep["yolo"].get("gpu", {}).get("error") is None and \
        "median_s" in rep["yolo"].get("gpu", {})
    rep["gate_check"] = {
        "expected_from_independent_facts": expect,
        "device_py_returned": rep["device_py_verdict"]["device"],
        "agrees": expect == rep["device_py_verdict"]["device"],
        # the outcome that actually matters: the gate said cuda AND real inference then worked
        "yolo_gpu_worked": yolo_gpu_worked,
        "gate_was_right_end_to_end": (rep["device_py_verdict"]["device"] == "cuda:0")
                                     == yolo_gpu_worked}
    print(f"gate_check: {rep['gate_check']}", flush=True)

    rep["elapsed_s"] = round(time.time() - t0, 1)
    out = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
    (out / "gpu_probe.json").write_text(json.dumps(rep, indent=1))
    print(f"\nwrote {out}/gpu_probe.json -- done in {rep['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
