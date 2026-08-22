"""Phase 1.1 ON KAGGLE: verify the viewpoint at native resolution, then run the detector.

Four jobs, one kernel, because all four need the 24 GiB dataset that only exists here.

  A. VIEWPOINT PROOF -- full-resolution 1920x1080 frames + 3x-upscaled student crops, written
     out as jpgs. Nothing is asserted about the camera here; the images come back and get
     judged by eye. The contact sheets so far were 320 px cells, which is too small to tell a
     front-mounted camera (faces visible) from a rear-mounted one (backs of heads) -- and that
     distinction is the whole premise of Stream 2.

  B. CAMERA MOTION -- is this a FIXED mount (CCTV-like) or handheld? Phase 2.2 seat-anchoring
     assumes seats stay at fixed pixel coordinates, so this is load-bearing and unmeasured.
     Nikon DSC_#### filenames mean a DSLR, which may well have been hand-held or bumped.
     Measured by phase correlation between the first and last frame of each video.

  C. DETECTION (Phase 1.1) -- pretrained YOLO11n, plain @1280 vs SAHI tiled, on tier-1 frames.
     tier-1 has NO ground truth, so this reports detection COUNTS, box-size distributions and
     latency -- never a recall number. Recall gets hand-checked against the overlays.

  D. PHONE RATE PER PHASE -- a native V4 frame showed ~9 phones in one room, which would make
     V4 a staged phone-cheating session rather than baseline footage. That changes what V4 may
     be used for downstream, so it gets measured across phases instead of eyeballed.

Outputs: native_*.jpg, crop_*.jpg, det_*.jpg, phone_*.jpg (annotated), phase1_detect.json
"""
import json, os, subprocess, sys, time
from pathlib import Path

# Kaggle hands out a T4 (sm_75) or a P100 (sm_60) nondeterministically, and its preinstalled
# torch is built for sm_70+ only. On a P100 every CUDA launch dies with
# cudaErrorNoKernelImageForDevice -- and torch.cuda.is_available() returns True anyway, so it
# lies. Gating on capability was not enough: SAHI's postprocess moved tensors to CUDA on its
# own and died there. Hiding the device is the only airtight fix, and it lets the kernel run on
# the CPU queue instead of burning GPU quota. The latency number that matters is on the
# event-day RTX 3050, not on Kaggle.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import cv2
import numpy as np

cv2.setNumThreads(4)
OUT = Path("/kaggle/working")
VID_EXT = {".mov", ".mp4"}
# Keyed on PHASE/FILENAME, never on filename alone. Phases reuse filenames, and the bare-filename
# version of this set was measured to discard a healthy video: V3/DSC_0163.MOV decodes 342/342
# frames at 59.94 fps (26.3 MB), while only V5/DSC_0163.MOV is dead (isOpened() false, 0 frames).
CORRUPT = {"V5/DSC_0163.MOV"}
PHASES = ("V3", "V4", "V5")
PERSON, PHONE, BOOK = 0, 67, 73           # COCO ids: person, cell phone, book


def bootstrap() -> None:
    """SAHI is not on the Kaggle image; ultralytics usually is. Install quietly, don't die."""
    for mod, pkg in (("ultralytics", "ultralytics"), ("sahi", "sahi")):
        try:
            __import__(mod)
        except ImportError:
            print(f"installing {pkg} ...", flush=True)
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)


def find_root() -> Path:
    root = Path("/kaggle/input")
    for p in root.rglob("V3"):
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


def vids_of(root: Path, ph: str) -> list[Path]:
    """All videos for a phase, deduped by filename (the mount nests V3/V3/)."""
    seen, out = set(), []
    for p in sorted((root / ph).rglob("*")):
        if p.suffix.lower() in VID_EXT and not is_corrupt(p) and p.name not in seen:
            seen.add(p.name)
            out.append(p)
    return out


def mid_frame(p: Path, frac: float = 0.5):
    cap = cv2.VideoCapture(str(p))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * frac))
    ok, fr = cap.read()
    cap.release()
    return fr if ok else None


# ---------------------------------------------------------------- B. camera motion
def drift(p: Path) -> dict:
    """Pixel drift between first and last frame -> fixed mount or not.

    phaseCorrelate on a downscaled grayscale pair gives global translation. A tripod/wall
    mount should read ~0-1 px; hand-held reads tens of px. Also report the mean abs
    difference so a pan that phase-correlation under-reports still shows up as high energy.
    """
    cap = cv2.VideoCapture(str(p))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok1, f1 = cap.read()
    if not ok1 or n < 3:
        cap.release()
        return {"file": p.name, "error": "unreadable"}
    cap.set(cv2.CAP_PROP_POS_FRAMES, n - 2)
    ok2, f2 = cap.read()
    cap.release()
    if not ok2:
        return {"file": p.name, "error": "no last frame"}
    g = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (480, 270),
                    interpolation=cv2.INTER_AREA).astype(np.float32) for f in (f1, f2)]
    (dx, dy), resp = cv2.phaseCorrelate(g[0], g[1])
    sx = 1920 / 480                                     # back to native pixels
    return {"file": p.name, "n_frames": n,
            "drift_px": round(float(np.hypot(dx, dy)) * sx, 2),
            "dx_px": round(float(dx) * sx, 2), "dy_px": round(float(dy) * sx, 2),
            "response": round(float(resp), 4),
            "mean_abs_diff": round(float(np.abs(g[0] - g[1]).mean()), 2)}


# ---------------------------------------------------------------- C. detection
def pick_device() -> str:
    """Always CPU here -- see the CUDA_VISIBLE_DEVICES note at the top of this file."""
    import torch
    print(f"device: cpu (torch {torch.__version__}, cuda hidden on purpose)", flush=True)
    return "cpu"


def load_yolo():
    from ultralytics import YOLO
    cands = [c for c in ("/kaggle/input/yolo11n/yolo11n.pt", "yolo11n.pt")
             if Path(c).exists()] + ["yolo11n.pt"]        # last one triggers auto-download
    for c in cands:
        try:
            m = YOLO(c)
            print(f"loaded weights: {c}", flush=True)
            return m
        except Exception as e:                            # noqa: BLE001
            print(f"  {c} -> {type(e).__name__}: {e}", flush=True)
    sys.exit("no yolo11n weights available")


def boxes_of(res, cls_id: int = PERSON) -> np.ndarray:
    """xyxy boxes of one COCO class from an ultralytics result."""
    b = res.boxes
    if b is None or b.cls is None:
        return np.zeros((0, 4), np.float32)
    keep = (b.cls.cpu().numpy() == cls_id)
    return b.xyxy.cpu().numpy()[keep]


def sharpness(img) -> float:
    """Laplacian variance -- one V3 frame came back visibly soft while V4/V5 were crisp, so
    image quality varies by phase and that directly limits small-object (phone) detection."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return round(float(cv2.Laplacian(g, cv2.CV_64F).var()), 1)


def draw(img, bxs, tag: str):
    v = img.copy()
    for x1, y1, x2, y2 in bxs.astype(int):
        cv2.rectangle(v, (x1, y1), (x2, y2), (0, 255, 255), 2)
    cv2.rectangle(v, (0, 0), (760, 46), (0, 0, 0), -1)
    cv2.putText(v, f"{tag}  n={len(bxs)}", (8, 33), cv2.FONT_HERSHEY_SIMPLEX,
                1.0, (0, 255, 255), 2, cv2.LINE_AA)
    return v


def main() -> None:
    t0 = time.time()
    bootstrap()
    root = find_root()
    print(f"root={root}", flush=True)
    per_phase = {ph: vids_of(root, ph) for ph in PHASES}
    for ph, v in per_phase.items():
        print(f"  {ph}: {len(v)} videos", flush=True)

    rep: dict = {}

    # ---------------- A. native-resolution viewpoint proof ---------------------
    print("\n[A] native-resolution frames", flush=True)
    picks = []
    for ph in PHASES:
        v = per_phase[ph]
        picks += [(ph, v[i]) for i in (len(v) // 6, len(v) // 2, 5 * len(v) // 6) if v]
    rep["native_frames"] = []
    for ph, p in picks:
        fr = mid_frame(p)
        if fr is None:
            continue
        f = OUT / f"native_{ph}_{p.stem}.jpg"
        cv2.imwrite(str(f), fr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        rep["native_frames"].append({"phase": ph, "file": p.name,
                                     "shape": list(fr.shape), "out": f.name})
        print(f"  {f.name}  {fr.shape}", flush=True)

    # ---------------- B. camera motion ---------------------------------------
    print("\n[B] camera drift (fixed mount?)", flush=True)
    sample = [p for ph in PHASES for p in per_phase[ph][:: max(1, len(per_phase[ph]) // 14)][:14]]
    drifts = [drift(p) for p in sample]
    ok = [d for d in drifts if "drift_px" in d]
    dv = np.array([d["drift_px"] for d in ok])
    rep["camera_drift"] = {
        "n": len(ok), "median_px": round(float(np.median(dv)), 2),
        "p95_px": round(float(np.percentile(dv, 95)), 2), "max_px": round(float(dv.max()), 2),
        "n_under_2px": int((dv < 2).sum()), "n_over_10px": int((dv > 10).sum()),
        "detail": drifts}
    print(f"  median={rep['camera_drift']['median_px']}px  p95={rep['camera_drift']['p95_px']}px "
          f"max={rep['camera_drift']['max_px']}px  <2px:{rep['camera_drift']['n_under_2px']}/{len(ok)}",
          flush=True)

    # ---------------- C. detection ------------------------------------------
    print("\n[C] YOLO11n person detection", flush=True)
    model = load_yolo()
    dev = pick_device()

    try:
        from sahi import AutoDetectionModel
        from sahi.predict import get_sliced_prediction
        wp = "/kaggle/input/yolo11n/yolo11n.pt" if \
            Path("/kaggle/input/yolo11n/yolo11n.pt").exists() else "yolo11n.pt"
        sahi_model = AutoDetectionModel.from_pretrained(
            model_type="ultralytics", model_path=wp,
            confidence_threshold=0.25, device=dev)
        have_sahi = True
    except Exception as e:                                # noqa: BLE001
        print(f"  SAHI unavailable ({type(e).__name__}: {e}) -- plain only", flush=True)
        have_sahi = False

    det_frames = []
    for ph in PHASES:
        v = per_phase[ph]
        for i in (len(v) // 6, len(v) // 2, 5 * len(v) // 6):
            for frac in (0.3, 0.7):
                det_frames.append((ph, v[i], frac))

    rows, lat_plain, lat_sahi = [], [], []
    for k, (ph, p, frac) in enumerate(det_frames):
        fr = mid_frame(p, frac)
        if fr is None:
            continue
        t = time.time()
        r = model.predict(fr, imgsz=1280, classes=[PERSON, PHONE, BOOK], conf=0.25,
                          device=dev, verbose=False)[0]
        lat_plain.append(time.time() - t)
        bp = boxes_of(r, PERSON)
        ph_plain = boxes_of(r, PHONE)

        bs = np.zeros((0, 4), np.float32)
        ph_sahi = np.zeros((0, 4), np.float32)
        if have_sahi:
            t = time.time()
            sr = get_sliced_prediction(fr[:, :, ::-1], sahi_model, slice_height=640,
                                       slice_width=640, overlap_height_ratio=0.2,
                                       overlap_width_ratio=0.2, verbose=0)
            lat_sahi.append(time.time() - t)

            def _sahi_cls(cid, _sr=sr):
                return np.array([o.bbox.to_xyxy() for o in _sr.object_prediction_list
                                 if o.category.id == cid], np.float32).reshape(-1, 4)
            bs, ph_sahi = _sahi_cls(PERSON), _sahi_cls(PHONE)

        wh = (bp[:, 2:] - bp[:, :2]) if len(bp) else np.zeros((0, 2))
        rows.append({"phase": ph, "file": p.name, "frac": frac,
                     "n_plain": int(len(bp)), "n_sahi": int(len(bs)),
                     "n_phone_plain": int(len(ph_plain)), "n_phone_sahi": int(len(ph_sahi)),
                     "sharpness": sharpness(fr),
                     "box_w_median": round(float(np.median(wh[:, 0])), 1) if len(wh) else None,
                     "box_h_median": round(float(np.median(wh[:, 1])), 1) if len(wh) else None,
                     "box_h_p05": round(float(np.percentile(wh[:, 1], 5)), 1) if len(wh) else None})
        if k < 8:                                          # overlays for eyeballing
            side = np.vstack([draw(fr, bp, f"{ph}/{p.stem} PLAIN@1280"),
                              draw(fr, bs, f"{ph}/{p.stem} SAHI 640/0.2")]) if have_sahi \
                else draw(fr, bp, f"{ph}/{p.stem} PLAIN@1280")
            cv2.imwrite(str(OUT / f"det_{ph}_{p.stem}_{int(frac*10)}.jpg"), side,
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
        if len(ph_sahi):                                   # phone evidence is the open question
            cv2.imwrite(str(OUT / f"phone_{ph}_{p.stem}_{int(frac*10)}.jpg"),
                        draw(fr, ph_sahi, f"{ph}/{p.stem} PHONE sahi"),
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"  {ph}/{p.name} @{frac}: plain={len(bp):3d} sahi={len(bs):3d} "
              f"phone={len(ph_plain)}/{len(ph_sahi)} sharp={rows[-1]['sharpness']}", flush=True)

    allw = [r["box_w_median"] for r in rows if r["box_w_median"]]
    allh = [r["box_h_median"] for r in rows if r["box_h_median"]]
    rep["detection"] = {
        "n_frames": len(rows), "have_sahi": have_sahi, "device": dev,
        "persons_per_frame_plain": round(float(np.mean([r["n_plain"] for r in rows])), 2),
        "persons_per_frame_sahi": round(float(np.mean([r["n_sahi"] for r in rows])), 2)
        if have_sahi else None,
        "box_w_median_px": round(float(np.median(allw)), 1) if allw else None,
        "box_h_median_px": round(float(np.median(allh)), 1) if allh else None,
        "latency_plain_s": {"median": round(float(np.median(lat_plain)), 3),
                            "p95": round(float(np.percentile(lat_plain, 95)), 3)},
        "latency_sahi_s": {"median": round(float(np.median(lat_sahi)), 3),
                           "p95": round(float(np.percentile(lat_sahi, 95)), 3)}
        if lat_sahi else None,
        "per_frame": rows}
    print(f"\n  persons/frame plain={rep['detection']['persons_per_frame_plain']} "
          f"sahi={rep['detection']['persons_per_frame_sahi']}", flush=True)
    print(f"  box median {rep['detection']['box_w_median_px']}x{rep['detection']['box_h_median_px']} px",
          flush=True)
    print(f"  latency plain={rep['detection']['latency_plain_s']} "
          f"sahi={rep['detection']['latency_sahi_s']}", flush=True)

    # ---------------- D. phone rate per phase --------------------------------
    # One native V4 frame looked like a staged phone-cheating session (~9 phones visible).
    # If that is phase-wide it poisons any use of V4 as "normal" footage for the unsupervised
    # branch, so it has to be a number, not an impression. Widest cheap scan I can afford:
    # one frame from ~20 videos per phase, sliced inference because phones are small.
    print("\n[D] phone rate per phase (SAHI, small objects)", flush=True)
    rep["phone_scan"] = {}
    for ph in PHASES:
        v = per_phase[ph]
        step = max(1, len(v) // 20)
        sel = v[::step][:20]
        n_ph, n_pe, hits, sh, names = [], [], 0, [], []
        for p in sel:
            fr = mid_frame(p, 0.5)
            if fr is None:
                continue
            if have_sahi:
                sp = get_sliced_prediction(fr[:, :, ::-1], sahi_model, slice_height=640,
                                           slice_width=640, overlap_height_ratio=0.2,
                                           overlap_width_ratio=0.2, verbose=0)
                cnt = {c: sum(1 for o in sp.object_prediction_list if o.category.id == c)
                       for c in (PERSON, PHONE)}
            else:
                rr = model.predict(fr, imgsz=1280, classes=[PERSON, PHONE], conf=0.25,
                                   device=dev, verbose=False)[0]
                cnt = {PERSON: len(boxes_of(rr, PERSON)), PHONE: len(boxes_of(rr, PHONE))}
            n_ph.append(cnt[PHONE]); n_pe.append(cnt[PERSON]); sh.append(sharpness(fr))
            names.append(p.name)
            hits += cnt[PHONE] > 0
        rep["phone_scan"][ph] = {
            "n_videos": len(n_ph),
            "phones_per_frame": round(float(np.mean(n_ph)), 2) if n_ph else None,
            "phones_max": int(max(n_ph)) if n_ph else None,
            "frames_with_phone_pct": round(100 * hits / max(1, len(n_ph)), 1),
            "persons_per_frame": round(float(np.mean(n_pe)), 2) if n_pe else None,
            "phones_per_person": round(float(sum(n_ph) / max(1, sum(n_pe))), 3),
            "sharpness_median": round(float(np.median(sh)), 1) if sh else None,
            "per_video": [{"file": f, "phone": a, "person": b}
                          for f, a, b in zip(names, n_ph, n_pe)]}
        s = rep["phone_scan"][ph]
        print(f"  {ph}: {s['phones_per_frame']} phones/frame  max={s['phones_max']}  "
              f"{s['frames_with_phone_pct']}% of frames  {s['phones_per_person']} per person  "
              f"sharp={s['sharpness_median']}", flush=True)

    # ---------------- A2. zoomed student crops (face visible? head px?) -------
    print("\n[A2] 3x student crops from detector boxes", flush=True)
    made = 0
    for ph in PHASES:
        v = per_phase[ph]
        fr = mid_frame(v[len(v) // 2])
        if fr is None:
            continue
        bx = boxes_of(model.predict(fr, imgsz=1280, classes=[0], conf=0.25, device=dev,
                                    verbose=False)[0])
        if not len(bx):
            continue
        order = np.argsort(-(bx[:, 3] - bx[:, 1]))[:4]      # biggest 4 = nearest students
        tiles = []
        for j in order:
            x1, y1, x2, y2 = bx[j].astype(int)
            pad = 10
            c = fr[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
            if c.size == 0:
                continue
            c = cv2.resize(c, (c.shape[1] * 3, c.shape[0] * 3), interpolation=cv2.INTER_CUBIC)
            cv2.putText(c, f"{x2-x1}x{y2-y1}px", (6, 26), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 255), 2, cv2.LINE_AA)
            tiles.append(c)
        if tiles:
            H = max(t.shape[0] for t in tiles)
            tiles = [np.pad(t, ((0, H - t.shape[0]), (0, 0), (0, 0))) for t in tiles]
            cv2.imwrite(str(OUT / f"crop_{ph}.jpg"), np.hstack(tiles),
                        [cv2.IMWRITE_JPEG_QUALITY, 94])
            made += 1
    print(f"  wrote {made} crop sheets", flush=True)

    (OUT / "phase1_detect.json").write_text(json.dumps(rep, indent=1))
    print(f"\ndone in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
