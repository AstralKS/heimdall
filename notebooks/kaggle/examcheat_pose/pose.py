"""Phase 3.3: body/hand pose on seated exam students -- can Phase 4 get lean/hand features?

Two pose models on the SAME frames, both whole-frame multi-person, no cropping:
  RTMO-s (rtmlib, ONNX, one-stage)  -- the plan's choice
  yolo11n-pose @1280 (ultralytics)  -- the low-risk fallback, already on the image
Cropping was measured WORSE locally (V5 wrist conf 0.813 per-crop@320 vs 0.900 whole-frame@1280
in the >200 px bucket) as well as 2.6x slower, so it is not in this kernel at all.

Person boxes come from plain YOLO11n @1280 class 0 -- the Phase 1.1 configuration, kept so pose
instances are stratified against the SAME box heights that phase measured (median 185 px). SAHI is
not used: measured 0.5% FEWER persons at 4.2x the compute.

The number that decides Phase 3.5's feature vector is per-keypoint confidence BY PERSON HEIGHT.
Back-row students are <120 px tall and their hands are behind desks; an aggregate would hide
exactly that. Wrists additionally get an honest-guess check: two independent models are asked for
the same wrist and their disagreement is measured. A confident wrist that two models put in
different places is a guess, and no amount of confidence makes it a feature.

Outputs: pose_*.jpg (skeletons, both models side by side), phase3_pose.json
"""
import json, os, subprocess, sys, time
from pathlib import Path

# Kaggle hands out a T4 (sm_75) or a P100 (sm_60) nondeterministically and its preinstalled torch
# is built sm_70+, so on a P100 every CUDA launch dies with cudaErrorNoKernelImageForDevice while
# torch.cuda.is_available() still returns True. Two runs already died this way.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import cv2
import numpy as np

cv2.setNumThreads(4)
VID_EXT = {".mov", ".mp4"}
# Keyed on PHASE/FILENAME, never on filename alone. Phases reuse filenames, and the bare-filename
# version of this set was measured to discard a healthy video: V3/DSC_0163.MOV decodes 342/342
# frames at 59.94 fps (26.3 MB), while only V5/DSC_0163.MOV is dead (isOpened() false, 0 frames).
CORRUPT = {"V5/DSC_0163.MOV"}
PHASES = ("V3", "V4", "V5")
PERSON = 0
FRACS = (0.2, 0.35, 0.5, 0.65, 0.8)       # 5 frames/video; ~4.7 s/frame CPU for both models
VIDS_PER_PHASE = 6

# COCO-17. Only these four are reported: wrists are what the hand features need, shoulders/nose
# are what the lean and turn features need, elbows sit between and show where degradation starts.
NAMED = {"nose": [0], "shoulder": [5, 6], "elbow": [7, 8], "wrist": [9, 10]}
SKEL = [(0, 5), (0, 6), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12),
        (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
BUCKETS = ("<120", "120-200", ">200")
KP_CONF = 0.5                              # below this a keypoint is not a usable feature input
RTMO_URL = ("https://download.openmmlab.com/mmpose/v1/projects/rtmo/onnx_sdk/"
            "rtmo-s_8xb32-600e_body7-640x640-dac2bf74_20231211.zip")


def bootstrap() -> None:
    for mod, pkg in (("ultralytics", "ultralytics"), ("onnxruntime", "onnxruntime"),
                     ("rtmlib", "rtmlib")):
        try:
            __import__(mod)
        except ImportError:
            print(f"installing {pkg} ...", flush=True)
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)


def find_root() -> Path | None:
    """The mount nests (…/datasets/<owner>/<slug>/V3/V3/…), so rglob for a V3 holding videos.

    /kaggle/working, not /kaggle/input, is the "am I on Kaggle" test: on Windows a bare
    "/kaggle/..." path is drive-relative, and ultralytics happily CREATED D:\\kaggle\\input while
    resolving a weights path, which then made this function sys.exit during a local run.
    """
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


def vids_of(root: Path, ph: str) -> list[Path]:
    """All videos for a phase, deduped by filename (the nesting yields each file twice)."""
    seen, out = set(), []
    for p in sorted((root / ph).rglob("*")):
        if p.suffix.lower() in VID_EXT and not is_corrupt(p) and p.name not in seen:
            seen.add(p.name)
            out.append(p)
    return out


def frame_at(p: Path, frac: float):
    cap = cv2.VideoCapture(str(p))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * frac))
    ok, fr = cap.read()
    cap.release()
    return fr if ok else None


def sharpness(img) -> float:
    """V3 is soft-focus as a phase (Laplacian median 32.6 vs V4 151.3 / V5 100.9), so every row
    carries its own number and V3 is never averaged into the others silently."""
    return round(float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()), 1)


def bucket_of(h: float) -> str:
    return "<120" if h < 120 else ("120-200" if h < 200 else ">200")


# ---------------------------------------------------------------- models
def load_rtmo():
    """RTMO at its default score_thr=0.7 returned 5 instances on a 13-student V5 frame; at 0.3 it
    returned 14. The default silently deletes the back rows, which are the whole question here."""
    from rtmlib import RTMO
    m = RTMO(RTMO_URL, model_input_size=(640, 640), score_thr=0.3,
             backend="onnxruntime", device="cpu")
    print("RTMO-s loaded (onnxruntime, cpu)", flush=True)
    return m


def load_yolo(name: str):
    from ultralytics import YOLO
    stem = name.split(".")[0]
    # Existence-checked first, then the bare name as a last resort so it auto-downloads. YOLO()
    # silently accepts a non-existent path and resolves the basename, which made the log lie
    # about which file was used.
    cands = [c for c in (f"/kaggle/input/{stem}/{name}", name) if Path(c).exists()] + [name]
    for c in cands:
        try:
            m = YOLO(c)
            print(f"loaded {c}", flush=True)
            return m
        except Exception as e:                                     # noqa: BLE001
            print(f"  {c} -> {type(e).__name__}: {e}", flush=True)
    sys.exit(f"no {name} weights available")


def persons(det, img) -> np.ndarray:
    r = det.predict(img, imgsz=1280, classes=[PERSON], conf=0.25, device="cpu", verbose=False)[0]
    b = r.boxes
    return np.zeros((0, 4), np.float32) if b is None or len(b) == 0 else b.xyxy.cpu().numpy()


def yolo_pose(pm, img):
    r = pm.predict(img, imgsz=1280, conf=0.25, device="cpu", verbose=False)[0]
    if r.keypoints is None or len(r.keypoints.data) == 0:
        return np.zeros((0, 17, 2), np.float32), np.zeros((0, 17), np.float32)
    d = r.keypoints.data.cpu().numpy()
    return d[:, :, :2], d[:, :, 2]


def assign(boxes: np.ndarray, kpts: np.ndarray, scores: np.ndarray) -> list[int]:
    """One pose instance per person box, or -1. Matched by how many confident keypoints fall
    inside the box (not by IoU) because RTMO returns no boxes of its own."""
    out = []
    for x1, y1, x2, y2 in boxes:
        best, bi = 0.0, -1
        for i in range(len(kpts)):
            ok = scores[i] > KP_CONF
            if not ok.any():
                continue
            k = kpts[i][ok]
            inside = ((k[:, 0] >= x1) & (k[:, 0] <= x2) & (k[:, 1] >= y1) & (k[:, 1] <= y2)).mean()
            if inside > best:
                best, bi = inside, i
        out.append(bi if best >= 0.5 else -1)                     # majority of body in this box
    return out


def draw(img, boxes, kpts, scores, idx, tag: str):
    v = img.copy()
    for bi, (x1, y1, x2, y2) in enumerate(boxes.astype(int)):
        cv2.rectangle(v, (x1, y1), (x2, y2), (0, 255, 255), 1)
        i = idx[bi]
        if i < 0:
            cv2.putText(v, "NO POSE", (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 0, 255), 1, cv2.LINE_AA)
            continue
        k, s = kpts[i], scores[i]
        for a, b in SKEL:
            if s[a] > KP_CONF and s[b] > KP_CONF:
                cv2.line(v, tuple(k[a].astype(int)), tuple(k[b].astype(int)), (0, 255, 0), 2)
        for j in range(17):
            if s[j] > KP_CONF:
                # wrists magenta: they are the keypoint the hand features depend on, so a human
                # looking at this jpg must be able to check them without counting joints.
                c = (255, 0, 255) if j in (9, 10) else (255, 200, 0)
                cv2.circle(v, tuple(k[j].astype(int)), 3, c, -1)
    cv2.rectangle(v, (0, 0), (900, 44), (0, 0, 0), -1)
    cv2.putText(v, tag, (8, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)
    return v


def main() -> None:
    t0 = time.time()
    bootstrap()
    root = find_root()
    local = root is None
    OUT = Path("/kaggle/working") if not local else Path(__file__).resolve().parents[3] / "results/pose_local"
    OUT.mkdir(parents=True, exist_ok=True)

    if local:
        # LOCAL SMOKE TEST ONLY: one archived native frame through the same code path, to prove
        # the weights download and the keypoints land on students. This box is measured ~12x
        # slower than Kaggle CPU (0.297 vs 3.77 s/frame in Phase 1.1), so every real number --
        # the per-bucket table, wrist availability, latency -- is produced by the kernel, not here.
        jobs = [("V5", Path(__file__).resolve().parents[3]
                 / "results/images/17_native_V5_front_overhead.jpg", 0.0)]
        print(f"LOCAL smoke test: {jobs[0][1].name}", flush=True)
    else:
        print(f"root={root}", flush=True)
        jobs = []
        for ph in PHASES:
            v = vids_of(root, ph)
            print(f"  {ph}: {len(v)} videos", flush=True)
            step = max(1, len(v) // VIDS_PER_PHASE)
            for p in v[::step][:VIDS_PER_PHASE]:
                jobs += [(ph, p, f) for f in FRACS]

    det = load_yolo("yolo11n.pt")
    ypose = load_yolo("yolo11n-pose.pt")
    try:
        rtmo = load_rtmo()
    except Exception as e:                                        # noqa: BLE001
        # Not fatal: yolo11n-pose alone still answers the wrist question, only the two-model
        # disagreement check is lost. Better a partial report than a dead 15-minute run.
        print(f"RTMO UNAVAILABLE ({type(e).__name__}: {e}) -- yolo11n-pose only", flush=True)
        rtmo = None

    MODELS = ["rtmo"] if rtmo else []
    MODELS.append("yolo11n_pose")
    rows: list[dict] = []
    lat: dict[str, list[float]] = {"detect": [], **{m: [] for m in MODELS}}
    saved: dict[str, int] = {}

    for k, (ph, p, frac) in enumerate(jobs):
        fr = cv2.imread(str(p)) if local else frame_at(p, frac)
        if fr is None:
            continue
        t = time.time(); boxes = persons(det, fr); lat["detect"].append(time.time() - t)
        hs = boxes[:, 3] - boxes[:, 1] if len(boxes) else np.zeros(0)
        sharp = sharpness(fr)

        res = {}
        for m in MODELS:
            t = time.time()
            kp, sc = rtmo(fr) if m == "rtmo" else yolo_pose(ypose, fr)
            lat[m].append(time.time() - t)
            kp = np.asarray(kp, np.float32).reshape(-1, 17, 2)
            sc = np.asarray(sc, np.float32).reshape(-1, 17)
            res[m] = (kp, sc, assign(boxes, kp, sc), len(kp))

        for bi in range(len(boxes)):
            x1, y1, x2, y2 = boxes[bi]
            h = float(hs[bi])
            row = {"phase": ph, "file": p.name, "frac": frac, "sharp": sharp,
                   "box_h": round(h, 1), "bucket": bucket_of(h)}
            for m in MODELS:
                kp, sc, idx, _ = res[m]
                i = idx[bi]
                row[f"{m}_found"] = i >= 0
                if i < 0:
                    continue
                for nm, ii in NAMED.items():
                    row[f"{m}_{nm}"] = round(float(np.mean([sc[i][j] for j in ii])), 4)
                # Wrist height inside the person box: 0 = top of head, 1 = bottom of the box.
                # For a seated student the box bottom IS the occluding desk edge, so wrists
                # pressed against 1.0 (or pushed past it) are wrists the detector cannot see.
                for side, j in (("l", 9), ("r", 10)):
                    if sc[i][j] > KP_CONF and h > 0:
                        row[f"{m}_wrist_{side}_yrel"] = round(float((kp[i][j][1] - y1) / h), 3)
                        row[f"{m}_wrist_{side}_inside"] = bool(x1 <= kp[i][j][0] <= x2)
            # Two models, one wrist. Distance normalised by box height so it is comparable
            # across rows; >0.15 means they disagree by more than a shoulder width.
            if len(MODELS) == 2:
                (ka, sa, ia, _), (kb, sb, ib, _) = res[MODELS[0]], res[MODELS[1]]
                if ia[bi] >= 0 and ib[bi] >= 0 and h > 0:
                    for side, j in (("l", 9), ("r", 10)):
                        if sa[ia[bi]][j] > KP_CONF and sb[ib[bi]][j] > KP_CONF:
                            row[f"wrist_{side}_disagree"] = round(
                                float(np.linalg.norm(ka[ia[bi]][j] - kb[ib[bi]][j]) / h), 3)
            rows.append(row)

        # Evidence quota is per phase, not global: a global counter fills up on V3 and V5 -- the
        # sharp phase the skeletons must be checked on -- never gets a jpg.
        if saved.get(ph, 0) < 3 and (local or frac == 0.5):
            tiles = [draw(fr, boxes, *res[m][:3], f"{ph}/{Path(p).stem} {m} n_inst={res[m][3]}")
                     for m in MODELS]
            cv2.imwrite(str(OUT / f"pose_{ph}_{Path(p).stem}_{int(frac*100):03d}.jpg"),
                        np.vstack(tiles) if len(tiles) > 1 else tiles[0],
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
            saved[ph] = saved.get(ph, 0) + 1
        print(f"  [{k+1}/{len(jobs)}] {ph}/{Path(p).name} @{frac}: persons={len(boxes)} "
              + " ".join(f"{m}={res[m][3]}" for m in MODELS) + f" sharp={sharp}", flush=True)

    # ---------------- report -------------------------------------------------
    # Keyed (phase, file, frac), never (file, frac): V3/V4/V5 share 107 filenames because each
    # camera numbered its own Nikon output from scratch, so a phase-blind key merges distinct
    # frames from different rooms into one. Measured on the run that produced reports/k_pose/
    # phase3_pose.json: 90 frames were really sampled and it reported n_frames 80. Same class of
    # bug as the corrupt-file gate that was keyed on the bare filename and threw away a healthy
    # V3/DSC_0163.MOV because only V5/DSC_0163.MOV is dead.
    rep: dict = {"n_frames": len({(r["phase"], r["file"], r["frac"]) for r in rows}),
                 "n_persons": len(rows),
                 "models": MODELS, "kp_conf_threshold": KP_CONF, "local_mode": local,
                 # First frame per stage is dropped: it carries lazy graph build / thread-pool
                 # warmup (measured 19.4 s vs a 2 s steady state locally) and is not a per-frame
                 # cost. The event-day figure is an RTX 3050 anyway; this is the CPU reference.
                 "latency_s": {m: {"median": round(float(np.median(v[1:] or v)), 3),
                                   "p95": round(float(np.percentile(v[1:] or v, 95)), 3),
                                   "n": len(v[1:] or v), "warmup_first_frame": round(v[0], 3)}
                               for m, v in lat.items() if v}}

    def block(sel: list[dict]) -> dict:
        o = {}
        for b in BUCKETS:
            s = [r for r in sel if r["bucket"] == b]
            if not s:
                continue
            e = {"n_persons": len(s)}
            for m in MODELS:
                f = [r for r in s if r.get(f"{m}_found")]
                e[m] = {"found_pct": round(100 * len(f) / len(s), 1),
                        **{nm: round(float(np.mean([r[f"{m}_{nm}"] for r in f])), 3)
                           if f else None for nm in NAMED},
                        # the fraction of FOUND persons whose wrist is still unusable
                        "wrist_below_conf_pct": round(
                            100 * float(np.mean([r[f"{m}_wrist"] < KP_CONF for r in f])), 1)
                        if f else None,
                        "wrist_at_or_past_box_bottom_pct": round(100 * float(np.mean(
                            [max([r.get(f"{m}_wrist_{s2}_yrel", 0) for s2 in "lr"]) >= 0.95
                             for r in f])), 1) if f else None}
            dis = [r[f"wrist_{s2}_disagree"] for r in s for s2 in "lr"
                   if f"wrist_{s2}_disagree" in r]
            e["wrist_model_disagreement"] = {
                "n": len(dis), "median_boxh": round(float(np.median(dis)), 3),
                "p90_boxh": round(float(np.percentile(dis, 90)), 3),
                "over_0.15_boxh_pct": round(100 * float(np.mean(np.array(dis) > 0.15)), 1)} \
                if dis else None
            o[b] = e
        return o

    rep["by_bucket"] = block(rows)
    rep["by_phase"] = {ph: block([r for r in rows if r["phase"] == ph])
                       for ph in sorted({r["phase"] for r in rows})}
    rep["per_person"] = rows

    print(f"\nlatency s: {rep['latency_s']}", flush=True)
    for name, blk in [("ALL", rep["by_bucket"])] + list(rep["by_phase"].items()):
        print(f"\n[{name}]", flush=True)
        for b, e in blk.items():
            for m in MODELS:
                d = e[m]
                print(f"  {b:8s} n={e['n_persons']:4d} {m:12s} found={d['found_pct']:5.1f}% "
                      f"nose={d['nose']} sh={d['shoulder']} el={d['elbow']} wr={d['wrist']} "
                      f"| wr<{KP_CONF}:{d['wrist_below_conf_pct']}% "
                      f"wr@box-bottom:{d['wrist_at_or_past_box_bottom_pct']}%", flush=True)
            if e["wrist_model_disagreement"]:
                w = e["wrist_model_disagreement"]
                print(f"  {b:8s} wrist disagreement median={w['median_boxh']} boxh "
                      f"p90={w['p90_boxh']} >0.15:{w['over_0.15_boxh_pct']}%", flush=True)

    (OUT / "phase3_pose.json").write_text(json.dumps(rep, indent=1))
    print(f"\nwrote {OUT}/phase3_pose.json -- done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
