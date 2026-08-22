"""Phase 3.1 ON KAGGLE: head yaw/pitch/roll per student, stratified by head pixel size.

Head yaw is the primary cheating cue in Stream 2 (looking at a neighbour's paper), and the
camera is front-mounted and elevated, so faces point roughly toward the lens -- already
confirmed by eye on native 1920x1080 frames. What is NOT known is whether a head-pose model
survives the head sizes this viewpoint produces: a locally measured V5 frame gave heads from
42 px (back row) to 139 px (front row) across 13 students. A single aggregate accuracy number
would average the front row's easy 139 px heads over the back row's 42 px heads and hide the
one failure mode that matters, so EVERY number here is bucketed <40 / 40-70 / >70 px.

Model: 6DRepNet (SixDRepNet, RepVGG-B1g2 deploy, 39.3 M params), 300W-LP-trained checkpoint.
Verified locally before this kernel was written: `pip install --no-deps sixdrepnet` (0.1.6)
imports on py3.13 + torch 2.13, and the checkpoint mirror
huggingface.co/osanseviero/6DRepNet_300W_LP_AFLW2000/model.pth is 157,315,191 bytes -- byte-
identical in size to the author's own cloud.ovgu.de copy, which is also still live (HTTP 200)
and kept here as a fallback. `load_state_dict` accepted it strict=True, so the checkpoint is
the reparameterised (deploy=True) form the class builds.

6DRepNet has NO confidence output and NO abstain path: it returns three angles for any 3x224x224
tensor, including garbage. On random noise it happily returned yaw ~51-61 deg locally. So
"coverage" here can only mean "the crop was usable", and a wrong angle on a 40 px head is
silent. That is why this kernel adds a label-free reliability probe: each crop is also run
mirrored, and a correct model must satisfy yaw(flip) = -yaw. |yaw + yaw_flip| is then a real
per-head error estimate that needs no ground truth, and it is reported per size bucket.

Outputs: hp_*.jpg (annotated frames), heads_*.jpg (3x crop strips), phase3_headpose.json
"""
import json, os, subprocess, sys, time
from pathlib import Path

# Kaggle hands out a T4 (sm_75) or a P100 (sm_60) nondeterministically and its preinstalled
# torch is built sm_70+, so on a P100 every CUDA launch dies with
# cudaErrorNoKernelImageForDevice while torch.cuda.is_available() still returns True. Two runs
# in this project already died that way. Hiding the device is the only airtight fix.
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
PERSON = 0                            # verified COCO id for this project
HF_REPO, HF_FILE = "osanseviero/6DRepNet_300W_LP_AFLW2000", "model.pth"
CKPT_URL = "https://cloud.ovgu.de/s/Q67RnLDy6JKLRWm/download/6DRepNet_300W_LP_AFLW2000.pth"
CKPT_BYTES = 157_315_191              # both sources served exactly this size when verified
MIN_WT_BYTES = 5_000_000              # a healthy yolo11n.pt is 5,613,764 B -- see check_weights

# Head geometry, tuned by eye on results/images/17_native_V5_front_overhead.jpg (13 persons,
# all 13 crops contained a head). Person boxes here run 0.42-1.73 aspect ratio because arms
# spread on the desk widen the box, so sizing off width alone breaks on the wide ones and
# sizing off height alone breaks on the one standing student -- min() of both is what worked.
KH, KW, HEAD_PAD = 0.42, 0.55, 0.25
BUCKETS = ((0, 40), (40, 70), (70, 10**9))
N_VIDS, FRACS = 4, (0.25, 0.5, 0.75)  # 4 videos x 3 frames x 3 phases = 36 frames
TIME_BUDGET_S = 780                   # stop sampling and still write the report, run cap ~15 min
MEAN, STD = np.float32([0.485, 0.456, 0.406]), np.float32([0.229, 0.224, 0.225])


def bootstrap() -> None:
    """--no-deps on purpose: sixdrepnet declares opencv-python/pandas/matplotlib pins that would
    churn the Kaggle image, and it only actually needs torch/torchvision/cv2/numpy/scipy/PIL."""
    for mod, args in (("ultralytics", ["ultralytics"]), ("sixdrepnet", ["--no-deps", "sixdrepnet"])):
        try:
            __import__(mod)
        except ImportError:
            print(f"installing {mod} ...", flush=True)
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args], check=False)


def find_root() -> Path:
    """The dataset does not mount at /kaggle/input/<slug>; it nests (…/<owner>/<slug>/V3/V3/…)."""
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
    """Deduped by filename -- the nested mount yields every file twice."""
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


def sharpness(img) -> float:
    """V3 is soft-focus as a phase (Laplacian variance median 32.6 vs V4 151.3 / V5 100.9), so
    every frame carries its own number and V3 is never averaged in silently."""
    return round(float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()), 1)


def check_weights(c: str) -> str:
    """-> c, or raise. Nothing here used to look at the weights file, and the previous run's
    `reports/k_headpose/yolo11n.pt` came out **0 bytes** while every head-pose number in
    phase3_headpose.json was computed and written anyway. Two ways that stays silent: YOLO()
    accepts a path that does not exist (it falls back to resolving the basename and re-downloading,
    so the log names a file that was never opened -- the same lie pose.py already documents), and a
    truncated/empty .pt does not fail at construction. An empty checkpoint makes the whole report
    meaningless rather than merely worse, so this raises instead of warning."""
    p = Path(c)
    if not p.exists():
        raise FileNotFoundError(f"yolo weights not on disk: {c}")
    n = p.stat().st_size
    if n < MIN_WT_BYTES:
        raise OSError(f"yolo weights truncated: {c} is {n} B, need >= {MIN_WT_BYTES} B "
                      f"(a healthy yolo11n.pt is 5,613,764 B) -- refusing to produce a report")
    return c


def load_yolo():
    """The candidate is checked before YOLO sees it AND `m.ckpt_path` is checked after, because the
    bare-name candidate is an auto-download: the file that has to be plausible only exists once
    construction has run. Both checks sit OUTSIDE the try -- a present-but-empty .pt is not a
    "try the next candidate" condition, it is a stop."""
    from ultralytics import YOLO
    for c in ("/kaggle/input/yolo11n/yolo11n.pt", "yolo11n.pt"):
        if Path(c).exists():
            check_weights(c)
        try:
            m = YOLO(c)
        except Exception as e:                                       # noqa: BLE001
            print(f"  {c} -> {type(e).__name__}: {e}", flush=True)
            continue
        used = str(getattr(m, "ckpt_path", "") or c)                 # what YOLO actually opened
        check_weights(used)
        print(f"loaded weights: {used} ({Path(used).stat().st_size} B)", flush=True)
        return m
    sys.exit("no yolo11n weights available")


def load_headpose(local_ckpt: str = ""):
    """-> (nn.Module in eval mode, euler_fn, provenance dict). HF mirror first: it is the same
    157,315,191 bytes as the author's cloud.ovgu.de copy and far faster/steadier from Kaggle."""
    import torch
    from sixdrepnet import SixDRepNet                    # Detector wrapper; .model is the net
    import sixdrepnet.utils as U

    prov = {"arch": "SixDRepNet RepVGG-B1g2 deploy", "expect_bytes": CKPT_BYTES}
    path = local_ckpt
    if not path:
        try:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(HF_REPO, HF_FILE)
            prov["source"] = f"hf:{HF_REPO}/{HF_FILE}"
        except Exception as e:                                       # noqa: BLE001
            print(f"  HF mirror failed ({type(e).__name__}: {e}) -> ovgu original", flush=True)
            from sixdrepnet.regressor import SixDRepNet as Net       # the nn.Module, not wrapper
            m = Net(backbone_name="RepVGG-B1g2", backbone_file="", deploy=True, pretrained=False)
            m.load_state_dict(torch.hub.load_state_dict_from_url(CKPT_URL, map_location="cpu"))
            prov["source"] = CKPT_URL
            return m.eval(), U.compute_euler_angles_from_rotation_matrices, prov
    else:
        prov["source"] = f"local:{path}"
    prov["bytes"] = os.path.getsize(path)
    prov["bytes_match"] = prov["bytes"] == CKPT_BYTES
    m = SixDRepNet(gpu_id=-1, dict_path=path).model.eval()           # strict load = deploy form
    print(f"  headpose: {prov['source']} {prov['bytes']}B match={prov['bytes_match']}", flush=True)
    return m, U.compute_euler_angles_from_rotation_matrices, prov


def head_box(bx, pad: float = HEAD_PAD):
    """Head crop from the person box, geometry only -- no face detector.

    A face detector was deliberately not used: at the 42 px heads this viewpoint produces in the
    back row it can fail silently, and a missing face would read downstream as "student absent"
    rather than "detector failed". min(KH*h, KW*w) is scale-robust across the 0.42-1.73 aspect
    ratios measured, and pad matches the ~20% box expansion 6DRepNet's own demo feeds its net.
    """
    x1, y1, x2, y2 = bx
    s = min(KH * (y2 - y1), KW * (x2 - x1))
    cx, s2 = (x1 + x2) / 2, s * (1 + 2 * pad)
    return np.array([cx - s2 / 2, y1 - s * pad, cx + s2 / 2, y1 - s * pad + s2]), float(s)


def prep(bgr):
    """cv2 instead of the package's Resize(224)+CenterCrop(224): the crop is already square, so
    the two are equivalent, and this avoids a PIL round-trip per head."""
    x = cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_LINEAR)[:, :, ::-1].astype(np.float32)
    return ((x / 255.0 - MEAN) / STD).transpose(2, 0, 1)


def bucket(s: float) -> str:
    for lo, hi in BUCKETS:
        if lo <= s < hi:
            return f"{lo}-{hi}" if hi < 10**9 else f">{lo}"
    return "?"


def heads_of(frame, boxes, net, euler, batch: int = 16):
    """-> list of per-head dicts. Runs every crop twice, original and mirrored: a correct model
    must give yaw(flip) = -yaw and roll(flip) = -roll, which is the only error estimate available
    without ground truth and the one that exposes small-head failure."""
    import torch
    H, W = frame.shape[:2]
    rows, tens = [], []
    for bx in boxes:
        hb, s = head_box(bx)
        x1, y1, x2, y2 = (int(round(v)) for v in hb)
        c = frame[max(0, y1):min(H, y2), max(0, x1):min(W, x2)]
        r = {"head_px": round(s, 1), "bucket": bucket(s), "head_box": [x1, y1, x2, y2],
             "person_box": [round(float(v), 1) for v in bx]}
        if c.size == 0 or min(c.shape[:2]) < 8:
            # Only real "returned nothing" case: crop fell outside the frame or is degenerate.
            r["null"] = "crop_invalid"
            rows.append(r)
            continue
        r["_i"] = len(tens)
        tens.append(prep(c))
        rows.append(r)
    if not tens:
        return rows
    x = torch.from_numpy(np.stack(tens))
    with torch.no_grad():
        ang = np.concatenate([(euler(net(x[i:i + batch])) * 180 / np.pi).cpu().numpy()
                              for i in range(0, len(x), batch)])
        flp = np.concatenate([(euler(net(torch.flip(x[i:i + batch], dims=[3]))) * 180 / np.pi)
                              .cpu().numpy() for i in range(0, len(x), batch)])
    for r in rows:
        if "_i" not in r:
            continue
        p, y, ro = (float(v) for v in ang[r["_i"]])
        pf, yf, _ = (float(v) for v in flp[r.pop("_i")])
        if any(np.isnan(v) for v in (p, y, ro)):
            r["null"] = "nan"
            continue
        r.update(pitch=round(p, 1), yaw=round(y, 1), roll=round(ro, 1),
                 flip_yaw_err=round(abs(y + yf), 1), flip_pitch_err=round(abs(p - pf), 1))
    return rows


def draw(frame, rows, tag: str):
    """detect.py's style (yellow, black header). The arrow is 6DRepNet's own Z-axis formula, so
    it cannot disagree with the model's sign convention -- it points where the model says the
    nose points, which is exactly what a human needs to eyeball."""
    v = frame.copy()
    for r in rows:
        x1, y1, x2, y2 = r["head_box"]
        ok = "null" not in r
        cv2.rectangle(v, (x1, y1), (x2, y2), (0, 255, 255) if ok else (0, 0, 255), 2)
        if not ok:
            continue
        cx, cy, L = (x1 + x2) // 2, (y1 + y2) // 2, max(18, (x2 - x1) // 2)
        yw, pt = -np.deg2rad(r["yaw"]), np.deg2rad(r["pitch"])
        tip = (int(cx + L * np.sin(yw)), int(cy - L * np.cos(yw) * np.sin(pt)))
        cv2.arrowedLine(v, (cx, cy), tip, (0, 0, 255), 3, tipLength=0.3)
        cv2.putText(v, f"y{r['yaw']:+.0f} p{r['pitch']:+.0f} {r['head_px']:.0f}px",
                    (x1, max(12, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1,
                    cv2.LINE_AA)
    cv2.rectangle(v, (0, 0), (900, 46), (0, 0, 0), -1)
    cv2.putText(v, f"{tag}  heads={sum('null' not in r for r in rows)}/{len(rows)}", (8, 33),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2, cv2.LINE_AA)
    return v


def strip(frame, rows, cell: int = 150):
    """3x head crops with their angles -- the small ones are unreadable in a full frame."""
    tiles = []
    for r in sorted((q for q in rows if "null" not in q), key=lambda q: -q["head_px"]):
        x1, y1, x2, y2 = r["head_box"]
        c = frame[max(0, y1):y2, max(0, x1):x2]
        if c.size == 0:
            continue
        t = np.zeros((cell + 28, cell, 3), np.uint8)
        t[:cell] = cv2.resize(c, (cell, cell), interpolation=cv2.INTER_CUBIC)
        cv2.putText(t, f"y{r['yaw']:+.0f} p{r['pitch']:+.0f}", (4, cell + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(t, f"{r['head_px']:.0f}px fe{r['flip_yaw_err']:.0f}", (4, cell + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
    return np.hstack(tiles) if tiles else None


def stats(rows: list[dict]) -> dict:
    """Every accuracy/coverage figure in this report goes through here, bucketed by head px."""
    ok = [r for r in rows if "null" not in r]
    y = np.array([r["yaw"] for r in ok]) if ok else np.zeros(0)
    fe = np.array([r["flip_yaw_err"] for r in ok]) if ok else np.zeros(0)
    return {
        "n": len(rows), "n_angle": len(ok), "n_null": len(rows) - len(ok),
        "null_pct": round(100 * (len(rows) - len(ok)) / max(1, len(rows)), 1),
        "yaw_median": round(float(np.median(y)), 1) if len(y) else None,
        "yaw_std": round(float(y.std()), 1) if len(y) else None,
        "yaw_p05": round(float(np.percentile(y, 5)), 1) if len(y) else None,
        "yaw_p95": round(float(np.percentile(y, 95)), 1) if len(y) else None,
        "abs_yaw_median": round(float(np.median(np.abs(y))), 1) if len(y) else None,
        "frac_abs_yaw_gt30": round(float((np.abs(y) > 30).mean()), 3) if len(y) else None,
        "pitch_median": round(float(np.median([r["pitch"] for r in ok])), 1) if ok else None,
        "roll_median": round(float(np.median([r["roll"] for r in ok])), 1) if ok else None,
        # Label-free reliability: a working model has flip_yaw_err ~0. Growing with smaller
        # heads = the model is degrading; large and flat = it is guessing.
        "flip_yaw_err_median": round(float(np.median(fe)), 1) if len(fe) else None,
        "flip_yaw_err_p90": round(float(np.percentile(fe, 90)), 1) if len(fe) else None,
        "frac_flip_err_gt15": round(float((fe > 15).mean()), 3) if len(fe) else None,
        "yaw_hist_15deg": np.histogram(y, bins=np.arange(-90, 91, 15))[0].tolist()
        if len(y) else None}


def verdict(s: dict) -> str:
    """Plainly says "not working" instead of letting a degenerate distribution pass as a result."""
    if not s["n_angle"]:
        return "NO DATA"
    if s["yaw_std"] is not None and s["yaw_std"] < 3:
        return f"DEGENERATE: yaw std {s['yaw_std']} deg -- model is pinned, not measuring"
    if s["flip_yaw_err_median"] is not None and s["flip_yaw_err_median"] > 20:
        return (f"UNRELIABLE: mirror test disagrees by {s['flip_yaw_err_median']} deg median "
                f"-- angles are not trustworthy")
    return "plausible"


def main() -> None:
    t0 = time.time()
    bootstrap()
    root = find_root()
    print(f"root={root}", flush=True)
    per_phase = {ph: vids_of(root, ph) for ph in PHASES}
    for ph, v in per_phase.items():
        print(f"  {ph}: {len(v)} videos", flush=True)

    model = load_yolo()
    net, euler, prov = load_headpose()
    rep: dict = {"model": prov, "geometry": {"kh": KH, "kw": KW, "pad": HEAD_PAD},
                 "buckets": [f"{lo}-{hi}" if hi < 10**9 else f">{lo}" for lo, hi in BUCKETS],
                 "frames": [], "note_v3": "V3 is soft-focus as a phase (Laplacian median 32.6 "
                                          "vs V4 151.3 / V5 100.9) -- reported separately, "
                                          "never averaged into a headline number"}
    all_rows: list[dict] = []
    lat_det, lat_hp, stopped = [], [], False

    for ph in PHASES:
        v = per_phase[ph]
        step = max(1, len(v) // N_VIDS)
        for vi, p in enumerate(v[::step][:N_VIDS]):
            for frac in FRACS:
                if time.time() - t0 > TIME_BUDGET_S:
                    stopped = True
                    break
                fr = mid_frame(p, frac)
                if fr is None:
                    continue
                t = time.time()
                bx = model.predict(fr, imgsz=1280, classes=[PERSON], conf=0.25, device="cpu",
                                   verbose=False)[0].boxes.xyxy.cpu().numpy()
                lat_det.append(time.time() - t)
                t = time.time()
                rows = heads_of(fr, bx, net, euler)
                lat_hp.append((time.time() - t) / max(1, len(rows)))
                for r in rows:
                    r.update(phase=ph, file=p.name, frac=frac)
                all_rows += rows
                ok = [r for r in rows if "null" not in r]
                rep["frames"].append(
                    {"phase": ph, "file": p.name, "frac": frac, "n_persons": int(len(bx)),
                     "n_angle": len(ok), "sharpness": sharpness(fr),
                     "head_px": [r["head_px"] for r in rows],
                     "yaw": [r["yaw"] for r in ok]})
                yv = [r["yaw"] for r in ok]
                print(f"  {ph}/{p.name} @{frac}: persons={len(bx):3d} heads={len(ok):3d} "
                      f"yaw med={np.median(yv):+6.1f} range=[{min(yv):+.0f},{max(yv):+.0f}] "
                      f"fliperr={np.median([r['flip_yaw_err'] for r in ok]):4.1f} "
                      f"sharp={rep['frames'][-1]['sharpness']}" if ok else
                      f"  {ph}/{p.name} @{frac}: persons={len(bx)} heads=0", flush=True)
                if vi == 0 and frac == 0.5:                       # evidence, one frame per video
                    cv2.imwrite(str(OUT / f"hp_{ph}_{p.stem}.jpg"),
                                draw(fr, rows, f"{ph}/{p.stem} 6DRepNet"),
                                [cv2.IMWRITE_JPEG_QUALITY, 90])
                    st = strip(fr, rows)
                    if st is not None:
                        cv2.imwrite(str(OUT / f"heads_{ph}_{p.stem}.jpg"), st,
                                    [cv2.IMWRITE_JPEG_QUALITY, 94])
            if stopped:
                break
        if stopped:
            break
    if stopped:
        print(f"\n!! time budget {TIME_BUDGET_S}s hit -- sampling truncated", flush=True)

    rep["truncated"] = stopped
    rep["overall"] = stats(all_rows)
    rep["by_bucket"] = {b: stats([r for r in all_rows if r["bucket"] == b])
                        for b in rep["buckets"]}
    rep["by_phase"] = {ph: stats([r for r in all_rows if r["phase"] == ph]) for ph in PHASES}
    rep["by_phase_bucket"] = {f"{ph}|{b}": stats([r for r in all_rows
                                                  if r["phase"] == ph and r["bucket"] == b])
                              for ph in PHASES for b in rep["buckets"]}
    hp = [r["head_px"] for r in all_rows]
    rep["head_px_hist"] = {
        "n": len(hp), "bins_10px": np.histogram(hp, bins=np.arange(0, 201, 10))[0].tolist(),
        "median": round(float(np.median(hp)), 1) if hp else None,
        "p05": round(float(np.percentile(hp, 5)), 1) if hp else None,
        "p95": round(float(np.percentile(hp, 95)), 1) if hp else None}
    rep["latency_s"] = {"detect_per_frame": round(float(np.median(lat_det)), 3) if lat_det else None,
                        "headpose_per_head": round(float(np.median(lat_hp)), 3) if lat_hp else None}
    rep["verdict"] = {"overall": verdict(rep["overall"]),
                      **{f"bucket {b}": verdict(rep["by_bucket"][b]) for b in rep["buckets"]},
                      **{f"phase {ph}": verdict(rep["by_phase"][ph]) for ph in PHASES}}

    print("\n=== head size buckets (the number that matters) ===", flush=True)
    for b in rep["buckets"]:
        s = rep["by_bucket"][b]
        print(f"  {b:>7} px: n={s['n']:4d} null={s['n_null']:3d} ({s['null_pct']}%)  "
              f"yaw med={s['yaw_median']} std={s['yaw_std']} "
              f"p05/p95={s['yaw_p05']}/{s['yaw_p95']}  |yaw|>30={s['frac_abs_yaw_gt30']}  "
              f"fliperr med={s['flip_yaw_err_median']} p90={s['flip_yaw_err_p90']}  "
              f"-> {verdict(s)}", flush=True)
    print("\n=== per phase (V3 is soft-focus, keep it separate) ===", flush=True)
    for ph in PHASES:
        s = rep["by_phase"][ph]
        print(f"  {ph}: n={s['n']:4d} yaw med={s['yaw_median']} std={s['yaw_std']} "
              f"hist(-90..90/15)={s['yaw_hist_15deg']}  fliperr={s['flip_yaw_err_median']} "
              f"-> {verdict(s)}", flush=True)
    print(f"\nlatency {rep['latency_s']}  heads={rep['head_px_hist']['n']} "
          f"head_px median={rep['head_px_hist']['median']}", flush=True)

    (OUT / "phase3_headpose.json").write_text(json.dumps(rep, indent=1))
    print(f"\ndone in {time.time()-t0:.0f}s -> phase3_headpose.json", flush=True)


def local_check(img_path: str, ckpt: str, out: str) -> None:
    """Minimum local de-risk: the model loads, one frame gives sane-shaped plausible angles, and
    one annotated jpg exists to look at. All statistics live in main(), on Kaggle, where the
    same model runs ~12x faster (Phase 1.1 measured 0.297 s/frame there vs 3.77 s here)."""
    os.environ["YOLO_AUTOINSTALL"] = "false"
    fr = cv2.imread(img_path)
    assert fr is not None, img_path
    bx = load_yolo().predict(fr, imgsz=1280, classes=[PERSON], conf=0.25, device="cpu",
                             verbose=False)[0].boxes.xyxy.cpu().numpy()
    net, euler, prov = load_headpose(ckpt)
    t = time.time()
    rows = heads_of(fr, bx, net, euler)
    print(f"{Path(img_path).name}: persons={len(bx)} heads={sum('null' not in r for r in rows)} "
          f"in {time.time()-t:.1f}s", flush=True)
    for r in sorted(rows, key=lambda q: -q["head_px"]):
        print(f"  {r['head_px']:6.1f}px [{r['bucket']:>5}] "
              + (f"yaw={r['yaw']:+7.1f} pitch={r['pitch']:+7.1f} roll={r['roll']:+7.1f} "
                 f"flip_yaw_err={r['flip_yaw_err']:5.1f}" if "null" not in r
                 else f"NULL {r['null']}") + f"  at x={r['head_box'][0]},y={r['head_box'][1]}")
    print("buckets:", {b: stats([r for r in rows if r["bucket"] == b])["n"]
                       for b in (f"{lo}-{hi}" if hi < 10**9 else f">{lo}" for lo, hi in BUCKETS)})
    print("overall:", json.dumps(stats(rows)), "\nverdict:", verdict(stats(rows)))
    cv2.imwrite(out, draw(fr, rows, f"LOCAL {Path(img_path).stem}"), [cv2.IMWRITE_JPEG_QUALITY, 92])
    st = strip(fr, rows)
    if st is not None:
        cv2.imwrite(out.replace(".jpg", "_strip.jpg"), st, [cv2.IMWRITE_JPEG_QUALITY, 94])
    print("wrote", out)


if __name__ == "__main__":
    if "--local" in sys.argv:
        a = sys.argv[sys.argv.index("--local") + 1:]
        local_check(a[0], a[1], a[2])
    else:
        main()
