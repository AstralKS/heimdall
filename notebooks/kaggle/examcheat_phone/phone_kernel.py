# GENERATED -- edit runner.py and rerun build_kernel.py; do not hand-edit.
# Sources: pipeline/phones.py + runner.py, imports hoisted to the top.
# Kaggle uploads one code file per script kernel, so the pipeline package cannot be imported.


import os

# Kaggle hands out a T4 (sm_75) or a P100 (sm_60) nondeterministically and its preinstalled torch
# is built sm_70+, so on a P100 every CUDA launch dies with cudaErrorNoKernelImageForDevice while
# torch.cuda.is_available() still returns True. Two runs already died this way.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import cv2
import json, os, subprocess, sys, time, urllib.request
import numpy as np
import time
from pathlib import Path

# ==============================================================================================
# ---- pipeline/phones.py ----
# ==============================================================================================
"""Phone cue for front-CCTV exam footage: candidate generation + per-student scoring.

Why this is not "YOLO with classes=[67]": measured on this footage, pretrained COCO `cell phone`
finds ~40-50% of the phones a human counts (3 boxed vs 6-7 visible in one V4 frame). Phones here
are 30-60 px, dark-on-dark against black clothing and dark desks, and half-wrapped in a hand.

Three families of candidate generator, so they can be COMPARED on one hand-labelled set instead
of argued about:

  plain - one forward pass on the whole frame. The measured baseline.
  tiled - SAHI slices. Slice size and the `imgsz` each slice is fed at are SEPARATE knobs, and
          the second is the real lever: a 320 px slice fed at 640 upscales a 40 px phone to
          80 px, which is the size range COCO's own cell-phone examples occupy. Tiling stays in
          play here (and only here) because it was measured to *add* phone detections, while
          being worthless for persons (11.33/frame @1.242 s vs plain 11.39 @0.297 s).
  crop  - one forward pass per DETECTED STUDENT, on that student's region resized so its long
          side is `side` px. Same upscaling idea as tiled, but the tiles are the ~11 places a
          phone can be instead of a 45-tile grid, and the same call site accepts a phone-specific
          detector or a whole-crop classifier unchanged. Motivated by a measured asymmetry: at
          3x crop resolution 4 of the 4 nearest V4 students visibly had a phone, against 6.3%
          phones-per-person from the full-frame detector.

Scoring is deliberately PER STUDENT, not per box. The downstream feature (plan 3.4 / 4.1) is
"does student X have a phone in this window", so a box-IoU number would measure something the
pipeline never consumes -- and hand-labelling 30-60 px boxes to IoU 0.5 is not a reliable
ground truth anyway, while "is there a phone in this student's crop" is.
"""


PERSON, COCO_PHONE = 0, 67
# l, t, r, b as fractions of the person box w/h. Down 0.30 because the desk sits BETWEEN the
# student and the lens on this viewpoint, so a phone lying next to the answer sheet is below the
# person box, not inside it. Up only 0.05: the row behind is above, and stealing its pixels would
# let one phone score two students.
REGION_PAD = (0.10, 0.05, 0.10, 0.30)


def expand(box, w: int, h: int, pad=REGION_PAD) -> list[int]:
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    return [max(0, int(x1 - pad[0] * bw)), max(0, int(y1 - pad[1] * bh)),
            min(w, int(x2 + pad[2] * bw)), min(h, int(y2 + pad[3] * bh))]


def person_regions(model, frame, imgsz: int = 1280, conf: float = 0.25,
                   device: str = "cpu") -> list[dict]:
    """Detected students, top-to-bottom, each with the region a phone of theirs could live in.

    Order is (y1, x1) so an index printed on a label sheet means the same student as the same
    index printed on the frame overlay -- the two are read side by side by a human.
    """
    r = model.predict(frame, imgsz=imgsz, classes=[PERSON], conf=conf, device=device,
                      verbose=False)[0]
    b = r.boxes
    bx = (b.xyxy.cpu().numpy() if b is not None and b.xyxy is not None
          else np.zeros((0, 4), np.float32))
    h, w = frame.shape[:2]
    out = []
    for xy in sorted(bx.tolist(), key=lambda q: (q[1], q[0])):
        out.append({"i": len(out), "person": [int(v) for v in xy], "region": expand(xy, w, h),
                    "person_w": int(xy[2] - xy[0]), "person_h": int(xy[3] - xy[1])})
    return out


def crops_of(frame, regions: list[dict], side: int) -> tuple[list, list[dict]]:
    """Region crops resized so max(w, h) == side, plus the mapping back to frame coords."""
    imgs, meta = [], []
    for rg in regions:
        x1, y1, x2, y2 = rg["region"]
        c = frame[y1:y2, x1:x2]
        if c.size == 0:
            continue
        s = side / max(c.shape[0], c.shape[1])
        interp = cv2.INTER_LANCZOS4 if s > 1 else cv2.INTER_AREA
        imgs.append(cv2.resize(c, (max(1, round(c.shape[1] * s)), max(1, round(c.shape[0] * s))),
                               interpolation=interp))
        meta.append({"i": rg["i"], "x0": x1, "y0": y1, "s": s})
    return imgs, meta


def _boxes(res, keep: set | None) -> np.ndarray:
    """(N, 5) xyxy+conf from one ultralytics result, optionally filtered to class ids."""
    b = res.boxes
    if b is None or b.xyxy is None or len(b) == 0:
        return np.zeros((0, 5), np.float32)
    xy, cf = b.xyxy.cpu().numpy(), b.conf.cpu().numpy()
    if keep is not None:
        m = np.isin(b.cls.cpu().numpy().astype(int), list(keep))
        xy, cf = xy[m], cf[m]
    return np.hstack([xy, cf[:, None]]).astype(np.float32)


def _kw(cls) -> dict:
    """`classes=` must reach predict(), not just post-filter: ultralytics applies the class
    filter INSIDE nms, before max_det truncates at 300. At the low dump confidence a busy
    1920x1080 exam frame yields hundreds of low-score chair/person boxes, which would evict the
    phone boxes we came for."""
    return {"classes": list(cls)} if cls else {}


def run_plain(model, frame, imgsz: int, conf: float, cls, device="cpu"):
    t = time.time()
    r = model.predict(frame, imgsz=imgsz, conf=conf, device=device, verbose=False, **_kw(cls))[0]
    return _boxes(r, set(cls) if cls else None), time.time() - t


def run_tiled(sahi_model, frame, slice_px: int, ovl: float, keep):
    from sahi.predict import get_sliced_prediction
    t = time.time()
    sr = get_sliced_prediction(frame[:, :, ::-1], sahi_model, slice_height=slice_px,
                               slice_width=slice_px, overlap_height_ratio=ovl,
                               overlap_width_ratio=ovl, verbose=0)
    d = [(*o.bbox.to_xyxy(), o.score.value) for o in sr.object_prediction_list
         if keep is None or o.category.id in keep]
    return np.array(d, np.float32).reshape(-1, 5), time.time() - t


def run_crop_det(model, frame, regions, side: int, conf: float, cls, device="cpu"):
    """Detect inside each student's upscaled region; boxes come back in FRAME coordinates."""
    imgs, meta = crops_of(frame, regions, side)
    if not imgs:
        return np.zeros((0, 5), np.float32), 0.0
    t = time.time()
    res = model.predict(imgs, imgsz=side, conf=conf, device=device, verbose=False, **_kw(cls))
    dt = time.time() - t
    keep = set(cls) if cls else None
    out = []
    for r, m in zip(res, meta):
        d = _boxes(r, keep)
        if len(d):
            d[:, :4] /= m["s"]
            d[:, [0, 2]] += m["x0"]
            d[:, [1, 3]] += m["y0"]
            out.append(d)
    return (np.vstack(out) if out else np.zeros((0, 5), np.float32)), dt


def run_crop_cls(model, frame, regions, side: int, pos_name: str = "phone", device="cpu"):
    """Whole-crop attribute classifier -> one probability per student, no box.

    This is the option-(c) formulation without the wrist dependency: the crop is the student's
    own region rather than a wrist neighbourhood, so it needs no pose input from the other work
    stream. If it works, narrowing the crop to wrists is a later refinement; if it does not, the
    wrist version inherits the same domain gap.
    """
    imgs, meta = crops_of(frame, regions, side)
    scores = {}
    if not imgs:
        return scores, 0.0
    t = time.time()
    res = model.predict(imgs, imgsz=side, device=device, verbose=False)
    dt = time.time() - t
    for r, m in zip(res, meta):
        names = r.names if isinstance(r.names, dict) else dict(enumerate(r.names))
        idx = next((k for k, v in names.items() if str(v).lower() == pos_name), None)
        p = r.probs.data.cpu().numpy() if r.probs is not None else None
        scores[m["i"]] = float(p[idx]) if p is not None and idx is not None else 0.0
    return scores, dt


def per_student(dets: np.ndarray, regions: list[dict]) -> dict[int, float]:
    """Max candidate confidence whose CENTRE falls in each student's region; 0 if none.

    Centre containment, not IoU: the question is which student a phone belongs to, and a 40 px
    box's centre answers that far more robustly than its extent.
    """
    out = {rg["i"]: 0.0 for rg in regions}
    if not len(dets):
        return out
    cx, cy = (dets[:, 0] + dets[:, 2]) / 2, (dets[:, 1] + dets[:, 3]) / 2
    for rg in regions:
        x1, y1, x2, y2 = rg["region"]
        m = (cx >= x1) & (cx <= x2) & (cy >= y1) & (cy <= y2)
        if m.any():
            out[rg["i"]] = float(dets[m, 4].max())
    return out


def pr_sweep(scores: list[float], labels: list[int], thrs) -> list[dict]:
    s, y = np.asarray(scores, float), np.asarray(labels, int)
    rows = []
    for t in thrs:
        p = s >= t
        tp, fp, fn = int((p & (y == 1)).sum()), int((p & (y == 0)).sum()), int((~p & (y == 1)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        rows.append({"thr": round(float(t), 3), "tp": tp, "fp": fp, "fn": fn,
                     "precision": round(prec, 3), "recall": round(rec, 3),
                     "f1": round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0})
    return rows


def average_precision(scores: list[float], labels: list[int]) -> float:
    """AP over the per-student ranking -- threshold-free summary of one configuration."""
    s, y = np.asarray(scores, float), np.asarray(labels, int)
    if y.sum() == 0:
        return float("nan")
    o = np.argsort(-s)
    y = y[o]
    tp = np.cumsum(y)
    prec = tp / np.arange(1, len(y) + 1)
    return round(float((prec * y).sum() / y.sum()), 4)
# ==============================================================================================
# ---- notebooks/kaggle/examcheat_phone/runner.py ----
# ==============================================================================================
"""Phase 3.4 ON KAGGLE, run 1: generate phone candidates from 10 configurations + the material
to hand-label them. No metric is computed here on purpose.

The measured starting point is that pretrained COCO `cell phone` (id 67) finds ~40-50% of the
phones a human counts on this footage. "Fix it" has three candidate meanings and this kernel
runs all three against each other on the same frames:

  (a) a phone-SPECIFIC detector -- two verified-reachable HF checkpoints (see WEIGHTS: byte sizes
      HEAD-checked before this was written), both YOLO-nano scale, trained on close-up phone
      photos. Their domain gap is the whole question, and it interacts with (b).
  (b) COCO + tiling with the tile size and the per-tile imgsz TUNED, at a low confidence. Tiling
      is only kept for this path because it was measured to add phone detections while being
      worthless for persons.
  (c) an attribute classifier over a whole student crop -- a driver-phone-use binary classifier.
      This is option (c) WITHOUT the wrist dependency: the crop is the student's own region, so
      it needs nothing from the body-pose work stream. If it fails here, a wrist-crop version
      inherits the same domain gap; if it works, narrowing to wrists is a later refinement.

Cutting across all three is the lever that the earlier measurement actually implies: RESOLUTION.
The 40-50% figure comes from full-frame inference where a phone is 30-60 px, while the hand count
that contradicted it was made on 3x-upscaled crops. So every family is run at more than one
effective magnification, and per-student crops (~11 per frame) are used as the tiles instead of a
45-tile grid.

Ground truth cannot be produced here -- a 40 px dark phone has to be judged by eye, upscaled. So
this kernel also writes `sheet_*.jpg`: every detected student's region, magnified 1.5-6x and
indexed, 6 per sheet. Those come back, get looked at, and the per-student binary labels they
yield are joined to the dumped candidates offline. Every candidate is dumped at conf >= 0.04 with
its score, so any threshold can be swept afterwards without re-running.

V3 is excluded: measured soft-focus as a phase (Laplacian variance median 32.6 vs V4 151.3,
V5 100.9), so it cannot be used to benchmark 40 px objects. V4 (a staged phone session, 55% of
frames) supplies the positives, V5 (10.5%) the negatives and the small-student stress case.

Outputs: frame_*.jpg (clean, for offline evidence overlays), idx_*.jpg (indexed regions),
sheet_*.jpg (labelling material), ovl_*.jpg (per-config overlays on the published frame),
phone_probe.json (every candidate box + latency + regions).
"""

# Kaggle hands out a T4 (sm_75) or a P100 (sm_60) nondeterministically and its preinstalled torch
# is built sm_70+, so on a P100 every CUDA launch dies with cudaErrorNoKernelImageForDevice while
# torch.cuda.is_available() still returns True. Two runs already died this way. Hide the device.
os.environ["CUDA_VISIBLE_DEVICES"] = ""



cv2.setNumThreads(4)
OUT = Path("/kaggle/working")
VID_EXT = {".mov", ".mp4"}
# Keyed on PHASE/FILENAME, never on filename alone: phases reuse filenames, and the bare-filename
# version of this set was measured to discard a healthy video -- V3/DSC_0163.MOV decodes 342/342
# frames at 59.94 fps (26.3 MB) while only V5/DSC_0163.MOV is dead (isOpened() false, 0 frames,
# 42.5 MB). Local copy, not an import from pipeline.track: build_kernel.py only inlines
# pipeline/phones.py, so a `from pipeline.track import ...` would be stripped into a NameError.
CORRUPT = {"V5/DSC_0163.MOV"}
PHASES = ("V4", "V5")                      # V3 omitted: soft-focus, see module docstring
N_PER = {"V4": 8, "V5": 4}
FRAC = 0.5
FORCE = ("V4", "DSC_0085.MOV", 0.7)        # the published frame: 3 boxed vs 6-7 visible by eye
CONF = 0.04                                # dump floor; the operating point is swept offline
BUDGET_S = 24 * 60                         # stop taking new frames past this, still write output

# HEAD-checked 2026-08-21 against huggingface.co; the byte size is re-verified at download time,
# because a silently truncated or HTML error-page "checkpoint" would only surface as a garbage
# metric. name -> (repo, path_in_repo, exact bytes)
WEIGHTS = {
    "phone_v8n_indusv.pt": ("IndUSV/yolov8n-mobile-phone", "yolov8n-mobile-phone.pt", 6234666),
    "phone_shadi.pt": ("ShadiMid/Phone_Detection", "best.pt", 6236643),
    "phonecls_risef.pt": ("RISEF/yolov11s-driver-phone", "weights/best.pt", 11025083),
}
# (name, family, spec). eff = the magnification a 40 px phone experiences, for reading the table.
CFGS = [
    ("plain_n1280", "plain", {"w": "yolo11n.pt", "imgsz": 1280, "cls": [COCO_PHONE]}),
    ("plain_n1920", "plain", {"w": "yolo11n.pt", "imgsz": 1920, "cls": [COCO_PHONE]}),
    ("plain_x1920", "plain", {"w": "yolo11x.pt", "imgsz": 1920, "cls": [COCO_PHONE]}),
    ("tile_n640", "tiled", {"w": "yolo11n.pt", "slice": 640, "ovl": 0.2, "isz": None,
                            "cls": [COCO_PHONE]}),          # reproduces the measured baseline
    ("tile_n320x2", "tiled", {"w": "yolo11n.pt", "slice": 320, "ovl": 0.3, "isz": 640,
                              "cls": [COCO_PHONE]}),        # 2x upscale per tile
    ("crop_n640", "crop", {"w": "yolo11n.pt", "side": 640, "cls": [COCO_PHONE]}),
    ("crop_n1280", "crop", {"w": "yolo11n.pt", "side": 1280, "cls": [COCO_PHONE]}),
    ("crop_x640", "crop", {"w": "yolo11x.pt", "side": 640, "cls": [COCO_PHONE]}),
    ("crop_ph8n", "crop", {"w": "phone_v8n_indusv.pt", "side": 640, "cls": None}),
    ("crop_phsh", "crop", {"w": "phone_shadi.pt", "side": 640, "cls": None}),
    ("cls_driver", "cls", {"w": "phonecls_risef.pt", "side": 224}),
]
_M: dict = {}


def bootstrap() -> None:
    for mod, pkg in (("ultralytics", "ultralytics"), ("sahi", "sahi")):
        try:
            __import__(mod)
        except ImportError:
            print(f"installing {pkg} ...", flush=True)
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)


def fetch(name: str) -> str | None:
    """Download a verified checkpoint, or return None and let the caller record the miss."""
    repo, sub, want = WEIGHTS[name]
    dst = Path("/tmp") / name
    if not dst.exists():
        try:
            urllib.request.urlretrieve(f"https://huggingface.co/{repo}/resolve/main/{sub}", dst)
        except Exception as e:                                             # noqa: BLE001
            print(f"  {name}: download FAILED {type(e).__name__}: {e}", flush=True)
            return None
    got = dst.stat().st_size
    if got != want:
        print(f"  {name}: size {got} != verified {want} -- refusing", flush=True)
        return None
    print(f"  {name}: {got} bytes ok ({repo})", flush=True)
    return str(dst)


def model(w: str):
    from ultralytics import YOLO
    if w not in _M:
        _M[w] = YOLO(w)
    return _M[w]


def sahi_model(w: str, isz):
    from sahi import AutoDetectionModel
    k = f"sahi::{w}::{isz}"
    if k not in _M:
        m = AutoDetectionModel.from_pretrained(model_type="ultralytics", model_path=w,
                                               confidence_threshold=CONF, device="cpu",
                                               image_size=isz)
        try:                        # see pipeline/phones._kw: keep class filtering inside nms
            m.model.overrides["classes"] = [COCO_PHONE]
        except Exception:                                                  # noqa: BLE001
            pass
        _M[k] = m
    return _M[k]


def find_root() -> Path:
    """The mount is NOT /kaggle/input/<slug>: it nests as .../<owner>/<slug>/V3/V3/..."""
    for p in Path("/kaggle/input").rglob("V3"):
        if p.is_dir() and any(q.suffix.lower() in VID_EXT for q in p.rglob("*")):
            return p.parent
    sys.exit("could not locate dataset root")


def is_corrupt(path) -> bool:
    """True if `path` is a known-unopenable file. Matches on filename plus phase appearing anywhere
    in the path, because the Kaggle mount nests (.../<slug>/V5/V5/DSC_0163.MOV) and the Modal volume
    does not (/data/examcheat/V5/DSC_0163.MOV)."""
    p = Path(path)
    parts = {q.upper() for q in p.parts}
    return any(p.name == name and ph in parts
               for ph, name in (k.split("/", 1) for k in CORRUPT))


def vids_of(root: Path, ph: str) -> list[Path]:
    """Deduped by filename -- the nesting yields each file twice."""
    seen, out = set(), []
    for p in sorted((root / ph).rglob("*")):
        if p.suffix.lower() in VID_EXT and not is_corrupt(p) and p.name not in seen:
            seen.add(p.name)
            out.append(p)
    return out


def read_frame(p: Path, frac: float):
    cap = cv2.VideoCapture(str(p))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * frac))
    ok, fr = cap.read()
    cap.release()
    return fr if ok else None


def picks(per_phase: dict) -> list[tuple[str, Path, float]]:
    out = []
    for ph in PHASES:
        v = per_phase[ph]
        n = min(N_PER[ph], len(v))
        for i in dict.fromkeys(round(k * (len(v) - 1) / max(1, n - 1)) for k in range(n)):
            out.append((ph, v[i], FRAC))
    hit = [p for p in per_phase.get(FORCE[0], []) if p.name == FORCE[1]]
    if hit:
        out = [(FORCE[0], hit[0], FORCE[2])] + [q for q in out if q[1].name != FORCE[1]]
    return out


def sheets(frame, regions, key: str, cols=3, per=6, tw=480, th=640) -> list[str]:
    """Magnified, indexed student regions -- the only way a 40 px phone can be judged by eye."""
    tiles = []
    for rg in regions:
        x1, y1, x2, y2 = rg["region"]
        c = frame[y1:y2, x1:x2]
        if c.size == 0:
            continue
        s = min(tw / c.shape[1], th / c.shape[0])
        v = cv2.resize(c, (max(1, round(c.shape[1] * s)), max(1, round(c.shape[0] * s))),
                       interpolation=cv2.INTER_LANCZOS4 if s > 1 else cv2.INTER_AREA)
        v = np.pad(v, ((0, th - v.shape[0]), (0, tw - v.shape[1]), (0, 0)))
        bar = np.zeros((34, tw, 3), np.uint8)
        cv2.putText(bar, f"#{rg['i']}  {rg['person_w']}x{rg['person_h']}px  x{s:.1f}", (6, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(np.vstack([bar, v]))
    names = []
    for k in range(0, len(tiles), per):
        ch = tiles[k:k + per]
        rows = []
        for j in range(0, len(ch), cols):
            r = ch[j:j + cols] + [np.zeros_like(ch[0])] * max(0, cols - len(ch[j:j + cols]))
            rows.append(np.hstack(r))
        f = f"sheet_{key}_{k // per}.jpg"
        cv2.imwrite(str(OUT / f), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 93])
        names.append(f)
    return names


def draw(frame, dets, regions, tag: str):
    v = frame.copy()
    for rg in regions:
        x1, y1, x2, y2 = rg["region"]
        cv2.rectangle(v, (x1, y1), (x2, y2), (110, 110, 110), 1)
        cv2.putText(v, str(rg["i"]), (x1 + 3, y1 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (210, 210, 210), 2, cv2.LINE_AA)
    for x1, y1, x2, y2, c in dets:
        cv2.rectangle(v, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 2)
        cv2.putText(v, f"{c:.2f}", (int(x1), int(y1) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 255, 255), 1, cv2.LINE_AA)
    cv2.rectangle(v, (0, 0), (900, 44), (0, 0, 0), -1)
    cv2.putText(v, f"{tag}  n={len(dets)}", (8, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (0, 255, 255), 2, cv2.LINE_AA)
    return v


def run_cfg(name: str, fam: str, spec: dict, frame, regions):
    if fam == "plain":
        return run_plain(model(spec["w"]), frame, spec["imgsz"], CONF, spec["cls"])
    if fam == "tiled":
        return run_tiled(sahi_model(spec["w"], spec["isz"]), frame, spec["slice"], spec["ovl"],
                         set(spec["cls"]) if spec["cls"] else None)
    if fam == "crop":
        return run_crop_det(model(spec["w"]), frame, regions, spec["side"], CONF, spec["cls"])
    sc, dt = run_crop_cls(model(spec["w"]), frame, regions, spec["side"])
    return sc, dt


def main() -> None:
    t0 = time.time()
    bootstrap()
    print("[weights] verifying reachable phone checkpoints", flush=True)
    resolved = {n: fetch(n) for n in WEIGHTS}
    cfgs = [(n, f, s) for n, f, s in CFGS
            if s["w"] not in WEIGHTS or resolved.get(s["w"])]
    for n, f, s in cfgs:
        if s["w"] in WEIGHTS:
            s["w"] = resolved[s["w"]]
    dropped = [n for n, _, _ in CFGS if n not in {c[0] for c in cfgs}]
    if dropped:
        print(f"  dropped configs (weights unreachable): {dropped}", flush=True)

    root = find_root()
    per_phase = {ph: vids_of(root, ph) for ph in PHASES}
    print(f"root={root} " + " ".join(f"{k}:{len(v)}" for k, v in per_phase.items()), flush=True)
    sel = picks(per_phase)
    print(f"[frames] {len(sel)} frames, {len(cfgs)} configs, conf>={CONF}", flush=True)

    rep = {"config": {"conf_dump": CONF, "phases": PHASES, "n_per_phase": N_PER, "frac": FRAC,
                      "region_pad_ltrb": [0.10, 0.05, 0.10, 0.30], "root": str(root),
                      "cfgs": [{"name": n, "family": f, **{k: str(v) for k, v in s.items()}}
                               for n, f, s in cfgs]},
           "frames": [], "weights": {n: bool(v) for n, v in resolved.items()}, "latency": {}}
    lat: dict = {n: [] for n, _, _ in cfgs}
    ndet: dict = {n: [] for n, _, _ in cfgs}

    for fi, (ph, p, frac) in enumerate(sel):
        if time.time() - t0 > BUDGET_S:
            print(f"  budget {BUDGET_S}s reached at frame {fi} -- stopping", flush=True)
            break
        fr = read_frame(p, frac)
        if fr is None:
            print(f"  {ph}/{p.name}: unreadable", flush=True)
            continue
        key = f"{ph}_{p.stem}_{int(frac * 10)}"
        t = time.time()
        regions = person_regions(model("yolo11n.pt"), fr)
        t_person = time.time() - t
        cv2.imwrite(str(OUT / f"frame_{key}.jpg"), fr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(OUT / f"idx_{key}.jpg"),
                    draw(fr, np.zeros((0, 5)), regions, f"{key} REGIONS"),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        rec = {"phase": ph, "file": p.name, "frac": frac, "key": key,
               "sharpness": round(float(cv2.Laplacian(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY),
                                                      cv2.CV_64F).var()), 1),
               "n_persons": len(regions), "person_latency_s": round(t_person, 3),
               "regions": regions, "sheets": sheets(fr, regions, key), "cand": {}}
        line = []
        for n, f, s in cfgs:
            try:
                d, dt = run_cfg(n, f, s, fr, regions)
            except Exception as e:                                         # noqa: BLE001
                rec["cand"][n] = {"error": f"{type(e).__name__}: {e}"}
                print(f"    {n}: FAILED {rec['cand'][n]['error']}", flush=True)
                continue
            if f == "cls":
                rec["cand"][n] = {"per_student": {str(k): round(v, 4) for k, v in d.items()}}
                k = sum(v >= 0.5 for v in d.values())
            else:
                rec["cand"][n] = {"boxes": [[int(a), int(b), int(c), int(e), round(float(g), 3)]
                                            for a, b, c, e, g in d]}
                k = len(d)
            lat[n].append(dt)
            ndet[n].append(k)
            line.append(f"{n}={k}")
            if fi == 0 and f != "cls":                 # per-config evidence on the known frame
                cv2.imwrite(str(OUT / f"ovl_{key}_{n}.jpg"), draw(fr, d, regions, f"{key} {n}"),
                            [cv2.IMWRITE_JPEG_QUALITY, 90])
        rep["frames"].append(rec)
        print(f"  [{fi}] {key} persons={len(regions)} sharp={rec['sharpness']} "
              f"{' '.join(line)}  {time.time() - t:.0f}s", flush=True)

    rep["latency"] = {n: {"median_s": round(float(np.median(v)), 3),
                          "p95_s": round(float(np.percentile(v, 95)), 3),
                          "raw_per_frame_mean": round(float(np.mean(ndet[n])), 2)}
                      for n, v in lat.items() if v}
    rep["elapsed_s"] = round(time.time() - t0, 1)
    # ultralytics auto-downloads yolo11n/yolo11x into the cwd, which IS the output directory --
    # 115 MB of checkpoints would otherwise dominate the artefact download.
    for f in OUT.glob("*.pt"):
        f.unlink()
    (OUT / "phone_probe.json").write_text(json.dumps(rep, indent=1, default=str))
    print("\n[latency / raw candidates per frame at conf>=%.2f]" % CONF, flush=True)
    for n, v in rep["latency"].items():
        print(f"  {n:14s} {v['median_s']:7.3f}s  cand/frame={v['raw_per_frame_mean']}", flush=True)
    print(f"\n{len(rep['frames'])} frames, {sum(f['n_persons'] for f in rep['frames'])} students "
          f"to label, done in {rep['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
