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
import time

import cv2
import numpy as np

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
