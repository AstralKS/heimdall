"""Phase 2.3 -- per-`Student_ID`, per-timestamp crop extraction.

Crops are the INPUT to Phase 3: 3.1 (6DRepNet head orientation) and 3.2 (Gaze-LLE) consume HEADS,
3.3 (rtmlib pose) consumes BODIES. So this module emits either, from the same single decode pass,
and crops are ALWAYS square: both nets take square input, and a stretched crop changes the very
aspect/yaw the features are supposed to measure.

COORDINATE CONVENTION -- the one bug that would silently ruin every crop:
  Pixels only exist in the ORIGINAL frame. `seats.py` clusters on `det["xyxy"]`, which `track.py`
  produced in REFERENCE (stabilised) coords via `stabilize.to_ref`: ``ref = raw - off``. Cropping
  with `xyxy` displaces every crop by that frame's drift -- `stabilize.py` measured p95 42.8 px and
  max 138.2 px over 42 tier-1 videos against a 105-292 px seat pitch, so at the tail a crop lands on
  the NEIGHBOUR and Phase 3 attributes its features to the wrong human.
  This module crops with **`det["xyxy_raw"]`** when present, else reconstructs ``raw = ref + off``
  from `offsets` -- the same inversion `overlay.py` does when it draws. The self-test asserts the two
  paths agree to 0 px, and measures how crop purity decays as the offset is deliberately misapplied.

ONE DECODE PASS. Tier-1 videos are 1920x1080@59.94 in a 24 GiB corpus, so re-opening per crop is not
an option: frames are walked once with `grab()` and only frames carrying sampled detections are
`retrieve()`d -- the trick track.py uses for its stride. The self-test counts `cv2.VideoCapture`
constructions and asserts 1.

CLIPPING IS RECORDED, NEVER HIDDEN. A student at the frame edge yields a truncated body; the missing
region is zero-filled and `clip_frac` says how much was lost, so downstream can tell "this pose is
partial" from "this student is bent double" -- the measured A1 failure mode.
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

# Verbatim from notebooks/kaggle/examcheat_headpose/headpose.py, tuned by eye there on
# results/images/17_native_V5_front_overhead.jpg (13 persons, all 13 crops contained a head).
# min() of both terms because person boxes run 0.42-1.73 aspect there, so width alone breaks the
# wide ones and height alone the standing student. NOT re-tuned here: 3.1's numbers assume these.
HEAD_KH, HEAD_KW, HEAD_PAD = 0.42, 0.55, 0.25
BODY_MARGIN = 0.15                  # body context; head mode adds none (HEAD_PAD is its pad)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def head_box(xyxy) -> tuple[list[float], float]:
    """Head sub-box of a person box: geometry, no face detector -- a detector fails silently on the
    ~42 px back-row heads and "no face" then reads as "student absent". Returns (box, head_px) so
    3.1 can stratify by head size."""
    x1, y1, x2, y2 = xyxy
    s = min(HEAD_KH * (y2 - y1), HEAD_KW * (x2 - x1))
    cx, s2 = (x1 + x2) / 2.0, s * (1 + 2 * HEAD_PAD)
    return [cx - s2 / 2, y1 - s * HEAD_PAD, cx + s2 / 2, y1 - s * HEAD_PAD + s2], float(s)


def raw_box(det: dict, off=(0.0, 0.0)) -> list[float]:
    """This frame's own pixel coords: `xyxy_raw` verbatim, else ref+off. See the module docstring."""
    if "xyxy_raw" in det:
        return [float(v) for v in det["xyxy_raw"]]
    x1, y1, x2, y2 = det["xyxy"]
    return [x1 + off[0], y1 + off[1], x2 + off[0], y2 + off[1]]


def extract_one(frame: np.ndarray, box, mode: str = "body", margin: float | None = None,
                out_px: int | None = None) -> dict:
    """One square crop from one already-decoded frame. `box` is in RAW frame coords."""
    H, W = frame.shape[:2]
    head_px = None
    if mode == "head":
        box, head_px = head_box(box)
    m = (BODY_MARGIN if mode == "body" else 0.0) if margin is None else float(margin)
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * (1 + 2 * m) / 2          # square: see module docstring
    wx1, wy1, wx2, wy2 = cx - side, cy - side, cx + side, cy + side
    gx1, gy1 = int(np.floor(max(wx1, 0))), int(np.floor(max(wy1, 0)))
    gx2, gy2 = int(np.ceil(min(wx2, W))), int(np.ceil(min(wy2, H)))
    got = max(gx2 - gx1, 0) * max(gy2 - gy1, 0)
    clip = float(max(0.0, 1.0 - got / max((wx2 - wx1) * (wy2 - wy1), 1e-9)))
    sides = [n for n, c in (("l", wx1 < 0), ("t", wy1 < 0), ("r", wx2 > W), ("b", wy2 > H)) if c]

    ww = max(wx2 - wx1, 1.0)
    s = 1.0 if out_px is None else out_px / ww
    cw = ch = max(1, round(ww * s))
    img = np.zeros((ch, cw, 3), frame.dtype)
    if got > 0:
        sub = frame[gy1:gy2, gx1:gx2]
        sw, sh = max(1, min(cw, round(sub.shape[1] * s))), max(1, min(ch, round(sub.shape[0] * s)))
        r = sub if (sw, sh) == sub.shape[1::-1] else cv2.resize(
            sub, (sw, sh), interpolation=cv2.INTER_AREA if s <= 1 else cv2.INTER_LANCZOS4)
        # paste offset = where the surviving pixels sat inside the REQUESTED box, so a truncated
        # student stays geometrically registered instead of appearing to have moved
        ox = max(0, min(cw - sw, round((gx1 - wx1) * s)))
        oy = max(0, min(ch - sh, round((gy1 - wy1) * s)))
        img[oy:oy + sh, ox:ox + sw] = r
    return {"img": img, "mode": mode, "margin": m, "crop_wh": [cw, ch],
            "box_want": [round(v, 2) for v in (wx1, wy1, wx2, wy2)],
            "box_used": [gx1, gy1, gx2, gy2], "clip_frac": round(clip, 4),
            "clipped_sides": "".join(sides),
            "head_px": None if head_px is None else round(head_px, 1)}


def crop_key(phase: str, video: str, f: int, sid: int, mode: str) -> str:
    """Sortable and collision-free. The PHASE is mandatory: `DSC_0032.MOV` exists in ALL THREE of
    V3/V4/V5 (verified in reports/examcheat_inventory.json -- 107 names are shared across the three
    phases), so a phase-less key silently overwrites one video with another. That exact bug already
    caused a frame-count undercount elsewhere in this project."""
    return f"{phase or 'NA'}__{Path(str(video)).stem}__f{int(f):06d}__sid{int(sid):03d}__{mode}"


def extract_crops(video_path, dets: list[dict], phase: str = "", offsets: dict | None = None,
                  mode: str = "body", margin: float | None = None, out_px: int | None = None,
                  sample_hz: float | None = None, out_dir=None,
                  keep_images: bool = True) -> dict:
    """All per-`Student_ID` crops for one video in ONE decode pass.

    `dets` must already carry `sid` (seats.assign_student_ids); sid < 0 is dropped. `sample_hz` thins
    the timestamp grid: headpose.py/pose.py run their models at seconds per frame, so a crop at every
    tracked frame is not what any Phase 3 consumer wants.
    """
    name = Path(str(video_path)).name
    offs = {int(k): (float(v[0]), float(v[1])) for k, v in (offsets or {}).items()}
    by_f: dict[int, list[dict]] = {}
    for d in dets:
        if int(d.get("sid", -1)) >= 0:
            by_f.setdefault(int(d["f"]), []).append(d)

    cap = cv2.VideoCapture(str(video_path))              # the ONLY open in this function
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    keys, nxt = [], -1e9
    for f in sorted(by_f):                               # first det frame at or after each tick
        if not sample_hz or f / fps >= nxt:
            keys.append(f)
            nxt = f / fps + 1.0 / float(sample_hz or 1)
    kset, last = set(keys), (keys[-1] if keys else -1)
    outp = Path(out_dir) if out_dir else None
    if outp:
        outp.mkdir(parents=True, exist_ok=True)

    crops, f, n_dec, t0 = [], -1, 0, time.perf_counter()
    while cap.grab():                        # grab-without-retrieve: skipped frames are never
        f += 1                               # decoded, and decode is the whole cost
        if f > last:
            break
        if f not in kset:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break
        n_dec += 1
        off = offs.get(f, (0.0, 0.0))
        for d in sorted(by_f[f], key=lambda q: int(q["sid"])):
            rb = raw_box(d, off)
            c = extract_one(frame, rb, mode, margin, out_px)
            k = crop_key(phase, name, f, int(d["sid"]), mode)
            c.update({"key": k, "video": name, "phase": phase, "sid": int(d["sid"]), "f": int(f),
                      "t_s": round(f / fps, 3), "tid": int(d.get("tid", -1)),
                      "conf": round(float(d.get("conf", 1.0)), 4), "off": [off[0], off[1]],
                      "src_box_raw": [round(v, 2) for v in rb]})
            if outp is not None:
                c["path"] = str(outp / f"{k}.jpg")
                cv2.imwrite(c["path"], c["img"], [cv2.IMWRITE_JPEG_QUALITY, 92])
            if not keep_images:
                c.pop("img")
            crops.append(c)
    cap.release()
    dt = time.perf_counter() - t0
    cf = np.array([c["clip_frac"] for c in crops]) if crops else np.zeros(1)
    return {"crops": crops, "video": name, "phase": phase, "mode": mode, "fps": fps,
            "size": [W, H], "n_crops": len(crops), "n_frames_decoded": n_dec,
            "n_frames_with_dets": len(by_f), "n_sids": len({c["sid"] for c in crops}),
            "sec_per_frame": round(dt / max(n_dec, 1), 4), "elapsed_s": round(dt, 3),
            "clip_frac_max": round(float(cf.max()), 4),
            "frac_crops_clipped": round(float((cf > 0.01).mean()), 4),
            "out_dir": str(outp) if outp else None}


def _t(im, s, xy, sc=0.48, col=(0, 255, 255)):
    cv2.putText(im, s, xy, FONT, sc, col, 1, cv2.LINE_AA)


def sample_sheet(crops: list[dict], out_path, n_cols: int = 6, tile: int = 110,
                 title: str = "") -> dict:
    """The plan's verify artefact: one ROW per `Student_ID`, one COLUMN per sampled timestamp.

    This is what proves crops are aligned to IDs; metrics cannot. `seats.id_metrics` only says a box
    sat nearer its own seat than any other -- it would pass unchanged if every crop were cut from the
    wrong pixels. If any row shows two different humans, the seat anchor leaked. Missing (sid, t)
    cells are drawn "--", not skipped: a shifted grid would break the row comparison the sheet exists
    for. Letterboxed, never stretched -- a squashed face mimics a head-pose difference.
    """
    by: dict[int, dict[int, dict]] = {}
    for c in crops:
        by.setdefault(int(c["sid"]), {})[int(c["f"])] = c
    sids, allf = sorted(by), sorted({int(c["f"]) for c in crops})
    if not sids or not allf:
        return {"out": None, "bytes": 0, "rows": 0, "cols": 0, "missing": 0}
    idx = np.linspace(0, len(allf) - 1, min(n_cols, len(allf))).astype(int)
    cols = [allf[i] for i in sorted(set(idx.tolist()))]
    LW, TH = 74, 42                     # two bands: one title, one timestamp row. A single band
    sheet = np.full((TH + tile * len(sids),      # let the title overwrite the first timestamps.
                     LW + tile * len(cols), 3), 28, np.uint8)
    _t(sheet, title[:150], (4, 16))
    for j, f in enumerate(cols):
        c0 = next((by[s][f] for s in sids if f in by[s]), None)
        _t(sheet, f"f{f} {c0['t_s']:.2f}s" if c0 else f"f{f}", (LW + j * tile + 3, TH - 8), 0.38,
           (200, 200, 200))
    missing = 0
    for i, sid in enumerate(sids):
        y = TH + i * tile
        _t(sheet, f"ID {sid}", (4, y + tile // 2), 0.5)
        for j, f in enumerate(cols):
            x, c = LW + j * tile, by[sid].get(f)
            if c is None:
                missing += 1
                _t(sheet, "--", (x + tile // 2 - 8, y + tile // 2), 0.5, (90, 90, 90))
                continue
            img = c.get("img")
            img = cv2.imread(c["path"]) if img is None and c.get("path") else img
            if img is not None and img.size:
                s = tile / max(img.shape[:2])
                r = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))),
                               interpolation=cv2.INTER_AREA)
                sheet[y:y + r.shape[0], x:x + r.shape[1]] = r
            if c["clip_frac"] > 0.01:                     # never let a lossy tile pass as complete
                _t(sheet, f"clip{c['clip_frac']:.2f}", (x + 2, y + tile - 4), 0.34, (0, 140, 255))
            cv2.rectangle(sheet, (x, y), (x + tile - 1, y + tile - 1), (70, 70, 70), 1)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet)
    return {"out": str(out_path), "bytes": out_path.stat().st_size if out_path.exists() else 0,
            "rows": len(sids), "cols": len(cols), "missing": missing,
            "size": [sheet.shape[1], sheet.shape[0]]}


if __name__ == "__main__":
    import sys
    import tempfile

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from seats import assign_student_ids, build_seats          # noqa: E402  end-to-end on purpose

    W, H, N, FPS = 640, 360, 60, 30.0
    PITCH, BW, BH, CY = 110, 80, 160, 170
    CX = [170, 280, 390, 600]                    # 3 in a row + one straddling the right edge
    # DELIBERATELY WEAK per-student colours: +-40 around grey 125, +-70 uniform pixel noise, then mp4
    # compression. Saturated primaries pin purity at 1.000 and the test then proves nothing -- that
    # version measured 1.000/0.999/1.000 and could not get worse. Calibrated, not arbitrary: measured
    # (SEP,NOISE) = (45,40) -> 0.949 trips the ceiling guard, (40,70) -> 0.632, (35,85) -> 0.464 trips
    # the floor guard. The usable band is narrow.
    B, SEP, NOISE = 125, 40, 70
    COLS = [(B + SEP, B - SEP // 3, B - SEP // 3), (B - SEP // 3, B + SEP, B - SEP // 3),
            (B - SEP // 3, B - SEP // 3, B + SEP), (B + SEP, B + SEP, B - SEP // 3)]
    # Drift is HORIZONTAL and ramps to exactly one seat pitch -- vertical drift cannot swap identities
    # within a row. 110 px sits between the p95 (42.8) and max (138.2) stabilize.py measured: a stress
    # value, stated as such.
    DX = PITCH / (N - 1)

    tmp = Path(tempfile.mkdtemp(prefix="crops_selftest_"))
    vp = tmp / "DSC_0032.MOV"                    # a name that exists in V3, V4 AND V5
    rng = np.random.default_rng(5)
    vw = cv2.VideoWriter(str(vp), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    dets = []
    for f in range(N):
        d = round(DX * f)
        fr = np.full((H, W, 3), B, np.uint8)     # flat grey: equidistant from every student colour
        for k, cx in enumerate(CX):
            x1, y1 = cx - BW // 2 + d, CY - BH // 2
            patch = np.clip(np.array(COLS[k], np.int16)
                            + rng.integers(-NOISE, NOISE, (BH, BW, 3)), 0, 255).astype(np.uint8)
            vx1, vy1, vx2, vy2 = max(0, x1), max(0, y1), min(W, x1 + BW), min(H, y1 + BH)
            if vx2 <= vx1 or vy2 <= vy1:
                continue                                     # student fully out of frame
            fr[vy1:vy2, vx1:vx2] = patch[vy1 - y1:vy2 - y1, vx1 - x1:vx2 - x1]
            # what a real detector emits: clipped to the frame, RAW coords; ref = raw - off
            b = [float(vx1), float(vy1), float(vx2), float(vy2)]
            dets.append({"f": f, "tid": k + 1, "conf": 0.9 - 0.01 * k, "xyxy_raw": b,
                         "xyxy": [b[0] - d, b[1], b[2] - d, b[3]]})
        vw.write(fr)
    vw.release()
    offsets = {f: [float(round(DX * f)), 0.0] for f in range(N)}

    seats = build_seats(dets, merge_frac=0.5)
    tagged = assign_student_ids(dets, seats)
    print(f"seats: n_seats={seats['n_seats']} pitch={seats['seat_pitch_px']:.1f}px (truth {PITCH}) "
          f"centres_x={[round(c[0]) for c in seats['seats']]} (truth {CX})")
    assert seats["n_seats"] == len(CX), seats["n_seats"]

    # ---- decode passes: 1 per call, whatever the crop count
    _orig, opens = cv2.VideoCapture, {"n": 0}
    cv2.VideoCapture = lambda *a, **k: (opens.__setitem__("n", opens["n"] + 1), _orig(*a, **k))[1]
    res = extract_crops(vp, tagged, phase="V3", offsets=offsets, sample_hz=5.0, out_dir=tmp / "body")
    cv2.VideoCapture = _orig
    print(f"\nbody: {res['n_crops']} crops / {res['n_frames_decoded']} decoded frames (of "
          f"{res['n_frames_with_dets']} with dets @sample_hz=5) sids={res['n_sids']} "
          f"{res['sec_per_frame'] * 1000:.1f} ms/frame  VideoCapture opens={opens['n']}")
    assert opens["n"] == 1, f"{opens['n']} decode passes, want 1"
    assert res["n_sids"] == len(CX) and len(list((tmp / "body").glob("*.jpg"))) == res["n_crops"]

    def purity(crops, sid):
        """Fraction of the CORE of sid's crops whose nearest reference colour is sid's own.

        The core is sid's own box at the crop centre -- what a Phase 3 net looks at, and what a
        misalignment fills with the NEIGHBOUR; a whole-crop mean sees a neighbour either way and is
        far less sensitive. Grey is a 5th class so background is not forced onto some student.
        """
        ref = COLS + [(B, B, B)]
        vals = []
        for c in (x for x in crops if x["sid"] == sid and x["clip_frac"] < 0.01):
            im = c["img"].astype(np.int16)
            h, w = im.shape[:2]
            core = im[h // 2 - BH // 2:h // 2 + BH // 2, w // 2 - BW // 2:w // 2 + BW // 2]
            lab = np.stack([np.abs(core - np.array(cc, np.int16)).sum(2) for cc in ref]).argmin(0)
            vals.append(float((lab == sid).mean()))
        return float(np.mean(vals)) if vals else 0.0

    # ---- THE alignment test, as a GRADED sweep. `err` scales how much of the offset is added back:
    # 1.0 is correct, 0.0 is the real bug (cropping reference coords as if they were raw pixels).
    # Purity must peak unsaturated at 1.0 and fall monotonically. A single pass/fail number could not
    # tell "aligned" apart from "metric saturated" -- which is exactly how the first version lied.
    ref_only = [{k: v for k, v in d.items() if k != "xyxy_raw"} for d in tagged]
    print("\nalignment sweep -- core purity per sid vs how much of the offset is applied:")
    curve, full = [], None
    for err in (1.0, 0.75, 0.5, 0.25, 0.0):
        sc = extract_crops(vp, ref_only, phase="V3", sample_hz=5.0,
                           offsets={f: [o[0] * err, o[1]] for f, o in offsets.items()})
        full = sc if err == 1.0 else full
        ps = [purity(sc["crops"], k) for k in range(3)]       # sid3 is clipped -> excluded
        curve.append(float(np.mean(ps)))
        print(f"  offset x{err:4.2f} (miss up to {PITCH * (1 - err):5.1f} px): "
              f"sid0 {ps[0]:.3f} sid1 {ps[1]:.3f} sid2 {ps[2]:.3f}  mean {curve[-1]:.3f}")
    mono = all(a >= b - 1e-9 for a, b in zip(curve, curve[1:]))
    # the same guard on box coords: reconstructing ref+off must land EXACTLY on xyxy_raw, not close
    dd = max(abs(np.array(a["box_used"]) - np.array(b["box_used"])).max()
             for a, b in zip(res["crops"], full["crops"]))
    print(f"  correct {curve[0]:.3f} -> fully-wrong {curve[-1]:.3f} = drop {curve[0] - curve[-1]:.3f}"
          f"; monotone: {mono}; xyxy_raw vs ref+off max delta {dd} px (drift 0 -> {PITCH} px)")
    assert 0.5 < curve[0] < 0.9, f"purity {curve[0]:.3f} saturated or broken -- retune SEP/NOISE"
    assert curve[0] - curve[-1] > 0.2, f"test cannot fail: {curve}"
    assert mono and dd == 0, f"mono={mono} delta={dd}"

    # ---- clipping: zero for the centred students, nonzero only at the frame edge
    cl = {k: [c["clip_frac"] for c in res["crops"] if c["sid"] == k] for k in range(len(CX))}
    print(f"\nclip_frac: sid0 {max(cl[0]):.4f} sid1 {max(cl[1]):.4f} sid2 {max(cl[2]):.4f} | "
          f"sid3 min {min(cl[3]):.3f} max {max(cl[3]):.3f} sides="
          f"{sorted({c['clipped_sides'] for c in res['crops'] if c['sid'] == 3})} | "
          f"frac_crops_clipped {res['frac_crops_clipped']}")
    assert max(cl[0]) == max(cl[1]) == max(cl[2]) == 0.0, "centred student reported as clipped"
    assert min(cl[3]) > 0.05, f"edge student not flagged: {cl[3]}"

    # ---- head mode reuses headpose.py geometry, out_px is square, keep_images=False drops pixels
    # (a 1080p run holds thousands of crops). And the phase MUST be in the key or V3/V4/V5 crops of
    # DSC_0032 overwrite each other.
    hres = extract_crops(vp, tagged, phase="V3", offsets=offsets, mode="head", sample_hz=1.0,
                         out_px=224, keep_images=False)
    h0, exp = hres["crops"][0], min(HEAD_KH * BH, HEAD_KW * BW)
    k3 = {c["key"] for c in res["crops"]}
    k4 = {crop_key("V4", c["video"], c["f"], c["sid"], c["mode"]) for c in res["crops"]}
    print(f"\nhead: {hres['n_crops']} crops  head_px={h0['head_px']} "
          f"(min({HEAD_KH}*{BH}, {HEAD_KW}*{BW})={exp:.1f})  crop_wh={h0['crop_wh']}  "
          f"above body-box centre: {h0['box_want'][3] < CY}  img dropped: {'img' not in h0}")
    print(f"keys: {len(k3)} unique / {len(res['crops'])} crops; V3-vs-V4 overlap {len(k3 & k4)}; "
          f"first {sorted(k3)[0]}")
    assert abs(h0["head_px"] - exp) < 1.0 and h0["box_want"][3] < CY and "img" not in h0
    assert all(c["crop_wh"] == [224, 224] for c in hres["crops"])
    assert len(k3) == len(res["crops"]) and not (k3 & k4)

    # ---- the plan's verify artefact
    sh = sample_sheet(res["crops"], Path(__file__).resolve().parents[1]
                      / "reports/_smoke/crops_sheet.png", n_cols=6,
                      title="Phase 2.3 synthetic: row=Student_ID, col=timestamp")
    print(f"\nsheet {sh['out']}\n  {sh['bytes']} bytes  {sh['size']} px  rows={sh['rows']} "
          f"cols={sh['cols']} missing_cells={sh['missing']}")
    assert sh["rows"] == len(CX) and sh["cols"] == 6 and sh["bytes"] > 5000
    print("\ncrops.py self-test OK")
