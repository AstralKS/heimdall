"""Detect + ByteTrack students through one video, in reference AND raw coordinates.

Two coordinate systems come out of here on purpose: seats.py clusters on "xyxy" (reference /
stabilised, so a seat is one fixed point for the whole clip) while overlay.py draws
"xyxy_raw" (this frame's own pixels, so the box lands on the human). See stabilize.py for the
measured drift -- 138 px max, ~0.7 of the ~200 px seat pitch -- that forces the split.
"""
from __future__ import annotations

import time
import warnings
from importlib.util import find_spec
from pathlib import Path

import cv2
import numpy as np

try:
    from .stabilize import Stabilizer
except ImportError:                      # so `python pipeline/track.py` works too
    from stabilize import Stabilizer

PERSON = 0                               # verified for this project: PERSON=0, PHONE=67, BOOK=73

# Keyed on PHASE/FILENAME, never on filename alone. Phases reuse filenames -- DSC_0032.MOV and
# DSC_0163.MOV each exist in two phases -- and the bare-filename version of this set was measured
# to be discarding a healthy video: V3/DSC_0163.MOV decodes 342/342 frames at 59.94 fps (26.3 MB),
# while only V5/DSC_0163.MOV is actually dead (isOpened() false, fps 0, 0 frames, 42.5 MB).
# NOTE this set is for files that cannot be OPENED. The 83 V5 files measured to truncate early
# (47.2% of V5) are deliberately NOT listed: the frame loop already stops cleanly at the first
# failed retrieve(), so they yield the frames they really have instead of a lie or a crash.
CORRUPT = {"V5/DSC_0163.MOV"}


def is_corrupt(path: str) -> bool:
    """True if `path` is a known-unopenable file. Matches on filename plus phase appearing anywhere
    in the path, because the Kaggle mount nests (.../<slug>/V5/V5/DSC_0163.MOV) and the Modal volume
    does not (/data/examcheat/V5/DSC_0163.MOV)."""
    p = Path(path)
    parts = {q.upper() for q in p.parts}
    return any(p.name == name and ph in parts
               for ph, name in (k.split("/", 1) for k in CORRUPT))

if find_spec("lap") is None:
    # Fail loudly HERE rather than 300 frames into a Kaggle run: ByteTrack's linear
    # assignment imports lap the first time a tracker is built.
    warnings.warn("ByteTrack needs the 'lap' solver and it is not installed: pip install lap")


def track_video(path: str, weights: str = "yolo11n.pt", imgsz: int = 1280,
                conf: float = 0.25, stride: int = 2, max_frames: int | None = None,
                stabilize: bool = True, device: str = "cpu",
                tracker: str = "bytetrack.yaml") -> dict:
    """Persons only, tracked. Keys are a contract with seats.py / overlay.py -- see module doc."""
    name = Path(path).name
    if is_corrupt(path):
        raise ValueError(f"{path} is in CORRUPT (unopenable by every decoder tried)")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        # An empty result would read as "no students detected" downstream, which is a far
        # worse failure than a crash, so every no-data path raises instead.
        raise ValueError(f"cannot open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    size = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]

    from ultralytics import YOLO          # ~2 s import, so keep it off the module import path
    model = YOLO(weights)

    stab: Stabilizer | None = None
    dets: list[dict] = []
    offsets: dict[int, list[float]] = {}
    lat: list[float] = []
    f, kept = -1, 0
    while max_frames is None or kept < max_frames:
        if not cap.grab():
            break
        f += 1
        if f % stride:
            continue                      # grab() without retrieve(): decoding thrown-away
        ok, frame = cap.retrieve()        # frames is the main avoidable cost of the loop
        if not ok:
            break
        if stabilize and stab is None:
            stab = Stabilizer(frame)      # first KEPT frame defines the reference frame
        off = stab.offset(frame) if stab is not None else (0.0, 0.0)
        offsets[f] = [float(off[0]), float(off[1])]
        t0 = time.perf_counter()
        # persist=True is what keeps track state alive across calls in a manual frame loop;
        # without it every frame starts a fresh tracker and every tid is new.
        r = model.track(frame, persist=True, tracker=tracker, classes=[PERSON],
                        imgsz=imgsz, conf=conf, verbose=False, device=device)[0]
        lat.append(time.perf_counter() - t0)
        kept += 1
        b = r.boxes
        if b is None or len(b) == 0:
            continue
        raw = b.xyxy.cpu().numpy().astype(float)
        cfs = b.conf.cpu().numpy()
        tids = b.id.cpu().numpy().astype(int) if b.id is not None else np.full(len(b), -1)
        ref = stab.to_ref(raw, off) if stab is not None else raw
        for i in range(len(b)):
            dets.append({"f": f, "tid": int(tids[i]),
                         "xyxy": [float(v) for v in ref[i]],
                         "xyxy_raw": [float(v) for v in raw[i]],
                         "conf": float(cfs[i])})
    cap.release()
    if kept == 0:
        raise ValueError(f"{path} opened but yielded zero frames")
    return {"file": name, "n_frames_read": kept, "fps": fps, "size": size,
            "stride": int(stride), "dets": dets, "offsets": offsets,
            "n_track_ids": len({d["tid"] for d in dets} - {-1}),
            "latency_s": {"median": float(np.median(lat)),
                          "p95": float(np.percentile(lat, 95))}}


if __name__ == "__main__":
    import os
    import sys
    import tempfile
    import types

    os.environ["YOLO_AUTOINSTALL"] = "false"     # never let a self-test pip-install anything
    if find_spec("lap") is None:
        # lap is absent locally; stub lapjv onto scipy so the REAL ByteTrack (Kalman, IoU
        # cascade, id bookkeeping) still runs. Only the assignment solver is substituted.
        from scipy.optimize import linear_sum_assignment

        def _lapjv(cost, extend_cost=False, cost_limit=np.inf):
            n, m = cost.shape
            x, y = np.full(n, -1, int), np.full(m, -1, int)
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] <= cost_limit:
                    x[i], y[j] = j, i
            return float(cost[x >= 0, :].sum()), x, y

        sys.modules["lap"] = types.SimpleNamespace(__version__="stub", lapjv=_lapjv)
        print("NOTE: 'lap' missing -> scipy lapjv stub in use for this test only")

    tmp = Path(tempfile.mkdtemp(prefix="track_selftest_"))
    W, H = 960, 540

    def _write(p, frames, fps=30.0):
        vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        for fr in frames:
            vw.write(fr)
        vw.release()

    # (a) SCHEMA + FRAME-LOOP TEST. Rectangles are not people, so zero dets is fine here:
    # what is under test is the contract, the stride bookkeeping and the max_frames cap.
    rng = np.random.default_rng(3)
    bg = cv2.GaussianBlur((rng.random((H, W, 3)) * 255).astype(np.uint8), (0, 0), 4)
    synth = []
    for i in range(12):
        fr = bg.copy()
        for k in range(4):
            x = 60 + 200 * k + 6 * i
            cv2.rectangle(fr, (x, 200), (x + 70, 330), (40, 40, 200), -1)
        synth.append(fr)
    sp = tmp / "synth.mp4"
    _write(sp, synth)

    res = track_video(str(sp), imgsz=640, stride=3, max_frames=3)
    assert set(res) == {"file", "n_frames_read", "fps", "size", "stride", "dets", "offsets",
                        "n_track_ids", "latency_s"}, res.keys()
    assert isinstance(res["file"], str) and isinstance(res["fps"], float)
    assert res["size"] == [W, H] and res["stride"] == 3
    assert res["n_frames_read"] == 3, res["n_frames_read"]           # max_frames honoured
    assert sorted(res["offsets"]) == [0, 3, 6], res["offsets"]       # "f" steps by stride
    assert set(res["latency_s"]) == {"median", "p95"}
    for d in res["dets"]:
        assert set(d) == {"f", "tid", "xyxy", "xyxy_raw", "conf"} and len(d["xyxy"]) == 4
    print(f"(a) schema OK: n_frames_read={res['n_frames_read']} f={sorted(res['offsets'])} "
          f"dets={len(res['dets'])} latency_med={res['latency_s']['median']:.3f}s")

    # (b) REAL-DETECTION TEST: an archived frame of the actual target domain (a classroom of
    # students, front-overhead) re-emitted 20x with a deliberate cumulative drift, which is
    # the only way to prove stabilise-plus-track is wired correctly rather than just running.
    src = Path(__file__).resolve().parents[1] / "results/images/17_native_V5_front_overhead.jpg"
    img = cv2.imread(str(src))
    assert img is not None, f"missing test frame {src}"
    img = cv2.resize(img, (W, H))
    DX, DY, N = 3.0, -2.0, 20                     # 3 px/frame -> 57 px by the end, ~p95 drift
    people = []
    for i in range(N):
        M = np.float32([[1, 0, DX * i], [0, 1, DY * i]])
        people.append(cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REPLICATE))
    pp = tmp / "people.mp4"
    _write(pp, people)

    rp = track_video(str(pp), imgsz=1280, stride=2, stabilize=True)
    err = [(abs(o[0] - DX * f), abs(o[1] - DY * f)) for f, o in rp["offsets"].items()]
    last = max(rp["offsets"])
    shifts = [(d["xyxy_raw"][0] - d["xyxy"][0], d["xyxy_raw"][1] - d["xyxy"][1])
              for d in rp["dets"] if d["f"] == last]
    print(f"(b) frames={rp['n_frames_read']} dets={len(rp['dets'])} "
          f"track_ids={rp['n_track_ids']} latency med/p95="
          f"{rp['latency_s']['median']:.2f}/{rp['latency_s']['p95']:.2f}s\n"
          f"(b) f{last}: injected ({DX * last:+.1f}, {DY * last:+.1f}) | recovered "
          f"{tuple(round(v, 2) for v in rp['offsets'][last])} | max offset err "
          f"({max(e[0] for e in err):.2f}, {max(e[1] for e in err):.2f}) px | raw-minus-ref box "
          f"({np.mean([s[0] for s in shifts]):+.2f}, {np.mean([s[1] for s in shifts]):+.2f})")
    assert len(rp["dets"]) > 0 and rp["n_track_ids"] > 0, "no people found in a classroom frame"
    assert max(e[0] for e in err) < 4 and max(e[1] for e in err) < 4, "drift not recovered"

    # stabilize=False on the SAME clip, so the identity claim is checked against real dets
    # (the A/B test downstream flips this flag and expects an unchanged schema).
    nb = track_video(str(pp), imgsz=1280, stride=2, max_frames=3, stabilize=False)
    assert set(nb) == set(rp) and all(v == [0.0, 0.0] for v in nb["offsets"].values())
    assert all(d["xyxy"] == d["xyxy_raw"] for d in nb["dets"]) and len(nb["dets"]) > 0
    print(f"(b) stabilize=False: offsets all zero and xyxy==xyxy_raw for "
          f"{len(nb['dets'])} real dets")
    print("track.py self-test OK")
