"""Standalone pose + head-direction overlay runner. Writes an annotated mp4, sample jpgs, a head-crop
verification strip and a json summary -- by default into reports/demo35_pose/.

Deliberately NOT wired into pipeline/demo.py or pipeline/orchestrator.py: this is the pose/head-dir
visual, it runs its own detector pass, and it must be runnable while the main pipeline is running.
Everything it needs from the pipeline it IMPORTS (pipeline.pose_overlay, which in turn imports
pipeline.overlay's label placement and colours); nothing under pipeline/ is modified.

ONE MODEL, ONE PASS: yolo11n-pose @1280 gives person boxes AND 17 keypoints, so unlike Phase 3.3
(which ran yolo11n for boxes then a separate pose model and matched them by keypoint containment)
there is no assignment step and no chance of pairing a skeleton to the wrong student. Tracking is
`persist=True` + bytetrack.yaml: without persist every frame starts a fresh tracker, every id is
new, and the head-movement history -- which is keyed on track id -- would be empty on every frame.

    export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
    export YOLO_CONFIG_DIR="C:/Users/kaush/Downloads/Dristi/.cache/ultralytics"
    "C:/Program Files/Python314/python.exe" tools/pose_demo.py samples/examcheat_probe/DSC_0151.MOV
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "false")   # never let a demo pip-install anything

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.pose_overlay import (KP_CONF, L_EAR, L_SHO, NOSE, R_EAR, R_SHO,  # noqa: E402
                                  HeadTracker, draw_pose_frame, head_dir)

PERSON = 0                                            # verified COCO id for this project
# Truncated: no moov atom, OpenCV cannot open them at all (documented in the corpus notes). Named
# here so a run against them fails with the reason instead of "0 frames, no students".
UNOPENABLE = {"DSC_0033.MOV", "DSC_0037.MOV"}
MIN_WT_BYTES = 5_000_000                              # healthy yolo11n-pose.pt is 6,255,593 B


def check_weights(p: str) -> str:
    """A missing or truncated .pt is a STOP, not a warning: YOLO() silently accepts a path that does
    not exist (it falls back to resolving the basename), so the log would name a file that was never
    opened -- the exact lie headpose.py/pose.py both document."""
    q = Path(p)
    if not q.exists():
        raise FileNotFoundError(f"pose weights not on disk: {p}")
    n = q.stat().st_size
    if n < MIN_WT_BYTES:
        raise OSError(f"pose weights truncated: {p} is {n} B, need >= {MIN_WT_BYTES} B")
    return p


def head_strip(frame, insts: list[dict], cell: int = 132, max_n: int = 8):
    """Zoomed head crops with their labels. The whole point of the verification: at 40-140 px a head
    is unreadable in a 1920x1080 still, so "does RIGHT mean this student is facing right" cannot be
    checked on the full frame -- only here."""
    tiles = []
    for d in sorted(insts, key=lambda q: -(q["xyxy"][3] - q["xyxy"][1]))[:max_n]:
        kp, sc = np.asarray(d["kp"], np.float32), np.asarray(d["kp_conf"], np.float32)
        x1, y1, x2, y2 = (float(v) for v in d["xyxy"])
        if sc[L_SHO] > KP_CONF and sc[R_SHO] > KP_CONF:
            s = float(np.hypot(*(kp[L_SHO] - kp[R_SHO]))) * 0.95
            cx = float((kp[L_SHO][0] + kp[R_SHO][0]) / 2)
            cy = float(kp[NOSE][1]) if sc[NOSE] > KP_CONF else y1 + s * 0.5
        else:                                          # geometry fallback, crops.py's head box
            s = min(0.42 * (y2 - y1), 0.55 * (x2 - x1)) * 1.5
            cx, cy = (x1 + x2) / 2, y1 + s * 0.5
        H, W = frame.shape[:2]
        a, b = max(0, int(cx - s / 2)), max(0, int(cy - s / 2))
        c = frame[b:min(H, int(b + s)), a:min(W, int(a + s))]
        if c.size == 0 or min(c.shape[:2]) < 8:
            continue
        t = np.zeros((cell + 34, cell, 3), np.uint8)
        t[:cell] = cv2.resize(c, (cell, cell), interpolation=cv2.INTER_CUBIC)
        hd, st = d["head"], d.get("state") or {}
        hot = bool(st.get("sustained"))
        cv2.putText(t, f"ID{d['tid']} {hd['dir']}" + (" !" if hot else ""), (4, cell + 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 0, 255) if hot else (0, 255, 255), 1,
                    cv2.LINE_AA)
        cv2.putText(t, f"y{hd['yaw']:+.2f} d{hd['down']:+.2f} ear{sc[L_EAR]:.1f}/{sc[R_EAR]:.1f}",
                    (4, cell + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (200, 200, 200), 1, cv2.LINE_AA)
        tiles.append(t)
    return np.hstack(tiles) if tiles else None


def run(video: str, out_dir: str, weights: str = "yolo11n-pose.pt", imgsz: int = 1280,
        conf: float = 0.25, stride: int = 2, max_frames: int | None = None,
        n_jpgs: int = 4, hold_s: float = 0.5, tag: str = "", legend: bool = True) -> dict:
    name = Path(video).name
    if name in UNOPENABLE:
        raise ValueError(f"{name} is truncated (no moov atom); OpenCV cannot open it")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    from ultralytics import YOLO                       # ~2 s import, keep it off the module path
    wp = str(ROOT / weights) if not Path(weights).exists() else weights
    model = YOLO(check_weights(wp))
    used = str(getattr(model, "ckpt_path", "") or wp)
    check_weights(used)                                # what YOLO actually opened, not what we asked

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{tag or 'pose'}_{Path(video).stem}"
    ht = HeadTracker(hold_s=hold_s)
    keep = [f for f in range(n_src if n_src > 0 else 10 ** 9) if f % stride == 0]
    if max_frames:
        keep = keep[:max_frames]
    kset, last = set(keep), (keep[-1] if keep else -1)
    picks = set(np.linspace(0, len(keep) - 1, min(n_jpgs, len(keep))).astype(int).tolist()) \
        if keep else set()
    out_fps = max(1.0, fps / max(1, stride))
    vw = cv2.VideoWriter(str(out / f"{stem}_pose.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                         out_fps, (W, H))
    buf = np.empty((H, W, 3), np.uint8)                # recycled; ~7 ms/frame of alloc otherwise

    per_frame, jpgs, lat_i, lat_d = [], [], [], []
    dir_tally: dict[str, int] = {}
    turns: dict[str, dict] = {}
    kp_conf_sum, kp_conf_n = np.zeros(17), 0
    n, f, t0 = 0, -1, time.time()
    while True:
        if not cap.grab() or f + 1 > last:
            break
        f += 1
        if f not in kset:
            continue                                   # grab() without retrieve(): decode skipped
        ok, fr = cap.retrieve()
        if not ok:
            break                                      # 47% of V5 truncates early; stop cleanly
        t_s = f / fps if fps else float(f)
        t = time.perf_counter()
        r = model.track(fr, persist=True, tracker="bytetrack.yaml", classes=[PERSON],
                        imgsz=imgsz, conf=conf, device="cpu", verbose=False)[0]
        lat_i.append(time.perf_counter() - t)

        insts = []
        b = r.boxes
        if b is not None and len(b) and r.keypoints is not None:
            xy = b.xyxy.cpu().numpy()
            cf = b.conf.cpu().numpy()
            tid = b.id.cpu().numpy().astype(int) if b.id is not None else np.full(len(b), -1)
            kd = r.keypoints.data.cpu().numpy()         # (N,17,3), row-aligned with boxes
            for i in range(min(len(b), len(kd))):
                kp, sc = kd[i][:, :2], kd[i][:, 2]
                hd = head_dir(kp, sc)
                st = ht.update(int(tid[i]), t_s, hd) if tid[i] >= 0 else {}
                insts.append({"f": f, "tid": int(tid[i]), "conf": float(cf[i]),
                              "xyxy": [float(v) for v in xy[i]], "kp": kp, "kp_conf": sc,
                              "head": hd, "state": st})
                dir_tally[hd["dir"]] = dir_tally.get(hd["dir"], 0) + 1
                kp_conf_sum += sc
                kp_conf_n += 1
                if st.get("sustained"):
                    k = str(tid[i])
                    e = turns.setdefault(k, {"tid": int(tid[i]), "dir": st["sustained"],
                                             "t_start": round(t_s - st["hold_s"], 3), "n": 0})
                    e.update(t_end=round(t_s, 3), hold_s=st["hold_s"], n=e["n"] + 1)

        t = time.perf_counter()
        v = draw_pose_frame(fr, insts, tag=f"{stem} f{f}", t_s=t_s, out=buf, legend=legend)
        lat_d.append((time.perf_counter() - t) * 1000.0)
        vw.write(v)
        if n in picks:
            jp = out / f"{stem}_f{f:05d}.jpg"
            cv2.imwrite(str(jp), v, [cv2.IMWRITE_JPEG_QUALITY, 90])
            jpgs.append(str(jp))
            hs = head_strip(fr, insts)
            if hs is not None:
                sp = out / f"{stem}_heads_f{f:05d}.jpg"
                cv2.imwrite(str(sp), hs, [cv2.IMWRITE_JPEG_QUALITY, 94])
                jpgs.append(str(sp))
        per_frame.append({"f": f, "t_s": round(t_s, 3), "n": len(insts),
                          "dirs": {d["head"]["dir"]: 1 for d in insts} and
                                  [f"{d['tid']}:{d['head']['dir']}" for d in insts],
                          "turns": [d["tid"] for d in insts
                                    if (d.get("state") or {}).get("sustained")]})
        n += 1
        if n % 20 == 0:
            print(f"  f{f} n={len(insts)} {time.time() - t0:.0f}s", flush=True)
    cap.release()
    vw.release()
    if n == 0:
        raise ValueError(f"{video} opened but yielded zero frames")

    n_kp = int(kp_conf_n)
    rep = {
        "video": str(video), "weights": used, "weights_bytes": Path(used).stat().st_size,
        "size": [W, H], "src_fps": round(fps, 3), "src_frames": n_src, "stride": stride,
        "n_frames_drawn": n, "out_fps": round(out_fps, 3), "n_instances": n_kp,
        "track_ids": sorted(ht.h), "n_track_ids": len(ht.h),
        "imgsz": imgsz, "conf": conf, "kp_conf_threshold": KP_CONF, "hold_s": hold_s,
        "dir_counts": dir_tally,
        "dir_pct": {k: round(100 * v / max(1, n_kp), 1) for k, v in dir_tally.items()},
        # Mean per-keypoint confidence is the honest coverage number: the head-direction cues are
        # only as good as nose/eye/ear/shoulder, and the ears are the ones that get covered.
        "mean_kp_conf": {k: round(float(kp_conf_sum[j] / max(1, n_kp)), 3) for k, j in
                         (("nose", 0), ("l_eye", 1), ("r_eye", 2), ("l_ear", 3), ("r_ear", 4),
                          ("l_sho", 5), ("r_sho", 6), ("l_wri", 9), ("r_wri", 10))},
        "sustained_turns": sorted(turns.values(), key=lambda q: q["t_start"]),
        "latency_s": {"infer_median": round(float(np.median(lat_i)), 3),
                      "infer_p95": round(float(np.percentile(lat_i, 95)), 3),
                      "infer_warmup_first": round(lat_i[0], 3),
                      "draw_ms_median": round(float(np.median(lat_d)), 2),
                      "draw_ms_p95": round(float(np.percentile(lat_d, 95)), 2)},
        "wall_s": round(time.time() - t0, 1),
        "mp4": str(out / f"{stem}_pose.mp4"), "jpgs": jpgs, "per_frame": per_frame}
    (out / f"{stem}_pose.json").write_text(json.dumps(rep, indent=1))
    rep["json"] = str(out / f"{stem}_pose.json")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--out", default="reports/demo35_pose")
    ap.add_argument("--weights", default="yolo11n-pose.pt")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--max-frames", type=int, default=None,
                    help="cap on DRAWN frames (after stride) -- keeps a CPU run short")
    ap.add_argument("--jpgs", type=int, default=4)
    ap.add_argument("--hold-s", type=float, default=0.5,
                    help="a lateral head direction must hold this long to be flagged as a TURN")
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-legend", action="store_true")
    a = ap.parse_args()

    rep = run(a.video, a.out, a.weights, a.imgsz, a.conf, a.stride, a.max_frames,
              a.jpgs, a.hold_s, a.tag, not a.no_legend)
    print(f"\n{Path(rep['video']).name}: {rep['n_frames_drawn']} frames drawn "
          f"({rep['n_instances']} student-instances, {rep['n_track_ids']} track ids) in "
          f"{rep['wall_s']}s")
    print(f"  latency: infer median {rep['latency_s']['infer_median']}s/frame "
          f"(warmup {rep['latency_s']['infer_warmup_first']}s)  draw median "
          f"{rep['latency_s']['draw_ms_median']} ms")
    print(f"  head dir: {rep['dir_pct']}  (viewer-frame; LEFT = toward left of image)")
    print(f"  mean kp conf: {rep['mean_kp_conf']}")
    if rep["sustained_turns"]:
        for t in rep["sustained_turns"]:
            print(f"  TURN id {t['tid']} {t['dir']} from t={t['t_start']}s to {t['t_end']}s "
                  f"(held {t['hold_s']}s, {t['n']} frames)")
    else:
        print(f"  TURN: none held >= {rep['hold_s']}s")
    print(f"  -> {rep['mp4']}\n  -> {rep['json']}")
    for j in rep["jpgs"]:
        print(f"  -> {j}")


if __name__ == "__main__":
    main()
