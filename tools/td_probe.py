"""Measure what the Testdataset CCTV clips actually support, before any rule is written.

Every behaviour rule is a threshold on a measured quantity, so the quantities have to be measured
on THIS footage first. The repo's existing numbers (nose 0.947-0.957, shoulders 0.964-0.969) come
from the Kaggle exam corpus: dense tiered classroom, DSLR, 1080p+. These clips are a different
domain -- CBT cubicle halls, 640x480-1280x720 CCTV, 8-25 fps, 1-11 candidates -- so none of those
numbers transfer.

Reports, per clip: person count and box-height distribution, per-joint keypoint confidence
(especially WRISTS, which no report in this repo has ever measured), head_dir label distribution
and its "?" rate, and whether the COCO cell-phone class fires at all.

Usage:  python tools/td_probe.py [--n 40] [--imgsz 1280]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.pose_overlay import head_dir  # noqa: E402

TD = Path(__file__).resolve().parents[2] / "Testdataset"
OUT = Path("reports/td_probe")
JOINTS = {0: "nose", 1: "l_eye", 2: "r_eye", 3: "l_ear", 4: "r_ear", 5: "l_sho", 6: "r_sho",
          9: "l_wri", 10: "r_wri", 11: "l_hip", 12: "r_hip"}
PHONE, BOOK = 67, 73


def clips() -> list[Path]:
    return sorted(TD.glob("**/*.mkv")) + sorted(TD.glob("**/*.mp4"))


def probe(path: Path, pose, coco, n: int, imgsz: int) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"file": path.name, "error": "cannot open"}
    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # spread the samples over the middle 90%: CCTV clips often open on a cut or a black frame
    idx = np.linspace(0.05 * nf, 0.95 * nf, n).astype(int)

    npers, heights, kpc = [], [], {j: [] for j in JOINTS}
    dirs: dict[str, int] = {}
    yaws, downs, ncues = [], [], []
    phones, books, lat = [], [], []
    for f in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, fr = cap.read()
        if not ok:
            continue
        t0 = time.perf_counter()
        r = pose.predict(fr, imgsz=imgsz, conf=0.25, classes=[0], verbose=False, device="cpu")[0]
        lat.append(time.perf_counter() - t0)
        nb = 0 if r.boxes is None else len(r.boxes)
        npers.append(nb)
        if nb and r.keypoints is not None:
            bx = r.boxes.xyxy.cpu().numpy()
            kp = r.keypoints.xy.cpu().numpy()
            sc = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else \
                np.zeros(kp.shape[:2])
            for i in range(nb):
                heights.append(float(bx[i][3] - bx[i][1]))
                for j in JOINTS:
                    kpc[j].append(float(sc[i][j]))
                hd = head_dir(kp[i], sc[i])
                dirs[hd["dir"]] = dirs.get(hd["dir"], 0) + 1
                yaws.append(hd["yaw"])
                downs.append(hd["down"])
                ncues.append(hd["n_cues"])
        rc = coco.predict(fr, imgsz=imgsz, conf=0.15, classes=[PHONE, BOOK], verbose=False,
                          device="cpu")[0]
        if rc.boxes is not None and len(rc.boxes):
            cl = rc.boxes.cls.cpu().numpy().astype(int)
            cf = rc.boxes.conf.cpu().numpy()
            wh = rc.boxes.xywh.cpu().numpy()
            for c, q, s in zip(cl, cf, wh):
                (phones if c == PHONE else books).append(
                    {"f": int(f), "conf": round(float(q), 3),
                     "px": [round(float(s[2])), round(float(s[3]))]})
    cap.release()

    def q(a, ps=(5, 50, 95)):
        return {} if not len(a) else {f"p{p}": round(float(np.percentile(a, p)), 3) for p in ps}

    tot = sum(dirs.values()) or 1
    return {
        "file": path.name, "size": [w, h], "fps": round(fps, 2), "n_frames": nf,
        "dur_s": round(nf / fps, 1) if fps else None, "sampled": len(npers),
        "persons_per_frame": {"mean": round(float(np.mean(npers)), 2) if npers else 0,
                              "max": int(max(npers)) if npers else 0,
                              "min": int(min(npers)) if npers else 0},
        "person_h_px": q(heights), "n_person_obs": len(heights),
        "kp_conf_median": {JOINTS[j]: round(float(np.median(v)), 3) for j, v in kpc.items() if v},
        "kp_frac_above_0.5": {JOINTS[j]: round(float(np.mean(np.array(v) > 0.5)), 3)
                              for j, v in kpc.items() if v},
        "head_dir": {k: round(v / tot, 3) for k, v in sorted(dirs.items())},
        "head_unknown_frac": round(dirs.get("?", 0) / tot, 3),
        "yaw_abs": q(np.abs(yaws)), "down": q(downs),
        "n_cues_median": float(np.median(ncues)) if ncues else 0,
        "coco_phone_hits": len(phones), "coco_phone_examples": phones[:6],
        "coco_book_hits": len(books),
        "pose_latency_s": {"median": round(float(np.median(lat)), 3),
                           "p95": round(float(np.percentile(lat, 95)), 3)} if lat else {},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=1280)
    a = ap.parse_args()
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    from ultralytics import YOLO
    pose, coco = YOLO("yolo11n-pose.pt"), YOLO("yolo11n.pt")
    OUT.mkdir(parents=True, exist_ok=True)
    res = []
    for p in clips():
        r = probe(p, pose, coco, a.n, a.imgsz)
        res.append(r)
        print(json.dumps(r, indent=1), flush=True)
    (OUT / "td_probe.json").write_text(
        json.dumps({"imgsz": a.imgsz, "n_sampled": a.n, "clips": res}, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT / 'td_probe.json'}")


if __name__ == "__main__":
    main()
