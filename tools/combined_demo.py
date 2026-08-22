"""ALL FOUR detection stages layered on ONE frame -- the hero visual. Writes into
reports/demo35_combined/ only.

    L1 students  yolo11n-pose + ByteTrack   person box + a track id that survives frames
    L2 heads     geometry x keypoints       one head box per student (pipeline.pose_overlay.head_box)
    L3 head pose 6DRepNet (sixdrepnet)      yaw/pitch numbers + the model's own gaze arrow
    L4 skeleton  RTMPose via rtmlib         COCO-17 body keypoints

THREE MODELS, ZERO MATCHING STEPS. Every layer is keyed on the SAME detection row, so no layer can
be attached to the wrong student -- which is the failure that would quietly ruin this frame:
    yolo11n-pose.track() -> row i = (box_i, tid_i, yolo_kp_i)
    head_box(box_i, yolo_kp_i)                 -> head_i           (same row)
    RTMPose(frame, bboxes=[box_i ...])         -> rtm_kp_i         (rtmlib is row-aligned to bboxes)
    6DRepNet(crop of head_i)                   -> yaw_i, pitch_i   (same row)
Phase 3.3 instead ran a detector and a pose model separately and paired them by keypoint
containment; that pairing is the step deleted here.

WHY BOTH yolo11n-pose AND RTMPose. RTMPose draws L4 because it was asked for, but the head-direction
WORD on each label comes from head_dir() on the yolo keypoints, whose thresholds (KP_CONF 0.5,
EAR_CONF 0.45) were measured against yolo11n-pose confidences on this corpus and are not transferable
to RTMPose's SimCC scores. Running both also buys a free cross-check -- kp_agree_px in the report is
the median yolo-vs-RTMPose distance on nose+shoulders -- and costs ~0.05 s/frame, which is nothing
next to 6DRepNet. Both per-model costs are measured and reported separately.

6DRepNet IS DRAWN BUT NOT TRUSTED. reports/k_headpose/phase3_headpose.json fails it on its own
label-free mirror test (yaw(flip) must equal -yaw): 25.5 deg median disagreement overall, 44.0 deg on
<40 px heads, and only phase V4 passes. This runner reruns that same mirror probe live, per head, and
any head over FLIP_WARN is drawn `~y+35` instead of `y+35`. It also flags with `!` the heads where
6DRepNet and the keypoint heuristic disagree about which SIDE the face is turned (their yaw signs are
opposite by convention -- see pose_overlay.py). Nothing here silently presents a guess as a
measurement.

    export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
    export YOLO_CONFIG_DIR="C:/Users/kaush/Downloads/Dristi/.cache/ultralytics"
    "C:/Program Files/Python314/python.exe" tools/combined_demo.py samples/speedtest/DSC_0098.MOV \
        --start-frac 0.5 --max-frames 14
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "false")   # never let a demo pip-install anything
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")    # CPU-only box; keep it explicit

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.pose_overlay import (FLIP_WARN, KP_CONF, L_SHO, NOSE, R_SHO,      # noqa: E402
                                  HeadTracker, draw_combined_frame, expand, head_box, head_dir,
                                  hp_dir)

PERSON = 0                                     # verified COCO id for this project
UNOPENABLE = {"DSC_0033.MOV", "DSC_0037.MOV"}  # truncated, no moov atom -- OpenCV cannot open them
MIN_WT_BYTES = 5_000_000                       # healthy yolo11n-pose.pt is 6,255,593 B
HP_CKPT_BYTES = 157_315_191                    # 6DRepNet 300W-LP; both mirrors serve exactly this
HF_REPO, HF_FILE = "osanseviero/6DRepNet_300W_LP_AFLW2000", "model.pth"
MEAN, STD = np.float32([0.485, 0.456, 0.406]), np.float32([0.229, 0.224, 0.225])
# rtmlib's own model zoo entries (rtmlib.Body.MODE), named here so the choice is auditable and so
# nothing is downloaded that the run does not use.
RTM = {"lightweight": ("rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504", (192, 256)),
       "balanced": ("rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504", (192, 256)),
       "wholebody": ("rtmw-dw-l-m_simcc-cocktail14_270e-256x192_20231122", (192, 256))}
RTM_URL = {"lightweight": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/",
           "balanced": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/",
           "wholebody": "https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/"}


def check_weights(p: str, need: int = MIN_WT_BYTES) -> str:
    """A missing or truncated checkpoint is a STOP, not a warning: YOLO() silently accepts a path
    that does not exist (it falls back to resolving the basename and re-downloading), so the log
    would name a file that was never opened -- and reports/k_headpose once shipped a 0-byte
    yolo11n.pt with a full report written on top of it. Both failures are documented in
    notebooks/kaggle/examcheat_headpose/headpose.py; this refuses instead of warning."""
    q = Path(p)
    if not q.exists():
        raise FileNotFoundError(f"weights not on disk: {p}")
    n = q.stat().st_size
    if n < need:
        raise OSError(f"weights truncated: {p} is {n} B, need >= {need} B")
    return p


def load_headpose():
    """-> (net.eval(), euler_fn, provenance). HF mirror, byte-size checked, exactly as headpose.py."""
    import torch
    from sixdrepnet import SixDRepNet
    import sixdrepnet.utils as U
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(HF_REPO, HF_FILE)
    check_weights(path, HP_CKPT_BYTES)         # strict: a short .pth makes every angle meaningless
    net = SixDRepNet(gpu_id=-1, dict_path=path).model.eval()   # strict load == the deploy form
    return net, U.compute_euler_angles_from_rotation_matrices, {
        "arch": "SixDRepNet RepVGG-B1g2 deploy", "source": f"hf:{HF_REPO}/{HF_FILE}",
        "bytes": os.path.getsize(path), "bytes_match": os.path.getsize(path) == HP_CKPT_BYTES}


def load_rtmpose(mode: str):
    """rtmlib RTMPose fed OUR boxes, not rtmlib's bundled RTMDet: the boxes must be the tracked
    person boxes or the skeleton would belong to a different detection than the id and the head."""
    from rtmlib import RTMPose
    stem, insz = RTM[mode]
    url = RTM_URL[mode] + stem + ".zip"
    m = RTMPose(url, model_input_size=insz, backend="onnxruntime", device="cpu")
    cache = Path.home() / ".cache/rtmlib/hub/checkpoints" / f"{stem}.onnx"
    return m, {"model": stem, "input_size": list(insz), "backend": "onnxruntime cpu",
               "onnx_bytes": cache.stat().st_size if cache.exists() else None}


def prep(bgr):
    """headpose.py's preprocessing: the crop is already square so cv2 resize == the package's
    Resize(224)+CenterCrop(224), without a PIL round-trip per head."""
    x = cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_LINEAR)[:, :, ::-1].astype(np.float32)
    return ((x / 255.0 - MEAN) / STD).transpose(2, 0, 1)


def headpose_batch(frame, boxes, net, euler, mirror: bool = True, batch: int = 16):
    """-> list of {"yaw","pitch","roll"[,"flip_yaw_err","flip_pitch_err"]} or None per box.

    `mirror` reruns every crop flipped. A correct model must give yaw(flip) = -yaw, which is the ONLY
    per-head error estimate available without ground truth -- 6DRepNet has no confidence output and
    no abstain path, so it returns three angles for literally any 224x224 tensor (it returned
    yaw 51-61 deg on random noise when this was checked). It doubles the cost of the layer, so the
    caller can turn it off; when it is off, no `~` warning can be drawn and the report says so.
    """
    import torch
    H, W = frame.shape[:2]
    out: list[dict | None] = [None] * len(boxes)
    idx, tens = [], []
    for i, bx in enumerate(boxes):
        x1, y1, x2, y2 = (int(round(float(q))) for q in bx)
        c = frame[max(0, y1):min(H, y2), max(0, x1):min(W, x2)]
        if c.size == 0 or min(c.shape[:2]) < 8:    # crop fell outside the frame, or is degenerate
            continue
        idx.append(i)
        tens.append(prep(c))
    if not tens:
        return out
    x = torch.from_numpy(np.stack(tens))
    with torch.no_grad():
        ang = np.concatenate([(euler(net(x[i:i + batch])) * 180 / np.pi).cpu().numpy()
                              for i in range(0, len(x), batch)])
        flp = np.concatenate([(euler(net(torch.flip(x[i:i + batch], dims=[3]))) * 180 / np.pi)
                              .cpu().numpy() for i in range(0, len(x), batch)]) if mirror else None
    for k, i in enumerate(idx):
        p, y, ro = (float(q) for q in ang[k])
        if any(np.isnan(q) for q in (p, y, ro)):
            continue                                # NaN is the one thing that is not an angle
        r = {"yaw": round(y, 1), "pitch": round(p, 1), "roll": round(ro, 1)}
        if flp is not None:
            pf, yf, _ = (float(q) for q in flp[k])
            r["flip_yaw_err"] = round(abs(y + yf), 1)
            r["flip_pitch_err"] = round(abs(p - pf), 1)
        out[i] = r
    return out


def head_strip(frame, insts, cell: int = 150, max_n: int = 9):
    """Zoomed head crops with both estimators' verdicts side by side. THE verification artifact: a
    64-140 px head is unreadable in a 1920x1080 still, so "is this student really facing left" can
    only be checked here, not on the hero frame."""
    tiles = []
    for d in sorted((q for q in insts if q.get("head_box") is not None),
                    key=lambda q: -q["head_px"])[:max_n]:
        # expand(): show the reviewer exactly the crop 6DRepNet was given, not the tighter box the
        # frame draws -- otherwise "the angle looks wrong" cannot be separated from "the crop was".
        x1, y1, x2, y2 = (int(round(float(q))) for q in expand(d["head_box"]))
        H, W = frame.shape[:2]
        c = frame[max(0, y1):min(H, y2), max(0, x1):min(W, x2)]
        if c.size == 0 or min(c.shape[:2]) < 8:
            continue
        t = np.zeros((cell + 42, cell, 3), np.uint8)
        t[:cell] = cv2.resize(c, (cell, cell), interpolation=cv2.INTER_CUBIC)
        hp, hd = d.get("hp"), (d.get("head") or {"dir": "?"})
        agree = hp is not None and hd["dir"] in ("LEFT", "RIGHT") \
            and hp_dir(hp["yaw"], hp["pitch"]) == hd["dir"]
        cv2.putText(t, f"ID{d['tid']} {d['head_px']:.0f}px {d['head_src']}", (4, cell + 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(t, (f"6DRep y{hp['yaw']:+.0f} p{hp['pitch']:+.0f} "
                        f"fe{hp.get('flip_yaw_err', float('nan')):.0f}") if hp else "6DRep -",
                    (4, cell + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (120, 120, 255) if (hp and hp.get("flip_yaw_err", 0) > FLIP_WARN)
                    else (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(t, f"kp {hd['dir']}" + ("  =" if agree else "")
                    + (f"  6DRep says {hp_dir(hp['yaw'], hp['pitch'])}"
                       if (hp and not agree) else ""),
                    (4, cell + 39), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (0, 255, 0) if agree else (0, 165, 255), 1, cv2.LINE_AA)
        tiles.append(t)
    return np.hstack(tiles) if tiles else None


def run(video: str, out_dir: str = "reports/demo35_combined", weights: str = "yolo11n-pose.pt",
        rtm_mode: str = "lightweight", imgsz: int = 1280, conf: float = 0.25, stride: int = 2,
        start_frac: float = 0.0, max_frames: int = 14, n_jpgs: int = 3, mirror: bool = True,
        hold_s: float = 0.5, tag: str = "", threads: int = 0) -> dict:
    name = Path(video).name
    if name in UNOPENABLE:
        raise ValueError(f"{name} is truncated (no moov atom); OpenCV cannot open it")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    import torch
    if threads:
        torch.set_num_threads(threads)
        cv2.setNumThreads(threads)
    from ultralytics import YOLO
    wp = str(ROOT / weights) if not Path(weights).exists() else weights
    det = YOLO(check_weights(wp))
    used = check_weights(str(getattr(det, "ckpt_path", "") or wp))   # what YOLO actually OPENED
    print(f"  yolo   {used} ({Path(used).stat().st_size} B)", flush=True)
    pose, rtm_prov = load_rtmpose(rtm_mode)
    print(f"  rtm    {rtm_prov}", flush=True)
    net, euler, hp_prov = load_headpose()
    print(f"  6DRep  {hp_prov}  torch_threads={torch.get_num_threads()}", flush=True)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{tag or 'combined'}_{Path(video).stem}"
    ht = HeadTracker(hold_s=hold_s)
    f0 = int(max(0, n_src * start_frac)) if n_src > 0 else 0
    keep = [f0 + i * stride for i in range(max_frames)]
    if n_src > 0:
        keep = [f for f in keep if f < n_src]
    kset, last = set(keep), (keep[-1] if keep else -1)
    picks = set(np.linspace(0, len(keep) - 1, min(n_jpgs, len(keep))).astype(int).tolist()) \
        if keep else set()
    out_fps = max(1.0, fps / max(1, stride))
    vw = cv2.VideoWriter(str(out / f"{stem}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (W, H))
    buf, skbuf = np.empty((H, W, 3), np.uint8), np.empty((H, W, 3), np.uint8)

    lat = {k: [] for k in ("yolo", "rtm", "hp", "draw", "frame")}
    per_frame, jpgs = [], []
    dir_tally: dict[str, int] = {}
    flips, head_pxs, agree, disagree, src_tally = [], [], 0, 0, {"kp": 0, "geom": 0}
    kp_agree: list[float] = []
    hero = None                                   # best frame: most students, then most heads
    n, f, t0 = 0, f0 - 1, time.time()
    if f0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        f = f0 - 1
    while keep:
        if not cap.grab() or f + 1 > last:
            break
        f += 1
        if f not in kset:
            continue                              # grab() without retrieve(): decode skipped
        ok, fr = cap.retrieve()
        if not ok:
            break                                 # 47% of V5 truncates early; stop cleanly
        t_s, tf = (f / fps if fps else float(f)), time.perf_counter()

        t = time.perf_counter()                   # ---- L1 students: boxes + track ids + yolo kpts
        r = det.track(fr, persist=True, tracker="bytetrack.yaml", classes=[PERSON], imgsz=imgsz,
                      conf=conf, device="cpu", verbose=False)[0]
        lat["yolo"].append(time.perf_counter() - t)
        b = r.boxes
        xy = b.xyxy.cpu().numpy() if (b is not None and len(b)) else np.zeros((0, 4), np.float32)
        cf = b.conf.cpu().numpy() if len(xy) else np.zeros(0, np.float32)
        tid = (b.id.cpu().numpy().astype(int) if (len(xy) and b.id is not None)
               else np.arange(len(xy)))
        ykd = (r.keypoints.data.cpu().numpy() if (len(xy) and r.keypoints is not None)
               else np.zeros((len(xy), 17, 3), np.float32))

        t = time.perf_counter()                   # ---- L4 skeleton: RTMPose on OUR boxes
        rkp = rsc = None
        if len(xy):
            rkp, rsc = pose(fr, bboxes=[[float(q) for q in row] for row in xy])
            rkp, rsc = np.asarray(rkp, np.float32), np.asarray(rsc, np.float32)
        lat["rtm"].append(time.perf_counter() - t)

        insts, hboxes = [], []                    # ---- L2 heads: one box per student, same row
        for i in range(len(xy)):
            ykp, ysc = ykd[i][:, :2], ykd[i][:, 2]
            hb, hpx, src = head_box(xy[i], ykp, ysc)
            hboxes.append(expand(hb))             # DRAW the tight box, FEED 6DRepNet the padded one
            src_tally[src] += 1
            head_pxs.append(round(hpx, 1))
            hd = head_dir(ykp, ysc)
            insts.append({"f": f, "tid": int(tid[i]), "conf": round(float(cf[i]), 3),
                          "xyxy": [round(float(q), 1) for q in xy[i]],
                          "head_box": hb, "head_px": hpx, "head_src": src,
                          "kp": rkp[i] if rkp is not None and i < len(rkp) else None,
                          "kp_conf": rsc[i] if rsc is not None and i < len(rsc) else None,
                          "head": hd, "state": ht.update(int(tid[i]), t_s, hd)})
            dir_tally[hd["dir"]] = dir_tally.get(hd["dir"], 0) + 1
            if insts[-1]["kp"] is not None:       # free cross-check: do the two pose models agree?
                for j in (NOSE, L_SHO, R_SHO):
                    if ysc[j] > KP_CONF and insts[-1]["kp_conf"][j] > KP_CONF:
                        kp_agree.append(float(np.hypot(*(ykp[j] - insts[-1]["kp"][j]))))

        t = time.perf_counter()                   # ---- L3 head pose: 6DRepNet, batched
        for d, hp in zip(insts, headpose_batch(fr, hboxes, net, euler, mirror)):
            d["hp"] = hp
            if hp is None:
                continue
            if "flip_yaw_err" in hp:
                flips.append(hp["flip_yaw_err"])
            if d["head"]["dir"] in ("LEFT", "RIGHT"):
                if hp_dir(hp["yaw"], hp["pitch"]) == d["head"]["dir"]:
                    agree += 1
                elif hp_dir(hp["yaw"], hp["pitch"]) in ("LEFT", "RIGHT"):
                    disagree += 1
        lat["hp"].append((time.perf_counter() - t) / max(1, len(insts)))

        t = time.perf_counter()
        v = draw_combined_frame(fr, insts, tag=f"{stem} f{f}", t_s=t_s, out=buf, sk=skbuf)
        lat["draw"].append((time.perf_counter() - t) * 1000.0)
        vw.write(v)
        lat["frame"].append(time.perf_counter() - tf)

        n_hp = sum(d.get("hp") is not None for d in insts)
        # HERO CHOICE, in priority order: fewest DUPLICATE tracks, then most students, then most
        # students visibly TURNED, then most angles, then the biggest single turn.
        #  - duplicates first because two IDs on one student discredits the demo exactly as fast as a
        #    missed student, and ByteTrack does hand out a second id when a bowed torso splits: the
        #    frame that scored highest on students alone had 14 boxes over 13 people.
        #  - turned next because ~9 of 12 students are heads-down writing on any given frame of this
        #    clip. That is correct behaviour, but a frame where somebody is looking at a neighbour is
        #    the one that shows the head-pose layer doing work.
        bx = np.array([d.get("xyxy_raw", d["xyxy"]) for d in insts], np.float32).reshape(-1, 4)
        n_dup = 0
        for i in range(len(bx)):
            for j in range(i + 1, len(bx)):
                iw = max(0.0, min(bx[i][2], bx[j][2]) - max(bx[i][0], bx[j][0]))
                ih = max(0.0, min(bx[i][3], bx[j][3]) - max(bx[i][1], bx[j][1]))
                a_i = (bx[i][2] - bx[i][0]) * (bx[i][3] - bx[i][1])
                a_j = (bx[j][2] - bx[j][0]) * (bx[j][3] - bx[j][1])
                inter = iw * ih
                # IoU *or* near-containment: a duplicate is often a small box inside a big one.
                n_dup += (inter / max(1.0, a_i + a_j - inter) > 0.5
                          or inter / max(1.0, min(a_i, a_j)) > 0.80)
        ang = [(round(float(d["hp"]["yaw"])), round(float(d["hp"]["pitch"])))
               for d in insts if d.get("hp") is not None]
        n_lat = sum(hp_dir(y_, p_) in ("LEFT", "RIGHT") for y_, p_ in ang)
        mx_yaw = max((abs(y_) for y_, _ in ang), default=0)
        key = (-n_dup, len(insts), n_lat, n_hp, mx_yaw)
        if hero is None or key > hero[0]:
            hero = (key, f, v.copy(), fr.copy(), [dict(d) for d in insts])
        if n in picks:
            jp = out / f"{stem}_f{f:05d}.jpg"
            cv2.imwrite(str(jp), v, [cv2.IMWRITE_JPEG_QUALITY, 92])
            jpgs.append(str(jp))
        per_frame.append({"f": f, "t_s": round(t_s, 3), "n": len(insts), "n_hp": n_hp,
                          "n_lateral": n_lat, "max_abs_yaw": mx_yaw, "n_dup_boxes": n_dup,
                          "ids": [d["tid"] for d in insts],
                          "dirs": [f"{d['tid']}:{d['head']['dir']}" for d in insts],
                          "yaw6d": [None if d.get("hp") is None else d["hp"]["yaw"]
                                    for d in insts],
                          "turns": [d["tid"] for d in insts
                                    if (d.get("state") or {}).get("sustained")]})
        n += 1
        print(f"  f{f} students={len(insts)} heads={n_hp} turned={n_lat} dup={n_dup} "
              f"{lat['frame'][-1]:.2f}s ({time.time() - t0:.0f}s total)", flush=True)
    cap.release()
    vw.release()
    if n == 0:
        raise ValueError(f"{video} opened but yielded zero drawn frames")

    # ---- the hero still + its verification strip ------------------------------------------------
    (hkey, hf, hv, hraw, hins) = hero
    png = out / f"{stem}_HERO_f{hf:05d}.png"
    cv2.imwrite(str(png), hv, [cv2.IMWRITE_PNG_COMPRESSION, 4])
    hjpg = out / f"{stem}_HERO_f{hf:05d}.jpg"
    cv2.imwrite(str(hjpg), hv, [cv2.IMWRITE_JPEG_QUALITY, 95])
    strip = head_strip(hraw, hins)
    sp = None
    if strip is not None:
        sp = out / f"{stem}_HEADS_f{hf:05d}.jpg"
        cv2.imwrite(str(sp), strip, [cv2.IMWRITE_JPEG_QUALITY, 95])

    def q(a, p):
        return round(float(np.percentile(a, p)), 3) if len(a) else None

    rep = {
        "video": str(video), "size": [W, H], "src_fps": round(fps, 3), "src_frames": n_src,
        "start_frame": f0, "stride": stride, "n_frames_drawn": n, "out_fps": round(out_fps, 3),
        "models": {"L1_students": {"weights": used, "bytes": Path(used).stat().st_size,
                                   "imgsz": imgsz, "conf": conf, "tracker": "bytetrack.yaml"},
                   "L2_heads": {"size": "clamp(max(1.35*head-kpt span, 0.52*shoulder span), "
                                        "[0.55,1.25] x min(0.42h,0.55w))",
                                "centre": "mean of confident nose/eyes/ears, lifted 0.14*size",
                                "drawn": "tight box (side == head_px)",
                                "fed_to_6DRepNet": "expand(box, 0.25)"},
                   "L3_headpose": hp_prov, "L4_pose": {"rtm_mode": rtm_mode, **rtm_prov}},
        "n_instances": sum(p["n"] for p in per_frame),
        "n_with_angle": sum(p["n_hp"] for p in per_frame),
        "track_ids": sorted(ht.h), "n_track_ids": len(ht.h),
        "head_box_source": src_tally,
        "head_px": {"median": q(head_pxs, 50), "p05": q(head_pxs, 5), "p95": q(head_pxs, 95),
                    "min": round(min(head_pxs), 1) if head_pxs else None,
                    "n_lt_40": int(sum(v < 40 for v in head_pxs))},
        "dir_counts": dir_tally,
        # The honesty block. mirror_flip_yaw_err is 6DRepNet's own label-free self-check; agreement
        # is against the keypoint heuristic, which is the estimator this corpus actually validated.
        "reliability": {
            "mirror": mirror,
            "flip_yaw_err_median": q(flips, 50), "flip_yaw_err_p90": q(flips, 90),
            "frac_flip_err_gt15": round(float(np.mean(np.array(flips) > FLIP_WARN)), 3)
            if flips else None,
            "lateral_agree": agree, "lateral_disagree": disagree,
            "lateral_agree_pct": round(100 * agree / max(1, agree + disagree), 1),
            "yolo_vs_rtmpose_px": {"median": q(kp_agree, 50), "p90": q(kp_agree, 90),
                                   "n": len(kp_agree)}},
        "latency_s": {f"{k}_median": q(vals, 50) for k, vals in lat.items() if k != "draw"}
        | {f"{k}_p95": q(vals, 95) for k, vals in lat.items() if k != "draw"}
        | {"draw_ms_median": q(lat["draw"], 50), "draw_ms_p95": q(lat["draw"], 95),
           "yolo_warmup_first": round(lat["yolo"][0], 3),
           "note": "hp_* is PER HEAD (batched); yolo/rtm/frame are per FRAME"},
        "wall_s": round(time.time() - t0, 1),
        "hero_frame": hf, "hero_png": str(png), "hero_jpg": str(hjpg),
        "hero_why": dict(zip(("neg_dup_boxes", "n_students", "n_turned", "n_with_angle",
                              "max_abs_yaw"), hkey)),
        "head_strip": str(sp) if sp else None,
        "mp4": str(out / f"{stem}.mp4"), "jpgs": jpgs, "per_frame": per_frame}
    (out / f"{stem}.json").write_text(json.dumps(rep, indent=1))
    rep["json"] = str(out / f"{stem}.json")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--out", default="reports/demo35_combined")
    ap.add_argument("--weights", default="yolo11n-pose.pt")
    ap.add_argument("--rtm-mode", default="lightweight", choices=sorted(RTM))
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--start-frac", type=float, default=0.0)
    ap.add_argument("--max-frames", type=int, default=14, help="DRAWN frames -- 6DRepNet is "
                                                              "~0.4 s per head on this CPU")
    ap.add_argument("--jpgs", type=int, default=3)
    ap.add_argument("--no-mirror", action="store_true",
                    help="skip 6DRepNet's flip self-check (halves L3 cost, loses the ~ warning)")
    ap.add_argument("--hold-s", type=float, default=0.5)
    ap.add_argument("--tag", default="")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()

    rep = run(a.video, a.out, a.weights, a.rtm_mode, a.imgsz, a.conf, a.stride, a.start_frac,
              a.max_frames, a.jpgs, not a.no_mirror, a.hold_s, a.tag, a.threads)
    L, R = rep["latency_s"], rep["reliability"]
    print(f"\n{Path(rep['video']).name}: {rep['n_frames_drawn']} frames, {rep['n_instances']} "
          f"student-instances, {rep['n_track_ids']} track ids, in {rep['wall_s']}s")
    print(f"  per frame: yolo {L['yolo_median']}s + rtmpose {L['rtm_median']}s + 6DRepNet "
          f"{L['hp_median']}s/head + draw {L['draw_ms_median']}ms = {L['frame_median']}s total")
    print(f"  head px: median {rep['head_px']['median']} p05 {rep['head_px']['p05']} "
          f"({rep['head_px']['n_lt_40']} heads < 40 px)  box source {rep['head_box_source']}")
    print(f"  6DRepNet mirror self-check: median {R['flip_yaw_err_median']} deg, p90 "
          f"{R['flip_yaw_err_p90']} deg, {R['frac_flip_err_gt15']} of heads > {FLIP_WARN} deg")
    print(f"  6DRepNet vs keypoint heuristic on LEFT/RIGHT: {R['lateral_agree']} agree / "
          f"{R['lateral_disagree']} disagree ({R['lateral_agree_pct']}%)")
    print(f"  yolo11n-pose vs RTMPose keypoints: median {R['yolo_vs_rtmpose_px']['median']} px "
          f"(n={R['yolo_vs_rtmpose_px']['n']})")
    print(f"  dirs {rep['dir_counts']}")
    print(f"  hero f{rep['hero_frame']} chosen because {rep['hero_why']}; runners-up "
          + ", ".join(f"f{p['f']}(n={p['n']},turned={p['n_lateral']},dup={p['n_dup_boxes']})"
                      for p in sorted(rep["per_frame"], reverse=True,
                                      key=lambda p: (-p["n_dup_boxes"], p["n"], p["n_lateral"],
                                                     p["n_hp"]))[1:4]))
    for k in ("hero_png", "hero_jpg", "head_strip", "mp4", "json"):
        print(f"  -> {rep[k]}")
    for j in rep["jpgs"]:
        print(f"  -> {j}")


if __name__ == "__main__":
    main()
