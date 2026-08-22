"""Head-direction study + yolo11n fallback check, all through raw onnxruntime.

1. Cross-validates the keypoint-only head-direction estimator against 6DRepNet
   yaw on real frames, so the sign convention in MODELS.md is measured, not
   guessed.
2. Runs the exported yolo11n_320.onnx with a hand-written decode and compares
   the person count / boxes against yolox_tiny_416 on the same frames.
"""
import os

import cv2
import numpy as np
import onnxruntime as ort

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ASSETS = os.path.join(ROOT, 'android', 'app', 'src', 'main', 'assets')
OUT = os.path.join(ROOT, 'android', 'verify')
os.makedirs(OUT, exist_ok=True)

import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location(
    'v', os.path.join(ROOT, 'android', 'scripts', '03_verify_raw_onnx.py'))
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)

SIXD = os.path.join(OUT, 'sixdrepnet_224_rotmat.onnx')
YOLO11 = os.path.join(ASSETS, 'yolo11n_320.onnx')
HP_MEAN = np.float32([0.485, 0.456, 0.406])
HP_STD = np.float32([0.229, 0.224, 0.225])
KH, KW, HEAD_PAD = 0.42, 0.55, 0.25     # from notebooks/kaggle/examcheat_headpose

SO = ort.SessionOptions()
SO.log_severity_level = 3
SO.intra_op_num_threads = 4


# ---------------- 6DRepNet helpers (mirror headpose.py) --------------------
def head_box(bx, pad=HEAD_PAD):
    x1, y1, x2, y2 = bx
    s = min(KH * (y2 - y1), KW * (x2 - x1))
    cx, s2 = (x1 + x2) / 2, s * (1 + 2 * pad)
    return np.array([cx - s2 / 2, y1 - s * pad, cx + s2 / 2,
                     y1 - s * pad + s2]), float(s)


def hp_prep(bgr):
    x = cv2.resize(bgr, (224, 224),
                   interpolation=cv2.INTER_LINEAR)[:, :, ::-1].astype(np.float32)
    return ((x / 255.0 - HP_MEAN) / HP_STD).transpose(2, 0, 1)


def euler_from_rotmat(R):
    """Same maths as sixdrepnet.utils.compute_euler_angles_from_rotation_matrices,
    in numpy. Returns (pitch, yaw, roll) in degrees."""
    R = np.asarray(R, dtype=np.float64)
    sy = np.sqrt(R[:, 0, 0] ** 2 + R[:, 1, 0] ** 2)
    singular = sy < 1e-6
    x = np.arctan2(R[:, 2, 1], R[:, 2, 2])
    y = np.arctan2(-R[:, 2, 0], sy)
    z = np.arctan2(R[:, 1, 0], R[:, 0, 0])
    xs = np.arctan2(-R[:, 1, 2], R[:, 1, 1])
    zs = np.zeros_like(z)
    x = np.where(singular, xs, x)
    z = np.where(singular, zs, z)
    return np.stack([x, y, z], 1) * 180.0 / np.pi


# ---------------- keypoint-only head direction ----------------------------
def gaze_from_kpts(k, s, thr=0.35):
    """Signed horizontal look direction in IMAGE space.
    positive = face points toward image-right (= the subject's own left).
    Returns dict with the two independent estimators + a discrete label."""
    d = {'nose_off': None, 'ear_ratio': None, 'label': 'unknown'}
    if s[0] < thr:
        return d
    if s[5] >= thr and s[6] >= thr:
        mid = 0.5 * (k[5][0] + k[6][0])
        sw = abs(k[5][0] - k[6][0]) + 1e-6
        d['nose_off'] = float((k[0][0] - mid) / sw)
    lv, rv = s[3] >= thr, s[4] >= thr
    if lv and rv:
        dl = np.linalg.norm(k[0] - k[3])
        dr = np.linalg.norm(k[0] - k[4])
        d['ear_ratio'] = float((dr - dl) / (dr + dl + 1e-6))
        d['label'] = 'front'
    elif lv and not rv:
        d['label'] = 'image_left'    # only subject's LEFT ear -> turned to own right
    elif rv and not lv:
        d['label'] = 'image_right'
    else:
        d['label'] = 'away/down'
    return d


# ---------------- yolo11n raw decode --------------------------------------
def y11_preprocess(img, size=320, pad=114):
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(w * r), int(h * r)
    canvas = np.full((size, size, 3), pad, np.uint8)
    canvas[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    rgb = canvas[:, :, ::-1].astype(np.float32) / 255.0
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None]), r


def y11_postprocess(out, ratio, conf=0.25, iou=0.45, cls_id=0):
    """out: (1, 84, 2100). rows 0-3 = cx,cy,w,h in input px; 4..83 = class
    scores (already sigmoid)."""
    p = out[0]
    scores = p[4 + cls_id]
    keep = scores > conf
    if not keep.any():
        return np.zeros((0, 4)), np.zeros((0,))
    b, sc = p[:4, keep].T, scores[keep]
    xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2,
                     b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1) / ratio
    order = sc.argsort()[::-1]
    kept = []
    while order.size:
        i = order[0]
        kept.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(xyxy[i, 0], xyxy[order[1:], 0])
        yy1 = np.maximum(xyxy[i, 1], xyxy[order[1:], 1])
        xx2 = np.minimum(xyxy[i, 2], xyxy[order[1:], 2])
        yy2 = np.minimum(xyxy[i, 3], xyxy[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        a_i = (xyxy[i, 2] - xyxy[i, 0]) * (xyxy[i, 3] - xyxy[i, 1])
        a_o = ((xyxy[order[1:], 2] - xyxy[order[1:], 0])
               * (xyxy[order[1:], 3] - xyxy[order[1:], 1]))
        ovr = inter / (a_i + a_o - inter + 1e-9)
        order = order[1:][ovr <= iou]
    kept = np.array(kept)
    return xyxy[kept], sc[kept]


# --------------------------------------------------------------------------
FRAMES = [('DSC_0151.MOV', 0.0), ('DSC_0058.MOV', 0.5), ('DSC_0177.MOV', 0.5),
          ('c34.mp4', 0.5), ('g25.mp4', 0.5)]


def main():
    det = ort.InferenceSession(V.DET_ONNX, SO, providers=['CPUExecutionProvider'])
    pose = ort.InferenceSession(V.POSE_ONNX, SO, providers=['CPUExecutionProvider'])
    y11 = ort.InferenceSession(YOLO11, SO, providers=['CPUExecutionProvider'])
    hp = (ort.InferenceSession(SIXD, SO, providers=['CPUExecutionProvider'])
          if os.path.exists(SIXD) else None)
    print('6DRepNet session:', 'loaded' if hp else 'MISSING (skipping)')

    pairs = []   # (sixd_yaw, nose_off, ear_ratio)
    for name, frac in FRAMES:
        path = os.path.join(ROOT, 'samples', 'examcheat_probe', name)
        cap = cv2.VideoCapture(path)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if n > 1:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * frac))
        ok, frame = cap.read()
        cap.release()
        if not ok:
            print(f'{name}: unreadable')
            continue

        blob, ratio = V.det_preprocess(frame)
        dets, labels = det.run(['dets', 'labels'], {'input': blob})
        boxes, bscores = V.det_postprocess(dets, labels, ratio)

        b11, r11 = y11_preprocess(frame)
        o11 = y11.run(None, {'images': b11})[0]
        boxes11, sc11 = y11_postprocess(o11, r11)
        print(f'\n=== {name} @{frac} {frame.shape[1]}x{frame.shape[0]}: '
              f'yolox_tiny416={len(boxes)} persons, yolo11n320={len(boxes11)} '
              f'persons')

        if len(boxes) == 0:
            continue
        centers, scales, blobs = [], [], []
        for b in boxes:
            c, s = V.bbox_to_center_scale(b)
            x, _, _ = V.pose_preprocess(frame, c, s)
            centers.append(c)
            scales.append(s)
            blobs.append(x)
        sx, sy = pose.run(['simcc_x', 'simcc_y'],
                          {'input': np.ascontiguousarray(np.stack(blobs))})
        kpts, vals = V.simcc_decode(sx, sy, np.array(centers), np.array(scales))

        # 6DRepNet on the geometric head crops
        yaws = [None] * len(boxes)
        if hp is not None:
            tens, idx = [], []
            for i, b in enumerate(boxes):
                hb, s = head_box(b)
                x1, y1, x2, y2 = (int(round(v)) for v in hb)
                H, W = frame.shape[:2]
                crop = frame[max(0, y1):min(H, y2), max(0, x1):min(W, x2)]
                if crop.size == 0 or min(crop.shape[:2]) < 8:
                    continue
                tens.append(hp_prep(crop))
                idx.append(i)
            if tens:
                arr = np.ascontiguousarray(np.stack(tens))
                R = hp.run(['rotmat'], {'input': arr})[0]
                Rf = hp.run(['rotmat'], {'input': arr[:, :, :, ::-1].copy()})[0]
                e, ef = euler_from_rotmat(R), euler_from_rotmat(Rf)
                for j, i in enumerate(idx):
                    yaws[i] = (float(e[j, 1]), float(abs(e[j, 1] + ef[j, 1])))

        vis = frame.copy()
        for i, (b, k, v) in enumerate(zip(boxes, kpts, vals)):
            g = gaze_from_kpts(k, v)
            yw = yaws[i]
            no = f'{g["nose_off"]:+.2f}' if g['nose_off'] is not None else '  n/a'
            er = f'{g["ear_ratio"]:+.2f}' if g['ear_ratio'] is not None else '  n/a'
            ys = (f'yaw={yw[0]:+6.1f} fliperr={yw[1]:5.1f}' if yw else 'yaw=  n/a')
            print(f'  p{i}: {ys}  nose_off={no} ear_ratio={er} '
                  f'label={g["label"]:<12} nose_s={v[0]:.2f} '
                  f'ears={v[3]:.2f}/{v[4]:.2f}')
            if yw and yw[1] < 15 and g['nose_off'] is not None:
                pairs.append((yw[0], g['nose_off'], g['ear_ratio']))
            cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])),
                          (0, 200, 255), 2)
            for a, c in V.SKEL:
                if v[a] > .35 and v[c] > .35:
                    cv2.line(vis, tuple(k[a].astype(int)), tuple(k[c].astype(int)),
                             (0, 255, 0), 2)
            for t in range(17):
                if v[t] > .35:
                    cv2.circle(vis, tuple(k[t].astype(int)), 3,
                               (0, 0, 255) if t <= 4 else (255, 128, 0), -1)
            if v[0] > .35:
                txt = f'{g["label"]} {no}'
                if yw:
                    txt += f' | 6D y{yw[0]:+.0f}'
                cv2.putText(vis, txt, (int(k[0][0]) - 50, int(k[0][1]) - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 2)
        for b in boxes11:
            cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])),
                          (255, 0, 255), 1)
        p = os.path.join(OUT, f'headdir_{os.path.splitext(name)[0]}.jpg')
        cv2.imwrite(p, vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f'  wrote {p}  (orange=yolox_tiny, magenta=yolo11n320)')

    if len(pairs) > 3:
        a = np.array(pairs, dtype=object)
        yaw = np.array([p[0] for p in pairs])
        noff = np.array([p[1] for p in pairs])
        both = [p for p in pairs if p[2] is not None]
        print(f'\n=== sign / agreement study over {len(pairs)} reliable heads '
              f'(6DRepNet flip-err < 15 deg) ===')
        print(f'  corr(sixd_yaw, nose_off)   = '
              f'{np.corrcoef(yaw, noff)[0,1]:+.3f}   '
              f'(negative => +yaw means face points image-LEFT)')
        print(f'  corr(sin(sixd_yaw), nose_off) = '
              f'{np.corrcoef(np.sin(np.deg2rad(yaw)), noff)[0,1]:+.3f}')
        if len(both) > 3:
            y2 = np.array([p[0] for p in both])
            er = np.array([p[2] for p in both])
            print(f'  corr(sixd_yaw, ear_ratio)  = '
                  f'{np.corrcoef(y2, er)[0,1]:+.3f}   over {len(both)} heads '
                  f'with both ears visible')
        big = np.abs(yaw) > 20
        if big.any():
            print(f'  heads with |yaw|>20: n={big.sum()}, '
                  f'sign agreement (sign(nose_off) == -sign(yaw)) = '
                  f'{(np.sign(noff[big]) == -np.sign(yaw[big])).mean():.2f}')
        print(f'  yaw range [{yaw.min():+.0f},{yaw.max():+.0f}]  '
              f'nose_off range [{noff.min():+.2f},{noff.max():+.2f}]')


if __name__ == '__main__':
    main()
