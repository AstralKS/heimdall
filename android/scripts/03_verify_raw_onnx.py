"""ACCEPTANCE TEST: run the shipped ONNX files through raw onnxruntime only
(no rtmlib wrappers), using the exact pre/post-processing documented in
android/MODELS.md, and draw the result.

Usage:
  "C:/Program Files/Python314/python.exe" android/scripts/03_verify_raw_onnx.py
"""
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ASSETS = os.path.join(ROOT, 'android', 'app', 'src', 'main', 'assets')
OUT_DIR = os.path.join(ROOT, 'android', 'verify')
os.makedirs(OUT_DIR, exist_ok=True)

DET_ONNX = os.path.join(ASSETS, 'yolox_tiny_416_person.onnx')
POSE_ONNX = os.path.join(ASSETS, 'rtmpose_s_256x192_body17.onnx')
VIDEO = os.path.join(ROOT, 'samples', 'examcheat_probe', 'DSC_0151.MOV')

DET_SIZE = (416, 416)          # (h, w)
POSE_W, POSE_H = 192, 256      # model input W, H
SIMCC_SPLIT = 2.0
PAD_VALUE = 114
DET_SCORE_THR = 0.4

# ImageNet mean/std as used by rtmlib RTMPose (applied channel-wise to the
# array as stored -- see MODELS.md "channel order" note).
MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


# --------------------------------------------------------------------------
# detector
# --------------------------------------------------------------------------
def det_preprocess(img):
    """Letterbox to 416x416, top-left aligned, pad 114. Returns NCHW float32
    BGR 0-255 and the scale ratio."""
    h, w = img.shape[:2]
    ratio = min(DET_SIZE[0] / h, DET_SIZE[1] / w)
    nw, nh = int(w * ratio), int(h * ratio)
    canvas = np.full((DET_SIZE[0], DET_SIZE[1], 3), PAD_VALUE, dtype=np.uint8)
    canvas[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    blob = canvas.transpose(2, 0, 1)[None].astype(np.float32)   # 1,3,416,416
    return np.ascontiguousarray(blob), ratio


def det_postprocess(dets, labels, ratio, score_thr=DET_SCORE_THR):
    """dets: (1,N,5) xyxy+score in letterboxed coords. labels: (1,N) int64."""
    d = dets[0]
    lb = labels[0]
    boxes, scores = d[:, :4] / ratio, d[:, 4]
    keep = (scores > score_thr) & (lb == 0)
    return boxes[keep], scores[keep]


# --------------------------------------------------------------------------
# pose
# --------------------------------------------------------------------------
def bbox_to_center_scale(box, padding=1.25):
    x1, y1, x2, y2 = box
    center = np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5], dtype=np.float32)
    scale = np.array([(x2 - x1) * padding, (y2 - y1) * padding],
                     dtype=np.float32)
    # force to the model aspect ratio (w/h)
    aspect = POSE_W / POSE_H
    if scale[0] > scale[1] * aspect:
        scale[1] = scale[0] / aspect
    else:
        scale[0] = scale[1] * aspect
    return center, scale


def pose_preprocess(img, center, scale, bgr_mean=True):
    """Affine-crop the (center, scale) box to POSE_W x POSE_H. For rot=0 this
    reduces to a pure scale+translate, which is what we build explicitly so
    the Kotlin side can do the same with a 2x3 matrix."""
    s = POSE_W / scale[0]                     # == POSE_H / scale[1]
    M = np.array([[s, 0, POSE_W * 0.5 - s * center[0]],
                  [0, s, POSE_H * 0.5 - s * center[1]]], dtype=np.float32)
    crop = cv2.warpAffine(img, M, (POSE_W, POSE_H), flags=cv2.INTER_LINEAR,
                          borderValue=(0, 0, 0))
    x = crop.astype(np.float32)
    if bgr_mean:
        x = (x - MEAN) / STD                  # rtmlib behaviour: applied to BGR
    else:
        x = (x[..., ::-1] - MEAN) / STD       # textbook: convert to RGB first
    return np.ascontiguousarray(x.transpose(2, 0, 1)), M, crop


def simcc_decode(simcc_x, simcc_y, centers, scales):
    """simcc_x (N,K,Wx), simcc_y (N,K,Wy) -> keypoints (N,K,2) in image px."""
    N, K, _ = simcc_x.shape
    x_locs = simcc_x.argmax(axis=-1).astype(np.float32)
    y_locs = simcc_y.argmax(axis=-1).astype(np.float32)
    vals = 0.5 * (simcc_x.max(axis=-1) + simcc_y.max(axis=-1))
    locs = np.stack([x_locs, y_locs], axis=-1)
    locs[vals <= 0.] = -1
    kpts = locs / SIMCC_SPLIT                                    # -> input px
    kpts = kpts / np.array([POSE_W, POSE_H], dtype=np.float32)    # -> 0..1
    kpts = kpts * scales[:, None, :] + centers[:, None, :] - scales[:, None, :] / 2
    return kpts, vals


# --------------------------------------------------------------------------
COCO17 = ['nose', 'l_eye', 'r_eye', 'l_ear', 'r_ear', 'l_sho', 'r_sho',
          'l_elb', 'r_elb', 'l_wri', 'r_wri', 'l_hip', 'r_hip', 'l_kne',
          'r_kne', 'l_ank', 'r_ank']
SKEL = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12),
        (5, 6), (5, 7), (6, 8), (7, 9), (8, 10), (1, 2), (0, 1), (0, 2),
        (1, 3), (2, 4), (3, 5), (4, 6)]


def head_dir_from_kpts(k, s, thr=0.35):
    """Coarse head direction from COCO keypoints. 0=nose 1=l_eye 2=r_eye
    3=l_ear 4=r_ear (subject's own left/right)."""
    nose, l_ear, r_ear = s[0], s[3], s[4]
    l_sho, r_sho = s[5], s[6]
    if nose < thr:
        return 'unknown', 0.0
    lv, rv = l_ear >= thr, r_ear >= thr
    # horizontal nose offset normalised by shoulder width
    if l_sho >= thr and r_sho >= thr:
        mid = 0.5 * (k[5][0] + k[6][0])
        sw = abs(k[5][0] - k[6][0]) + 1e-6
        off = (k[0][0] - mid) / sw
    else:
        off = 0.0
    if lv and rv:
        lab = 'front'
    elif lv and not rv:
        lab = 'turn_right'   # only subject's LEFT ear visible -> turned right
    elif rv and not lv:
        lab = 'turn_left'
    else:
        lab = 'away'
    return lab, off


def main():
    for p in (DET_ONNX, POSE_ONNX):
        if not os.path.exists(p):
            sys.exit(f'missing {p}')
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.intra_op_num_threads = 4
    det = ort.InferenceSession(DET_ONNX, so, providers=['CPUExecutionProvider'])
    pose = ort.InferenceSession(POSE_ONNX, so, providers=['CPUExecutionProvider'])

    cap = cv2.VideoCapture(VIDEO)
    ok, frame = cap.read()
    cap.release()
    assert ok
    print(f'frame {frame.shape}')

    blob, ratio = det_preprocess(frame)
    dets, labels = det.run(['dets', 'labels'], {'input': blob})
    print(f'raw det outputs: dets={dets.shape} labels={labels.shape} '
          f'label set={sorted(set(labels[0].tolist()))} '
          f'score range=[{dets[0,:,4].min():.3f}, {dets[0,:,4].max():.3f}] '
          f'sorted_desc={bool(np.all(np.diff(dets[0,:,4]) <= 1e-6))}')
    boxes, bscores = det_postprocess(dets, labels, ratio)
    print(f'{len(boxes)} persons above {DET_SCORE_THR}: '
          f'scores {np.round(bscores, 3).tolist()}')

    for bgr_mean in (True, False):
        centers, scales, blobs = [], [], []
        for b in boxes:
            c, s = bbox_to_center_scale(b)
            x, _, _ = pose_preprocess(frame, c, s, bgr_mean=bgr_mean)
            centers.append(c)
            scales.append(s)
            blobs.append(x)
        batch = np.ascontiguousarray(np.stack(blobs))
        sx, sy = pose.run(['simcc_x', 'simcc_y'], {'input': batch})
        kpts, vals = simcc_decode(sx, sy, np.array(centers), np.array(scales))
        tag = 'BGR-mean (rtmlib)' if bgr_mean else 'RGB-mean (textbook)'
        print(f'\n[{tag}] simcc_x={sx.shape} simcc_y={sy.shape} '
              f'x_sum={sx[0,0].sum():.4f} x_range=[{sx.min():.3f},{sx.max():.3f}]')
        print(f'  mean kpt score = {vals.mean():.4f}  '
              f'frac>0.5 = {(vals > 0.5).mean():.3f}')
        if bgr_mean:
            keep_kpts, keep_vals = kpts, vals

        ref = os.path.join(ROOT, 'android', 'scripts', '_ref_kpts.npy')
        if os.path.exists(ref):
            rk = np.load(ref)
            if rk.shape == kpts.shape:
                print(f'  max |diff| vs rtmlib reference = '
                      f'{np.abs(rk - kpts).max():.3f} px')

    # ---- draw ----
    vis = frame.copy()
    for b, sc in zip(boxes, bscores):
        cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])),
                      (0, 200, 255), 2)
        cv2.putText(vis, f'{sc:.2f}', (int(b[0]), int(b[1]) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
    for k, v in zip(keep_kpts, keep_vals):
        for a, b_ in SKEL:
            if v[a] > 0.35 and v[b_] > 0.35:
                cv2.line(vis, tuple(k[a].astype(int)), tuple(k[b_].astype(int)),
                         (0, 255, 0), 2)
        for i in range(17):
            if v[i] > 0.35:
                col = (0, 0, 255) if i <= 4 else (255, 128, 0)
                cv2.circle(vis, tuple(k[i].astype(int)), 4, col, -1)
        lab, off = head_dir_from_kpts(k, v)
        if v[0] > 0.35:
            cv2.putText(vis, f'{lab} {off:+.2f}',
                        (int(k[0][0]) - 40, int(k[0][1]) - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    out = os.path.join(OUT_DIR, 'verify_raw_onnx_DSC_0151.jpg')
    cv2.imwrite(out, vis, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f'\nwrote {out}')

    # crop mosaic, to eyeball the affine transform itself
    crops = []
    for b in boxes[:6]:
        c, s = bbox_to_center_scale(b)
        _, _, crop = pose_preprocess(frame, c, s)
        crops.append(crop)
    if crops:
        mos = np.hstack(crops)
        cv2.imwrite(os.path.join(OUT_DIR, 'verify_pose_crops.jpg'), mos)
        print(f'wrote {os.path.join(OUT_DIR, "verify_pose_crops.jpg")}')

    # ---- timing ----
    import time
    t0 = time.perf_counter()
    for _ in range(10):
        det.run(['dets', 'labels'], {'input': blob})
    t_det = (time.perf_counter() - t0) / 10 * 1000
    one = np.ascontiguousarray(batch[:1])
    t0 = time.perf_counter()
    for _ in range(10):
        pose.run(['simcc_x', 'simcc_y'], {'input': one})
    t_pose1 = (time.perf_counter() - t0) / 10 * 1000
    t0 = time.perf_counter()
    for _ in range(5):
        pose.run(['simcc_x', 'simcc_y'], {'input': batch})
    t_poseN = (time.perf_counter() - t0) / 5 * 1000
    print(f'\ndesktop CPU (4 threads, ARM64): det416={t_det:.1f} ms  '
          f'pose x1={t_pose1:.1f} ms  pose x{len(batch)}={t_poseN:.1f} ms')


if __name__ == '__main__':
    main()
