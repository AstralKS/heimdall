"""Validation round 2:
 (a) numpy euler port vs sixdrepnet's own util (proves the Kotlin-portable maths)
 (b) horizontal-mirror self-consistency of the keypoint head-direction proxy
 (c) a labelled head-crop strip so the proxy can be eyeballed against real heads
 (d) yolo11n @320 vs @640 person recall + latency vs yolox_tiny @416
"""
import importlib.util
import os
import time

import cv2
import numpy as np
import onnxruntime as ort

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ASSETS = os.path.join(ROOT, 'android', 'app', 'src', 'main', 'assets')
OUT = os.path.join(ROOT, 'android', 'verify')

spec = importlib.util.spec_from_file_location(
    'v', os.path.join(ROOT, 'android', 'scripts', '03_verify_raw_onnx.py'))
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)
spec6 = importlib.util.spec_from_file_location(
    'h', os.path.join(ROOT, 'android', 'scripts', '06_head_direction.py'))
H = importlib.util.module_from_spec(spec6)
spec6.loader.exec_module(H)

SO = ort.SessionOptions()
SO.log_severity_level = 3
SO.intra_op_num_threads = 4
FRAMES = [('DSC_0151.MOV', 0.0), ('DSC_0058.MOV', 0.5), ('DSC_0177.MOV', 0.5)]


def grab(name, frac):
    cap = cv2.VideoCapture(os.path.join(ROOT, 'samples', 'examcheat_probe', name))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n > 1:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * frac))
    ok, f = cap.read()
    cap.release()
    return f if ok else None


def run_pose(det, pose, frame):
    blob, ratio = V.det_preprocess(frame)
    dets, labels = det.run(['dets', 'labels'], {'input': blob})
    boxes, bs = V.det_postprocess(dets, labels, ratio)
    if len(boxes) == 0:
        return boxes, None, None
    cs, ss, bl = [], [], []
    for b in boxes:
        c, s = V.bbox_to_center_scale(b)
        x, _, _ = V.pose_preprocess(frame, c, s)
        cs.append(c)
        ss.append(s)
        bl.append(x)
    sx, sy = pose.run(['simcc_x', 'simcc_y'],
                      {'input': np.ascontiguousarray(np.stack(bl))})
    k, v = V.simcc_decode(sx, sy, np.array(cs), np.array(ss))
    return boxes, k, v


def main():
    # ---------- (a) euler port ----------
    try:
        import torch
        import sixdrepnet.utils as U
        rng = np.random.default_rng(0)
        A = rng.normal(size=(6, 3, 3)).astype(np.float32)
        Q = np.stack([np.linalg.qr(a)[0] for a in A])       # random rotations
        mine = H.euler_from_rotmat(Q)
        theirs = (U.compute_euler_angles_from_rotation_matrices(
            torch.from_numpy(Q)) * 180 / np.pi).numpy()
        print(f'(a) numpy euler port vs sixdrepnet util: max abs diff = '
              f'{np.abs(mine - theirs).max():.2e} deg  '
              f'(order = pitch, yaw, roll)')
    except Exception as e:                                  # noqa: BLE001
        print('(a) skipped:', type(e).__name__, e)

    det = ort.InferenceSession(V.DET_ONNX, SO, providers=['CPUExecutionProvider'])
    pose = ort.InferenceSession(V.POSE_ONNX, SO, providers=['CPUExecutionProvider'])

    # ---------- (b) mirror self-consistency ----------
    print('\n(b) horizontal-mirror self-consistency of the keypoint proxy')
    print('    (flip the frame; nose_off and ear_ratio must negate)')
    rows = []
    for name, frac in FRAMES:
        fr = grab(name, frac)
        if fr is None:
            continue
        fl = fr[:, ::-1].copy()
        W = fr.shape[1]
        b0, k0, v0 = run_pose(det, pose, fr)
        b1, k1, v1 = run_pose(det, pose, fl)
        if k0 is None or k1 is None:
            continue
        # match persons by mirrored box centre
        c0 = np.stack([(b0[:, 0] + b0[:, 2]) / 2, (b0[:, 1] + b0[:, 3]) / 2], 1)
        c1 = np.stack([W - (b1[:, 0] + b1[:, 2]) / 2,
                       (b1[:, 1] + b1[:, 3]) / 2], 1)
        for i in range(len(b0)):
            j = int(np.argmin(np.linalg.norm(c1 - c0[i], axis=1)))
            if np.linalg.norm(c1[j] - c0[i]) > 30:
                continue
            g0 = H.gaze_from_kpts(k0[i], v0[i])
            g1 = H.gaze_from_kpts(k1[j], v1[j])
            # NOTE: in the mirrored frame the anatomical left/right keypoints
            # swap roles, so ear_ratio must be re-read with 3<->4 swapped.
            if g0['nose_off'] is not None and g1['nose_off'] is not None:
                rows.append((name, g0['nose_off'], g1['nose_off'],
                             g0['ear_ratio'], g1['ear_ratio']))
    if rows:
        a = np.array([[r[1], r[2]] for r in rows])
        print(f'    n={len(rows)} matched persons')
        print(f'    nose_off:  mean|x + x_flip| = {np.abs(a[:,0]+a[:,1]).mean():.3f}'
              f'   corr(x, -x_flip) = {np.corrcoef(a[:,0], -a[:,1])[0,1]:+.3f}')
        e = np.array([[r[3], r[4]] for r in rows if r[3] is not None
                      and r[4] is not None])
        if len(e):
            # ear_ratio in the flipped frame keeps its sign because the l/r ear
            # indices swap with the mirror -> it must AGREE, not negate.
            print(f'    ear_ratio: n={len(e)} mean|x - x_flip| = '
                  f'{np.abs(e[:,0]-e[:,1]).mean():.3f}  '
                  f'corr(x, x_flip) = {np.corrcoef(e[:,0], e[:,1])[0,1]:+.3f}')

    # ---------- (c) labelled head strip ----------
    print('\n(c) head-crop strip, sorted by |ear_ratio| (largest turn first)')
    tiles = []
    for name, frac in FRAMES:
        fr = grab(name, frac)
        if fr is None:
            continue
        b, k, v = run_pose(det, pose, fr)
        if k is None:
            continue
        for i in range(len(b)):
            g = H.gaze_from_kpts(k[i], v[i])
            if g['ear_ratio'] is None:
                continue
            hb, s = H.head_box(b[i])
            x1, y1, x2, y2 = (int(round(t)) for t in hb)
            Hh, Ww = fr.shape[:2]
            crop = fr[max(0, y1):min(Hh, y2), max(0, x1):min(Ww, x2)]
            if crop.size == 0 or min(crop.shape[:2]) < 16:
                continue
            t = np.zeros((200 + 34, 200, 3), np.uint8)
            t[:200] = cv2.resize(crop, (200, 200), interpolation=cv2.INTER_CUBIC)
            cv2.putText(t, f'ear{g["ear_ratio"]:+.2f}', (4, 214),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1)
            cv2.putText(t, f'nose{g["nose_off"]:+.2f} {s:.0f}px', (4, 230),
                        cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 255, 255), 1)
            tiles.append((abs(g['ear_ratio']), t))
    tiles.sort(key=lambda x: -x[0])
    if tiles:
        strip = np.hstack([t for _, t in tiles[:9]])
        p = os.path.join(OUT, 'headdir_strip.jpg')
        cv2.imwrite(p, strip, [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f'    wrote {p} ({len(tiles)} heads, showing top 9)')

    # ---------- (d) yolo11n 320 vs 640 ----------
    print('\n(d) person recall / latency: yolox_tiny416 vs yolo11n320 vs yolo11n640')
    y320 = ort.InferenceSession(os.path.join(ASSETS, 'yolo11n_320.onnx'), SO,
                                providers=['CPUExecutionProvider'])
    p640 = os.path.join(ASSETS, 'yolo11n_640.onnx')
    y640 = (ort.InferenceSession(p640, SO, providers=['CPUExecutionProvider'])
            if os.path.exists(p640) else None)
    for name, frac in FRAMES:
        fr = grab(name, frac)
        if fr is None:
            continue
        blob, ratio = V.det_preprocess(fr)
        d, lb = det.run(['dets', 'labels'], {'input': blob})
        nx, _ = V.det_postprocess(d, lb, ratio)
        b3, r3 = H.y11_preprocess(fr, 320)
        n3, _ = H.y11_postprocess(y320.run(None, {'images': b3})[0], r3)
        msg = f'    {name}: yolox416={len(nx):2d}  yolo11n320={len(n3):2d}'
        if y640 is not None:
            b6, r6 = H.y11_preprocess(fr, 640)
            n6, _ = H.y11_postprocess(y640.run(None, {'images': b6})[0], r6)
            msg += f'  yolo11n640={len(n6):2d}'
        print(msg)
    reps = 8
    for tag, sess, size in (('yolox_tiny416', det, None),
                            ('yolo11n320', y320, 320),
                            ('yolo11n640', y640, 640)):
        if sess is None:
            continue
        if size is None:
            x = {'input': V.det_preprocess(grab(*FRAMES[0]))[0]}
            names = ['dets', 'labels']
        else:
            x = {'images': H.y11_preprocess(grab(*FRAMES[0]), size)[0]}
            names = None
        t0 = time.perf_counter()
        for _ in range(reps):
            sess.run(names, x)
        print(f'    {tag}: {(time.perf_counter()-t0)/reps*1000:6.1f} ms/frame '
              f'(desktop CPU, 4 threads)')


if __name__ == '__main__':
    main()
