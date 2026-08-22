"""Trigger rtmlib model downloads and report where the .onnx files landed.

Run:  "C:/Program Files/Python314/python.exe" android/scripts/01_harvest_rtmlib.py
"""
import glob
import os
import sys

import cv2

from rtmlib.tools.file import _get_rtmhub_dir, download_checkpoint

CKPT_DIR = os.path.join(_get_rtmhub_dir(), 'checkpoints')
print('rtmlib checkpoint dir:', CKPT_DIR)

# Smallest human-person detector + smallest / small RTMPose-body7 variants.
URLS = {
    'yolox_tiny_416': 'https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_tiny_8xb8-300e_humanart-6f3252f9.zip',  # noqa
    'rtmpose_s_256x192': 'https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.zip',  # noqa
    'rtmpose_t_256x192': 'https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-t_simcc-body7_pt-body7_420e-256x192-026a1439_20230504.zip',  # noqa
}

got = {}
for tag, url in URLS.items():
    try:
        p = download_checkpoint(url)
        got[tag] = p
        print(f'OK   {tag}: {p} ({os.path.getsize(p)/1e6:.2f} MB)')
    except Exception as e:  # noqa: BLE001
        print(f'FAIL {tag}: {type(e).__name__}: {e}')

print('\n--- all files in checkpoint dir ---')
for f in sorted(glob.glob(os.path.join(CKPT_DIR, '**'), recursive=True)):
    if os.path.isfile(f):
        print(f'{os.path.getsize(f)/1e6:9.2f} MB  {f}')

# Now sanity-run rtmlib's own Body(lightweight) on a real frame so we have a
# reference set of keypoints to compare our raw-onnxruntime pipeline against.
if 'yolox_tiny_416' in got and 'rtmpose_s_256x192' in got:
    from rtmlib import Body
    cap = cv2.VideoCapture('samples/examcheat_probe/DSC_0151.MOV')
    ok, frame = cap.read()
    cap.release()
    if not ok:
        sys.exit('could not read frame')
    body = Body(mode='lightweight', backend='onnxruntime', device='cpu')
    kpts, scores = body(frame)
    print('\nrtmlib Body(lightweight) reference on DSC_0151 frame 0:')
    print('  keypoints', kpts.shape, 'scores', scores.shape)
    import numpy as np
    np.save('android/scripts/_ref_kpts.npy', kpts)
    np.save('android/scripts/_ref_scores.npy', scores)
    for i, (k, s) in enumerate(zip(kpts, scores)):
        print(f'  person {i}: nose={k[0].round(1)} meanscore={s.mean():.3f}')
