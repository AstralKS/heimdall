"""Zoom helper for HAND-LABELLING 30-60 px phones. Not part of the pipeline.

A 40 px phone is invisible in a downscaled 1920x1080 view, so every judgement is made on an
upscaled crop. The crop carries a grid annotated in ORIGINAL frame coordinates, because the
label has to come back out in native pixels and eyeballing an offset introduces more error
than the phone is wide.

usage: zoom.py <img> <x0> <y0> <w> <h> <scale> <out>
"""
import sys
import cv2
import numpy as np


def zoom(img, x0, y0, w, h, scale, step=20, label_every=100):
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(img.shape[1], x0 + w), min(img.shape[0], y0 + h)
    c = img[y0:y1, x0:x1]
    v = cv2.resize(c, (c.shape[1] * scale, c.shape[0] * scale), interpolation=cv2.INTER_LANCZOS4)
    for gx in range(int(np.ceil(x0 / step)) * step, x1, step):
        px = (gx - x0) * scale
        major = gx % label_every == 0
        cv2.line(v, (px, 0), (px, v.shape[0]), (0, 255, 0) if major else (0, 130, 0),
                 1 if not major else 1)
        if major:
            cv2.putText(v, str(gx), (px + 2, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 255, 0), 1, cv2.LINE_AA)
    for gy in range(int(np.ceil(y0 / step)) * step, y1, step):
        py = (gy - y0) * scale
        major = gy % label_every == 0
        cv2.line(v, (0, py), (v.shape[1], py), (0, 255, 0) if major else (0, 130, 0), 1)
        if major:
            cv2.putText(v, str(gy), (2, py - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 255, 0), 1, cv2.LINE_AA)
    return v


if __name__ == "__main__":
    p, x0, y0, w, h, s, out = sys.argv[1], *map(int, sys.argv[2:7]), sys.argv[7]
    im = cv2.imread(p)
    cv2.imwrite(out, zoom(im, x0, y0, w, h, s), [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(out, im.shape)
