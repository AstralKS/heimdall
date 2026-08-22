"""Global translation registration for the "fixed" exam-hall camera.

Measured on 42 tier-1 videos with cv2.phaseCorrelate (first vs last frame): median 2.25 px,
p95 42.8 px, max 138.2 px of pure translation -- DSC_0030 alone drifts 136 px vertically.
Seat pitch is ~200 px, so that worst case is ~0.7 of a seat: without registration a
seat-anchored Student_ID silently migrates to the neighbouring seat mid-video. This module
puts every frame's boxes into ONE reference frame so seat anchoring is done once.
"""
from __future__ import annotations

import cv2
import numpy as np

MIN_RESPONSE = 0.15


class Stabilizer:
    """Phase-correlation registration against a fixed reference frame."""

    def __init__(self, ref_bgr: np.ndarray, work_w: int = 480) -> None:
        h, w = ref_bgr.shape[:2]
        self.work_w = int(min(work_w, w))
        self.scale = w / float(self.work_w)      # measure at 480 px, report in native px
        self._ref = self._prep(ref_bgr)
        # offset() runs once per frame, so the reference image and the window -- both
        # constant -- are built once here instead of inside the hot path.
        self._win = cv2.createHanningWindow((self._ref.shape[1], self._ref.shape[0]), cv2.CV_32F)
        self.last_response: float = 1.0
        self.n_rejected: int = 0

    def _prep(self, bgr: np.ndarray) -> np.ndarray:
        """Grey, 480 px wide, float32 -- phaseCorrelate rejects anything else."""
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        wh = (self.work_w, max(1, int(round(g.shape[0] / self.scale))))
        # global translation is a low-frequency signal, so INTER_AREA downscaling keeps it
        # intact while cutting the correlation cost ~16x at 1920 -> 480.
        return cv2.resize(g, wh, interpolation=cv2.INTER_AREA).astype(np.float32)

    def offset(self, bgr: np.ndarray) -> tuple[float, float]:
        """Global (dx, dy) in NATIVE px that `bgr` is shifted by relative to the reference."""
        # SIGN CONVENTION (verified empirically in the self-test below, not reasoned about):
        # phaseCorrelate(ref, cur) returns cur's own displacement, so a feature at ref
        # (x, y) sits at (x + dx, y + dy) in this frame. Hence ref = raw - off, which is
        # exactly what to_ref does and what overlay.py inverts by adding off back.
        (dx, dy), resp = cv2.phaseCorrelate(self._ref, self._prep(bgr), self._win)
        self.last_response = float(resp)
        if self.last_response < MIN_RESPONSE:
            # A low peak means no single dominant translation was found (someone walking
            # across frame, heavy occlusion, a hard cut). Applying the resulting bogus
            # large shift would damage every box far more than assuming zero motion.
            self.n_rejected += 1
            return (0.0, 0.0)
        return (float(dx) * self.scale, float(dy) * self.scale)

    def to_ref(self, boxes_xyxy: np.ndarray, off: tuple[float, float]) -> np.ndarray:
        """Map boxes from this frame's coords into reference coords. New (N,4) float array."""
        b = np.array(boxes_xyxy, dtype=float).reshape(-1, 4)   # np.array copies: input is never touched
        b[:, [0, 2]] -= float(off[0])
        b[:, [1, 3]] -= float(off[1])
        return b


if __name__ == "__main__":
    TRUE = (30.0, -18.0)                      # known shift, in the p95..max band we measured
    rng = np.random.default_rng(7)
    ref = cv2.GaussianBlur((rng.random((1080, 1920, 3)) * 255).astype(np.uint8), (0, 0), 3)
    cx, cy = 900, 500
    cv2.circle(ref, (cx, cy), 26, (255, 255, 255), -1)        # a feature to follow
    cur = np.roll(np.roll(ref, int(TRUE[0]), axis=1), int(TRUE[1]), axis=0)

    st = Stabilizer(ref)
    off = st.offset(cur)
    print(f"ground truth {TRUE}  recovered ({off[0]:+.2f}, {off[1]:+.2f})  "
          f"response {st.last_response:.4f}")
    assert abs(off[0] - TRUE[0]) < 2 and abs(off[1] - TRUE[1]) < 2, "offset sign/magnitude wrong"

    raw = np.array([[cx + TRUE[0] - 30, cy + TRUE[1] - 30,
                     cx + TRUE[0] + 30, cy + TRUE[1] + 30]])   # box on the feature, this frame
    mapped = st.to_ref(raw, off)
    mx, my = (mapped[0, 0] + mapped[0, 2]) / 2, (mapped[0, 1] + mapped[0, 3]) / 2
    print(f"to_ref centre ({mx:.2f}, {my:.2f})  expected ({cx}, {cy})  raw untouched: "
          f"{raw[0, 0] == cx + TRUE[0] - 30}")
    assert abs(mx - cx) < 2 and abs(my - cy) < 2, "to_ref maps the wrong way"

    noise = (rng.random((1080, 1920, 3)) * 255).astype(np.uint8)   # nothing in common with ref
    guard, rejected = st.offset(noise), st.n_rejected
    print(f"guard: response {st.last_response:.4f} -> off {guard}  n_rejected {rejected}")
    assert guard == (0.0, 0.0) and rejected == 1, "low-response guard did not fire"
    print("stabilize.py self-test OK")
