# MODELS.md — model I/O contract for the Android app

Everything here was **read off the actual `.onnx` files** in
`app/src/main/assets/` with `onnxruntime.InferenceSession.get_inputs()/get_outputs()`,
not assumed. Pre/post-processing was read out of the installed `rtmlib` package
(`rtmlib/tools/base.py`, `object_detection/yolox.py`, `pose_estimation/rtmpose.py`,
`pre_processings.py`, `post_processings.py`), which is the library
`android/scripts/01_harvest_rtmlib.py` harvested these files from.

The Kotlin side of this contract lives in exactly two files:

- `app/src/main/java/com/dristi/examwatch/infer/ModelSpec.kt` — every constant
- `app/src/main/java/com/dristi/examwatch/infer/OnnxPoseEngine.kt` — every tensor op

Nothing else in the app knows a model exists.

---

## What is in `assets/`

| file | size | used? | notes |
|---|---|---|---|
| `yolox_tiny_416_person.onnx` | 20.3 MB | **yes, detector** | NMS baked in |
| `rtmpose_t_256x192_body17.onnx` | 13.4 MB | **yes, pose** | fastest SimCC variant |
| `rtmpose_s_256x192_body17.onnx` | 21.9 MB | available | ~1.6× slower, more accurate |
| `yolo11n_320.onnx` | 10.6 MB | **NO — incompatible** | see warning below |
| `yolo11n_640.onnx` | 10.7 MB | **NO — incompatible** | see warning below |

Selection is by exact filename via `ModelSpec.PREFERRED_DET` / `PREFERRED_POSE`, with
substring-hint matching only as a fallback. It is deliberately *not* left to
`assets.list()` ordering, because five models are present and two of them cannot be
decoded by this code.

### Warning: the `yolo11n_*` files will not work with `OnnxPoseEngine`

Ultralytics YOLO11 has a structurally different head from YOLOX:

| | YOLOX (used) | YOLO11 (not used) |
|---|---|---|
| output shape | `(1, N, 5)` post-NMS | `(1, 84, 8400)` |
| layout | anchor-major | **channel-major (transposed)** |
| objectness channel | yes | **none** |
| box encoding | already xyxy pixels | xywh, needs transpose + NMS |

Feeding one to `decodeYolox` would not crash — it would emit confident garbage boxes,
which is worse. Using them needs a separate decoder selected explicitly.

---

## Stage 1 — detector: `yolox_tiny_416_person.onnx`

### Verified I/O

```
IN   input   [1, 3, 416, 416]   float32
OUT  dets    [1, <dynamic>, 5]  float32
OUT  labels  [1, <dynamic>]     int64
```

Input H/W are **fixed at 416**, so `ModelSpec.DET_INPUT_FALLBACK` (320) is ignored for
this file — it only applies if a model with dynamic input axes is dropped in.
`OnnxPoseEngine` reads the real shape from the session at load time.

### Preprocessing

1. **Letterbox.** `ratio = min(416 / srcH, 416 / srcW)`; resize to
   `(srcW*ratio, srcH*ratio)`.
2. **Paste at the TOP-LEFT** of a 416×416 canvas pre-filled with **114** (mid-grey).
   *Not centred.* This is the single most important detail here: because the padding is
   all on the right/bottom, un-letterboxing is a bare `/ ratio` with **no offset term**.
   Centre-padding on the way in and forgetting the offset on the way out is the classic
   "every box is shifted" bug.
3. **No normalisation.** YOLOX takes raw 0–255. mmdet's YOLOX config has no mean/std and
   no `bgr_to_rgb`, so the channel order is **BGR**.
4. Layout **NCHW**, `float32`, batch 1.

The app uses nearest-neighbour for this resize (rtmlib uses `INTER_LINEAR`). At these
downscale factors the detector is insensitive to it and nearest is ~3× cheaper; if recall
on small/far people looks poor, this is a fair thing to upgrade.

### Postprocessing — NMS is already in the graph

This is the `outputs.shape[-1] == 5` branch of rtmlib's `YOLOX.postprocess`:

```
row i of dets = (x1, y1, x2, y2, score)   # already in 416-space input pixels
                                          # already de-duplicated by NMS
box_src = dets[i, :4] / ratio             # un-letterbox; divide only
keep if score >= DET_SCORE_THRESHOLD (0.45)
keep if labels[i] == 0                    # person; all-zero for this person-only model
```

`N` is dynamic and shrinks with the number of detections. No grid decode, no `exp()`, no
client-side NMS.

`OnnxPoseEngine.decodeYolox` dispatches on the output's last dimension and also supports
the **raw** head (`(1, numAnchors, 5 + numClasses)`, strides 8/16/32, `exp()` on w/h,
`score = obj * cls`, then client-side NMS) so a re-export without the NMS module still
works.

---

## Stage 2 — pose: `rtmpose_t_256x192_body17.onnx`

### Verified I/O

```
IN   input    ['batch', 3, 256, 192]           float32     # H=256, W=192 (portrait)
OUT  simcc_x  ['batch', <dynamic K>, 384]      float32     # 384 = 192 * 2
OUT  simcc_y  ['batch', <dynamic K>, 512]      float32     # 512 = 256 * 2
```

The keypoint count `K` is a **dynamic** axis in the graph, so it cannot be read
statically; the app falls back to `Coco.NUM_KEYPOINTS = 17`, which is correct for the
`body17` variants shipped here.

`simcc_split_ratio` is **derived**, not hardcoded: `384 / 192 = 2.0`. A re-export at a
different ratio is picked up automatically.

This is a **top-down, single-person** model: it is run once per detected box, so pose
cost is *linear* in the number of people. `ModelSpec.MAX_PERSONS = 4` caps it, and boxes
are sorted by area so the nearest people win.

### Preprocessing

1. **Box → centre/scale**, `rtmlib.bbox_xyxy2cs(padding=1.25)`:
   `centre = box midpoint`, `scale = (w, h) * 1.25`.
2. **Aspect fix** to the model's 192/256 = 0.75, always by *growing* the short side,
   never cropping:
   `if sw > sh*0.75 then sh = sw/0.75 else sw = sh*0.75`.
3. **Affine warp** to 192×256.

   `top_down_affine` calls `get_warp_matrix` with `rot=0`. Its three point
   correspondences are `centre → (W/2, H/2)`, `centre + (0, -sw/2) → (W/2, H/2 - W/2)`
   and `centre + (-sw/2, -sw/2) → (0, H/2 - W/2)`. Solving those yields a **uniform,
   axis-aligned scale `s = W / sw` about `centre`** with no rotation or shear — and
   because step 2 guarantees `sw/sh == W/H`, the same `s` satisfies the vertical axis.

   So the warp is exactly a **crop + bilinear resize**, which is what the app
   implements: `dst(u,v)` samples `src(left + u/s, top + v/s)` where
   `left = cx - sw/2`, `top = cy - sh/2`. `cv2.warpAffine` samples at *integer*
   destination coordinates with no half-pixel offset, so none is added.

   Out-of-bounds samples are **0**, matching `warpAffine`'s default
   `BORDER_CONSTANT` — a person at the frame edge gets a black margin, not an
   edge-clamped smear.
4. **Normalise**: `(pixel - mean) / std` with
   `mean = (123.675, 116.28, 103.53)`, `std = (58.395, 57.12, 57.375)`.
5. Layout **NCHW**, `float32`, batch 1.

### The channel-order subtlety — read this before "fixing" the keypoints

`rtmlib` feeds OpenCV-native **BGR** straight into the network and applies those
ImageNet mean/std triples **positionally in BGR order** — there is no `cvtColor`
anywhere in its pipeline. But mmpose **trained** RTMPose with `bgr_to_rgb=True`, i.e.
the model wants **RGB**. So rtmlib is effectively swapping R and B relative to training.

It still works well in practice — the R and B means differ by only ~20/255 — and,
crucially, the `android/scripts/_ref_kpts.npy` reference in this repo was produced *by*
rtmlib.

`ModelSpec.INPUT_CHANNEL_ORDER` therefore **defaults to `BGR`** so this port reproduces
that reference. Flipping it to `RGB` matches how the model was actually trained. It is a
one-line change and is worth A/B-ing on device: it is the single most likely cause of
"keypoints are subtly but consistently off".

(This applies to the **pose** model only. The detector genuinely wants BGR.)

### Postprocessing — SimCC decode

```
for each keypoint j:
    bx, vx = argmax(simcc_x[j]), max(simcc_x[j])
    by, vy = argmax(simcc_y[j]), max(simcc_y[j])
    score  = 0.5 * (vx + vy)          # MEAN of the two axis maxima
    if score <= 0: locs = (-1, -1)    # rtmlib marks these invalid
    kp = (bx, by) / simcc_split_ratio          # bins -> input pixels
    kp = kp / (192, 256) * (sw, sh) + centre - (sw, sh)/2   # -> source pixels
```

**`score` is the MEAN, not the min.** rtmlib's 2D decoder (`get_simcc_maximum`) uses
`0.5*(vx+vy)` while its 3D decoder (`get_simcc_maximum3d`) uses `min`. They genuinely
differ; the 2D path is the one that applies here. Using `min` would depress every score
and silently push keypoints below the 0.5 draw threshold.

### Keypoint layout — COCO-17

```
0 nose   1 l_eye   2 r_eye   3 l_ear   4 r_ear
5 l_sho  6 r_sho   7 l_elb   8 r_elb   9 l_wri  10 r_wri
11 l_hip 12 r_hip 13 l_kne  14 r_kne  15 l_ank  16 r_ank
```

Absent keypoints come back with score ≈ 0 and placeholder coordinates. **Every consumer
must gate on confidence AND on a positive coordinate** — a limb drawn to `(0,0)` is the
signature diagonal line to the screen corner that ruins a pose overlay. `OverlayView`
and `HeadDirection` both apply both gates, and a limb requires *both* ends to pass.

---

## Downstream contract (not model-specific, but part of the pipeline)

`HeadDirection.compute()` is a faithful port of `pipeline/pose_overlay.py:head_dir()`.
Its thresholds are **measurements from this project's footage**, not tunables:

- `KP_CONF = 0.5`
- `EAR_CONF = 0.45` — a visible ear scored 0.63–0.97 and an occluded one 0.16–0.35 on
  `DSC_0098` f252; 0.45 sits in the empty gap between those two populations
- cue denominators `DX_SHO = 0.30`, `DX_EYE = 0.55`, `DEAR = 0.60`
- cue weights `W_SHO = 1.0`, `W_EYE = 0.6`, `W_EAR = 0.8`
- `YAW_T = 0.55`, `UP_REF = 0.45`, `UP_SPAN = 0.45`, `DOWN_T = 0.55`

**Sign convention** (derived once so nobody flips it): `yaw > 0` ⟺ nose right of the
eye/shoulder midline ⟺ only the **right** ear visible ⟺ face points toward the
**viewer's right**. Labels are viewer-frame. The front-camera frame is mirrored in
`FrameConverter` *before* inference precisely so these labels stay correct without a
sign flip.

Because a pose model reports **degrees nowhere in this pipeline**, `yaw` is a signed
*score*, not an angle. Phase 3.1 ran 6DRepNet on this corpus and its own mirror test
failed it (25.5° median disagreement, 44.0° on sub-40px heads), so there is no accurate
angle to lose.

---

## If you re-export or swap a model

`OnnxPoseEngine` reads input/output **shapes from the session at load time** and only
falls back to `ModelSpec` constants for axes that are dynamic. So these change for free:

- rtmpose-t ↔ -s ↔ -m
- a detector at 320/416/640
- a different `simcc_split_ratio`
- NMS-baked ↔ raw YOLOX head

These require a code change:

- a non-YOLOX detector head (e.g. the `yolo11n` files) → new decoder
- a heatmap (non-SimCC) pose head → new `decodeSimcc`
- a non-COCO-17 keypoint layout → `Coco.kt` and the head heuristic's joint indices
