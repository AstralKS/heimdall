# HEIMDALL — Stream 2: per-student behaviour signals in an exam hall

Given a fixed overhead camera in an exam hall, Stream 2 answers three questions per
student, per 10-second window:

1. **Who is this?** — a stable `Student_ID` that survives occlusion and re-entry, anchored
   to a seat rather than to a detection.
2. **Where are they looking?** — head direction (`FWD` / `LEFT` / `RIGHT` / `DOWN`) in the
   *viewer's* frame, derived from pose keypoints.
3. **Is this window unusual?** — an anomaly score over a 7-dimensional feature vector.

It is one of three streams; fusion and the VLM explanation layer are **out of scope here**
and blocked on Streams 1 and 3.

---

## See the result without installing anything

![all-in-one overlay](reports/demo35_combined/hero58_DSC_0058_HERO_f00340.jpg)

[`reports/demo35_combined/hero58_DSC_0058_HERO_f00340.jpg`](reports/demo35_combined/hero58_DSC_0058_HERO_f00340.jpg)
— four layers composited onto one frame:

| layer | what it is | model |
|---|---|---|
| L1 | person box + persistent `Student_ID` | YOLO11n-pose + ByteTrack |
| L2 | head box | keypoint-derived, geometric fallback |
| L3 | gaze arrow + yaw/pitch | 6DRepNet (RepVGG-B1g2) |
| L4 | 17-joint skeleton + wrists | RTMPose-s (ONNX Runtime) |

**There are no matching steps between layers.** Every layer is keyed on the same detection
row, so no layer can attach to the wrong student — which is the usual failure mode when a
detector, a head model and a pose model are run independently and then joined by IoU.

The HUD is deliberately self-incriminating. It reports per-frame agreement between the two
independent head-direction estimators, and marks disagreement inline: `?=kp` where the
keypoint heuristic disagrees on the axis, `!` on a side flip, `~y` where 6DRepNet fails its
own mirror self-check, and dimmed text on heads under 40 px. A frame where the two methods
disagree looks like disagreement, not like confidence.

`reports/demo35_combined/` also holds the same render as PNG, the source frames, a short
MP4, and the per-frame JSON behind every number in the HUD.

---

## What works, and what does not

Being blunt about this, because the numbers are in the repo and anyone can read them.

**Solid.** Detection, tracking, seat-anchored ID stability, head direction, and the
composited overlay. The head-direction thresholds are *measurements* from this footage, not
guesses — e.g. `EAR_CONF = 0.45` sits in a genuinely empty gap between visible ears
(0.63–0.97) and occluded ears (0.16–0.35) on `DSC_0098` f252.

**Not validated: the anomaly scorer.** `models/anomaly/scorer.json` self-reports it, quoting
its own field verbatim:

> `"verdict": "NOT validated: the 95% CI includes chance and permutation p = 0.0515"`

Grouped 5-fold CV (appearance groups at cosine 0.95, 83 bags / 139 windows / 47 positive):
pooled OOF AP **0.473** against a chance floor of **0.337**, CI95 **[0.308, 0.652]** — which
contains chance — and permutation **p = 0.0515**. At the 0.5 threshold it flags 72 windows at
precision 0.50 / recall 0.77. Branch B2 was demoted (`w = 0.0`, `b2_used = false`), so fusion
delivers exactly **zero** gain over B1 alone. Treat the score as a triage hint, not a verdict.

**Rejected on its own evidence: 6DRepNet's angles.** Its mirror self-check disagreed by a
25.5° median, and 44.0° on sub-40px heads. It is drawn in the hero render because the arrow
is legible and useful, but no threshold depends on its degrees, and the Android port does not
ship it. `yaw` elsewhere in this pipeline is a signed *score*, never an angle.

**Latency.** On a Modal T4 the p50 is 0.049–0.057 s per window, well inside the 10 s ceiling.
On local CPU the p50 is 3.709 s and the p95 reaches 12.591 s — **the ceiling fails on CPU**.
This is a GPU-deployed component.

---

## Quickstart

Requires Python 3.11+ with `torch`, `ultralytics`, `opencv-python`, `onnxruntime`, `rtmlib`.
`yolo11n.pt` and `yolo11n-pose.pt` are committed, so no first-run download is needed.

```bash
pip install -r requirements.txt
```

Render the all-in-one overlay on your own clip:

```bash
python tools/combined_demo.py path/to/clip.MOV --tag mydemo --max-frames 14 --jpgs 4
```

`--start-frac 0.65` picks the window; `--rtm-mode lightweight` trades accuracy for speed;
`--stride 2` halves the frames scanned. Output lands in `reports/demo35_combined/`.

The full Stream 2 pipeline, with windowing and scoring:

```bash
python -m pipeline.demo
```

Note that `warmup_s + win_s` must fit inside the clip — the tracker will not emit a
`Student_ID` until warm-up completes, so a clip shorter than that yields an empty report.

**Do not `source env.sh`.** It redirects eight cache variables to a `D:` drive that only
existed on the original build machine.

---

## Android proof-of-concept

`android/` is a native Kotlin + CameraX app that runs person detection, a 17-joint skeleton,
and head-direction inference **on-device, live, from the phone camera** — no server.

Verified to build on Windows on ARM64 (`gradle assembleDebug` → 143 MB debug APK). **It has
not yet been run on physical hardware.** Gradle 8.7 / AGP 8.5.2 / Kotlin 1.9.24, minSdk 26.

- [`android/BUILD.md`](android/BUILD.md) — toolchain setup and the exact build command
- [`android/MODELS.md`](android/MODELS.md) — the model I/O contract, every constant read off
  the real `.onnx` files rather than assumed. Worth reading before touching inference: it
  documents the letterbox-offset trap, the SimCC mean-vs-min score bug, and why two of the
  five harvested models cannot be decoded by this app at all.

Two model assets ship in `android/app/src/main/assets/`; three unused ones are excluded and
regenerable via `android/scripts/`. See `.gitignore` for what was left out and why.

---

## Repo map

| path | contents |
|---|---|
| `pipeline/` | tracking, seat anchoring, head direction, overlay rendering, demo driver |
| `models/` | anomaly scorer + its fitted state and self-reported validation verdict |
| `tools/` | `combined_demo.py`, the all-in-one overlay renderer |
| `android/` | on-device live PoC (Kotlin, CameraX, ONNX Runtime) |
| `eval/`, `splits/` | evaluation harness and data splits |
| `data/` | corpus audit / probe / scene-split scripts (**code, not data**) |
| `reports/` | every metric backing every claim above; `demo35_combined/` is the deliverable |
| `notebooks/` | Kaggle and Modal run notebooks |
| `webdemo/` | small local viewer for rendered output |

**Docs:** [`RUNNING.md`](RUNNING.md) is the operational log — every command, result and dead
end, in order. [`STREAM2_IMPLEMENTATION_PLAN.md`](STREAM2_IMPLEMENTATION_PLAN.md) is the
architecture and phase plan. [`MIGRATION.md`](MIGRATION.md) explains what is deliberately
absent from this repo and how to reconstruct it.
