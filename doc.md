# Stream 2 — front-camera behavioural analysis

Status document for the front-camera (Stream 2) temporal behaviour pipeline. Written 2026-08-22.

Everything in this repo before this work reasoned about **single frames**: person detection,
seat-anchored `Student_ID`, head direction, and a per-window anomaly score. Nothing said *"this
student held a turn toward his neighbour for four seconds, twice, while his hands were out of
view."* This document covers the pipeline being built to close that gap, what has been measured on
the real test footage, and what is not done yet.

---

## 1. Architecture placement

The system is six layers. This work is layers 2–3, and produces the records layer 4 will consume.

| layer | name | this work |
|---|---|---|
| 1 | Data Acquisition | reused (`ingest.py`, `track.py`) |
| 2 | ML Perception | reused pose/track, **new** per-student signal timeline |
| 3 | Cross-Modal Fusion & **Temporal Analysis** | **new** — baseline, pattern rules, correlation |
| 4 | AI Reasoning & Decision (VLM) | **next step** — consumes the event records below |
| 5 | Alert Generation & Event Logging | **new** — `events.json`, evidence clips, stills |
| 6 | Human-in-the-Loop Dashboard | queue of alerts, each with clip + marked still + reason |

Tier 1 (layers 2–3) is cheap, runs over everything, and is deliberately **not** the thing that
makes the final claim. When it flags a window, that window is handed to a VLM (layer 4) for a
short, more accurate, explainable verdict. This document is tier 1.

## 2. Two passes, because threshold tuning must be fast

```
Pass A   video -> perception -> signals.jsonl        ~0.14-0.30 s/frame, cached, once per clip
Pass B   signals.jsonl -> baseline -> rules -> correlate -> events.json -> render      seconds
```

Pass A is the only expensive step and the only step that opens the video (besides evidence cutting
and rendering). Without this split, every threshold change costs ~19 minutes of re-scanning. The
frozen interface between them is [`pipeline/BEHAVIOUR_CONTRACT.md`](pipeline/BEHAVIOUR_CONTRACT.md).

## 3. What was measured first, and why it rewrote the design

Numbers from `tools/td_probe.py` and `tools/run_pass_a.py` on the five CBT-cubicle CCTV test clips
(88–282 s, 640x480–1280x720, 8–25 fps, 1–13 candidates). Each of these contradicted an assumption
the earlier code made.

**3.1 Absolute head-pose thresholds are unusable on this footage.** `head_dir` labels 91–97% of
all observations `LEFT` or `RIGHT`, and `|yaw|` has a median of **1.27–1.60 against a clip ceiling
of 1.60**. On the hero clip the p5/p50/p95 of `|yaw|` are **1.600 / 1.600 / 1.600** — fully
saturated — and **91.9%** of observations exceed the existing `YAW_T = 0.55`. These cameras are
corner-mounted while candidates face a monitor, so **a profile view is the resting state**, and a
saturated score has no gradation left for a deviation to be measured against.

Two consequences, both implemented:
- `signals.py` emits `yaw_raw`, the same weighted head-cue sum **without** the ±1.6 clip, importing
  the identical weights so the two cannot drift apart. Rules read `yaw_raw`; the overlay still
  draws the clipped `yaw`.
- Every rule threshold is in **MAD units of that student's own baseline**, never a global value.

**3.2 Which joints can carry a rule.** Fraction of keypoints above conf 0.5: shoulders 0.88–1.00,
hips 0.68–0.97, nearer wrist 0.60–0.94, far wrist 0.47–0.94, nose 0.33–0.94, ears strongly
asymmetric (clip 03: `l_ear` 0.94 / `r_ear` 0.04 — exactly what a profile view predicts). So rules
are built on shoulders and hips; wrists carry an explicit visibility flag. A wrist-confidence
collapse *while the torso stays confident* is not a failure, it is the behaviour "both hands
hidden".

**3.3 Object detection cannot be a trigger here.** COCO class 67 (cell phone) fires 0–20 times per
36 frames, and clip 03 — *titled* "CCTV Mobile Usage" — scores **zero**. The bundled
`phone_v8n_indusv.pt` fires at 0.94 on a monitor, 0.68 on a desk and 0.50 on a cubicle wall
(rendered to be sure: `reports/td_probe/indusv_f8868.jpg`), while missing the one candidate
actually holding something to her ear. So tier 1 never names an object. It detects the **posture**
— hand-to-head, hands out of view — which is present in all three phone clips. A fine-tuned phone
detector is the last task, not this one.

**3.4 An ingest bug that was poisoning the warm-up.** Reading sequentially from frame 0 returns
garbage on 2 of 6 clips: the hero clip yields **22 unusable frames** (`std` 7.8 rising to 23,
against a healthy 74) and clip 03 yields 7. A single `cap.set(CAP_PROP_POS_FRAMES, 0)` before the
first `read()` fixes it completely. This matters because those first seconds are exactly where the
seat map is built. `signals.py` applies the fix and records `leading_bad_frames` in its metadata
rather than silently working around it.

## 4. Modules

| file | role | state |
|---|---|---|
| `pipeline/BEHAVIOUR_CONTRACT.md` | frozen pass A / pass B interface: row schema, meta, z-score records, `Event`, `events.json` | done |
| `pipeline/signals.py` | pass A. One pose+track sweep at 5 Hz -> one row per `(sid, t)` with ~40 scale-free signals | done, self-tested |
| `pipeline/baseline.py` | per-student causal robust baseline (median + MAD) -> z-scores | done, self-tested |
| `pipeline/patterns.py` | declarative rule engine, hysteresis + minimum hold + refractory -> `Event` | in progress |
| `pipeline/correlate.py` | merge overlapping events, co-occurrence confidence, staff suppression | in progress |
| `pipeline/events.py` | event log, 20 s evidence clips, marked keyframes | in progress |
| `pipeline/alert_overlay.py` | pattern chips, per-student state colour, alert banner, strip timeline | in progress |
| `tools/run_pass_a.py` | pass A driver over all clips | done |
| `tools/td_probe.py` | the measurement harness section 3 is built on | done |
| `tools/analyze_clip.py` | single entrypoint `analyze(video, out_dir)` for the later upload UI | not started |

### Two rules every module obeys

1. **Absence is a feature, not a gap.** A missing sample is a missing row — never interpolated,
   never zero-filled. A student bent double is missed by the detector, and that *is* a posture.
2. **No absolute pixel or angle threshold may gate a rule.** Lengths are divided by box height,
   shoulder width, or the clip's measured seat pitch; deviations are in the student's own MAD
   units. This is what lets a threshold move to a camera we have never seen.

### The baseline is causal on purpose

The baseline for a sample at time `t` uses only that student's samples strictly **before** `t`: an
expanding window while `t < warmup_s`, then a trailing 30 s window. A whole-clip median would be
marginally better on a finished file and would not exist in the live dashboard this feeds, so it is
not used. `warmup_s = min(20 s, 25% of the clip)`, and **no rule may fire inside it**.

The self-test enforces this, and it has already earned its keep: it failed on the first run because
the MAD floor was being calibrated across the whole clip, which meant a student turning at t=60 was
silently rescaling every z-score at t=10. The floor is now calibrated on the warm-up window only —
the same trade `seats.build_seats` makes.

Two stated limitations, both measured rather than asserted:
- A trailing baseline **adapts**. The same 0.5 total change in head pitch gives peak |z| 2.7 spread
  over 80 s (absorbed, does not fire) and peak |z| 50 delivered in 2 s (fires). That is the right
  bias for catching events and the wrong bias for catching slow drifts.
- A student who never moves has MAD ~ 0, and dividing by that would manufacture a 500-sigma event
  from one pixel of jitter. The floor is `max(15% of the pooled cross-student scale, 5% of the
  signal's own magnitude)`; on a perfectly constant synthetic series that caps |z| at 20 instead of
  10000.

## 5. Pattern set — 14 rules covering 22 of the 44 behaviours

Tier **A** = built on shoulder/hip/box geometry, expected to hold. Tier **B** = depends on wrists
or the pitch cue, needs calibration against its own baseline distribution before the threshold is
trusted.

| rule | behaviours | signal (all deviations vs the student's own baseline) | tier |
|---|---|---|---|
| `HEAD_TURN_SUSTAINED` | 1, 2 | yaw deviation held >= 3 s, side as an attribute | A |
| `HEAD_TURN_EXTREME` | 3 | yaw deviation + both ears weak + shoulder rotation agreeing | B |
| `GAZE_SHIFT_REPEATED` | 4 | >= 3 baseline crossings within 5 s | A |
| `HEAD_DOWN_SUSTAINED` | 5 | pitch deviation >= 5 s (the lap-check posture) | B |
| `TORSO_ROTATION` | 9, 13 | shoulder azimuth + width-ratio deviation >= 3 s | A |
| `LEAN_INTO_NEIGHBOUR` | 6, 14 | centroid shifted toward an *occupied* neighbour, >= 2 s | A |
| `STAND_UP` | 11 | box height up and centroid-y up together, >= 2 s | A |
| `SEAT_VACATED` | 12 | seat unoccupied >= 10 s after being occupied | A |
| `PROXIMITY_PAIR` | 19, 20 | inter-head distance below baseline, >= 2 s | A |
| `REACH_TO_NEIGHBOUR` | 23, 24 | wrist extends toward a neighbour, >= 1 s | B |
| `HAND_TO_HEAD` | 10, 27 | wrist within r x shoulder-width of the head, >= 2 s | A |
| `HANDS_OUT_OF_VIEW` | 22, 26 | both wrists below the hip line, or a confidence collapse while the torso stays confident, >= 5 s | B |
| `POSTURE_SHIFT_ABRUPT` | 7, 17 | centroid/shoulder velocity spike vs own baseline | B |
| `TRACKING_LOSS` | 44 | frame detection count collapses vs its rolling median | A |

**Deliberately dropped, with the reason**, so the coverage claim is honest: ceiling gaze (no
calibration target), desk-plane behaviours (need a desk model or more than 8 fps), pocket/bag (no
reliable bag class), finger tapping (below this resolution), all object-identity behaviours
(deferred with the phone work), exam-timing behaviours (need start/end bell metadata we do not
have), audio behaviours (Stream 3), and seat/roster mismatch (needs a registered roster).

## 6. Confidence is a triage score, not a verdict

```
confidence = clip(0.25*dev + 0.30*hold + 0.20*coverage + 0.25*co_firing, 0, 1)
```
with `dev = min(peak_dev / (2*threshold), 1)`, `hold = min(hold_s / (2*min_hold_s), 1)`, and
`co_firing = min(count / 2, 1)`. `coverage` is reported alongside it, so a low-observation event
says so. A person tagged `role="staff"` is multiplied by 0.35 — **downgraded, never dropped**,
because an invigilator behaving oddly is still worth showing a human.

Staff suppression matters concretely: clips 01 and 02 both contain a walking invigilator leaning
over a candidate, which would otherwise fire `PROXIMITY_PAIR` and `LEAN_INTO_NEIGHBOUR` on sight.
A track that never anchors to a seat, or that stands tall while crossing two or more seat pitches,
is tagged staff.

## 7. Pass A results on the test set

`imgsz=960`, `sig_hz=5`, ByteTrack, CPU only (ARM64, no GPU). 18.6 min for 856 s of video.

| clip | duration | rows | seats | peak concurrent | occupancy | s/frame | lead_bad |
|---|---|---|---|---|---|---|---|
| `hero_seat12` | 88.4 s | 3489 | 18 | 12 | 0.51 | 0.136 | 22 |
| `c04_talking` | 143.1 s | 3210 | 12 | 8 | 0.47 | 0.171 | 0 |
| `c01_phone` | 131.3 s | 1279 | 13 | 4 | 0.15 | 0.136 | 0 |
| `c02_phone` | 212.2 s | 2485 | 13 | 5 | 0.18 | 0.296 | 0 |
| `c03_mobile` | 281.8 s | 2110 | 7 | 4 | 0.18 | 0.292 | 7 |

Read `seats` against `peak concurrent`: the seat map is clustered from track anchors, so a sparse
hall with people walking through over-segments (c01: 13 seats for 4 concurrent candidates). That is
a known cost of inferring seats from motion rather than from a registered map, and it is why
`correlate.py`'s staff heuristic reads per-track span rather than seat identity alone.

## 8. Verification approach

- Every module ends in a self-test that builds a **synthetic** case with a known answer, asserts
  it, prints what it measured, and only then touches real footage.
- **Invariance guard**: translate and rescale a whole clip's detections and assert the signals are
  unchanged. `signals.py` checks 13 scale-free signals this way. A rule that changes when the
  camera moves is a rule that learned the room.
- **Baseline-necessity check**: run the head rules with a global threshold and with the per-student
  baseline on the same data, and report both counts. On the synthetic case the global threshold
  flags a resting student on **100%** of samples while the baseline flags **0%**, and both catch the
  actual 4 s turn. This is measured, not asserted.
- **Staff-suppression check** on clips 01 and 02, which contain the walking invigilator.

## 9. Not done, and not claimed

- **No accuracy claim.** Precision and recall have **not** been measured. The clip filenames name
  the violation but not the second it happens, so there is no frame-level ground truth to score
  against. Everything reported is label-free: coverage, alerts per student-minute, baseline
  stability.
- Layers 4–6 are pending: VLM verification, the alert queue UI, the upload entrypoint.
- The phone detector is not fine-tuned; tier 1 does not name objects.
- The 2.2 h seat-exchange clip and all audio behaviours are out of scope for this pass.
- The Android app in this repo is a proof-of-concept toy (on-device pose and person detection). It
  is not part of this pipeline.
- The shipped hero overlay from the previous milestone has two known defects: one duplicate
  detection giving a single student two ids, and one missing skeleton. Neither is fixed yet.

## 10. Running it

```bash
# pass A: sweep every clip once, cache the signal timelines (~19 min for the 5 test clips)
python tools/run_pass_a.py --imgsz 960 --sig-hz 5

# module self-tests
python pipeline/signals.py
python pipeline/baseline.py
```

Environment notes for this machine: use the system Python (ARM64 has no `opencv` wheel matching the
pinned `requirements.txt`), set `PYTHONUTF8=1`, and point `YOLO_CONFIG_DIR` at a local cache. Do not
source `env.sh` — it derives its cache paths from a drive that does not exist here.
