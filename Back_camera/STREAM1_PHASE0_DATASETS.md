# Stream 1 (rear camera) — Phase 0: what public data actually exists

**Revision 5, 2026-08-23 — the lens numbers are re-run.** The arc overlays were challenged (they fit
curtains, and in one room seated students), which surfaced a real bug: arcs were not de-duplicated, so
12–35% per scene were re-measurements of one edge. Fixed, plus two new adversarial columns in §2.3 — a
worst-region jackknife and a static/moving split. Verdict unchanged; the back band is now **+5.5 to
+9.1%**. `STREAM1_PHASE04_BACK_AUDIT.md` Revision 3 has the detail.

**Revision 4, 2026-08-22 — the lens verdict is corrected.** Revision 3 reported the back 1,900 as
"100% fisheye, all four rooms." **That was a by-eye reading and it was wrong.** A gated measurement
(`data/lens_check.py`, synthetic ground truth, results in `reports/lens_check.json`) shows the four
rooms carry **wide-angle barrel distortion, not fisheye**: full-width bow +5.5 to +9.1% against a
+0.88% near-rectilinear control and a +11.32% strong-barrel control, with no image circle in any
room. §2.3, §6 item 7 and §7.1 are corrected; the audit doc's §4 carries the method and the retraction
in full. The practical consequence shrinks: Brown–Conrady undistortion, not the fisheye model.

**Revision 3, 2026-08-22 — the back 1,900 are now AUDITED.** Revision 2's central caveat was that
Stream 1's only in-viewpoint data had never been measured. It has been, on the user's own copy:
**[`STREAM1_PHASE04_BACK_AUDIT.md`](STREAM1_PHASE04_BACK_AUDIT.md)** holds every number. Sections
2.1, 2.2, 2.3, 6 and 7.1 are updated with measured values, and each carries a ✅ CONFIRMED,
⚠️ CORRECTED or 🔴 ANSWERED marker showing what the prediction was and how it turned out —
predictions are kept visible, not quietly overwritten. Two results change the plan: **the training
data is wide-angle barrel-distorted** (Revision 3 said fisheye; see Revision 4 above) and **the
`Stand` class labels invigilators, not students.** One claim in Revision 2 was outright wrong and is
corrected in §6.1: rear-view exam *video* does exist, it was simply never published.

**Revision 2, 2026-08-22.** Revision 1 was written before the camera was specified and assumed a
ceiling-mounted IR fisheye. The user has now locked the configuration, which inverts the dataset
priority. Superseded sections are marked 🔴 **SUPERSEDED** and kept, not deleted — every dataset
fact in them was verified and is still true, it just matters less now.

---

## 0. Locked configuration

| decision | value | date |
|---|---|---|
| Data policy | **public datasets only** | 2026-08-22 |
| Cross-camera identity | **shared seat grid** (not appearance re-ID) | 2026-08-22 |
| 20 s evidence bundle | **Stream 1 owns it** (Stream 2 dropped Phases 5 & 7) | 2026-08-22 |
| **Sensor** | **normal visible-light camera, locked in colour mode** — not IR | 2026-08-22 |
| **Mounting** | **rear wall, elevated oblique, looking forward across the rows** | 2026-08-22 |
| **Lens** | **rectilinear / moderate wide-angle (~90–100° HFOV) — NOT fisheye.** If one camera cannot cover the hall, use **two rectilinear rear cameras**, not one fisheye | 2026-08-22 |

The sensor and mounting decisions closed the blockers Revision 1 ended on. The lens decision
closed the last parameter the architecture's "rear fish-eye camera" phrasing left open.

### Why not fisheye — the pixel budget

A 2048 px fisheye spread over 180° yields **~11 px/degree**. A 4K rectilinear over ~90° HFOV
yields **~43 px/degree**, because it does not spend pixels on ceiling and side walls. Estimated
(assumptions stated, not measured): 15 m hall depth, furthest student, ~0.6 m of visible seated
height above the desk:

| lens | px on the furthest student | verdict |
|---|---|---|
| 4K rectilinear, ~50° VFOV | **~93** | ✅ comfortable |
| 1080p rectilinear, ~50° VFOV | ~46 | ⚠️ exactly Stream 2's p05 floor |
| 2048² fisheye, 180° | **~26** | ❌ unusable |

Stream 2 measured person boxes at **115×137 px median, 46×62 px p05**, and 46×62 was already the
regime where SAHI tiling was under consideration. 26 px is not a hard case.

Three further reasons, independent of the pixel budget:

1. **The measured cross-lens penalty is the largest in the repo** — §2.3's table: 71.2% vs 96.9%
   detection recall, IoU@0.5 22.5% vs 65.6%, box inflation 2.23× vs 1.18×. Note what that table
   actually contrasts, now that it has been measured: a **near-rectilinear** scene against a
   **strong-barrel** one (+0.88% vs +11.32% full-width bow), not rectilinear against fisheye. So it
   is a lower bound on the fisheye penalty, not an estimate of it — that damage came from a lens
   inside the rectilinear family, and fisheye is a projection change on top of it. And the mitigation
   (undistortion, Phase 1.1) was never built.
2. **It compounds the depth problem of §3.** Fisheye angular resolution falls off toward the image
   edge, and in a rear-oblique view the far rows land off-axis. Both falloffs stack.
3. **It degrades the seat grid, which is load-bearing.** A homography onto the seat plane is
   well-conditioned on a rectilinear image; fisheye requires a lens model or an undistortion pass
   first, injecting calibration error into the single mechanism chosen for cross-camera identity.

The reason to *tolerate* fisheye is also gone: the rotated-box argument (§4) was entirely about
ceiling-down mounting, which is dropped. Fisheye is now pure cost.

**The coverage exception, and how to take it.** Mounted at the rear wall, the nearest row is close
and laterally spread, so it subtends the largest angle and may not fit. If it does not: **two
rectilinear rear cameras.** The shared seat grid already requires multi-camera-to-one-ground-plane
correspondence for front↔back, so back-left↔back-right is the same code path, not new work — and
FRIDA validates exactly that machinery. Measure hall depth, width and mounting height before
ordering.

---

## 1. The headline, restated for this configuration

The good news is larger than expected. Stream 2's front camera was verified by eye at native
resolution as a **front-mounted elevated oblique CCTV camera, mounted high at the front of the
room looking back and down across the rows** (`reports/phase0_findings.md`, "View type —
CONFIRMED CORRECT"; `RUNNING.md` Phase 0.5d). Stream 1 as now specified is the **mirror image of
that** — same elevation class, same obliquity, same barrel-distortion regime, same
scale-falls-off-with-depth problem, opposite direction. Stream 1 is not a new geometry. It is
Stream 2's geometry turned around, and Stream 2's measured geometric priors carry over.

The bad news is specific and needs saying plainly:

> **This decision maximises reuse of Stream 2's *code* and minimises reuse of Stream 2's *data*.**
> Stream 2's keystone corpus (ExamCheat-MultiV, 116.8 min of real exam video) is **entirely
> front-view** and does not transfer. Stream 1's only in-viewpoint data is **1,900 still images**
> — now audited, and the audit both improved and complicated this picture.

Both halves of that are new findings in this revision, and §2 and §3 are the evidence.

**Revision 3 update — how that assessment survived measurement.** Better than expected on
substance: the back 1,900 beat the front 1,100 on box count (12,481 vs 7,192), on minimum box size
(p05 59×77 vs 46×62), on class balance (54.9% vs 65% dominant), on movement-class coverage (1.8–4.0×),
and — most consequentially — on **scene count, 4 rooms vs 2**, which makes a genuine 3-way
scene-disjoint split possible for the first time in this project. Worse than expected on two
specifics that no amount of data volume fixes: the data is **wide-angle barrel-distorted** against a
rectilinear deployment (§2.3 — Revision 3 said *fisheye* here; measurement corrected that, and the
penalty is smaller than it looked), and the **`Stand` class is mislabelled** (§2.2). And one thing got
strictly better: the "no rear-view video exists" claim was wrong — ~8.5 h of it was recorded, just
not published (§6.1). Net: Stream 1's *data* position is stronger than Revision 2 assumed; its
*label* position is weaker.

---

## 2. The data that is actually in Stream 1's viewpoint

### 2.1 The 1,900 back-facing images — Stream 1's Tier 1, and it was nearly deleted

`Dataset_labelled` (Roboflow `megh-desai/cctv-fraud-detection-1yo3b`, `Dataset_labelled.zip`,
908 MB) contains **3,000 images: 1,100 front-facing and 1,900 back-facing.** Stream 2 audited
only the 1,100 and set the 1,900 aside, correctly — a rear view is useless to a front-camera
stream. `front = total − back` is how the 1,100 was even derived
(`reports/phase0_findings.md` line 15).

**Those 1,900 back-facing images are rear-oblique exam-hall frames. That is Stream 1's
viewpoint, and it is the only public source of it found anywhere in this survey.**

🔴 **Action required, time-sensitive.** `STREAM2_IMPLEMENTATION_PLAN.md` §0.4 and the cleanup
list at `RUNNING.md:624` both instruct: *delete `BACK CAMERA.zip` (597 MB) after final
sign-off.* `RUNNING.md:40` records *"(Back-facing zip NOT yet deleted — pending final
sign-off.)"* — so it still exists. **Cancel that deletion.** The files are also inside the
retained `Dataset_labelled.zip` (the zip was verified an *exact filename subset*, 0 back-only),
so nothing is lost either way — but `BACK CAMERA.zip` is the already-separated form of Stream 1's
only in-viewpoint dataset, and re-deriving the split is wasted work.

✅ **MEASURED, 2026-08-22.** These 1,900 images have now been audited on the user's own copy of
the data. Full numbers: **[`STREAM1_PHASE04_BACK_AUDIT.md`](STREAM1_PHASE04_BACK_AUDIT.md)**.
Headline: 1920×1080 throughout, **12,481 boxes** (vs the front's 7,192), **4 rooms** rather than
the front's 2 scenes, box p05 **59×77** (better than the front's 46×62), shipped split 96.5% /
100% leaked, and **all four rooms are wide-angle with barrel distortion — not fisheye** (measured;
Revision 3 claimed fisheye by eye and was wrong). The paragraph below is what this section
predicted before the audit ran; each prediction is now marked with how it turned out. Two findings
the predictions did not anticipate are in §2.2 (the `Stand` class) and §2.3 (the lens).

**What was predicted here before measurement, and how each held up:**

- ✅ **CONFIRMED — the official split is just as leaked.** Back subset: valid **96.5%**, test
  **100.0%** at cos ≥ 0.95 (median max-cos 0.9956 / 0.9968). And worse than predicted in one
  respect: the shipped back test set is **35 images**, too small to report from even if it were
  clean. The standing rule holds unchanged.
- ✅ **CONFIRMED — no same-room validation set exists.** Per-room near-duplicate density: room s0
  median **669 twins ≥0.95 of 703 frames**, s1 406/550, s2 469/531. Same picture as the front
  subset. But the *remedy improves*: with 4 rooms instead of 2 scenes, Stream 1 can hold out a
  validation room **and** a separate test room — a genuine 3-way scene-disjoint split, which the
  front subset's 2 scenes could never support. The `val_leaked_monitor.txt` naming convention
  still applies to any monitor block carved from a training room.
- ✅ **CONFIRMED — and now quantified in seconds, not frame ids.** Back subset: median frame-id
  gap **238**, **0.32%** adjacent, **longest consecutive run 2**. The frames carry a burned-in
  OSD clock, which let the ids be calibrated: **29.95 fps** in s0, **25.00** in s1 and s2 — so the
  median gap is **7.9–9.5 real seconds**. Motion is untrainable from this export, as predicted.
  ➜ **But the surrounding claim was wrong and is corrected in §6:** the source video is not
  nonexistent. Roughly **8.5 hours of continuous 25–30 fps rear-oblique exam-hall footage** was
  recorded across the four rooms on 2023-06-17; only every ~240th frame was published.

### 2.2 The labels are Stream 1's taxonomy, not Stream 2's

`Dataset_labelled`'s six classes. Front column measured by Stream 2 over the 1,100 front images
(7,192 boxes); **back column measured 2026-08-22** over the 1,900 back images (12,481 boxes).

| class | back boxes | back share | front boxes | front share |
|---|---|---|---|---|
| `correct posture` | 6,846 | **54.9%** | 4,658 | 65% |
| `LeftSideMove` | 1,963 | 15.7% | 836 | 11.6% |
| `Stand` | 1,483 | 11.9% | 373 | 5.2% |
| `RightSideMove` | 1,344 | 10.8% | 739 | 10.3% |
| `ForwardMove` | 483 | 3.9% | 189 | 2.6% |
| `BackwardMove` | 362 | 2.9% | 397 | 5.5% |

Stream 2's verdict on these was *"a coarse posture/direction signal … **not** the 10-class
behaviour taxonomy"* — because Stream 2's job is head pose, hand gestures and objects. **For
Stream 1 these are close to the actual target classes.** The architecture assigns Stream 1 body
posture, orientation, leaning and movement; `LeftSideMove`/`RightSideMove` are body-rotation
proxies and `ForwardMove`/`BackwardMove`/`Stand` are the leaning and out-of-seat cues.

✅ **On the numbers the back subset is the better half**, which the caveats below predicted it
might not be: imbalance is **less** severe (54.9% vs 65% dominant) and every movement class except
`BackwardMove` is far better populated — `LeftSideMove` 2.3×, `Stand` 4.0×, `ForwardMove` 2.6×,
`RightSideMove` 1.8×.

🔴 **But one class is semantically wrong, and no statistic in the table shows it. `Stand` labels
the INVIGILATOR, not a student standing up.** 30 of 30 crops sampled across all four rooms and
both depth bands are standing *staff* — lanyards, exam scripts, podiums, walking the aisles. Not
one is a seated student who stood up. 66% of `Stand` boxes sit in the top image band (where only
19% of all boxes are), and per-room share tracks staff behaviour, not student behaviour: s0 17.0%,
s1 13.0%, **s2 2.5%**, s3 12.3% — the room where the invigilator sat down has almost no `Stand`
labels. Full evidence in
[`STREAM1_PHASE04_BACK_AUDIT.md` §6](STREAM1_PHASE04_BACK_AUDIT.md).

For a proctoring system this inverts the class's meaning: "an adult is standing at the front of the
room" is the most *normal* thing in an exam hall, not an anomaly. Consequences: **do not use
`Stand` as a suspicion signal** (drop it, or relabel `person_standing` and use it as context —
knowing where the invigilator is helps suppress false positives near them); a genuine
student-stood-up detector **cannot be trained or validated on this data**; and **the other five
classes must be re-inspected by eye before any of them is trusted**, since `Stand` was wrong in a
way every summary statistic missed.

Two caveats from before the audit that still stand: the labels are **per-frame static** (they name
a posture, not a motion, despite the "Move" names), and imbalance remains real at 54.9% even
though it improved.

### 2.3 The annotations cannot train a detector — for either stream

Off-the-shelf YOLO11n vs `Dataset_labelled` ground truth, 25–30 sampled frames per scene:

| criterion | scene0 (near-rectilinear) | scene1 (strong barrel) |
|---|---|---|
| GT centre inside a detection | **96.9%** | **71.2%** |
| ≥70% of GT box covered | 84.4% | 67.0% |
| IoU ≥ 0.3 | 90.0% | 53.9% |
| IoU ≥ 0.5 | 65.6% | **22.5%** |
| detection area / GT area | 1.18× | **2.23×** |
| persons found vs labels present | **2.12× more** | **3.22× more** |

The annotations are **incomplete** — YOLO finds 2.1–3.2× more real people than are labelled, so
training on them teaches a detector to *suppress* real students. That conclusion is
viewpoint-independent and applies to the back 1,900 too.

➜ **The back subset's value to Stream 1 is the posture/orientation labels on rear-view crops,
not detection supervision.** Detection stays pretrained.

➜ And the right-hand column is the warning, though **not the one Revision 2 first drew from it.**
Deployment is now rectilinear (§0), so scene1's 22.5% IoU@0.5 and 2.23× box inflation do not
describe the deployment view. The risk inverted instead — and the audit has now resolved it, in a
**less bad direction than Revision 3 reported.**

🔴 **ANSWERED, 2026-08-22 — the back 1,900 is wide-angle with barrel distortion. NOT fisheye.**
All four rooms. Measured, not judged by eye, with a synthetic ground-truth gate:
`data/lens_check.py`, results in `reports/lens_check.json`, one-page summary in
`reports/lens/lens_verdict.png`, method and full retraction in
[`STREAM1_PHASE04_BACK_AUDIT.md` §4](STREAM1_PHASE04_BACK_AUDIT.md).

| scene | full-width bow % | 95% CI | % of arcs bowing outward | worst region deleted | static half |
|---|---|---|---|---|---|
| front scene0 = R-602 (near-rectilinear control) | **+0.88** | [−1.37, +3.20] | **67%** — near a coin flip | +0.32 | +0.50 |
| front scene1 = Room 813 (strong-barrel control) | **+11.32** | [+10.12, +12.67] | **100%** | +10.74 | +11.20 |
| back, 4 rooms | **+5.5 to +9.1** | all excluding zero | **85–97%** | +3.9 to +8.7 | +5.1 to +10.1 |

The outward column is the part that needs no lens model at all: curvature belonging to *objects*
(curtain folds, a seated student's back) is randomly signed and converges on 50%, curvature belonging
to the *lens* is systematically outward. The last two columns exist because the arc overlays drew a
fair objection — arcs *are* being fitted to curtains, and in R-603 (55 frames of a seated exam, where
a median cannot remove people who never move) to students as well. Rejecting those arcs individually
proved impossible; two attempts are recorded as failed in `lens_check.py`. So instead: **delete the
worst sixth of the frame** (whichever cell holds the curtains, its deletion is one of the six refits —
for two back rooms the worst cell *is* the window wall, and losing it costs R-603 +7.86 → +5.60), and
**keep only the arcs on the content that moved least over the clip**, which reads *higher* in three of
four back rooms at 100% outward. People and fabric dilute the signal rather than produce it. R-602,
the control, has curtains on its own window wall with arcs fitted along them, and reads +0.88.
CSE Lab-812 is the weakest room and should be quoted as such: +5.45, CI [+2.72, +7.37], +3.92 worst-case.

⚠️ **Revision 3 said "100% fisheye, all four rooms," on my by-eye reading. That is retracted.** It
rested on three claims; measurement kept one and destroyed two. Kept: the bowed wall, ceiling and
tile lines are real, and now quantified at several times the near-rectilinear control. Destroyed: the
"curved corner vignetting = edge of the image circle" evidence is **refuted** — corner luminance is
often *higher* than centre (back_s0 TL 192 vs mid 99; front_s0 TR 177 vs mid 86) and the pattern differs
per room, which a shared lens's vignette physically cannot do; those dark corners were curtains,
brick and doormats. Also retracted: **~110–130° HFOV**, for which there was never a valid estimate.
Sharpest single check — **R-602 and R-603 are neighbouring rooms on the same DVR and read +0.88 and
+7.86**, so this instrument reads lenses, not rooms.

So the conditional this section set out has fired, but softly: **Stream 1's only in-viewpoint
training data sits in a more distorted lens geometry than it will deploy on.** That still puts
Stream 2's never-completed undistortion work (Phase 1.1) on Stream 1's path — to bring the *training
data* to the deployment geometry, not the reverse — but at a fraction of the cost, because barrel at
this magnitude takes the ordinary **Brown–Conrady polynomial (`cv2.undistort`, k1/k2)** rather than
the fisheye camera model (`cv2.fisheye`), with modest edge loss. The blocker is no longer "which
model" but "a trustworthy calibration": `lens_check.py`'s own `k1` is an explicitly **unvalidated**
diagnostic and must not be used — per-line object curvature (±5–13%) swamps the lens signal (~2%) at
these radii. That needs a checkerboard or bundle adjustment on the source video. The two alternatives
remain rejected on evidence: training distorted and deploying rectilinear is the 22.5%-IoU transfer
in the table above, and switching deployment reopens a decision made on pixel-budget physics (§0) to
accommodate a 1,900-image public dataset.

⚠️ **A method note worth carrying forward, now with its own correction.** The audit script's cheap
statistical hint reported box height explained by image row r² = 0.23 versus by radius r² = 0.02 — an
11× ratio pointing at "rectilinear" — and I overrode it with my eye. **The hint was pointing the
right way and my eye was wrong.** The proxy still is not sound enough to settle the question (seated
grids confound depth with image row, and neither tracks the lens), so `audit_back.py` should keep
printing it labelled **HINT ONLY** and keep refusing to emit a verdict. But the Phase 0.5d lesson was
mis-drawn: a cheap statistic cannot settle a geometry question, **and neither can an unaided eye.**
What settles it is a measurement with a control that does not depend on anyone's judgement — which is
why `lens_check.py --selftest` imposes a known distortion and refuses to report scene numbers unless
it recovers it. That gate caught six successive estimators that all looked plausible, including one
that reported a 3% bow on a provably straight scene. Keep the gate.

### 2.4 ExamCheat-MultiV does not transfer — hypothesis tested and refuted

I checked whether "MultiV" meant multi-**view**, which would have handed Stream 1 real rear-view
video and handed the seat grid free correspondence pairs. **It does not.**

107 filenames appear in all three of V3/V4/V5 with different durations, which looked like three
synchronised cameras on one session. `RUNNING.md` §0.5c refuted it visually: V3, V4 and V5 are
the same physical hall but **different cohorts in different clothing**, each phase internally
consistent across its whole DSC range. **Each of V3/V4/V5 is one session, one camera placement.**
The shared filenames are independent per-camera Nikon numbering.

So of ExamCheat-MultiV's 635 real videos / 116.8 min: V3–V5 are *"exactly the front-mounted
overhead/oblique CCTV view **Stream 2** needs"*, the 6 V2 behaviour clips (8.05 min) and V2
`DSC_0205–0208` (7.5 min) are staged 3rd/4th rooms at the same *"correct angle"*, and V1 plus the
67 crops are excluded outright (one actor, portrait phone video, one-directionally confounded —
a naive `fps≥45⇒normal` rule scores 81.3% against a 63.3% baseline using zero pixels).

**There is no rear-view footage in it.** Stream 1 does not inherit Stream 2's keystone corpus.
It remains useful for behaviour priors, for the window/anomaly machinery, and as the source of
Stream 2's per-student scores at fusion time — but not as Stream 1 training or eval data.

---

## 3. What the rear-oblique view can and cannot see

Reasoned from the front/rear cue table Stream 2 used to settle its own viewpoint
(`RUNNING.md:444` — *"a rear camera sees the chair back and the student's back, never the desk
front"*). Pre-committing this before writing feature code:

| signal | visible from behind? | note |
|---|---|---|
| head position, gross head yaw | ✅ | from silhouette + ear/shoulder relation, not from the face |
| **shoulder-line orientation** | ✅ | the primary body-rotation cue — turning toward a neighbour |
| torso lean (displacement from seat centroid) | ✅ | the primary leaning cue |
| standing / out-of-seat | ✅ | strongest signal in the view |
| gross movement, trajectory | ✅ | needs video, which §2.1 says this data does not have |
| **hands** | ❌ | occluded by the student's own torso — hands are in front, on the desk |
| face, gaze, expression | ❌ | Stream 2's job |
| phone / chit / paper on desk | ❌ | Stream 2's job |
| hips, knees | ❌ | occluded by the chair back |

This is a coherence result worth noting: **the viewpoint, the `Dataset_labelled` label set, and
the architecture's Stream 1 / Stream 2 split all agree on the same division of labour.** The
architecture is not arbitrary here — hands and faces genuinely cannot be seen from behind, and
shoulder rotation genuinely cannot be seen well from the front.

**Pose consequence, pre-committed:** a full 17-keypoint COCO skeleton is not available from
behind. Build Stream 1's features on **head, shoulders and elbows only**; discard hips, knees,
ankles and wrists rather than consuming low-confidence estimates of them. RTMPose will still
*emit* those keypoints — silently trusting them is the failure mode to avoid.

**The new hard problem:** scale falloff with depth. Stream 2 measured p05 person boxes at
**46×62 px** in the same class of view, and that is with the near rows *facing* the lens. Stream 1
must report every metric **stratified by row / depth**, exactly as Stream 2 was forced to
stratify head-orientation accuracy by head size. A single pooled number across a hall whose far
rows are 4× smaller than its near rows is not a capability estimate.

---

## 4. 🔴 SUPERSEDED — the overhead-fisheye datasets (Revision 1 Tier 1)

All facts below were verified in-session and remain accurate. They are **demoted from training
data to secondary use**, because every one of these datasets is **ceiling-mounted looking
straight down** and Stream 1 is now rear-wall oblique.

| dataset | size | annotations | why it is demoted |
|---|---|---|---|
| **CEPDOF** | 8 videos, **25,504 frames**, ≤13 people, small classroom, 2048²@1/10 Hz + 1080²@10 Hz | rotated boxes `[cx,cy,w,h,angle]`, **`person_ID` consistent across frames** | ceiling-down; rotated-box convention not needed |
| **WEPDTOF** | 16 clips, **188 identities**, 1–35 people/frame, in-the-wild indoor | CEPDOF format, temporally consistent IDs, ROI masks | ceiling-down, and not exam halls |
| **FRIDA** | 4 segments, **18,318 frames, 242,809 boxes**, 20 people, 2,000 sq ft classroom, **3 synchronised overlapping ceiling fisheyes**, 2048²@1.5 fps | CEPDOF format, **IDs consistent across cameras** | ceiling-down — but see below, this one keeps real value |
| **LOAF** | ~42K images, 45 scenes, 180° FOV | **radius-aligned** boxes, no track IDs | ceiling-down; ⚠️ **licence not stated**; page self-inconsistent on annotation count (448K counters vs 458K text — quote as ~450K, never a precise figure) |
| **HABBOF** | <6,000 frames, ≤4 people | human-aligned boxes | ceiling-down, tiny |
| **MW-R** | not stated | rotated boxes | ceiling-down |
| **DEPOF** | 65 GT inter-person distances + occlusion labels V-V/V-O/O-O | rotated boxes + measured real-world distances | ceiling-down |

**What survives the demotion, and it is not nothing:**

1. **FRIDA is still the test bed for the shared seat grid.** Three synchronised overlapping views
   with identities consistent *across cameras* is structurally the same problem as front/back
   correspondence: project detections from N views onto one ground plane and match. The
   homography-to-ground-plane machinery is viewpoint-agnostic even though FRIDA's viewpoints are
   not Stream 1's. This is the strongest remaining reason to obtain a COSSY dataset, and it
   validates the seat-grid decision before it is trusted in a real hall.
2. **CEPDOF / WEPDTOF remain the only MOT identity ground truth available.** Stream 2's Phase 2.1
   (MOTA / IDF1 / ID-switch count) was **never completed** because no labelled tracking data
   existed. These can score the *tracker logic*. ⚠️ But the numbers are **not capability
   estimates for Stream 1**: ceiling-down views have little inter-person occlusion, while
   rear-oblique-across-rows has severe inter-row occlusion. A tracker that scores well on CEPDOF
   has been shown to work in the easy occlusion regime only.
3. **Distortion robustness**, if the rear camera is wide-angle — same lens family, different
   scene geometry.

**RAPiD** (`duanzhiihao/RAPiD`, CVPR OmniCV 2020, YOLOv3/Darknet-53 with rotated boxes,
**weights released** as GitHub release assets, no form) is **no longer a candidate detector** —
its entire value proposition is rotated boxes for the overhead view. Reported AP@IoU 0.5 at
1024 px: MW-R 96.7 / HABBOF 98.1 / **CEPDOF 85.8**. Kept on record in case the mounting decision
is ever revisited.

## 4b. 🔴 SUPERSEDED — the IR sections (Revision 1 §1, §4, Tier 3)

The sensor is now visible-light, so:

- **LLVIP** (15,488 aligned visible+LWIR pairs), **SLP** (in-bed, 109 participants, LWIR),
  **TIDOS** (thermal doorway) — all irrelevant. LLVIP was in any case the wrong band: **LWIR
  8–14 µm** thermal, not the NIR ~850 nm that a night-vision CCTV camera produces.
- **CEPDOF's four-way illumination A/B** (lights-on / All-off / IRfilter / IRill, 3,000 frames
  each at identical 1080²@10 Hz in one room) drops from a **required experiment** to an
  **optional low-light robustness check**. It is still the cleanest such experiment available if
  hall lighting ever turns out to be marginal, and it is a real saving that it is no longer on
  the critical path.
- **The pose tier's risk is unchanged and still the weakest link.** **WEPDTOF-Pose** (from SSPCM,
  CVPR 2023) is the only real indoor overhead-fisheye keypoint set, distributed **via Baidu Pan
  only** (code `s723`) with **no licence stated anywhere** — but it is also ceiling-down, so it
  is now demoted too. **NToP570K** (NeRF-rendered top-view fisheye, >570k images, reports
  +33.3% AP for ViTPose-B) is likewise top-view; project page **not verified in either
  revision**. Net effect: Stream 1 has **no in-viewpoint pose data at all**, which is why §3
  pre-commits to a reduced keypoint set rather than planning around fine-tuned pose.

---

## 5. What carries over from Stream 2

**Code — safe to reuse, stream-agnostic:** `pipeline/seats.py` (259 lines, the strongest existing
component and the basis of the shared seat grid), `windows.py` (246), `ingest.py` (246),
`orchestrator.py` (480), `stabilize.py` (89, `cv2.phaseCorrelate` drift correction),
`overlay.py` (344), `track.py` (212), `device.py` (140), and the anomaly stack
(`b1_mil.py` 360, `b2_normality.py` 389, `fusion.py` 387, `fit_all.py` 230).

**Models:**

| Stream 2 component | carries over? |
|---|---|
| YOLO11n-pose detection + **ByteTrack** | ✅ axis-aligned is correct for this view — this is the big win of the oblique decision |
| RTMPose-s skeleton | ⚠️ upper body only (§3) |
| SAHI tiled inference | ⚠️ **re-measure.** Stream 2 dropped it for persons (0.5% *fewer* people for **4.2×** compute), but the rear view's far rows are smaller, so the tradeoff may flip. Do not assume either way |
| 6DRepNet head pose | ❌ useless from behind — and it was **rejected** anyway (25.5° median mirror disagreement, 44.0° on sub-40 px heads) |
| Gaze-LLE | ❌ needs the face side |
| Phone/chit YOLOv8 path | ❌ Stream 2's job, not visible from behind |

**Inherited constraints, unchanged:** public datasets only; Kaggle-first with Modal for heavy
work; **6 GB VRAM ceiling** (RTX 3050 on event day); 2–3 s realistic latency target. Reference
point: off-the-shelf YOLO11n at `imgsz=1280` runs **~1.0 s/frame on CPU, 2 threads, 1920×1080**
after warm-up — the 10.8 s first call was lazy init and must not be quoted.

**Do not `source env.sh`** — it points eight cache variables at a `D:` drive that does not exist
on this machine.

---

## 6. What does not transfer — stated plainly

1. ⚠️ **CORRECTED, 2026-08-22 — rear-view exam video exists; it was not published.** The original
   claim here was "no rear-view exam video exists, public or in-repo," and that is wrong. The
   burned-in OSD clocks on the back 1,900 show the export is a ~1-frame-per-8-seconds sample of
   **four continuous recordings of ~2 h 10 m each — roughly 8.5 hours of 25–30 fps rear-oblique
   exam-hall CCTV, all on 2023-06-17.** What is public is every ~240th frame. The gap in the plan
   is real and unchanged *for now* — 1,900 stills cannot train movement — but it is a **request**,
   not an impossibility: ask the Roboflow owner (`megh-desai`, `cctv-fraud-detection-1yo3b`, CC BY
   4.0) and/or the apparent source institution (DIU, visible on the room captions and furniture).
   Cheaper than any alternative and in the exact deployment viewpoint.
2. **Nobody is seated at a desk in any of the overhead-fisheye data.** CEPDOF is lunch meetings,
   FRIDA is arrivals and departures, WEPDTOF is offices and malls. Viewpoint, distortion,
   crowding and identity: yes. Seated exam behaviour: **zero**.
3. ✅ **RESOLVED BETTER THAN EXPECTED — there are 4 rooms, not ~2 scenes.** The prediction was
   "only ~2 scenes are likely available." The back subset has **four distinct rooms** (Lab-811 704
   frames, Room-802 551, Lab-812 532, R-603 55), so cross-room generalisation **can** be
   demonstrated from this data: hold out a validation room *and* a test room. This is the one
   respect in which Stream 1's data position is better than Stream 2's, which was stuck at 2
   scenes.
4. ✅ **RESOLVED — no cross-stream leak, and no free correspondence either.** The audit checked
   frame-id pairing as this item asked. **0 shared frame ids** between the front 1,100 and back
   1,900 (front range 24210–413165 sits inside the back range 254–1034529, sharing a global
   counter but no frame). So: a fused-system evaluation over both subsets **is** independent — the
   leak risk is closed. And the hoped-for upside did not materialise: there is **no free front/back
   correspondence ground truth**, so the shared seat grid must still be validated on FRIDA as
   planned.
5. **SCB-Dataset viewpoint is unverified.** Stream 2's plan leans on it for behaviour transfer.
   Its viewpoint (front/side/rear) was never checked and the HuggingFace mirror returned
   `400 content-blocked`. Check before relying on it.
6. 🔴 **NEW — the `Stand` class labels invigilators, not students** (§2.2). 11.9% of the back
   subset's boxes are staff. This does not "not transfer" so much as actively mislead: the class
   name promises the out-of-seat event and the pixels deliver the most normal thing in the room.
7. 🟡 **NEW, and downgraded on measurement — the training data is more distorted than the
   deployment will be** (§2.3). All four back rooms are wide-angle with **barrel distortion, ~10×
   the near-rectilinear control (+5.5 to +9.1% full-width bow) — but NOT fisheye.** Revision 3's
   "100% fisheye" was my by-eye reading and is retracted. Undistortion of the training data is still
   on the critical path, but as **Brown–Conrady `cv2.undistort` (k1/k2)**, not `cv2.fisheye` — and
   the real blocker is a trustworthy calibration, which `lens_check.py` does not supply.

---

## 7. Next actions

### 7.1 ✅ DONE — the back-facing 1,900 are audited (mirror of Stream 2's Phase 0.4)

**Ran 2026-08-22 on the user's own copy of the data. Findings:
[`STREAM1_PHASE04_BACK_AUDIT.md`](STREAM1_PHASE04_BACK_AUDIT.md).** Every row of the criteria table
below was measured; the outcome column records what came back. Two of the results change the plan
(§2.2 `Stand`, §2.3 the lens) and are reflected in those sections.

The runner is **`Back_camera/audit_back.py`**, to be placed at `data/audit_back.py`. It imports
`THUMB`, `SCENE_T`, `DUP_T`, `_jpgs`, `_split_of`, `_union_find`, `_frame_id` from `data/audit.py`
— the *same* 16×16 z-normalised signature and cosine clustering — so every back number is directly
comparable to the published front numbers rather than to a reimplementation. Three subcommands
matching `audit.py`: `extract`, `audit`, `sheets`. As run:

```
py stage/data/audit_back.py extract --root stage
py stage/data/audit_back.py audit  --root stage
py stage/data/audit_back.py sheets --root stage
```

Two notes that held up in practice:

- **It needs no zip.** `extract` prefers `BACK CAMERA.zip`'s filenames if that zip is present, and
  otherwise takes the **complement of `splits/foldA/*.txt`**. In the event the zip *was* on this
  machine and was used — and reading the zips rather than the extracted folder is what resolved the
  provenance conflict in the audit's §1.
- **The pre-committed rules fired automatically**, as `VERDICT:` lines in stdout and a `verdicts`
  array in `reports/audit_back.json`. The count came back **exactly 1,900**, so the abort did not
  trigger — which is itself the strongest available confirmation that the repo's front/back
  arithmetic is right.

**Verified before use, not just written**: `Back_camera/_selftest_audit_back.py` builds a synthetic
fixture with known properties and asserts 27 behaviours — every verdict fires when it should, plus
**three negative controls** where a rule must stay silent (uniform resolution, 2 scenes present,
a 3-frame run), the mismatch abort, and the two clean-error paths. All 27 pass. The fixture is
synthetic: it proves the *instrument* works, and says nothing about the real data. It earned its
keep — it caught two robustness gaps (an ambiguous depth-band edge case, and unguarded statistics
when a subset has no parsable frame ids) before either could corrupt a real number.

| output | pre-committed criterion | outcome |
|---|---|---|
| resolution, box count, students/frame, box-size distribution | report as measured; **stratify by depth**, no pooled-only numbers | 1920×1080 uniform · 12,481 boxes · 6.6/frame, max 27 · median 111×152, **p05 59×77** (front: 46×62) · 4 depth bands monotone 81×117→178×221, **2.2× scale range**, furthest band p05 height **66 px** |
| scene count via cos ≥ 0.90 clustering | if < 2 scenes, cross-scene folds are impossible — say so, do not substitute a same-scene split | 18 clusters, but 11 are singletons — the real structure is **4 rooms** read off burned-in captions (704/551/532/55). 3-way scene-disjoint split is possible; better than the front subset's 2 |
| **lens composition — rectilinear vs fisheye per scene** | **a decision input, not a statistic** (§2.3). Judge by eye at native resolution; the r² hints are **hints only** | 🟡 **wide-angle barrel in all 4 rooms, but NOT fisheye** — measured at **+5.5 to +9.1% full-width bow** vs a near-rectilinear control's +0.88% (`lens_check.py`, synthetic-GT gated). **The by-eye "100% fisheye" verdict this row first recorded is retracted.** Both cheap checks failed here: the r² hint pointed the *right* way (row 0.23 vs radius 0.02) and my eye overrode it. The criterion itself was wrong — this needed neither a statistic nor an eye but a measurement with a control |
| leak audit of the shipped split | expect ~100% leaked; **never use the shipped split** regardless of result | valid **96.5%**, test **100%**. Worse: the shipped test set is **35 images** |
| near-duplicate density per scene | if a same-scene val is impossible, build fold A/B and name the monitor file `val_leaked_monitor.txt` | s0 669 twins of 703, s1 406/550, s2 469/531. Same-room val impossible, as in the front subset — but 4 rooms means room-disjoint val *and* test |
| per-class label distribution | report the imbalance explicitly; 65% single class in the front subset | 54.9% dominant — **better** than the front. Movement classes 1.8–4.0× better populated. 🔴 But `Stand` is **invigilators** (§2.2) — a defect no statistic in this row could show |
| frame-id gap / longest consecutive run | determines whether *any* motion work is possible | median gap 238 · 0.32% adjacent · longest run **2**. Motion impossible from this export. **Calibrated to seconds** via the OSD clock: 25–30 fps, so 238 ids = **7.9–9.5 s** |
| **front↔back frame-id pairing** | if pairs exist: correspondence ground truth for the seat grid **and** a fused-eval independence caveat (§6.4) | **0 shared ids.** No free correspondence (FRIDA still needed); fused eval **is** independent |

The one thing the script deliberately does **not** decide is lens composition — it prints hints and
defers to the eye, because Stream 2 Phase 0.5d established that a 320 px contact-sheet cell cannot
even separate a front view from a rear one. **That design choice is now vindicated:** the hint was
wrong and the eye was right. Do not "improve" the script by making it emit a lens verdict.

Two things the audit found that no pre-committed criterion asked for, both from looking at frames
rather than statistics: the **burned-in OSD clock** (which unlocked the fps calibration, and the
room identities, and the fact that the source video exists) and the **`Stand` label defect**. Worth
recording as method: the criteria table caught what it was pointed at, and the two most consequential
findings came from outside it.

Negative control, per the project's standing evidence bar: shuffle the labels and confirm any
posture-classification signal collapses to chance. (Not in the audit script — that belongs with the
first training run, which per §7.3 has not started.)

Prerequisite: numpy + Pillow. This box's bare `py` (3.14.3) had neither; `py -m pip install numpy
pillow` fixed it (numpy 2.5.2, PIL 12.3.0) and is what made the local run possible. Prefix every
invocation `PYTHONUTF8=1 PYTHONIOENCODING=utf-8`, per `MIGRATION.md`. All output is ASCII-only.

### 7.1b Follow-on work the audit created

In priority order, and none of it needs new data:

1. 🔴 **Re-inspect the five remaining classes by eye**, the way `Stand` was inspected. Blocking for
   modelling: `Stand` was semantically wrong in a way every statistic missed, so the other five
   carry the same unquantified risk. Cheapest high-value task on the list.
2. ⚠️ **Resolve the 1,900 vs 1,195 partition discrepancy.** The Desktop `Dataset_labelled/` folder
   contains a *second, disagreeing* front/back partition (`front_facing/` 1,805, `back_facing/`
   1,195, `img_N.jpg`-named) that was never in any zip. This audit used the zip-verified
   1,100/1,900 because the whole Stream 2 evidence chain rests on it. Ask whoever built the `img_N`
   partition which is correct — if theirs is, the audit re-runs on 1,195 images.
3. **Build room-disjoint folds** on the caption-derived rooms, not the 18 appearance clusters.
   Extend `data/scene_split.py`. Note the clustering merged two *discontinuous clips* in R-603, so
   cluster count ≠ clip count.
4. **Request the source video** from `megh-desai` and/or DIU (§6.1). Parallel, no dependencies, and
   it is the only route to Stream 1's movement mandate in the deployment viewpoint.
5. **Estimate a per-room lens model and undistort** (§2.3). Straight desk, wall and tile lines in
   every frame are the calibration targets.

### 7.2 Blocked / needs a person

- **Cancel the `BACK CAMERA.zip` deletion** in `STREAM2_IMPLEMENTATION_PLAN.md` §0.4 and
  `RUNNING.md`'s cleanup list (§2.1 above). Nothing is lost if it is deleted, but the separated
  form is worth keeping.
- **Dataset request forms.** CEPDOF, WEPDTOF, **FRIDA**, HABBOF and DEPOF each need a real name,
  institution and email on an on-page form (pages note "tested only in Chrome"). **I cannot
  submit these.** Given §4, **FRIDA is the only one worth requesting now** — for seat-grid
  validation. CEPDOF is second, for tracker scoring only. LLVIP is no longer needed.
- **Repo placement** — still unconfirmed: Stream 1 on a **branch of the existing repo**, alongside
  Stream 2, so fusion shares `seats.py` and `windows.py` rather than duplicating them.

### 7.3 Explicitly not started

Per the locked data policy — report before pipeline code — no Stream 1 detector, seat-grid
calibration or evidence-ring-buffer code has been written.
