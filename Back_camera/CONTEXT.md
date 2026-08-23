# HEIMDALL Stream 1 (back camera) — CONTEXT

**Written 2026-08-23. Single entry point: what is done, what it measured, what was tested, what is
still blocked.** Every number here is read off an artifact on disk, not remembered. Where a claim of
mine turned out to be wrong it is marked 🔴 RETRACTED rather than deleted — that is the house style
(§9), and **every** retraction in §7 is a claim of mine, not someone else's.

**Revised 2026-08-23 (Rev 4) after a reader challenged one box in the summary figure.** The challenge
was correct, and chasing it turned up a second, unrelated corpus-level defect. Two things changed
substantively: `Stand` is **not even a reliable staff mask** (§4 finding 1, the blockquote), and the
corpus holds **five rooms, not four**, with Room-802 starting 42 frames earlier than documented (§4
finding 3). Both are now gated or scoped rather than asserted. Full detail in
`STREAM1_PHASE04_BACK_AUDIT.md` Rev 4.

Repo: `https://github.com/DrishtiAI-DJSCE/DI1_25_HEIMDALL` · working copy of this stream:
`Desktop/Back_camera/`.

---

## 1. What Stream 1 is

HEIMDALL is a 6-layer AI exam-hall proctoring system. The work is split three ways:

| stream | scope | status |
|---|---|---|
| Stream 2 | **front** camera | **done** — it is the existing repo |
| **Stream 1** | **back / rear camera** | **this stream — Phase 0 complete, modelling not started** |
| Stream 3 | ceiling fisheye + mic array | other people |
| — | hardware procurement | separate team |

Stream 1 owns one thing the other streams do not: the **20-second evidence bundle**.

## 2. Six locked decisions

Locked by the user; do not re-open, the reasoning is written down.

1. **Public datasets only.**
2. **Cross-camera identity = a shared seat grid**, not appearance re-ID.
3. **Stream 1 owns the 20 s evidence bundle.**
4. **Normal visible-light camera, not IR.** (Overrides the design doc's "fish-eye IR" spec.)
5. **Rear wall, elevated, oblique — looking forward across the rows.**
6. **Rectilinear ~90–100° HFOV, NOT fisheye. 4K preferred.**

Decision 6 is what makes §5 matter: the *training data* is more distorted than the thing it deploys on.

## 3. Phase status

| phase | what | artifact | state |
|---|---|---|---|
| 0 | dataset survey — what public data exists for a rear view | `STREAM1_PHASE0_DATASETS.md` **Rev 5** | ✅ done |
| 0.4 | audit of the 1,900 back-facing images | `STREAM1_PHASE04_BACK_AUDIT.md` **Rev 4** | ✅ done |
| 0.4-lens | is the back subset's lens fisheye? | `lens_check.py`, `lens_figure.py`, `lens_verdict.png` | ✅ done, **challenged and re-tested** |
| 0.4-rooms | which rooms does the corpus actually contain? | `room_check.py` (gate + selftest) | ✅ done, **found a defect — 5 rooms, not 4** |
| 0.5 | label semantics — inspect the 5 remaining classes by eye | `stand_check.py` exists for this | 🔴 **blocking, not started** |
| 0.6 | room-disjoint folds | extend `data/scene_split.py` | ⬜ not started |
| 1+ | detector / pipeline code | — | ⬜ deliberately not started |

The locked policy is **report before pipeline code**. §5 and §6 are exactly what that policy exists to
catch, and both fired.

## 4. Phase 0.4 — the back subset, audited

Ran on the user's own copy. Machine-readable: `stage/reports/audit_back.json`.

`Dataset_labelled` = **3,000 images = 1,100 front + 1,900 back**, confirmed against the zips; the split
arithmetic closes exactly. The 1,900 rear-oblique frames are Stream 1's **only public in-viewpoint
data**. Read the **zips**, not `Desktop/Dataset_labelled/` — that folder has been mutated since and
holds a *second, disagreeing* partition (§8 item 2).

**Five findings, in order of how much they change the plan:**

**1. 🔴 The `Stand` class does not label a student standing up.** 30 of 30 sampled crops across the
rooms are staff — lanyards, exam scripts, podiums, walking the aisles. **1,483 boxes, 11.9% of the
dataset.** 66% sit in the top image band; per-room share is 17 / 14.2 / **2.5** / 12 / 3.7 % — the
room where the invigilator sat down has almost no `Stand` labels. **No summary statistic revealed this.
Only cropping the boxes did.** Never use `Stand` as a suspicion signal. Crops:
`stage/reports/stand_band0.png`, `stage/reports/stand_stratified.png`.

> **Rev 4 qualifier — do not shorten this to "`Stand` = invigilator".** A reader checked the money-shot
> figure and found a CSE Lab-812 frame where the `Stand` box sits on a young person in the side aisle
> with no lanyard and no scripts, while the room's recurring invigilator stands a few metres away with
> papers in hand and **no annotation at all**. Confirmed: that invigilator is `Stand`-labelled in frames
> 435152 and 597356, so it is the same person, unmarked here. `Stand` is therefore **not even a reliable
> *staff mask*** — it both misses staff and lands on non-staff. The 30-of-30 class-level claim still
> holds *as a sample*, but it must never be restamped onto an individual box as though verified there.
> Re-check any room with `py stand_check.py --room "<name>"`.

**2. 🟡 Every room is wide-angle barrel — NOT fisheye** (bow measured in four of the five). §5, in full.

**3. 🔴 The corpus holds FIVE rooms, not four, and one range endpoint was ~14,600 ids off.** 58 frames
belonged to no documented room: **16** (ids 254–5918) are a fifth room, `AB4 - 5th F - CSE Lab
class-610`; **42** (ids 602495–616610) are Class Room-802, whose range began at 617119 instead of
**602495**. Every range-iterating script silently skipped all 58 — 75 of them `Stand` boxes. The old
mapping had looked corroborated because a dHash clusterer "reproduced" its sizes (704/551/532/55), but
both methods dropped the *same* 58 frames, so the agreement was **circular, not independent**. Now
gated: `py room_check.py` (+ `--selftest` negative control). Audit §3.

**4. 🟢 On volume and structure it beats the front subset.**

| | back 1,900 | front 1,100 |
|---|---|---|
| boxes | **12,481** | 7,192 |
| box p05 | **59×77** | 46×62 |
| dominant class share | **54.9%** | 65% |
| movement classes | `Stand` 4.0× · `ForwardMove` 2.6× · `LeftSideMove` 2.3× · `RightSideMove` 1.8× | — |
| scenes | **5 rooms** (704 / 593 / 532 / 55 / 16) | 2 scenes |
| resolution | 1920×1080, all 1,900 | — |

Five rooms makes a genuine **3-way room-disjoint split** possible for the first time; two scenes could
only support the A/B two-fold arrangement in `data/scene_split.py`. **Lab class-610's 16 frames are too
thin to be a fold** — treat it as a held-out sanity room, not a split member. Depth bands are monotone
81×117 → 178×221 (**2.2× scale range**), and even the furthest band's p05 height is **66 px**, above the
front subset's 46 px floor. ⇒ **stratify every Stream 1 metric by depth band; a pooled number averages
a 2.2× scale range.**

**5. 🟢 The source video EXISTS.** Burned-in OSD clocks calibrate the frame ids: 25–30 fps, so the
median 238-id gap is **7.9–9.5 real seconds**. The published export is a ~1-frame-per-8s sample of
**four ~2h10m continuous recordings, ~8.5 h total, all 2023-06-17** — Lab-811 / Room-802 / Lab-812 /
R-603, chairs marked DIU. Motion is untrainable *from this export*, but the footage was recorded.
Asking for it is a request, not an impossibility (§8 item 3). Calibration:
`stage/reports/osd_timestamps.png`.

> **Rev 4:** the fifth room does not fit that pattern and is not counted in the ~8.5 h. Its 16 frames
> span 11:47:16–12:59:41 — 72 minutes of wall clock at roughly **one frame per 4.5 min**, ~34× sparser
> than the other rooms. So either Lab-610 was sampled differently or most of its export was dropped.
> Open, and it does not change any other number here.

**Two questions closed:**

- **The shipped split is unusable.** valid 96.5% leaked (median max-cos 0.9956), **test 100% leaked**
  and only 35 images. Discard it; build room-disjoint folds. Near-duplicate density is 74–95% *within*
  a scene, so frame-level random splitting cannot work here either.
- **0 shared front↔back frame ids.** No free seat-grid correspondence (so FRIDA is genuinely needed),
  but also **no fused-evaluation independence problem** — front and back are disjoint material.

## 5. Phase 0.4-lens — the lens question, and the challenge to it

**Verdict: wide-angle barrel distortion, not fisheye. Correct with Brown–Conrady `cv2.undistort`
(k1/k2), not `cv2.fisheye`.** One-page summary: `stage/reports/lens/lens_verdict.png` (regenerate with
`lens_figure.py`, never hand-edit — it reads only the JSON and the saved overlays, so it cannot drift
from the measurement).

Method, briefly: a rectilinear lens maps world-straight lines to image-straight lines, so fit arcs to
long edges in a 60-frame median background, measure each arc's **sagitta by projection**, and normalise
to a **full-width-equivalent bow** `100·s·W/c²` so the number is length-invariant. The normal is
oriented radially, which makes the sign physical: **+ = bows away from the image centre = barrel.**
Burned-in OSD text is masked out — it is composited *after* the lens, so it is perfectly straight and
would rig the result.

### 5.1 Final numbers — `stage/reports/lens_check.json`

| scene | room | role | arcs | med chord | **bow %** | 95% CI | outward | worst region | static half |
|---|---|---|---|---|---|---|---|---|---|
| front_s0 | R-602 | **negative control** | 12 | 363 px | **+0.88** | [−1.37, +3.20] | 67% | +0.32 (−TR) | +0.50 |
| back_s2 | CSE Lab-812 | back | 20 | 396 px | **+5.45** | [+2.72, +7.37] | 85% | +3.92 (−TL) | +5.12 |
| back_s1 | Class Room-802 | back | 16 | 362 px | **+6.76** | [+5.38, +8.30] | 94% | +6.30 (−TL) | +8.10 |
| back_s3 | AB4-5F R-603 | back | 35 | 473 px | **+7.86** | [+6.52, +8.93] | 97% | +5.60 (−TL) | +8.77 |
| back_s0 | CSE Lab-811 | back | 25 | 392 px | **+9.08** | [+7.65, +10.49] | 96% | +8.72 (−BR) | +10.12 |
| front_s1 | Class Room-813 | **positive control** | 16 | 346 px | **+11.32** | [+10.12, +12.67] | 100% | +10.74 (−BR) | +11.20 |

**Back band = +5.5 to +9.1%. Every CI excludes zero. Lab-812 is the weakest room — quote it as such.**

Three things carry the argument, in descending order of how hard they are to fake:

1. **The sign test needs no lens model at all.** Object curvature is *randomly signed*; lens curvature
   is systematically outward. **85–97% of back-room arcs bow outward against the control's 67%** — near
   a coin flip.
2. **R-602 and R-603 are neighbouring rooms, same DVR, same day, same OSD format — and read +0.88 vs
   +7.86.** The instrument reads **lenses**, not rooms.
3. **No image circle in any of the six scenes.** A fisheye is a different *projection* (~180°, visible
   image circle), not a large value of barrel distortion. The figure deliberately has **no fisheye
   marker on its axis**; placing one there would be a fabricated number.

### 5.2 The challenge: "you are boxing curtains rather than students"

**The objection was materially right, and the honest response was to own the valid half, correct the
wrong half, and then answer it with a test that does not need the objection resolved.**

- **Right:** arcs do land on curtains, and in R-603 on **seated students** — a green arc runs down a
  student's hair and back. Neither is a world-straight line, and the whole method assumes world-straight.
- **My docstring was wrong, and that is a defect:** it said the median *removes* the students. A median
  **suppresses transient occupants, not stationary ones**, and back_s3 is 55 frames sampled across ~2 h
  of a *seated* exam, so its students survive into the background.
- **Two of my own readings were also wrong** and I corrected them at native resolution: R-603's left
  third is **not** curtains but window mullions, structural columns, a railing and ceiling beams — all
  world-straight, so legitimate.

**Three attempts to build a curtain-vs-architecture discriminator all failed** and are recorded verbatim
in `lens_check.py`'s docstring as **failed attempt 5** so nobody repeats them:

| attempt | why it is impossible |
|---|---|
| per-arc fit residual | identically **0.00** in every scene — it is computed on the *analytic* arc from `arc_pts`, a perfect conic by construction that never touched the image |
| snap to the true gradient ridge, re-test conicity | ~1.3 px in **all six scenes including the near-rectilinear control** — edge-localisation noise on a median stack, not object shape |
| temporal-MAD threshold | unimodal at p50 5.0–9.1 grey levels in **every** scene including the control; compressed CCTV inflates temporal variance along any strong edge, so any threshold would be tuning |

*(Side benefit of the second: `snapbow ≈ bow` everywhere, which proves the fits track real image edges.)*

**What answered the objection instead — ablate by position, do not classify:**

- **Worst-region jackknife.** 3×2 grid over the frame; assign each arc to the cell holding its midpoint;
  refit six times, each dropping one cell; report the **minimum**. Contaminating furniture is
  *somewhere*, and every somewhere gets deleted in one refit — so the objection is answered **without
  ever identifying a curtain**. Back rooms hold **+3.9 … +8.7%**. And it independently found the region
  the user pointed at: for back_s1/s2/s3 the worst cell is **TL, the window/curtain wall**, and deleting
  it drops R-603 from +7.86 to +5.60. The verdict survives anyway.
- **Static/moving split** on the stack's per-pixel temporal MAD, cut at **each scene's own median**
  (because of the third failed attempt above — a fixed threshold would have been fitted to the answer).
  **Reported, never used as a filter.** The static half reads **higher** in three of four back rooms at
  100% outward ⇒ **people and swaying fabric dilute the signal rather than produce it.**
- **The cleanest fact:** R-602, the *negative control*, has curtains on its own window wall with arcs
  fitted along them — and reads **+0.88%**.

### 5.3 A real bug the objection surfaced, unrelated to curtains

**Arcs were not de-duplicated.** Only a seed's midpoint was tested against the already-measured
corridor, so a seed a few px off an accepted arc passed the test, then the fit converged onto that same
edge and measured it twice — **12–35% of arcs per scene were re-measurements of one physical edge** (a
stack of five copies of one edge in front_s1, four in back_s2). Fixed by testing the **final** arc over
its whole length against a 7 px corridor at ≥50% overlap.

**The point estimates barely moved. `n` was inflated — and `n` is what every CI and the sign test rest
on.** A point estimate can be fine while `n` is a lie. Re-running moved the back band from +6.8…+8.4 to
+5.5…+9.1, and scene clustering reproduced its earlier sizes exactly (front 569+531; back
704/551/532/55). **Rev 4: that last clause was worthless as corroboration.** The clusterer and the
range mapping shared a blind spot — the same 58 frames — so reproducing 704/551/532/55 confirmed
nothing except that both were wrong the same way (finding 3, audit §3). The clustering is fine as a
*scene grouping*; it is not evidence that the mapping is complete. `room_check.py` is.

### 5.4 What is still NOT available: a k1 you could undistort with

`lens_check.py` prints a per-scene `k1` and labels it an **explicitly unvalidated diagnostic**. On the
real scenes it comes out **+0.29 to +0.90**, which is physically implausible — that implausibility *is*
the evidence it is unusable. Per-line object curvature (±5–13%) swamps the lens signal (~2%) at these
radii. I stopped patching rather than ship a number with a manufactured CI.

**So: the lens *question* is closed; the lens *correction* is not.** Undistorting the training data
needs real k1/k2 from a checkerboard or a bundle adjustment on the source video — which puts it
**downstream of §8 item 3** and out of reach of this script.

## 6. Test inventory and current status

Three gates, all green. Nothing in §4 or §5 should be read if any is red.

### 6.1 `lens_check.py --selftest` — synthetic ground truth

Impose a **known** k1 by warping a *real* CCTV background, then require the estimator to recover the
imposed sign. Bow is judged as a **delta against the scene's own k_gen = 0 baseline**, because that
baseline is a real frame with genuine residual distortion (+0.88%) — demanding absolute zero would test
the control's optics instead of the code.

**This gate caught six successive estimators that all looked plausible, one of which reported a 3% bow
on a provably straight scene. Keep the gate.**

**Re-run 2026-08-23 on `stage/reports/lens/bg_front_s0_n569.png` — PASSED on all five rows:**

| k generated | lines | med chord | bow % | **bow δ** | bow δ 95% CI | outward | k1? | verdict |
|---|---|---|---|---|---|---|---|---|
| +0.000 | 12 | 363 | +0.88 | **+0.00** | [−2.19, +2.26] | 67% | −0.005 | **PASS** |
| +0.040 | 10 | 331 | +2.23 | **+1.34** | [+0.36, +3.57] | 90% | +0.050 | **PASS** |
| +0.080 | 11 | 387 | +2.15 | **+1.27** | [−1.69, +3.44] | 82% | +0.092 | **PASS** |
| +0.150 | 8 | 394 | +4.74 | **+3.86** | [+2.70, +6.18] | 100% | +0.179 | **PASS** |
| −0.080 | 10 | 346 | −0.44 | **−1.32** | [−3.70, +1.21] | 50% | −0.022 | **PASS** |

`SELFTEST PASSED`. Note the gate tests the **sign**, not the magnitude: `bow δ` is compressed relative
to `k_generated` (+0.15 recovers as +3.86%) because a *second* warp of an already-distorted real frame is
not the same operation as the first. `k1?` is printed but **not gated** — §5.4.

### 6.2 `_selftest_audit_back.py` — the audit runner

**Re-run 2026-08-23: `SELFTEST: ALL PASS` — 27 assertions across 5 sections.** Two of the sections
exercise the happy path (`audit`, `sheets`); **three are negative controls** that require the runner to
*fail loudly*:

| section | requires |
|---|---|
| `extract — count-mismatch ABORT` | aborts with rc=1 on "expected 1900, got 20" rather than proceeding on a mismatched set — a **pre-committed rule**, honoured when it fires. Also checks the front-complement selection and that `--override` proceeds only with a warning |
| `extract — missing zip` | a clear error naming Roboflow, not a traceback |
| `audit — empty tree` | a clear error, no traceback |

### 6.3 `room_check.py --selftest` — the room-mapping completeness gate

**Run 2026-08-23: `selftest PASSED`.** Three parts, two of them negative controls that must make the
gate **fail**:

| part | requires | observed |
|---|---|---|
| mapping missing the fifth room | exit 1 | `FAIL: 16 frames belong to NO room` ✅ |
| the old Room-802 lower bound (617119) | exit 1 | `FAIL: 42 frames belong to NO room` ✅ |
| the corrected 5-room mapping | exit 0 | passes ✅ |

Then `py room_check.py` on the real corpus: **`OK: every frame belongs to exactly one known room, counts
match`** — 704 + 593 + 532 + 55 + 16 = 1,900. This gate is what found §4 finding 3. **It exists because
the previous justification for the mapping was cross-method agreement, and that agreement was circular
(§9).** `stand_check.py` deliberately has **no** gate — it is an inspection tool with no number to
validate, and pretending otherwise would be the same mistake in a new place.

Run it from `stage/data/` after copying it there — same `audit.py` import constraint as §10:

```bash
cp _selftest_audit_back.py stage/data/ && cd stage/data && py _selftest_audit_back.py
```

### 6.3 Method invariants the code is written to hold

- **Never resample; warp coordinates only.** (`cv2.undistort`-per-k1 blurred the image and biased every
  estimate that followed.)
- **Objectives must be dimensionless.** Minimising `8s/c²` let a positive k1 inflate the chord `c`
  without straightening anything.
- **Bootstrap *through* any data-dependent trim, never after it.** A CI conditioned on the trim's
  outcome understates uncertainty.
- **Mask the OSD.** Burned-in timestamps are composited after the lens, so they are perfectly straight.
- **When a number cannot be validated, demote it — do not manufacture a CI for it.** (§5.4.)
- **Report a split you cannot justify thresholding; never tune one.** (§5.2, static/moving.)

## 7.🔴 Retracted claims, kept visible

| claim | status |
|---|---|
| "All four rooms are fisheye" | 🔴 **RETRACTED.** It was my own by-eye reading of native frames. The user said the back is not fisheye and **the user was right.** |
| "Curved corner vignetting = the edge of the image circle" | 🔴 **REFUTED by measurement.** Corner luminance is often *higher* than centre (back_s0 TL 192 vs mid 99; front_s0 TR 177 vs mid 86) and the pattern differs per room — which one lens's vignette physically cannot do. Those dark corners were curtains, brick and doormats. |
| "~110–130° HFOV" | 🔴 **RETRACTED** — never validly estimated. |
| Room 813 as a "fisheye control" | Downgraded to **strong-barrel control**. |
| "The median removes the students" (my docstring) | 🔴 **CORRECTED** to *suppresses, not removes* — §5.2. |
| "Rear-view video doesn't exist anywhere" | 🔴 **WRONG** — §4 finding 5. |
| "The corpus is 4 rooms: 704 / 551 / 532 / 55" | 🔴 **CORRECTED to 5 rooms: 704 / 593 / 532 / 55 / 16.** 58 frames belonged to no room. Room-802 starts at 602495, not 617119. §4 finding 3, audit §3. Gated by `room_check.py`. |
| "The mapping is corroborated — dHash clustering reproduces its sizes" | 🔴 **RETRACTED as evidence.** Circular: both methods dropped the same 58 frames, so they agreed on 1,842 of 1,900 and neither could see the rest. |
| "`Stand` = the invigilator" (as a per-box claim) | 🔴 **NARROWED.** True of 30 of 30 *sampled crops*; false on an individual box in CSE Lab-812, where it missed the invigilator and marked a non-staff person. It is not even a reliable staff mask. The "never a suspicion signal" conclusion is unchanged and now stronger. |

**The method lesson, corrected.** `audit_back.py`'s cheap r²-row-vs-radius hint said *rectilinear* and
was pointing the **right way** (0.23 vs 0.02); my eye overrode it and was wrong. So keep the hint
labelled `HINT ONLY` and keep `audit_back.py` refusing to emit a lens verdict — but the original lesson
was mis-drawn. A cheap statistic cannot settle a geometry question **and neither can an unaided eye.**
Only a measurement with a control that depends on nobody's judgement can.

## 8. Open blockers, in order

1. 🔴 **Re-inspect the five remaining label classes by eye** — `correct posture`, `LeftSideMove`,
   `RightSideMove`, `ForwardMove`, `BackwardMove`. `Stand` passed every statistical check and was still
   wrong — twice: wrong as a *class* semantics claim, then wrong again *per box* even after being
   corrected. So these carry the same unquantified risk. `stand_check.py` generalises to any class in
   one line. **Blocking for all Stream 1 modelling, and the cheapest high-value task on the list.**
2. **Resolve the 1,900 vs 1,195 partition discrepancy.** Desktop `Dataset_labelled/` holds an
   `img_N.jpg`-named re-partition (`front_facing/` 1,805, `back_facing/` 1,195) that was never in any zip
   and disagrees with the zip-verified numbers the whole evidence chain rests on. Needs whoever built it.
   **If theirs is right, the audit re-runs.**
3. **Request the source video** from `megh-desai` (Roboflow `cctv-fraud-detection-1yo3b`, CC BY 4.0)
   and/or DIU. **The only known route to Stream 1's *movement* mandate in the deployment viewpoint.**
   No dependencies — can start today.
4. **Build room-disjoint folds** on the caption-derived *room*, not on the 18 appearance clusters
   (clustering merged two discontinuous clips in R-603). Extend `data/scene_split.py`. ⚠️ Use the
   **corrected 5-room mapping** and gate on `room_check.py` first; `CSE Lab class-610` (16 frames) is
   too thin to be a fold member. **Re-run the near-duplicate scan before splitting** — the recorded
   duplicate rows (s0 669/703, s1 406/550, s2 469/531, s3 52/54) were computed on the old 4-room
   mapping and predate the 58 recovered frames.
5. **A trustworthy per-room lens calibration** — §5.4. Downstream of item 3.
6. **Measure the fifth room's bow.** `CSE Lab class-610` has **no** bow measurement — it was not in the
   mapping when `lens_check.py` ran. Its lack of an image circle was checked by eye only. 16 frames is
   thin for a 60-frame median background, so this may return "not measurable", which is an acceptable
   answer. Cheap: add the scene to `lens_check.py` and re-run.
7. **Resync `stage/data/audit_back.py`.** It is 33 lines stale against the root copy and still instructs
   settling the lens question **by eye** — the exact method that produced the retracted fisheye verdict —
   and it is the copy the documented command trail executes.
8. **SCB-Dataset's viewpoint was never verified.** Stream 2's plan leans on it for behaviour transfer;
   the HuggingFace mirror returns `400 content-blocked`. Check front/side/rear before relying on it for a
   rear view.
9. **Does SAHI earn its cost on the rear view?** Stream 2 dropped it for persons (0.5% *fewer* people for
   4.2× compute). The audit slightly *weakens* the case for revisiting it — the far rows are larger than
   assumed (p05 height 66 px vs the front's 46 px floor). Re-measure anyway; assume nothing.

**Needs a person, not code:**

- **Submit the FRIDA request form** (needs a real name, institution, email — I cannot submit it). FRIDA
  is the only one worth requesting post-decision, and the audit *confirmed* it is needed since front↔back
  share 0 frame ids. CEPDOF second, tracker scoring only. LLVIP and SLP are not needed.
- **Measure hall depth, width and mounting height** before ordering hardware.
- **Retire the `BACK CAMERA.zip` deletion instruction in 4 places** — `STREAM2_IMPLEMENTATION_PLAN.md`
  ~131 and ~240, `RUNNING.md` ~624, `MIGRATION.md` 49. ⚠️ Line 240 is a **compound bullet**: only the
  `BACK CAMERA.zip` half changes, the `raw/examcheat/*.zip` deletion stays. Nothing is lost if the zip
  goes (its filenames are an exact subset of the retained `Dataset_labelled.zip`) but it is the
  already-separated form of Stream 1's only in-viewpoint data, and **reading it is what resolved the
  provenance conflict in item 2.**
- **Confirm repo placement.** My stated default, unanswered: **Stream 1 on a branch of the existing
  repo** alongside Stream 2, so fusion shares `seats.py` and `windows.py` instead of duplicating them.
  Cheap now, expensive later.

## 9. The evidence standard this stream is held to

Every claim is either backed by a measured number on an honest split, or explicitly marked retracted.
**Why this exists:** the previous attempt at this system reported strong metrics and failed in reality,
because the dataset's official split is **100% leaked**. A flattering unverified number is the specific
failure mode being defended against.

Concretely, and inherited from Stream 2: pre-commit pass/fail rules before measuring and honour them when
they fire; run negative controls and permutation nulls rather than comparing against the positive
fraction; treat a self-test that scores AP 1.000 as **broken, not passing**; mark in-sample numbers "NOT
a capability estimate"; record metric defects that bias *in your own favour*; never quote a metric
without its CI; write 🔴 RETRACTED next to superseded claims rather than deleting them. If a result is
marginal, say **"not shown to work"** rather than presenting it as working.

Stream 1 added: **when the user contradicts a published claim of mine, measure it — neither capitulate
nor defend** (§5.2 is that, end to end), and **when you cannot build a discriminator you can validate,
ablate by position instead of labelling.**

Rev 4 added two more, both learned the hard way on this stream:

- **A class-level rate from a sample must never be restamped onto an individual instance.** "30 of 30
  sampled crops are staff" is a fact about 30 crops. Printing `Stand = INVIGILATOR` over *every* box in a
  figure converts it into 1,483 per-box assertions that were never checked, and one of them was visibly
  false. Interpretive claims belong in a footer, attributed to their sample size.
- **Two methods agreeing is not corroboration when they share a blind spot.** The room ranges
  "reproduced" the dHash clusterer's sizes only because both dropped the same 58 frames. Prefer a
  **completeness gate** — every item accounted for, totals reconciling — over cross-method agreement,
  and give the gate a negative control so a mapping that *cannot* fail is never mistaken for one that
  passed.

## 10. Environment and how to reproduce

**This box:** Windows 11, `bash`. **`python` is not on PATH — use `py`.** matplotlib is **not**
installed (hence `lens_figure.py` draws with PIL + cv2). OpenCV is installed and is what the measurement
uses.

⚠️ **Do not `source env.sh`** — it points eight cache vars at a nonexistent `D:` drive. The data is on
**this Desktop**, not `D:\Signal2`.
⚠️ **Prefix every CLI with `PYTHONUTF8=1 PYTHONIOENCODING=utf-8`.**
⚠️ **Never use `Dataset_labelled`'s official split — it is 100% leaked.**
⚠️ **Do not download the 24 GiB ExamCheat corpus locally** — 0.38 MiB/s ⇒ 14.3 h. Read it via a Kaggle
kernel or a Modal volume.
⚠️ **Clone the repo blobless** (`--filter=blob:none`) or it times out.
⚠️ Credentials are deliberately uncommitted and must be recreated per-machine. Kaggle username is
`astralks` (lowercase) — **not** the HuggingFace `ASTRALK`.

**Command trail** (from `Back_camera/`):

```bash
py stage/data/audit_back.py extract --root stage
py stage/data/audit.py       extract
py stage/data/audit_back.py audit  --root stage
py stage/data/audit_back.py sheets --root stage
cp lens_check.py stage/data/lens_check.py
py stage/data/lens_check.py --selftest stage/reports/lens/bg_front_s0_n569.png
py stage/data/lens_check.py --root stage --frames 60
py lens_figure.py --root .
py room_check.py --selftest                          # Rev 4 gate — must PASS before trusting §4/§5 rooms
py room_check.py                                     # every frame -> exactly one room
py stand_check.py --all                              # reports/labels/stand_<room>.png
py stand_check.py --frames 435152,597356,425521      # the identity comparison
py back_figure.py --root .                           # reports/back_moneyshot.png
```

The gate takes a couple of minutes; the full run longer. Both self-tests are in §6.

⚠️ `room_check.py`, `stand_check.py` and `back_figure.py` run **from `Back_camera/` directly** (no
`audit.py` import), unlike `lens_check.py` below. `room_check.py` is the authority on the room mapping —
if you change a range anywhere, change it there and re-run `--selftest`.

⚠️ `lens_check.py` is **authored** in `Back_camera/` but **imports `audit.py`** for the scene clusterer,
so it must be copied into `stage/data/` and invoked by that path. `py lens_check.py` from `Back_camera/`
fails with `ModuleNotFoundError: No module named 'audit'`.

⚠️ The `stage/` tree is **disposable**: the two zips in it are **hardlinks** to the Desktop originals, so
it occupies no extra space and deleting it destroys nothing.

## 11. Artifact map

**Scripts** (`Back_camera/`)

| file | role |
|---|---|
| `audit_back.py` | the Phase 0.4 audit runner → repo `data/audit_back.py` |
| `_selftest_audit_back.py` | its self-test — 27 assertions, 3 negative controls |
| `lens_check.py` | the lens instrument; gate is `--selftest`. Its docstring is the record of **five** failed approaches — read it before touching the method |
| `lens_figure.py` | composes the one-page verdict from the JSON + saved overlays only |
| `room_check.py` | **the room-mapping gate.** Asserts every frame lands in exactly one known room and the counts sum to 1,900; exit 1 otherwise. `--selftest` is the negative control (must reject the 4-room mapping *and* the old 617119 endpoint). `--sheets` renders OSD caption strips for unassigned frames. **It is the authority on `ROOMS`; `back_figure.py` and `stand_check.py` copy from it.** No OCR — a human reads the strips |
| `stand_check.py` | per-room `Stand` contact sheets for by-eye class checks. **An inspection tool, not a measurement** — no gate, no selftest, because there is no number to validate. Quote its output as "k of n sampled", never as a class percentage |
| `back_figure.py` | the one-page back-camera summary figure. Fails loud on text overrun rather than clipping |

**Reports** (`stage/reports/`)

| file | role |
|---|---|
| `audit_back.json` | every Phase 0.4 number, machine-readable |
| `lens_check.json` | every Phase 0.4-lens number, machine-readable |
| `lens/lens_verdict.png` | **the one-page lens verdict** — regenerate, never hand-edit |
| `lens/bg_*.png` | the six 60-frame median backgrounds |
| `lens/lines_*.png` | per-scene arc overlays — red = bows outward, green = inward, cyan = the chord |
| `osd_timestamps.png` | the fps calibration behind the 7.9–9.5 s frame gap |
| `stand_band0.png`, `stand_stratified.png` | the 30 `Stand` crops that overturned the class |
| `back_moneyshot.png` | the one-page back-camera summary (1920×1554) — regenerate with `back_figure.py` |
| `labels/stand_<room>.png` | one `Stand` contact sheet per room, all five — regenerate with `stand_check.py --all` |
| `labels/stand_compare_435152_597356_425521.png` | the identity comparison behind the Rev 4 `Stand` qualifier: the same invigilator `Stand`-labelled in two frames, unmarked in the third |

**Evidence images:** `stage/samples/contact_sheets_back/` — per-room grids plus native-resolution frames
for the by-eye calls.

**Docs:** `STREAM1_PHASE0_DATASETS.md` (Rev 5) · `STREAM1_PHASE04_BACK_AUDIT.md` (Rev 4) · this file.

---

*If a number in this file disagrees with `audit_back.json` or `lens_check.json`, the JSON is right and
this file is stale — re-run and regenerate rather than editing the prose.*
