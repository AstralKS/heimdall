# Stream 1 — Phase 0.4: audit of the 1,900 back-facing images

**Revision 4 · 2026-08-23 · a per-box claim was challenged, and the challenge held up twice over**

Revision 4 was prompted by the user reading the money-shot figure and saying, of its CSE Lab-812
panel, that *"invigilator is not marked while a random student is marked as invigilator."* Both
halves are correct. Chasing it down turned up a second, unrelated defect in the room mapping.

- **§6 — `Stand` is not even a reliable *staff* mask.** The class-level finding (`Stand` = staff, not
  a student standing up) survives; what does not survive is quoting "30/30" over an individual box.
  In frame 425521 the `Stand` box is on a non-staff person **and** the room's recurring invigilator,
  `Stand`-labelled at the podium in frames 435152 and 597356, stands unlabelled in the same frame.
  New tool `stand_check.py` makes this check repeatable; the figure now carries per-box verdicts.
- **§3 — there are FIVE rooms, not four, and Class Room-802's range was wrong.** The 58 frames
  Revision 2 dismissed as clustering artefacts are a fifth room (`CSE Lab class-610`, 16 frames) plus
  42 Room-802 frames outside its documented range. Every range-iterating script skipped all 58. New
  gate `room_check.py` (with negative controls) now refuses any mapping that leaves a frame homeless.
- **§6 — 21 boxes are under 8 px on a side**, one of them in the money-shot frame itself. Zero-area
  training targets.
- **§4, §7 — scope notes, not new results.** The bow measurement covers four of the five rooms; the
  duplicate scan predates the corrected mapping. Both flagged where they are quoted.

Nothing in Revision 3 is retracted. The lesson carried forward is narrower than "the labels are
bad": **a class-level rate from a sample must not be restamped onto an individual instance as though
it had been verified there** — and a mapping that "reproduces" another method's counts can be
agreeing with a shared blind spot rather than being corroborated.

**Revision 3 · 2026-08-23 · the overlays were challenged, and the challenge held up**

Revision 3 revises **§4** again, prompted by the user objecting to the arc overlays — the arcs are
being fitted to curtains. They are, and in R-603 to seated students as well, because a median removes
transient occupants and 55 frames of an exam contain none. Two fixes and one real bug came out of it,
all in `lens_check.py`:

- **Bug: arcs were not de-duplicated.** Only a seed's midpoint was tested against the
  already-measured corridor, so **12–35% of arcs per scene were re-measurements of one physical
  edge** — five copies of a single edge in front_s1. Point estimates barely moved; `n` was inflated,
  and `n` is what the CI and the sign test rest on. Fixed; every number in §4 is re-run.
- **New: worst-region jackknife.** Delete each cell of a 3×2 grid in turn and report the worst refit.
- **New: static/moving split** on the stack's temporal MAD, reported rather than used as a filter.

The verdict is unchanged and the back band moved from +6.8…+8.4 to **+5.5…+9.1**. Two attempts at
rejecting curtain arcs directly are recorded as **failed** in the script's docstring so nobody repeats
them. Revision 2's other sections stand.

**Revision 2 · 2026-08-22 · measured, not estimated**

Revision 2 rewrites **§4 (lens)** in full. Revision 1 asserted "all four rooms are fisheye" on my
by-eye reading of native frames; that is **retracted**. Measurement with a synthetic ground-truth
gate shows wide-angle barrel distortion, not fisheye, and refutes the corner-vignetting evidence I
had led with. Every other section is unchanged from Revision 1.

Run on the user's own copy of the data. Command trail:

```
py stage/data/audit_back.py extract --root stage     # 1900 images, 1900 labels
py stage/data/audit.py       extract                 # 1100 front, for the pairing check
py stage/data/audit_back.py audit  --root stage      # reports/audit_back.json
py stage/data/audit_back.py sheets --root stage      # native frames for the by-eye calls
py stage/data/lens_check.py --selftest <bg.png>      # the gate: must PASS before reading §4
py stage/data/lens_check.py --root stage --frames 60 # reports/lens_check.json  (§4)
py lens_figure.py --root .                           # reports/lens/lens_verdict.png — one-page §4
py room_check.py --selftest                          # Rev 4 gate: must PASS before reading §3
py room_check.py                                     # every frame -> exactly one room  (§3)
py stand_check.py --all                              # reports/labels/stand_<room>.png  (§6)
py stand_check.py --frames 435152,597356,425521      # the identity comparison  (§6)
py back_figure.py --root .                           # reports/back_moneyshot.png — the summary figure
```

Everything below is from those runs. Two items are still **by eye**, and both are by-eye on purpose:
§6's class semantics, which `stand_check.py` refuses to decide because it crops pixels and cannot
judge staff-vs-student; and §3's room identity, which is the burned-in OSD caption read off
`room_check.py --sheets` — `room_check.py` gates the *mapping* (every frame lands in exactly one
room, counts sum to 1,900) but does no OCR, so the room *names* rest on a human reading. §4 used to
be a by-eye call too, and being wrong about it is why it is now gated on a synthetic control.
Nothing here is from the Stream 2 docs unless labelled as a comparison.

---

## 0. Headline: five findings, in order of how much they change the plan

1. **🔴 The `Stand` class labels the INVIGILATOR, not a student standing up.** 30 of 30 sampled
   boxes across four rooms. 1,483 boxes — 11.9% of the dataset — is staff. **Revision 4: it is not
   even a reliable *staff* mask.** In one checked frame `Stand` sits on a non-staff person *and*
   misses the invigilator standing a few metres away, who carries no box at all. §6.
2. **🟡 All measured rooms are wide-angle with barrel distortion — but NOT fisheye.** Measured, with a
   synthetic ground-truth gate: full-width bow +5.5 to +9.1% against a +0.88% near-rectilinear
   control and a +11.32% strong-barrel control, and **85–97% of arcs bowing outward against the
   control's 67%** — a sign test that furniture cannot fake, since object curvature is randomly
   signed. It survives deleting the worst sixth of the frame, and the arcs on the *least-moving*
   content read **higher**, not lower. Correctable with the ordinary Brown–Conrady polynomial, not
   the fisheye model. **This retracts Revision 1's "all four rooms are fisheye," which was my
   by-eye reading and was wrong.** One-page summary: `stage/reports/lens/lens_verdict.png`. §4.
3. **🔴 Revision 4: there are FIVE rooms, not four, and one room's id range was wrong.** 58 frames
   that Revision 2 wrote off as clustering artefacts are in fact a fifth room (`CSE Lab class-610`,
   16 frames) plus 42 Class Room-802 frames that fell outside its documented range. Every
   range-iterating script was silently skipping all 58. Now gated by `room_check.py`. §3.
4. **🟢 The data is materially better than the front subset in every other respect** — 1.7× the
   boxes, larger minimum boxes, better movement-class coverage, and 5 rooms instead of 2 scenes,
   which makes a genuine 3-way room-disjoint split possible for the first time. §3, §5, §7.
5. **🟢 The source videos exist and are ~2h10m each.** The dataset is a ~1-frame-per-8-seconds
   sample of continuous 25/30 fps CCTV. Motion is untrainable *from this export*, but the material
   that would fix it is a request away, not a nonexistent thing. §8.


---

## 1. Provenance — resolved, and it corrects the folder on the Desktop

Three artefacts were on the machine. The **zips** are authoritative; the extracted
`Desktop/Dataset_labelled/` folder has been mutated since (it contains `.agents/`,
`skills-lock.json`, `rename_train.bat` and a `train new/` directory that were never in the zip).

| artefact | jpgs | shipped split | naming |
|---|---|---|---|
| `Dataset_labelled.zip` | 3,000 | train 2,578 / valid 202 / test 220 | Roboflow `<id>_jpg.rf.<hash>` |
| `Downloads/cctv fraud detection.v1i.yolov8.zip` | 3,000 | 2,578 / 202 / 220 | identical — this is the same export, un-renamed |
| `BACK CAMERA.zip` | 1,900 | flat `images/` + `labels/` | exact filename subset of the above |

So **front = 3,000 − 1,900 = 1,100**, and the split arithmetic closes exactly:
1,779+799 = 2,578 · 86+116 = 202 · 35+185 = 220. **The repo's Phase 0 numbers are confirmed
against the user's own copy.**

⚠️ **One unresolved discrepancy, flagged not resolved.** The mutated folder also contains a
*second, disagreeing* front/back partition — `front_facing/` (1,805) and `back_facing/` (1,195),
`img_N.jpg`-named, summing to 3,000 but splitting 1,805/1,195 rather than 1,100/1,900. It shares 0
filenames with `train new/` in the Roboflow naming and only 121 files with the Roboflow-named set.
It was never in any zip. **Somebody re-partitioned front/back later and got a substantially
different answer.** This audit uses the zip-verified 1,900, because that is what the entire Stream 2
evidence chain is built on. Whoever made the `img_N` partition should be asked which is correct —
if theirs is, the back subset is 1,195 images and this audit needs re-running.

## 2. Count, resolution, split

| | |
|---|---|
| images | **1,900** — matched the pre-committed expectation exactly, no abort |
| labels | 1,900 (one per image, none missing) |
| resolution | **1920×1080, all 1,900.** No mixed sizes |
| shipped split | train 1,779 / valid 86 / **test 35** |

The shipped split is 94% train with a **35-image test set**. Even without the leakage in §7, 35
images could not support a reportable metric.

## 3. Scenes — 5 real rooms, not 4, and not 18 scenes

**Revision 4, 2026-08-23. This section previously read "4 real rooms" and gave Class Room-802 the
range 617119–799628. Both were wrong; the corrected table is below and the old one is kept beneath
it.** Clustering at cos ≥ 0.90 gives 18 clusters, but that number is an artefact: 11 are
singletons. Reading the burned-in room captions off the frames gives the real structure.

| room | frames | room caption | frame-id range | wall clock |
|---|---|---|---|---|
| s0 | 704 | `AB4-7th-CSE Lab-811` | 800394–1034529 | 11:49:51 – 14:00:08 |
| s1 | **593** | `AB4-7th Class Room-802` | **602495**–799628 | 11:56:31 – 13:58:12 |
| s2 | 532 | `AB4-7th -CSE Lab-812` | 414605–601388 | 11:53:21 – 13:57:55 |
| s3 | 55 | `AB4-5th F-class R-603` | 6164–24139 | 12:00:58 – 13:10:14 (two clips, not one) |
| **s4** | **16** | **`AB4 - 5th F - CSE Lab class-610`** | **254–5918** | 11:47:16 – 12:59:41 |

704 + 593 + 532 + 55 + 16 = **1,900 exactly.** All on **2023-06-17**, all overlapping in time, so
five cameras in five rooms ran simultaneously. The chair backs read `DIU` — Daffodil International
University. Licence on the Roboflow export is CC BY 4.0.

### 🔴 What Revision 2 got wrong here, and why nothing caught it

Revision 2's table ended with a row reading `| 14 more | 58 total | — | — | 11 are single frames |`
and moved on. Those 58 frames were treated as clustering noise. **They are not noise. They are two
coherent groups, and reading their OSD captions — regenerate with `py room_check.py --sheets` —
identifies both:**

- **16 frames, ids 254–5918, captioned `AB4 - 5th F - CSE Lab class-610`: a FIFTH ROOM**, a
  computer lab, appearing in no mapping in this project. It carries 5 `Stand` boxes.
- **42 frames, ids 602495–616610, captioned `...Room 802`**, and carrying Class Room-802's own
  whiteboard handwriting (`ROOM: 802 / Date 17-06-2...`, matching reference frame 645586). **So
  Room-802 begins at 602495, not 617119 — the documented endpoint was ~14,600 ids too high.** These
  42 frames hold **70 `Stand` boxes**, 4.7% of the class.

The reason nothing flagged it: Revision 2 justified the ranges by noting they "reproduce the
appearance-cluster sizes to the frame (704/551/532/55)". That agreement was real but **circular** —
the ranges and the clusterer share the same blind spot, so they agreed on 1,842 of 1,900 frames and
the remainder was attributed to clustering artefacts by both. Two methods agreeing is not
independent corroboration when they fail the same way.

**Every range-iterating script silently skipped those 58 frames**, including `back_figure.py`. This
is now gated: **`py room_check.py`** asserts every frame lands in exactly one known room and the
counts sum to 1,900, and exits 1 otherwise. Its `--selftest` is a negative control — it confirms
the gate rejects both the four-room mapping and the old 617119 endpoint before trusting it to pass
the corrected one.

**This is the single biggest structural advantage over the front subset**, which had only 2 scenes
and therefore could only support the A/B two-fold arrangement in `data/scene_split.py`. Rooms of
704/593/532 make a **genuine 3-way room-disjoint split arithmetically possible** — train on two
rooms, validate on a third, test on a fourth — for the first time in this project. **Lab class-610
is too small (16 frames) to be a fold**; assign it deliberately or drop it, but do not let it fall
through a range gap as it has been doing.

⚠️ Appearance clustering merged **discontinuous clips** in s3: ids 6164→17039 track wall-clock at
25 fps, then 17039→22086 covers 60 minutes in 5,047 ids. So s3 is two separate recordings of one
room. Cluster count ≠ clip count; split on *room*, which is what the caption gives you.

<details><summary>Superseded Revision 2 table (kept for the record)</summary>

| cluster | frames | room caption | frame-id range | wall clock |
|---|---|---|---|---|
| s0 | 704 | `AB4-7th-CSE Lab-811` | 800394–1034529 | 11:49:51 – 14:00:08 |
| s1 | 551 | `AB4-7th Class Room-802` | 617119–799628 | 11:56:31 – 13:58:12 |
| s2 | 532 | `AB4-7th -CSE Lab-812` | 414605–601388 | 11:53:21 – 13:57:55 |
| s3 | 55 | `AB4-5th F-class R-603` | 6164–24139 | 12:00:58 – 13:10:14 (two clips, not one) |
| 14 more | 58 total | — | — | 11 are single frames |

Top 3 clusters = 1,787 of 1,900 (94%).

</details>


## 4. Lens — 🟡 wide-angle barrel in every room, but NOT fisheye (measured in four of five)

**Revision 2, 2026-08-22. This section previously read "🔴 all four rooms are fisheye," on my
by-eye reading. That was wrong and is retracted.** It has been replaced by a measurement with a
synthetic ground-truth gate: `data/lens_check.py`, results in `reports/lens_check.json`.

**Determination: ordinary wide-angle CCTV lenses with moderate-to-strong barrel distortion. No
fisheye, no image circle, in any of the rooms.**

⚠️ **Revision 4 scope note.** The *measurement* covers four rooms (`back_s0`–`s3`). The fifth room
found in §3, `CSE Lab class-610`, has **no bow measurement** — it was not in the mapping when
`lens_check.py` ran, and 16 frames is thin for a 60-frame median background. What can be said about
it is what was seen on its frames by eye: wide-angle, barrel visible on the wall and ceiling lines,
**no image circle** — consistent with the other four and definitely not fisheye. Quote the
+5.5…+9.1% range as **four measured rooms**, not five. Re-running `lens_check.py` over Lab-610 is a
small, cheap follow-up.

### Method, and why the earlier answer cannot be trusted

Plumb-line test on a **median background** over 60 frames per room — the cameras are fixed, so the
median erases the students and leaves only architecture that is straight in the world (wall-ceiling
junctions, tile grout, desk edges, window frames, whiteboards). Circular arcs are fitted to those
edges and the signed **sagitta** measured, with the normal oriented radially so the sign is physical:
**+ = bows away from the principal point = barrel**. Randomly-curved clutter bows without regard to
the image centre and averages out; radial lines through the centre are not bowed by radial distortion
and correctly contribute ~0. Reported as the bow a full-image-width chord would show (`100·s·W/c²`),
which is length-invariant, so a 300 px line and a 1,100 px line are comparable.

Two invariants the script is built around, both learned by watching wrong answers survive:
**never resample the image** — evaluating straightness on interpolated pixels measures the
interpolator, since blur destroys weak edges monotonically and drives any edge-count ratio to the
grid edge; only *coordinates* are ever warped. And **any objective must be dimensionless** —
minimising curvature `8s/c²` lets a positive coefficient inflate the chord and drive the objective
down quadratically without straightening anything.

`--selftest` is the gate, and it is what makes this section citable: it imposes a **known** distortion
on a real background by warping it and requires recovery. It does not depend on anybody's eye, and it
caught **six** successive estimators that all looked plausible — including one that reported a 3%
bow on a scene that is provably straight. Current status: **PASSED**, correct sign and magnitude on
imposed k = 0.00 / +0.04 / +0.08 / +0.15 / −0.08, with the undistorted row drifting +0.00.

### Measured result

Revision 5 numbers. Each physical edge now counts **once** — the previous revision tested only a
seed's midpoint against the already-measured corridor, so a seed a few px off an accepted arc
re-measured the same edge, and **12–35% of arcs per scene were duplicates** (one edge in front_s1
counted five times). That barely moved any mean but inflated `n`, which is what the CI width and the
sign test are built on, so the arc counts below are lower and two CIs are honestly wider.

| scene | room | arcs | median chord | **full-width bow %** | 95% CI | median bow | **% bowing outward** | worst region deleted | static half |
|---|---|---|---|---|---|---|---|---|---|
| front_s0 | R-602 (control) | 12 | 363 px | **+0.88** | [−1.37, +3.20] | +1.39 | **67%** | +0.32 (−TR) | +0.50 |
| front_s1 | Class Room-813 (control) | 16 | 346 px | **+11.32** | [+10.12, +12.67] | +12.03 | **100%** | +10.74 (−BR) | +11.20 |
| back_s0 | CSE Lab-811 | 25 | 392 px | **+9.08** | [+7.65, +10.49] | +9.45 | **96%** | +8.73 (−BR) | +10.12 |
| back_s1 | Class Room-802 | 16 | 362 px | **+6.76** | [+5.38, +8.30] | +6.12 | **94%** | +6.30 (−TL) | +8.10 |
| back_s2 | CSE Lab-812 | 20 | 396 px | **+5.45** | [+2.72, +7.37] | +5.28 | **85%** | +3.92 (−TL) | +5.12 |
| back_s3 | R-603 | 35 | 473 px | **+7.86** | [+6.52, +8.93] | +7.79 | **97%** | +5.60 (−TL) | +8.77 |

The two front rooms bracket the scale and separate by 13× with non-overlapping intervals, which is
the evidence that the instrument reads lenses and not rooms. Sharper still: **R-602 and R-603 are
neighbouring rooms on the same DVR, same day, same OSD format — and read +0.88 and +7.86.** A method
confounded by room furniture could not produce that. R-602 **has curtains too**, on the window wall
in the left of its frame, with arcs fitted along them; it still reads +0.88.

**The sign test is the strongest column in that table and the least dependent on any assumption.**
Curvature that belongs to *objects* — curtain folds, cable runs, a seated student's back — is randomly
signed, so its outward fraction converges on 50%. Curvature that belongs to the *lens* is systematically
outward. The four back rooms run **85–97% outward**; the near-rectilinear control sits at **67%**,
near a coin flip, which is what it should look like. On synthetic ground truth the fraction tracks the
imposed distortion — 67% at k=0, 90% at +0.04, 100% at +0.15, and back to 50% at −0.08 where the
imposed pincushion cancels the control's own residual barrel. This needs no model of the lens at all,
only the sign convention, and it says the same thing the magnitudes do.

**Two columns exist because the overlays drew a fair objection.** Shown the R-603 overlay, the user
pointed out that arcs are being fitted to curtains rather than to anything to do with students. Half
of that is a misreading — this is a lens measurement, not a detector, and it median-stacks 60 frames
precisely to get students *out* of the way — but the substantive half is right, and it is worse than
stated: R-603 is **55 frames of a seated exam**, and a median removes *transient* occupants, not
stationary ones, so its students survive into the background and arcs do get fitted along a hair line
and a back. A person's outline is not a world-straight line, and neither is a curtain fold.

Rejecting those arcs individually turned out to be impossible, and two attempts are recorded in
`lens_check.py` as failed so nobody repeats them: the per-arc fit residual is identically **0.00**
(it was being computed on the analytic arc, which never touched the image), and snapping each sample
to the true gradient ridge before re-testing conicity gives **~1.3 px in all six scenes including the
rectilinear control** — edge-localisation noise on a median stack, not object shape. A hand-drawn
per-scene curtain mask would be exactly the unaided-eye judgement this script exists to replace. So
the objection is answered two ways that need no arc labelling at all:

- **Worst region deleted.** Partition the frame into a 3×2 grid, assign each arc to the cell holding
  its midpoint, and refit six times, each time discarding that cell's arcs; report the worst. Drapery
  is furniture and furniture occupies a *place*, so whichever cell holds it, its deletion is one of
  the six cases. The worst case costs the back rooms **+3.92 / +6.30 / +5.12→(TL) / +5.60** — and the
  user's instinct was right about direction: for back_s2 and back_s3 the worst cell *is* **TL**, the
  window-and-curtain wall, and losing it drops R-603 from +7.86 to +5.60. It does not drop it to the
  control, which is at +0.88 and whose own worst case is +0.32.
- **Static half.** The per-pixel temporal MAD of the stack says how much each pixel moved over the
  clip; split the arcs at each scene's **own** median MAD and report the half that moved least. Not
  used as a filter — the per-arc MAD is unimodal at 5–9 grey levels in every scene *including* the
  control, so no threshold separates architecture from people and inventing one would be tuning. As a
  split it is still a real test, and it comes out the opposite way to the worry: the static half reads
  **higher** in three of four back rooms (+10.12 / +8.10 / +5.12 / +8.77) and bows outward in **100%**
  of its arcs in three of them. People and swaying fabric are *diluting* the signal, not producing it.
  A lens belongs to the camera, so the content that never moves should show it most cleanly, and does.

**And the magnitudes are not carried by a handful of extreme arcs.** The published statistic is a
chord²-weighted *mean*, which is not robust, so the unweighted **median** is reported alongside it and
agrees in every scene (column above). Worth stating what could *not* be checked: fewer than three arcs
land inside the central 60% of the frame in most scenes, because architecture lines live near the frame
edges, so there is no centre-only cross-check to offer.

**CSE Lab-812 (back_s2) is the weakest room and should be quoted as such**: +5.45, the widest CI
[+2.72, +7.37], 85% outward, and +3.92 after its worst region goes. It is still four times the
control and its CI still excludes zero, but it is not interchangeable with the other three.

So the four back rooms carry real barrel distortion — several times the near-rectilinear control, CIs
excluding zero, surviving the loss of any sixth of the frame — but sit clearly *below* the most extreme
room in the corpus. Nothing here is a fisheye:

- **no image circle in any room.** The corners are filled with scene content in all six scenes.
- **no lens vignetting.** This was my headline evidence for "the edge of the image circle" and it is
  **refuted by measurement**: corner luminance is frequently *higher* than centre (back_s0 TL 192 vs
  mid 99; front_s0 TR 177 vs mid 86), and the pattern differs completely from room to room, which a
  vignette of a shared camera model physically cannot do. The dark curved corners were curtains,
  brick and doormats. Numbers per room in `reports/lens_check.json`.
- **no hemispherical projection.** Even Room 813 at +11.32% shows a normal room, not a 180° wrap.
  My "fisheye control" label for it was also mine, also by eye, and is downgraded to
  "strong-barrel control." Nothing in this corpus needs the fisheye camera model.
- **~110–130° HFOV is retracted.** I have no valid FOV estimate; this script cannot produce one.

### What the script does NOT deliver

**A per-room `k1` you could undistort with.** `lens_check.py` prints one as an explicitly unvalidated
diagnostic and it must not be used. The failure is in the data, not the arithmetic: on imposed
k = −0.080 the four highest-sensitivity lines should each read ≈ −2.15% bow; one read −2.22 and the
other three read +6.67, +0.56, −0.00, i.e. already straight. Per-line object curvature runs ±5–13%
while the lens signal at these radii is ~2%, and warping changes which lines are detected at all.
A weighted vote, a trimmed vote and a Huber/IRLS joint fit all land near −0.02 on that row. Quoting
any of them with a confidence interval would be inventing precision.

The aggregate bow is a validated **classifier** (strong barrel vs near-rectilinear); it is not a
calibration. A usable lens model needs a proper calibration — checkerboard if the rooms are ever
accessible, or multi-frame bundle adjustment on the source video. That is §11's follow-on item 5,
and it is now correctly scoped as *out of reach of this script* rather than nearly done.

### What this costs

Decision 6 (rectilinear deployment, ~90–100° HFOV) was locked on pixel-budget physics, and that
physics is unchanged — see §5, where the measured box sizes *support* it. The data-vs-deployment
mismatch the survey's §2.3 predicted is **real but much smaller than I reported**: the back subset is
wide-angle-barrel against a rectilinear deployment, not fisheye against rectilinear. Three options:

| option | verdict |
|---|---|
| **Undistort the training data** toward a rectilinear model, then train | **Recommended, and now cheap.** Barrel at this magnitude is correctable with the standard Brown–Conrady polynomial (`cv2.undistort`, k1/k2) — **not** the fisheye model (`cv2.fisheye`), which is what my retracted reading would have forced. Edge FOV loss is modest. Needs the real calibration above, which is the blocker |
| Train distorted, deploy rectilinear | **Rejected on measured evidence.** The front subset's cross-lens transfer is the worst number in the repo: IoU@0.5 22.5% vs 65.6%, box area inflation 2.23×. That evidence stands regardless of what the lens is called |
| Switch deployment to match the data | **Rejected.** Reopens a decision made on physics: ~26 px on the furthest student vs ~93 rectilinear. Matching a lens to a 1,900-image public dataset is the tail wagging the dog |

### The retracted statistical hint

`audit_back.py`'s own cheap hint reported box height explained by image row r² = 0.23 versus by
radius r² = 0.02, an 11× ratio favouring "rectilinear," and I overrode it with my eye. **It was
pointing the right way.** That reasoning is still not sound enough to settle the question — depth and
row are confounded in a seated grid and neither tracks the lens — so the runner should keep deferring
rather than printing a verdict. But the lesson from Stream 2's Phase 0.5d was mis-drawn here: a cheap
proxy cannot settle a geometry question, **and neither can an unaided eye.** Only the gated
measurement can, and the gate is the part that matters.

## 5. Geometry — 🟢 better than the front subset, and it vindicates the lens decision

| | back 1,900 | front 1,100 |
|---|---|---|
| boxes | **12,481** | 7,192 |
| students/frame | mean 6.6, median 6, **max 27** | mean 6.5, max 21 |
| box median | 111×152 | 115×137 |
| box **p05** | **59×77** | 46×62 |
| box p95 | 207×311 | 230×290 |

Two things worth saying plainly. Back boxes are **taller** (152 vs 137 median) — consistent with a
rear view seeing more of the seated body and less occlusion by the desk front. And the **smallest
boxes are bigger**: p05 59×77 against the front's 46×62. The rear-oblique viewpoint's worst case is
*less* severe than the front-oblique viewpoint's worst case, on real data.

### Stratified by depth band (image row; band 0 = top of frame = furthest)

| band | cy | boxes | median box | p05 height | dominant class |
|---|---|---|---|---|---|
| 0 | 0.00–0.25 | 2,384 | 81×117 | **66** | `Stand` 981 → see §6 |
| 1 | 0.25–0.50 | 6,286 | 103×134 | 78 | `correct posture` 3,509 |
| 2 | 0.50–0.75 | 3,135 | 148×192 | 127 | `correct posture` 2,237 |
| 3 | 0.75–1.00 | 676 | 178×221 | 155 | `correct posture` 533 |

Near-to-far scale ratio ≈ **2.2×** (221 → 117 median height). **Even the furthest band's p05 height
is 66 px** — above the 46 px p05 floor that Stream 2 measured and that decision 6's pixel budget was
argued against. The scale problem in this viewpoint is real but milder than assumed.

**Every Stream 1 metric must be reported per band.** A pooled number here averages a 2.2× scale
range and would hide exactly the failure mode that matters.

## 6. 🔴 Labels — `Stand` is the invigilator

| class | back boxes | share | front boxes |
|---|---|---|---|
| `correct posture` | 6,846 | **54.9%** | 4,658 (65%) |
| `LeftSideMove` | 1,963 | 15.7% | 836 |
| `Stand` | 1,483 | 11.9% | 373 |
| `RightSideMove` | 1,344 | 10.8% | 739 |
| `ForwardMove` | 483 | 3.9% | 189 |
| `BackwardMove` | 362 | 2.9% | 397 |

The imbalance is **less severe than the front subset** (54.9% vs 65% dominant) and the movement
classes are far better populated — `LeftSideMove` 2.3×, `Stand` 4.0×, `RightSideMove` 1.8×,
`ForwardMove` 2.6×. On paper this is the better dataset for Stream 1's assigned job.

**Then there is `Stand`.** 66% of its 1,483 boxes sit in band 0, where only 19% of all boxes are —
a 3.5× enrichment at the *far* end of the room. I cropped and inspected them:

- 12 crops from band 0 of s0: **12/12 invigilators.**
- 18 more, stratified across s1/s2/s3 and the middle bands to rule out a sampling artefact:
  **18/18 invigilators.**
- **30/30.** Standing adults with lanyards, holding exam scripts, at podiums and whiteboards, or
  walking the aisles between seated students. In s0 the same invigilator recurs across many frames.
  **Not one is a seated student who stood up.**

Per-room `Stand` share confirms it tracks staff behaviour, not student behaviour. Recomputed
2026-08-23 on the corrected 5-room mapping of §3 — `s1` was **13.0%** under the old range and is
14.2% now that Room-802's missing 42 frames (70 `Stand` boxes) are included:

| room | frames | boxes | `Stand` | share | boxes < 8 px |
|---|---|---|---|---|---|
| s0 Lab-811 | 704 | 4,831 | 819 | 17.0% | 7 |
| s1 Room-802 | 593 | 3,601 | 510 | **14.2%** | 7 |
| s2 Lab-812 | 532 | 3,395 | 85 | **2.5%** | 7 |
| s3 R-603 | 55 | 520 | 64 | 12.3% | 0 |
| s4 Lab-610 | 16 | 134 | 5 | 3.7% | 0 |
| **total** | **1,900** | **12,481** | **1,483** | **11.9%** | **21** |

A room where the invigilator sat down (s2) has almost no `Stand` labels. The totals reconcile
exactly with §1's headline 12,481 / 1,483 / 11.9%, which is the check that the corrected mapping
accounts for every box rather than merely for every frame.

**🔴 Also new in Revision 4: 21 boxes corpus-wide are under 8 px on a side** — 7 `correct posture`,
6 `Stand`, 4 `RightSideMove`, 3 `ForwardMove`, 1 `LeftSideMove`, including a `Stand` box of **0×4 px**
in frame 579160 and a `RightSideMove` box of **1.3×0.1 px** in frame 425521 (the money-shot frame
itself). These are zero-area training targets. Drop them before any training run. The count is
computed at render time by `degenerate()` in `back_figure.py`, not typed in, so the figure cannot
drift from the labels.

### 🔴 Revision 4, 2026-08-23 — `Stand` is not even a reliable *staff* mask

The 30/30 above still stands as a statement about those 30 crops, and the class-level reading —
`Stand` means "staff", not "student stood up" — survives. **But "30/30" was being quoted as though
it licensed a per-box claim, and it does not.** A reader looking at the money-shot figure
(`stage/reports/back_moneyshot.png`) spotted that its CSE Lab-812 panel had stamped
"Stand = INVIGILATOR" on a box that is not an invigilator. They were right, on both halves:

- **The `Stand` box in frame 425521 is not staff.** Box `(1676, 393, 1737, 566)`, 61×173 px: a young
  person in a pale top walking the right-hand side aisle. No lanyard, no exam scripts, not at the
  podium, and matching **none of the 11 other Lab-812 `Stand` subjects** sampled evenly across that
  room's timeline (all adult women in salwar kameez, several with lanyards or scripts, mostly at the
  podium). Regenerate the sheet with `py stand_check.py --room "CSE Lab-812"`.
- **In that same frame the room's actual invigilator carries no box of any class.** She is
  identifiable by recurrence, not by guess: the same woman in a pale-blue hijab and blue kameez is
  `Stand`-labelled at the podium in Lab-812 frames **435152** and **597356** (exam scripts in hand;
  lanyard visible in 597356). In 425521 she is standing at the front holding papers and is
  **unlabelled**. Regenerate with
  `py stand_check.py --frames 435152,597356,425521`. Zero of the frame's 27 boxes overlap her.

**So in one frame `Stand` simultaneously misses the invigilator and lands on someone who is not
staff.** Consequence 1 below said `Stand` might be salvaged as useful context — "knowing where the
invigilator is helps suppress false positives near them". **That salvage is now in doubt:** a mask
that both omits staff and includes non-staff cannot be trusted to gate suppression either.

Scope, stated precisely so this is not over-read in the other direction: this is **one frame,
checked by eye, and it is an outlier.** A 12-crop sheet spanning Lab-812's 85 `Stand` boxes across
70 frames shows the class claim holding broadly in that room. **1 of 4** money-shot frames had a
wrong per-box verdict; the Lab-811, Room-802 and R-603 boxes were re-checked and are all staff
(lanyard/ID, lanyard + scripts, at the front table). Neither "30/30" nor "1 bad box" is a corpus
rate, and neither should be quoted as one.

The method lesson, which generalises past this class: **a class-level finding from a sample must not
be restamped onto an individual instance as if it had been verified there.** The figure now carries
per-box verdicts (`STAND_VERDICT` in `back_figure.py`), colours a failed box red, and attributes the
30/30 to its sample in the footer. `stand_check.py` exists to make this check repeatable rather than
a one-off, and its docstring pre-commits the sampling and reporting rules.

### Why this is the most important finding in the audit

A proctoring system reads "student stood up" as an anomaly. This class means "an adult is standing
at the front of the room," which is the single most *normal* thing in an exam hall. Train Stream 1
on `Stand` as shipped and you get a detector that fires continuously on the invigilator — and that
has **never seen** the event the class name promises, because a student standing up is essentially
absent from these labels.

It was invisible to every statistic in the run. Only the crops showed it. Three consequences:

1. **Do not use `Stand` as a suspicion signal.** Either drop it, or relabel it `person_standing`
   and treat it as context — arguably useful context, since knowing where the invigilator is helps
   suppress false positives near them.
2. **A genuine "student stood up" detector cannot be trained or validated on this data.** That
   capability needs new labels.
3. **Re-inspect the other five classes by eye before trusting any of them.** `Stand` was wrong in a
   way no summary statistic revealed; the movement classes have not had the same scrutiny. This is
   now the next task, ahead of any modelling.

## 7. Split hygiene — the shipped split is unusable, as expected

| | n | leaked @cos≥0.95 | median max-cos | max |
|---|---|---|---|---|
| valid | 86 | **96.5%** | 0.9956 | 0.9999 |
| test | 35 | **100.0%** | 0.9968 | 0.9999 |

Near-duplicate density within each room, at cos ≥ 0.95: s0 median **669 twins of 703**, s1 406/550,
s2 469/531, s3 52/54. A duplicate-free same-room val does not exist, exactly as in the front subset.

⚠️ **Revision 4: these four rows were computed on the Revision-2 clusters**, so they exclude
Room-802's 42 recovered frames and all 16 `CSE Lab class-610` frames (§3). The *conclusion* is not
at risk — 74–95% twin rates do not become usable by adding 58 frames — but **re-run the duplicate
scan on the corrected 5-room mapping before building folds**, so no recovered frame lands in a
held-out room with a twin still in train.

**Therefore:** discard the shipped split. Build room-disjoint folds. Any monitor block carved from a
training room must be named `val_leaked_monitor.txt` per the existing convention, never reported,
and never used for checkpoint selection — train a fixed epoch schedule. The honest metric is a
**held-out room**, and unlike the front subset there are enough rooms to hold one out *and* keep a
separate test room.

## 8. Temporal — untrainable from this export, but the source video exists

| | |
|---|---|
| frames with parsable id | 1,900 / 1,900 |
| median frame-id gap | 238 |
| adjacent pairs (gap ≤ 1) | **0.32%** |
| longest consecutive run | **2** |

The burned-in OSD lets the ids be calibrated to wall-clock — this is new information the frame names
alone could not give:

| room | Δids | Δseconds | **fps** | median 238-id gap in seconds |
|---|---|---|---|---|
| s0 Lab-811 | 234,135 | 7,817 | **29.95** | **7.9 s** |
| s1 Room-802 | 182,509 | 7,301 | **25.00** | **9.5 s** |
| s2 Lab-812 | 186,783 | 7,474 | 24.99 | 9.5 s |

So the frame ids are true frame numbers, and **this export is a ~1-frame-per-8-seconds sample of
continuous recordings that each run about 2 hours 10 minutes.** At 8–9.5 s spacing there is no
motion signal: consecutive samples are independent scenes of the same room. The pre-committed
temporal rule fires and it stands.

**But the framing changes.** The survey said "no rear-view video exists anywhere." That is now
wrong, and I should correct it: **roughly 8.5 hours of continuous 25–30 fps rear-oblique exam-hall
video existed on 2023-06-17 across five rooms.** It simply was not published — only every ~240th
frame was. Two concrete asks, both cheaper than any alternative:

- the Roboflow project owner (`megh-desai`, project `cctv-fraud-detection-1yo3b`, CC BY 4.0);
- the apparent source institution, DIU, visible on the furniture and room captions.

Either would unblock Stream 1's *movement* mandate directly, in the exact deployment viewpoint. That
is a far better position than "the data does not exist."

## 9. Front↔back pairing — no correspondence, and that is a clean negative

| | |
|---|---|
| front frame ids | 1,100, range 24210–413165 |
| back frame ids | 1,900, range 254–1,034,529 |
| **shared ids** | **0** |

The front range sits *inside* the back range, so the two subsets share a global frame counter but
**no frame**. Two consequences, both useful:

- ❌ **No free front/back correspondence ground truth.** The shared seat grid must be validated on
  FRIDA as already planned — this data cannot substitute.
- ✅ **No fused-evaluation independence problem.** Front and back are disjoint material, so a
  fused-system evaluation over both is not double-counting the same moments.

## 10. What to do next, in order

1. **Re-inspect the five remaining classes by eye**, the way §6 did for `Stand`. Highest value,
   lowest cost, and `Stand` proved the statistics cannot substitute. Blocking for modelling.
2. **Resolve the 1,900 vs 1,195 partition discrepancy** (§1) with whoever built `back_facing/`.
3. **Build room-disjoint folds** on the caption-derived rooms, not on the 18 appearance clusters —
   3-way is possible here. Extend `data/scene_split.py`.
4. **Request the source video** from `megh-desai` and/or DIU (§8). Parallel, no dependencies.
5. **Calibrate a per-room lens model properly** (§4) — checkerboard if the rooms are ever
   accessible, else multi-frame bundle adjustment on the source video. Now correctly scoped as
   *out of reach of `lens_check.py`*, whose `k1` is an unvalidated diagnostic: the barrel distortion
   is real and measured, but a number good enough to undistort with is not available yet. Lower
   urgency than Revision 1 implied — Brown–Conrady suffices, no fisheye model needed.
6. Only then: detector work. The locked policy is report before pipeline code, and §6 is exactly
   the kind of thing that policy exists to catch.

## 11. Reproducibility

Runner: `Back_camera/audit_back.py` → repo `data/audit_back.py`. Self-test:
`Back_camera/_selftest_audit_back.py`, 27 assertions including 3 negative controls, all passing.
Lens runner: `Back_camera/lens_check.py` → repo `data/lens_check.py`; its gate is
`--selftest`, which imposes a known distortion on a real background and requires recovery —
**PASSED** on k = 0.00 / +0.04 / +0.08 / +0.15 / −0.08. It is authored in `Back_camera/` but imports
`audit.py` for the scene clusterer, so **copy it into `stage/data/` before each run**
(`cp lens_check.py stage/data/lens_check.py`) and invoke it by the path in the command trail above —
`py lens_check.py` from `Back_camera/` cannot resolve the import. Figure composer:
`Back_camera/lens_figure.py`, which reads *only* `lens_check.json` and the saved overlays, so the
one-page summary cannot drift from the measurement — regenerate it, never hand-edit it.
Machine-readable output: `stage/reports/audit_back.json`, `stage/reports/lens_check.json`. Evidence
images: `stage/samples/contact_sheets_back/` (per-room grids + native-resolution frames),
`stage/reports/osd_timestamps.png` (the fps calibration), `stage/reports/stand_band0.png` and
`stage/reports/stand_stratified.png` (the 30 `Stand` crops), `stage/reports/lens/` (the six median
backgrounds plus per-scene arc overlays — red = bows outward, green = inward, cyan = chord), and
**`stage/reports/lens/lens_verdict.png`** (the one-page lens verdict).

The `stage/` tree is disposable: the two zips in it are **hardlinks** to the Desktop originals, so it
occupies no extra space and deleting it destroys nothing.
