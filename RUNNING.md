# RUNNING LOG — Stream 2 (Front Overhead CCTV Cheating Detection)

Living record of what we did, what we measured, and what it means. Append a new entry per
completed step. Every claim here is backed by a number or an image in `results/images/`.

Plan: [`STREAM2_IMPLEMENTATION_PLAN.md`](STREAM2_IMPLEMENTATION_PLAN.md) ·
Audit detail: [`reports/phase0_findings.md`](reports/phase0_findings.md)

---

## Scope reminders (locked with user)
- **"Front-facing" = front-mounted OVERHEAD / oblique CCTV** (high at front of room, looking back
  and down across rows). NOT a face-level camera. The provided data matches this. ✅
- Training on **Kaggle first**, **Modal for heavy**. Local PC = **CPU smoke tests only** (2 threads).
- Event-day target GPU: **Ryzen 7 + RTX 3050 6 GB** — tuning config deferred to event day, but
  6 GB is a hard model-selection ceiling.
- Latency: **2–3 s realistic target**; 10 s is an extreme ceiling, *not* a design metric.
- **VLM is OUT OF SCOPE for now** — belongs to the fusion layer, blocked on Streams 1 & 3
  (two other people). Future model: LFM2.5-VL ~2.5B, not a 7B.
- No fine eye/pupil gaze — measured as physically impossible at this resolution (see 2026-08-21).

---

## 2026-08-21 — Phase 0: Foundation + dataset audit

### 0.1–0.3 Environment (DONE)
- Caches redirected to **D:** via `env.sh` (`HF_HOME`, `TORCH_HOME`, `PIP_CACHE_DIR`,
  `YOLO_CONFIG_DIR`, `KAGGLE_CONFIG_DIR`). **Critical:** C: had only 21 GB free (92% full).
- venv at `.venv` (Python 3.13.5). Installed: **torch 2.13.0+cpu**, torchvision 0.28.0,
  opencv 5.0.0, **ultralytics 8.4.124**, sahi 0.12.6, rtmlib 0.0.16, onnxruntime 1.29.0,
  supervision 0.30.0, timm 1.0.28, sklearn 1.9.0, kaggle 2.2.4.
- All 15 imports verified OK. `cuda_available=False`, **2 CPU threads** → local is smoke-test only.
- Credentials verified working: **HF** token (`canReadGatedRepos`, `repo.write`, `job.write`),
  **Kaggle** Bearer `KGAT_…`, **Modal** (`~/.modal.toml`, profile `keshav-public07` active).
  ⚠️ `~/.kaggle/kaggle.json` has `key` but **no `username`** → official CLI needs it added.

### 0.4 Dataset audit (DONE) — `data/audit.py`
Front-facing subset extracted: **1100 images @ 1920×1080** + 1100 labels → `raw/front/`.
Confirmed `BACK CAMERA.zip` is an **exact filename subset** of the total (0 back-only), so
`front = total − back` is sound. *(Back-facing zip NOT yet deleted — pending final sign-off.)*

**Three disqualifying problems found:**

| Finding | Number |
|---|---|
| Distinct scenes | **2 only** (569 + 531 frames) |
| Official val split leaked | **100.0%** (median max-cos **0.9971**) |
| Official test split leaked | **100.0%** (median max-cos **0.9970**, max 0.9999) |
| Temporal structure | median frame-gap **244**, adjacent pairs **0.27%**, longest run **2** |

➜ **Any metric ever reported on this dataset's shipped split measured memorisation.** That is the
root cause of the previous attempt's "great metrics, terrible real performance."
➜ **No motion modelling is possible from this data** — real video (ExamCheat-MultiV) is mandatory.

**Labels are posture/movement, not cheating:**
`correct posture 4658 · LeftSideMove 836 · RightSideMove 739 · BackwardMove 397 · Stand 373 ·
ForwardMove 189` → **65% is one class.**

**Geometry:** 6.5 students/frame (max 21); student box median **115×137 px**, p05 46×62 px;
implied head **~52×41 px** median, 21×19 px at p05.
➜ **Fine eye/pupil gaze is physically unavailable.** Head *orientation* and gaze *direction*
(Gaze-LLE: head+scene context, no eye pixels) remain feasible. SAHI @1280 justified by p05 boxes.

**Visual evidence:**
- `results/images/03_scene0_contact_sheet.jpg` — scene0, medium classroom, elevated oblique
- `results/images/04_scene1_fisheye_contact_sheet.jpg` — scene1, large hall, **fisheye distortion**
- `results/images/05_scene0_student_crops_native.jpg` — native-res crops: faces in profile,
  hands, pen, paper all clearly legible (126–298 px boxes)
- `results/images/06_scene1_student_crops_native.jpg` — fisheye hall crops still legible (75–155 px)

### 0.3b Pretrained-detector smoke test (DONE) — **the important result**
Ran **off-the-shelf YOLO11n (COCO, person class only)** on real frames, no fine-tuning.

![YOLO11n person detection](results/images/01_yolo11n_person_detection_1280.jpg)

**It detects essentially every student in the rectilinear view with clean boxes — zero training.**

Quantified over 25–30 sampled frames per scene, GT-vs-detection matched several ways:

| Criterion | scene0 (classroom) | scene1 (fisheye hall) |
|---|---|---|
| **GT centre inside a detection** ("found at all") | **96.9%** | **71.2%** |
| ≥70% of GT box covered | 84.4% | 67.0% |
| IoU ≥ 0.3 | 90.0% | 53.9% |
| IoU ≥ 0.5 | 65.6% | 22.5% |
| detection area / GT area | **1.18×** | **2.23×** |
| persons found vs labels present | **2.12×** more | **3.22×** more |

**Three conclusions:**
1. **The dataset's annotations are INCOMPLETE** — YOLO finds 2.1–3.2× more real people than are
   labelled. Training a detector on these labels would teach it to *suppress* real students
   (unlabelled people become background = false-negative supervision). Confirms requirement #1
   ("every student identified") cannot be met by fine-tuning on this data.
2. **Pretrained YOLO11n already solves student detection on the rectilinear front-overhead view**
   (96.9% found). The low IoU@0.5 is a **box-convention mismatch** (labels are tighter/torso-ish,
   det/GT 1.18×), *not* missed people. ➜ Phase 1 fine-tuning is likely unnecessary for scene0;
   use the pretrained detector. Do **not** report IoU@0.5 against these labels as a headline metric.
3. **Fisheye (scene1) is the genuine hard case** — only 71.2% found, det/GT 2.23×. Needs
   undistortion and/or SAHI tiling; test both before considering any fine-tune.

**Latency (CPU, 2 threads, 1920×1080 input):** ~**1.0 s/frame at imgsz=1280** after warm-up
(the 10.8 s first call was lazy init — do not quote it). Comfortable headroom vs the 2–3 s target
once on the RTX 3050.

---

## 2026-08-21 — Phase 0.4b: honest scene-disjoint split — `data/scene_split.py`

The shipped split is 100% leaked, so the split had to be rebuilt. Building it surfaced a
harder fact than expected.

### A duplicate-free same-scene val does not exist (measured)
First attempt held out whole near-duplicate groups and swallowed 568 of 569 frames. That was
not a bug — it is the data:

| | scene0 (rectilinear) | scene1 (fisheye) |
|---|---|---|
| median **direct** pair cosine | 0.9635 | 0.9790 |
| **median # twins ≥0.95 per frame** | **444** of 568 | **527** of 530 |
| pairs ≥0.95 | 65.5% | 98.4% |
| frames with zero twin ≥0.95 | 1 | 0 |

Within a scene, essentially every frame is a near-duplicate of every other. So *no* subset of
a scene can serve as a clean val.

### What was built instead
`splits/fold{A,B}/` — both directions, because one alone would hide which way transfer fails:

| fold | train | val* | test (held-out scene) |
|---|---|---|---|
| **A** | 484 (scene0 rectilinear) | 85 | **531 (scene1 fisheye)** |
| **B** | 451 (scene1 fisheye) | 80 | **569 (scene0 rectilinear)** |

`*` val = **`val_leaked_monitor.txt`** — the name carries the warning into every log line. It is
a contiguous same-scene block for watching curves only. **Never report it; never early-stop or
select checkpoints on it** (that picks the most memorised weights) → train a **fixed epoch
schedule**. All 6 classes appear in every split, so cross-scene eval is well-defined.

### Proof the test split is clean — `reports/scene_split_verify.json`
| fold | test vs train max-cos | median | limit | val vs train max-cos |
|---|---|---|---|---|
| A | **0.5061** | 0.4491 | 0.90 | 0.9959 |
| B | **0.5061** | 0.4305 | 0.90 | 0.9994 |

**VERDICT: PASS.** Cross-scene max cosine is **0.5061** vs the 0.90 limit — clean by a wide
margin, not marginally. Compare the shipped split: median max-cos **0.9971**, 100% leaked.
Cross-scene similarity range is 0.18–0.51; within-scene it is 0.82–1.00 — the two distributions
do not touch.

**Known difficulty, stated up front:** rare classes shift hard across scenes (`Stand` 70 train →
294 test in fold A; `ForwardMove` 38 → 147). This is a real cross-viewpoint transfer test, so
expect low numbers — that is the split being honest, not the model being broken.

---

## 2026-08-21 — Phase 0.5: ExamCheat-MultiV acquired and verified

Kaggle CLI now works: wrote `D:/Signal2/.cache/kaggle/kaggle.json` with `"username":"ASTRALK"`
added (`KAGGLE_CONFIG_DIR` pointed at an empty dir). ✅ *closes an open item.*

**Full inventory pulled via API → `reports/examcheat_inventory.json`: 786 files, 24.00 GiB
(25,769,418,222 bytes)** — the byte-exact completeness check for the download.

| dir | n | GiB | stem prefixes | what it is |
|---|---|---|---|---|
| V1 | 83 | 0.95 | c 23 · n 20 · g 18 · m 15 · nor 7 | labelled |
| V2 | 30 | 3.36 | mixed (s 6, dsc_ 4, numeric 8, …) | messy |
| V3 | 239 | 6.25 | dsc_ 239 | unlabelled |
| V4 | 107 | 5.24 | dsc_ 107 | unlabelled |
| V5 | 177 | 8.12 | dsc_ 177 | unlabelled |
| 224×224 crops | 150 | 0.08 | c 28 · m 28 · n 28 · g 27 · nor 27 · s 12 | "preprocessed" |

**636 videos, not the advertised 637.** V3–V5 = **523 unlabelled**, confirming the earlier read.

### First read: two incompatible halves — `results/images/07_examcheat_probe_viewpoint.jpg`
Probed **10** videos with the decoder (`data/probe_video.py`), one per class + each phase:

| half | files | resolution | fps | content |
|---|---|---|---|---|
| **V1 (labelled)** | 83 | **1080×1920 PORTRAIT** | 30.02 | **phone video of a single staged actor** on a red chair, tiled floor, filmed close from above |
| **V3 + V4 + V5 (unlabelled)** | **523** | **1920×1080 landscape** | 59.94 | **real exam hall, elevated oblique view down rows of blue desks, many students** |

➜ V3–V5 is exactly the front-mounted overhead/oblique CCTV view Stream 2 needs. V1 is a
close-up portrait phone shot of one acted subject that will not transfer to it.

> ⚠️ **This 10-file sample also put V2 in the portrait/staged half. Measuring all 30 V2 files
> later proved that wrong, and the correction matters a lot** — see §0.5b. Sampling one file per
> phase was too few to characterise a 9-resolution junk-drawer directory.

### But the 224×224 crop set DOES contain labels in the right domain — `results/images/09_examcheat_59fps_cheat_crops.jpg`
First hypothesis was that the crop set was wholly camera-confounded (cheating from the staged
phone setup, normal from the classroom). **Measured over all 150 crops, that is half-true — and
the half that is false is the useful half.** Frame rate separates two sub-collections cleanly:
29–30 fps = staged actor on a red chair (the V1/V2 source); 59 fps = real students at blue exam
desks (the V3–V5 source). Full contingency, `reports/examcheat_crop_confound.json`:

| class | staged 30 fps | **real hall 59 fps** | total |
|---|---|---|---|
| c (copy) | 24 | 4 | 28 |
| g (gesture) | 18 | 9 | 27 |
| m (mobile) | 13 | 15 | 28 |
| n (normal) | **0** | 28 | 28 |
| nor (normal) | **0** | 27 | 27 |
| s (unknown) | 12 | 0 | 12 |
| **total** | **67** | **83** | 150 |

**The shortcut is one-directional and total in that direction: every one of the 55 normal clips is
real-hall, and all 67 staged clips are cheating.** So "staged scene ⇒ cheating" is 100% precise
over 44.7% of the set. Train on all 150 and the model learns *red chair vs blue desk*, scoring
near-perfectly while learning nothing about behaviour — a second, independent instance of the
exact failure mode that sank the previous attempt. (The naive `fps>=45 ⇒ normal` rule scores
81.3% vs a 63.3% majority baseline, using no pixels at all.)

➜ **Decision: discard the 67 staged clips for behaviour training. Use only the 83 real-hall
clips** — 28 cheat (c 4 · g 9 · m 15) vs 55 normal, **589 s ≈ 9.8 min total**, one camera, same
source as the 523 unlabelled V3–V5 videos. Both classes present, no scene shortcut. This keeps a
supervised behaviour head (B1) viable **in-domain**, which the earlier read had written off.

**Consequences and caveats, stated up front:**
- 28 cheating clips is tiny, and `c`=4 makes a 3-way behaviour head unrealistic → target
  **binary cheat-vs-normal** (28/55) first; per-category only if it survives.
- These are pre-cropped single-student 224×224 clips, so they train a **classifier, not a
  detector**, and they are already tracked/cropped — they do not exercise A1/A2.
- **Unverified and important:** which V3–V5 source video each crop came from is unknown.
  If a crop's source video also feeds B2's normality training, that is leakage. Needs
  content-matching against V3–V5 frames once the archive is unzipped → tracked as an open item.
- The 12 `s` clips are all staged; `s` token meaning still unknown.



---

## 2026-08-21 — Phase 0.5b: full-corpus verification of all 786 files, run ON Kaggle

The local download had degraded to **0.38 MiB/s (14.3 h ETA)**, so verification moved to the
data instead of moving the data to verification: `notebooks/kaggle/examcheat_verify/verify.py`
runs where the dataset is already mounted and returns ~1 MB of JSON. **Every one of the 786
files was opened with the decoder in 539 s** (8 threads, `cv2.setNumThreads(0)` per worker so
OpenCV's pool doesn't fight the executor). Partial local zip (~4.7 GiB) left on disk, untouched.

Its own per-phase grouping came back broken — Kaggle mounts at
`/kaggle/input/datasets/<owner>/<slug>/V3/V3/…`, so `phase_of()` read the *owner* name,
collapsing all six directories into one row, zeroing the `startswith("V")` duration filter and
skipping the contact sheets. **The raw per-file measurements are unaffected**, so
`data/examcheat_report.py` recomputes everything locally from the returned JSON + signatures
→ `reports/examcheat_verify_report.json`. No second cloud run needed for the numbers.

### 1. Integrity — **1 of 786 files is corrupt**
`V5/DSC_0163.MOV` (40.6 MB) — decoder returns `fps=None`, zero frames readable. The other
**785 are fully readable**. So the corpus is **635 real videos + 150 crops**, not 636+150.

### 2. Properties — decoder-measured over all 786, replacing the 10-file extrapolation
| phase | n | GiB | resolution | fps | duration min / **median** / max | total |
|---|---|---|---|---|---|---|
| V1 | 83 | 0.95 | 1080×1920 portrait | 30 | 2.3 / **5.2** / 11.2 s | 7.6 min |
| **V2** | 30 | 3.36 | **9 different resolutions** | 30 / 50 / 60 | 6.9 / **36.8** / **354.9 s** | **34.3 min** |
| V3 | 239 | 6.25 | 1920×1080 | 59.94 | 1.0 / **6.1** / 13.5 s | 24.0 min |
| V4 | 107 | 5.24 | 1920×1080 | 59.94 | 6.8 / **11.1** / 19.7 s | 20.2 min |
| V5 | 177 | 8.12 | 1920×1080 | 59.94 | 3.6 / **9.7** / 80.6 s | 30.8 min |
| crops224 | 150 | 0.08 | 224×224 | 30 & 59.94 | 1.1 / **6.4** / 62.8 s | 22.6 min |

**Whole corpus = 139.4 min of video; the V1–V5 real videos are only 116.8 min.** Plan for ~2 h
of footage total, not "24 GiB of data" — the GiB are high bitrate, not long duration.

The crop numbers reproduce the earlier local measurement exactly (independent confirmation):
**83 real-hall @59.94 fps = 589.0 s (9.8 min)**, classes `n 28 · nor 27 · m 15 · g 9 · c 4`;
**67 staged @29–30 fps = 764.7 s**, classes `c 24 · g 18 · m 13 · s 12` (still zero normals).

### 3. **V2 is not a portrait junk drawer — it hides the only long labelled footage**
The 10-file probe mislabelled V2. Measured over all 30, it is genuinely heterogeneous
(9 resolutions: 478×850 ×10, 1920×1080 ×7, 360×640 ×4, 1280×720 ×4, plus 5 one-offs incl. a
`WhatsApp Video …mp4`). But hidden inside it:

| group | n | format | duration | names |
|---|---|---|---|---|
| **behaviour-named** | **6** | **1920×1080 @59.94** | 62.6–116.3 s, **483 s = 8.05 min** | `all_DSC_0037` · `copy` · `notes_DSC_0033` · `gesture_DSC_0034` · `mobile_DSC_0035` · `mobile-2_DSC_0036` |
| second camera | 4 | 1280×720 @50 | 27.3–172.0 s, 450.6 s = 7.5 min | `DSC_0205…0208` |
| phone/portrait misc | 20 | 478×850, 360×640, … | 6.9–354.9 s | `1–8.mp4`, `s3–s8`, `k1/k2`, `d_1_0/1` |

Those 6 are the only **long, full-resolution, behaviour-labelled, multi-person** videos in the
dataset — the earlier read had them as staged portrait phone footage and dismissed them.
I initially assumed they were the real exam hall, which would have made them the single most
valuable asset here. **The frames say otherwise** — they are a *third*, staged room with ~5
repeat actors. Full assessment and revised role in §7 below; the honest verdict is
**integration/demo asset, not B1 training data.**

### 4. Duration feasibility — **the 20 s evidence clip is not cuttable from V3–V5**
| pool | n | total | ≥10 s | ≥15 s | ≥20 s | ≥30 s |
|---|---|---|---|---|---|---|
| V1–V5 (all real videos) | 635 | 116.8 min | 212 (33.4%) | 42 (6.6%) | 29 (4.6%) | 18 (2.8%) |
| **V3–V5 (real hall)** | 522 | 74.9 min | 183 (35.1%) | **15 (2.9%)** | **4 (0.8%)** | **1 (0.2%)** |

**Only 4 of 522 real-hall videos reach 20 s.** Phase 5.1's evidence bundle (10 s before + 10 s
after) therefore **cannot** be cut from the V3–V5 pool — confirmed with numbers, not inferred.
The long V2 files (62–355 s) and V5's 80.6 s outlier are the *only* places a genuine 20 s window
exists. ➜ **Phase 5.1 must demo the 20 s bundle on the long V2 clips**, and Phase 4.1's windows
must be **≤10 s** to fit 35% of the corpus (or accept variable-length windows with masking).

### 5. Scenes — 231 distinct scenes, but concentrated
`cos ≥ 0.90` on the same 16×16 signature used in 0.4: **231 clusters over 785 videos, 193 of
them singletons.** Per directory:

| phase | scenes | largest clusters | reading |
|---|---|---|---|
| V3 | 17 | **130**, 83, 7, 3 | two dominant camera setups |
| V4 | 5 | **103** of 107 | effectively **one** scene |
| V5 | 9 | **109**, 36, 21, 4 | three setups |
| V1 | 46 | 13, 10, 9, 4 | many short staged takes |
| V2 | 25 | 3, 3, 2, 1… | heterogeneous, as expected |
| crops224 | 129 | 3, 3, 3… | crops of many different students |

**No cluster mixes two phases (0 of 231).** So a phase-held-out split is clean *at the
signature level* — but see the caveat below, because two independent signals say that is not the
whole story.

### 6. Filename collisions looked like leakage — **the pixels say they are not** ⚠️→✅
Two metadata signals looked alarming and both turned out to be benign. Recording them because
the *reasoning* was right even though the conclusion was wrong.

**(a) 107 filenames exist in all three of V3, V4 and V5** (175 of 177 V5 names appear in V3),
with different durations for the same name — `DSC_0037.MOV` is 3.65 s in V3, 7.26 s in V4,
9.81 s in V5. Hypothesis: "MultiV" = multi-**view**, three synchronised cameras on one session,
which would make a phase-held-out split catastrophically leaky. **Refuted visually** —
`results/images/10_examcheat_v3v4v5_same_name.jpg`, the same DSC number across all three phases:

| phase | framing | cohort |
|---|---|---|
| V3 | tightest, 2 desk rows, dim | one cohort — man in **red plaid shirt** recurs in DSC_0032 → 0220 |
| V4 | wider, 3+ rows, mid-brightness | a different cohort — masked students, **striped-top** woman recurs |
| V5 | widest, many rows, bright | a third cohort — women in **red/orange hijabs** |

Same physical hall (identical blue desks, navy chairs, cream right-hand wall), but **different
people in different clothing per phase, and consistent people within a phase across its whole
DSC range.** So each of V3/V4/V5 is **one session, one camera placement** — the shared filenames
are independent per-camera Nikon numbering. ➜ **Phase-held-out across V3/V4/V5 is a genuine
session + viewpoint shift, not leakage.** Confirms the signature result (0 of 231 clusters mix
phases) rather than contradicting it.

**(b) 9 labelled clips are named `<behaviour>_DSC_<id>` where that id exists in V3–V5** — e.g.
`V2/gesture_DSC_0034.MOV` vs `V3|V4|V5/DSC_0034.MOV`. This read as "the labelled clips are cut
from the unlabelled pool" → direct B1/B2 leakage. **Also refuted:** the V2 files are a
**completely different room** (see below), and `V2/DSC_0205.MOV` vs `V3|V5/DSC_0205.MOV` is a
side-by-side of two unrelated rooms — `results/images/13_examcheat_v2_720p_third_room.jpg`.
The DSC id is camera numbering, nothing more. **No exclusion rule needed.** Had I acted on the
metadata alone I would have thrown away 21 usable videos for no reason.

### 7. What the V2 behaviour-named files actually are — a **third**, staged, correct-viewpoint room
`results/images/11_examcheat_v2_staged_multiactor.jpg` (6 files × 4 timepoints):

- **A different room from the exam hall**: brown wooden chairs stacked at the back, cream
  painted wall, terrazzo floor, orange-brown door frame. **No blue desks anywhere.**
- **The same ~5 male actors in identical clothing across all 6 videos** (grey hoodie, black
  jacket, dark beanie, striped sweater), seated sparsely on wooden chairs, paper on their laps.
- **Viewpoint is correct**: elevated front-left oblique, looking down across the group. ✅

So these are **staged multi-actor sessions**, not real exam footage — a middle tier between V1
(one actor, portrait phone) and V3–V5 (real hall, ~20 students). Honest scoring of them:

| property | verdict |
|---|---|
| front-overhead oblique viewpoint | ✅ correct |
| multiple simultaneous people (~5) | ✅ exercises A1 detection + A2 tracking/ID |
| 1920×1080 @59.94, 62–116 s, **483 s = 8.05 min** | ✅ only long labelled footage in the dataset |
| behaviour label per file (`copy`/`notes`/`gesture`/`mobile`/`mobile-2`/`all`) | ✅ clip-level |
| **staged actors, ~5 subjects, one room, one session** | ❌ severe domain gap to V3–V5 |
| **6 clips total** | ❌ n=6 — a demo asset, not a training set |

➜ **Revised role: these 6 are the Phase 5.1 / Phase 6 demo-and-integration asset**, not B1
training data. They are the only videos that are simultaneously long enough for a 20 s evidence
bundle, multi-person enough to exercise tracking, and labelled enough to check that a fired
detection matches the named behaviour. That is exactly what the end-to-end demo needs.
`V2/DSC_0205–0208` (1280×720@50, 27–172 s) are a **fourth** room — white walls, wooden chairs,
~10–12 mixed-gender students — usable the same way.

### 8. V1 is a single actor — subject diversity is effectively 1
`results/images/14_examcheat_v1_actor_and_crops.jpg`: **all** sampled V1 files (`c17`, `c33`,
`g21`, `m23`, `n19`) show **the same young man in the same blue/white patterned shirt on the same
red chair on the same tiled floor.** 83 files, one subject, one outfit, one location. Any
classifier trained on V1 learns that person. The staged crops in row 2 (`g14`, `m21`) are visibly
crops of him, confirming the 67 staged crops derive from V1; `n43`/`nor27` show the blue-desk
hall, confirming the 83 real-hall crops derive from V3–V5. **The crop-confound finding from
earlier is independently re-confirmed, this time visually.**

---

## 2026-08-21 — Phase 0.5c: Modal verified — `notebooks/modal/hello.py`

The last untouched half of step 0.5. Installed `modal 1.5.4` into the venv and ran
`modal run notebooks/modal/hello.py`, which deliberately checks the three things that fail
*separately* rather than one "hello":

| check | result |
|---|---|
| auth from this machine (`~/.modal.toml`, profile `keshav-public07`) | ✅ |
| remote container runs our code and returns a value | ✅ `{'echo': 42, 'python': '3.12.10', 'machine': 'x86_64'}` |
| GPU visible **and computing** (not just driver-loaded) | ✅ **Tesla T4, 14.56 GiB**, `torch 2.13.0+cu130`, `cuda_available=True`, 2048² matmul finite |
| OpenCV present and functional in the image | ✅ `cv2 5.0.0`, resize verified |

Image build 36 s (cached from here on). Run:
`https://modal.com/apps/keshav-public07/main/ap-guYHrYsvkdIGRJgi4ft2cp`

⚠️ **The T4's 14.56 GiB is a training convenience, not the deployment budget.** Event-day target
is an **RTX 3050 6 GB** — model selection stays bound by 6 GB regardless of what trains fine here.

➜ **Phase 0 is COMPLETE.** 0.1–0.3 environment ✅ · 0.3b pretrained-detector baseline ✅ ·
0.4 dataset audit ✅ · 0.4b honest scene-disjoint split ✅ · 0.5 Kaggle + ExamCheat verification
+ Modal ✅.

---


Everything above collapses into this. **Verification of ExamCheat-MultiV is COMPLETE**: 786/786
files opened with the decoder, 5 contact sheets reviewed, every claim below has a number or an
image behind it.

| tier | asset | n | minutes | viewpoint | labels | role |
|---|---|---|---|---|---|---|
| **1** | **V3 / V4 / V5** real exam hall | **522** | **74.9** | ✅ front-overhead oblique, 1920×1080@59.94 | ✗ none | **A1 detection, A2 tracking/ID, B2 normality, scene-disjoint test.** 3 sessions × 3 camera placements = a real phase-held-out split |
| **2** | **83 real-hall 224×224 crops** | 83 | 9.8 | ✅ same source as tier 1, pre-cropped | ✅ 28 cheat (c4·g9·m15) / 55 normal | **B1 supervised head, binary first.** No detector/tracker exercise |
| **3** | **6 V2 behaviour videos** | 6 | 8.05 | ✅ correct angle, ~5 actors, **staged, 3rd room** | ✅ clip-level behaviour name | **Phase 5.1 evidence-bundle + Phase 6 end-to-end demo.** Only long multi-person labelled footage |
| 3b | V2 `DSC_0205–0208` | 4 | 7.5 | ✅ correct angle, ~10 students, **4th room** | ✗ | extra demo/eval footage |
| **✗** | V1 + 67 staged crops | 150 | 20.3 | ✗ portrait phone, **1 actor** | ✅ | **EXCLUDE** — one subject; the crops are 100% one-directionally confounded |
| ✗ | V2 misc phone/portrait | 20 | 18.8 | ✗ 9 resolutions, 360×640–848×700 | ✗ | ignore |

**Three hard constraints this verification pins down:**
1. **≤10 s behaviour windows.** Only 35.1% of tier-1 videos reach 10 s, 2.9% reach 15 s,
   **0.8% reach 20 s**. Phase 4.1 must use ≤10 s windows (or variable-length + masking).
2. **The 20 s evidence bundle must be demoed on tier 3/3b**, the only clips long enough.
   Phase 5.1's spec is unchanged; the source video for the demo is now decided by measurement.
3. **B1 is a 28-vs-55 binary problem on 9.8 min of pre-cropped video.** Tiny. `c`=4 rules out a
   3-way head. Expect to lean hard on tier 1 for B2 and on transfer from SCB-Dataset.

## 2026-08-21 — Phase 0.5d: **viewpoint verified by eye at native 1920×1080** (not from metadata)

Every viewpoint claim before this one came off a 320 px contact-sheet cell, which cannot separate
"front camera, faces visible" from "rear camera, backs of heads" — and that distinction *is*
Stream 2. So the detect kernel's part A pulls 9 uncompressed-resolution frames (3 per phase) back
out of Kaggle and they get judged as images.

**Verdict: front-mounted elevated oblique CCTV. Confirmed, three independent cues in every frame:**

| cue | what the pixels show | why it settles it |
|---|---|---|
| desk occlusion order | the desk edge is **in front of** each student, between them and the lens | a rear camera sees the chair back and the student's back, never the desk front |
| faces | faces are oriented **toward** the lens in every row | rear-mounted footage shows crowns/backs of heads |
| row perspective | tiered steps visible, rows **rise and shrink away** from the lens | the camera is at the low/front end of the raked hall looking back and up-across |

Evidence: `results/images/17_native_V5_front_overhead.jpg` (sharpest), `16_native_V4_…`, `15_native_V3_…`.

**Two things the native frames revealed that the contact sheets hid:**

1. **Students are large.** ~200–400 px tall, faces ~60–100 px — far better than `Dataset_labelled`'s
   115×137 median person box. Head-pose (6DRepNet) is viable on these; **eye-level gaze mostly is
   not**, because heads are bowed at papers so often that the eyes are simply not imaged. Phase 3
   should treat gaze as an opportunistic extra and head orientation as the primary signal.
2. **Image quality is not uniform.** `native_V3_DSC_0151` is visibly soft while V4/V5 are crisp.
   Since phone-sized objects are the smallest thing the pipeline must find, sharpness is now
   measured per frame (Laplacian variance) alongside every detection count.

**Bonus, and it matters for B2:** cheating-relevant behaviour is plainly visible in *unlabelled*
tier 1 — in one V5 frame a student is turned fully sideways with a finger raised mid-gesture,
another is out of her seat leaning across to pass paper, phones sit on desks, several students are
slumped head-down. Tier 1 is not "normal footage"; it contains the positives too.

⚠️ **New open question — is V4 a staged phone session?** `16_native_V4_phones_everywhere.jpg`
shows roughly **nine** students holding or resting a phone on the desk in a single frame. If that
is phase-wide, V4 cannot be used as baseline/normal footage for the B2 unsupervised branch — it
would train "phone in hand" as normal and destroy the detector's whole point. Being an impression
off one frame, it is not actionable yet: the kernel now measures phones-per-frame per phase over
20 videos each (sliced inference, since phones are small). Answer pending. **Do not design B2
until this number exists.**

---

## 2026-08-21 — Phase 1.1: detector + camera-motion + phone rate, run on Kaggle CPU

`notebooks/kaggle/examcheat_detect/detect.py`, kernel `astralks/examcheat-detect` v3, COMPLETE.
Report `out/phase1_detect.json`; overlays `out/det_*.jpg`, `out/phone_*.jpg`, `out/crop_*.jpg`.
Ran on **CPU on purpose**: Kaggle allocates a T4 (sm_75) or a **P100 (sm_60)** nondeterministically
and its preinstalled torch is built sm_70+, so on a P100 every launch dies with
`cudaErrorNoKernelImageForDevice` *while `torch.cuda.is_available()` returns True*. Capability-gating
YOLO was not enough — SAHI's postprocess moves its own tensors to CUDA and died there. Fix:
`CUDA_VISIBLE_DEVICES=""` before the torch import. Kaggle latency was never the number that
matters; the RTX 3050 is.

### 1. Detection — YOLO11n works, and **SAHI is not worth it here**

18 frames, 6 videos × 3 phases, plain @1280 vs SAHI 640/0.2:

| metric | plain @1280 | SAHI 640/0.2 |
|---|---|---|
| persons/frame | **11.39** | 11.33 |
| CPU latency median | **0.297 s** | 1.242 s |
| CPU latency p95 | 1.226 s | 1.895 s |

**SAHI finds 0.5% fewer people for 4.2× the compute.** Per frame it trades ±2 either way — it
recovers a partly-cut back-row body here, loses a merged pair there. That is noise, not a gain.
➜ **A1 decision: plain YOLO @1280 for persons. Drop SAHI from the person path.** (It *does* help
for phones — see §3 — so tiling stays available as a small-object option, not as the default.)

Person box sizes at native 1920×1080 (per-frame medians, and the 5th percentile = smallest students):

| phase | persons/frame | box median | h_p05 (smallest) | sharpness (Laplacian var) |
|---|---|---|---|---|
| V3 | 8–10 | ~250×280 | 158–215 px | **14–105, median 32.6** ⚠️ |
| V4 | 9–11 | ~225×175 | 94–139 px | 142–171, median 151.3 |
| V5 | **13–18** | ~190×175 | 96–119 px | 80–118, median 100.9 |

Even the smallest 5% of students are **~95 px tall** — an order of magnitude above where person
detection collapses, and 3–4× better than `Dataset_labelled`'s 115×137 median box. V5 is the
crowded/small case as predicted, but it is not a hard case for detection.

**Recall spot-check by eye** (there is no ground truth on tier 1, so this is the only honest check):
- `det_V3_DSC_0151_3.jpg` — the *blurriest* frame in the corpus (sharpness 14.3, visibly out of
  focus) and **all 9 visible students are boxed**. Soft focus does not hurt person detection.
- `det_V4_DSC_0049_3.jpg` — 11 boxed, **1 miss**: the student bent fully double toward the floor at
  bottom-left. SAHI misses her too. ⚠️ That is not a harmless miss — *bending down to the floor is
  itself a cheating posture*, so A1 loses exactly the frames A3/B1 most need. Log as a known
  failure mode for Phase 2 (track continuity must carry a student through it).

### 2. Camera motion — **not a rigid mount.** Seat-anchoring needs drift compensation

Phase correlation, first vs last frame, 42 videos across V3–V5, in native px:

| median | p95 | max | <2 px | >10 px |
|---|---|---|---|---|
| **2.25 px** | **42.83 px** | **138.24 px** | 21/42 (50%) | 8/42 (19%) |

Half the corpus is effectively nailed down (`DSC_0150` 0.09 px, `DSC_0102` 0.04 px). The other half
is not: `DSC_0030` moves **136 px vertically** over 906 frames, `DSC_0220` 67 px, `DSC_0081` 44 px.
This is a DSLR that was re-aimed or bumped, not a wall-mounted CCTV.

➜ **Phase 2.2's "seats live at fixed pixel coordinates" assumption is false as written.** It is
cheap to fix and must be fixed: register every frame to the video's first frame with the same
`phaseCorrelate` translation (already implemented, ~1 ms on a 480×270 gray pair) and anchor seats
in the *stabilised* frame. Without this, a 138 px drift is ~0.7 of a seat pitch and Student_IDs
would silently swap seats mid-video.

### 3. Phones — **V4 is a staged phone-cheating session, and COCO 'cell phone' cannot find them**

Sliced inference, one mid-frame from 20 videos per phase:

| phase | phones/frame | max in a frame | frames with ≥1 phone | phones per person | sharpness |
|---|---|---|---|---|---|
| V3 | 0.35 | 3 | 25.0% | 0.039 | 32.6 |
| **V4** | **0.70** | 3 | **55.0%** | **0.063** | 151.3 |
| V5 | 0.11 | 1 | 10.5% | 0.007 | 100.9 |

**Every number above is a lower bound, and the V3↔V4 comparison is confounded** — V3 is 4.6× blurrier
than V4 and blur suppresses small-object recall, so V3's 0.35 is depressed by an unknown amount. The
clean contrast is V4 vs V5 (comparable sharpness): **9× the phones per person.**

The eyeball verdict that started this is now confirmed at crop resolution and it is stronger than
the detector's count. In `crop_V4.jpg`, **4 out of the 4 nearest students each have a phone** — one
resting a hand on it, one holding it in both hands over her answer sheet, one writing with the right
hand while reading the phone in his left, one with it beside his paper (and behind him, a student
leaning bodily across to read a neighbour's script). In `phone_V4_DSC_0085_7.jpg` the detector boxes
**3** while I can count **6–7** by eye in the same frame.

Two conclusions, both load-bearing:

1. ⚠️ **Pretrained COCO `cell phone` (id 67) is not a usable phone detector on this footage.**
   ~40–50% recall by hand count. Phones here are 30–60 px, dark-on-dark against black clothing and
   desks, and half-wrapped in a hand. Phase 3's object cue needs a phone-specific model
   (SCB-Dataset transfer or a small finetune on tier-2 crops), or must be reformulated as a
   hand-region attribute rather than an object detection.
2. 🔴 **Tier 1 is not "normal" footage, and this changes B2.** Phones are out in **10.5%–55% of
   sampled frames in every phase**, plus visible paper-passing, turning, leaning and head-down
   sleeping. The classical unsupervised-VAD assumption — train on normal, flag deviation — does not
   hold on V3/V4/V5 at contamination rates this high; the model would learn phone-in-hand as normal.
   ➜ B2 must either be a **contamination-robust** formulation (e.g. one-class with a trimmed
   quantile, or PU learning) or train on a **filtered** clean subset, with V4 excluded outright as
   the most contaminated phase. **This supersedes the plan's B2 framing and is now the top design
   question for Phase 4.** It is also good news for weak labelling: tier 1 contains abundant
   positives, not just background.

### 4. Viewpoint — reconfirmed by the overlays, at full resolution

Independently of §0.5d, `det_V4_DSC_0049_3.jpg` settles it beyond argument: tiered rows recede
*upward and away*, every desk sits between its student and the lens, and faces (not crowns) point at
the camera. `crop_V5.jpg` resolves a student's **eyes and gaze direction** at 287×305 px native
while she is turned sideways with a finger raised, mid-gesture at a neighbour. **Front-mounted
elevated oblique CCTV, confirmed. Head pose is comfortably viable; gaze is viable whenever the head
is up.**

➜ **Phase 1.1 is DONE for tier 1.** Remaining 1.1 work: the fisheye/undistortion pass on
`Dataset_labelled` scene 1.

---

## Next up
- ~~**Phase 1.1** YOLO11n + SAHI on tier-1~~ ✅ **done** — plain @1280 wins, SAHI dropped from the
  person path, box sizes and failure modes recorded above.
- **Phase 1.1 remainder:** fisheye + undistortion on `Dataset_labelled` scene 1.
- **Phase 2.2 must add drift compensation** before seat-anchoring — measured requirement, not a
  nice-to-have (§2 above: p95 42.8 px, max 138 px).
- **Decide B2's formulation** given measured contamination of tier 1 (§3.2). Blocks Phase 4.
- Then Phase 2 (tracking + seat-anchored Student_ID) — requirement #1.

## Open items
- ~~Add `"username"` to `kaggle.json`~~ ✅ done — real Kaggle username is **`astralks`**, not
  `ASTRALK` (the HF username). `kernels_list(mine=True)` confirmed it after a 409 on push.
- ~~Unknown source video per 224×224 crop~~ → **partly resolved**: the 83 real-hall crops come
  from the V3–V5 blue-desk hall and the 67 staged crops from V1 (visually confirmed,
  `14_examcheat_v1_actor_and_crops.jpg`). The *exact* source video per crop is still unknown, so
  the B1-crop / B2-normality overlap risk stands — mitigate by holding out whole V3/V4/V5
  **phases** for B2 rather than individual videos.
- ~~9 labelled clips cut from the V3–V5 pool~~ ✅ **refuted** — coincidental Nikon numbering
  across independent cameras, not shared content (§6b). No exclusion rule needed.
- ~~Is V4 a staged phone session?~~ ✅ **confirmed** (§3) — and the wider finding is that *no* phase
  is clean normal footage.
- 🔴 **No usable phone detector yet.** COCO id 67 gives ~40–50% recall here. Needs a phone-specific
  model before phone presence can be a feature.
- **A1 misses the fully-bent-over posture** (student doubled toward the floor). Known failure mode;
  Phase 2 tracking must bridge it.
- **1 corrupt file: `V5/DSC_0163.MOV`** — must be skipped by every loader.
- ExamCheat-MultiV promised CSV annotations **do not exist**; labels are filename-prefix only.
- ~~V3–V5 unlabelled → B2 unsupervised normality carries the open-set requirement~~ → still true,
  but now **also contaminated**; see §3.2. The open-set requirement stands, the "train on normal"
  recipe does not.
- `s` token meaning still unknown (12 clips, all V1-staged).
- **V3 is soft-focus as a phase** (sharpness median 32.6 vs V4 151.3 / V5 100.9). Fine for person
  detection, but do not use V3 to benchmark any small-object or fine-grained cue.
- Delete `BACK CAMERA.zip` after final sign-off (verification already passed).
- Hashemite dataset (MDPI Data 7(9):122, CC BY 4.0) repo URL still to retrieve.
- Licence confirmed by the API on download: **CC-BY-SA-4.0**.
- Partial local zip `raw/examcheat/…zip` (~4.7 GiB of 24.00) left on disk; the Kaggle-side
  workflow means it is no longer needed — delete on sign-off. Verifying in-cloud cost **~11 min
  of kernel time vs a 14.3 h local download**; keep working this way.



---

## §1.2 — B2 formulation decision (design, no new measurement)

Phase 1.1 left one blocking question: tier 1 is contaminated, so how does B2 learn "normal"?
The plan offered (a) contamination-robust one-class or (b) filtered clean subset with V4 excluded.
**Locked: (a). Train trimmed-robust on the whole pool. No phase excluded, no hard filter.**

**The frame rate was the wrong unit.** The alarming 25.0 / 55.0 / 10.5% figures are *per frame* —
they fire when *any* of ~11 students has a phone. B2's training unit is a per-`Student_ID` window,
and the same run measured **phones-per-person at 3.9% (V3) / 6.3% (V4) / 0.7% (V5)**. An order of
magnitude milder. Both numbers are correct; they answer different questions. "Is tier 1 normal
footage?" → no, 55% of V4 frames show cheating. "How dirty is B2's training set?" → ~4–6%.

**Why filtering loses.** Option (b) needs a per-window cleanliness screen, and the only screen
available is the phone detector measured at **~40–50% recall**. It would leave over half the
contaminated windows in, cover *none* of the turning / paper-passing / leaning / head-down
behaviours (unmeasured, uncounted), and hand back a subset that is dirty *and looks clean*. That is
strictly worse than a robust fit that assumes dirt. The crop evidence sharpens this: **4 of 4
nearest V4 students hold a phone** against 6.3% detected corpus-wide, so recall collapses with
distance and the true per-student rate is bounded below by ~6% and plausibly far higher in V4. We
cannot measure cleanliness well enough to filter on it — so don't filter, be robust, and sweep.

**Why not drop V4.** It is one of three camera placements and three cohorts. Dropping it costs a
third of the corpus, weakens the phase-held-out protocol that is the only real barrier between B1
and B2, and discards the richest source of positives for weak labelling.

**Implementation.** Trimmed-likelihood fit: train STG-NF on all windows, iteratively drop the
lowest-likelihood `q` fraction, refit. Sweep `q` ∈ {0.05, 0.10, 0.20, 0.30, 0.40} — measured lower
bound through pessimistic-V4 — and publish the sweep, not the winner.

🔴 **Honest guard, written down now so it cannot be quietly skipped later:** if held-out AUC is
not stable across that sweep, B2 has not earned the title of detector and gets demoted to a
novelty/diagnostic input to 4.4. Picking the best `q` post hoc would be fitting the test set.

**Consequence for 4.1** (the reason this had to be decided first): windows carry a `cleanliness`
score — phone-detection count inside that student's crop — as a **recorded covariate and ablation
axis only. Windows are never dropped at build time.** The exclusion threshold lives in 4.3 where
it can be swept, not baked into the dataset. `STREAM2_IMPLEMENTATION_PLAN.md` 4.1/4.3 updated.

---

## 2026-08-21 — Phase 2.1–2.2 run 1 on Kaggle CPU: the A/B is void, and the seat-pitch estimator was broken

`notebooks/kaggle/examcheat_track/runner.py`, kernel **`astralks/examcheat-track` v1**: detect →
ByteTrack → stabilise → seats → `Student_ID` → overlay, on **10 real tier-1 videos** (3 per phase
plus the drift case `DSC_0030`), **two passes each** (stabilised / not), `imgsz=1280 conf=0.25
stride=2 max_frames=600`, **1831.6 s = 30.5 min** of Kaggle CPU for 20 passes / 32,004 detections.
Report `reports/k_track/phase2_track.json`; overlays `reports/k_track/ovl_V3_DSC_0071*`,
`ovl_V3_DSC_0151*`. Detection latency reproduced Phase 1.1 exactly — **median 0.306 s/frame**
(per-pass medians 0.293–0.326 s), so nothing here is a speed finding.

**The kernel asked three questions and got one useful answer, one void answer, and a bug.**

### 1. 🔴 The stabilisation A/B verdict is VOID — it is one video, computed on broken seat maps

The kernel printed *"stabilisation INCREASES track_id_breaks+sid_collisions by **4.90** per video
(hurts)"*. That number is arithmetic on n=1:

| quantity | stab | nostab | delta |
|---|---|---|---|
| `track_id_breaks`, **all 10 videos** | 2.8 mean | 2.8 mean | **0.0 — identical on every video** |
| `sid_collisions`, **9 of 10 videos** | — | — | **0 on each** |
| `sid_collisions`, **`DSC_0059` alone** | **92** | **43** | **+49** |

49 ÷ 10 = **4.90 exactly**. **6 of the 10 videos are bit-identical on *every* `id_metrics` key**;
of the four that differ, only `DSC_0059` moves either key the verdict sums.

Two independent reasons that verdict settles nothing:

1. **Nine identical videos is the *expected* result, not a null.** Phase 1.1 measured first→last
   drift at **median 2.25 px with 50% of videos under 2 px**, and this run measures the seat pitch
   at **105–292 px** on the videos where the pitch estimate is trustworthy. **2 px cannot change a
   seat assignment at a 105 px pitch.** The A/B as sampled had no power to detect anything.
2. **Every seat map underneath it was wrong** (§2). Even `DSC_0030` — the 136 px mover, the one
   video where compensation must show up if it ever does — returned 2023 vs 2024 `student_id_switches`
   on a **49-seat** map for a video averaging 12.9 persons/frame. That is two wrong answers being
   compared, not a measurement of drift compensation.

Where stabilisation *did* move a number it moved **both ways** — `student_id_switches` 0 → 40 worse
on `DSC_0121`, 307 → 291 better on `DSC_0059` — which at this n is noise.

➜ **Honest status: the drift A/B measured nothing. Re-measured in run 2, pending.** Drift
compensation stays in the pipeline (it is ~1 ms on a 480×270 gray pair, and the p95 42.8 px / max
138.2 px tail is real), but it is **not yet shown to buy anything**. The `Next up` bullet above
("Phase 2.2 must add drift compensation — measured requirement, not a nice-to-have") is
**superseded**: the requirement is unproven either way. Do not cite this run as evidence for or
against it.

### 2. 🔴 The real result: the seat-pitch estimator collapses under track fragmentation

`_pitch()` measured the **median nearest-neighbour distance over per-track anchors**. When one seat
spawns several ByteTrack fragments, most nearest-neighbour pairs are **two fragments of the same
seat**, so the median measures fragment scatter rather than seat spacing. And because
`merge_px = merge_frac × pitch`, an under-estimated pitch merges *less*, which leaves *more*
fragments alive — **the error feeds itself.**

| phase | video | frames read | track ids | seats built | **pitch px** | persons/frame | **seats ÷ persons/frame** |
|---|---|---|---|---|---|---|---|
| V3 | DSC_0071 | 302 | 9 | 8 | **263.3** | 8.04 | **1.00** |
| V3 | DSC_0151 | 30 | 9 | 9 | **292.3** | 8.60 | **1.05** |
| V3 | DSC_0231 | 252 | 10 | 9 | **233.0** | 8.85 | **1.02** |
| V4 | DSC_0049 | 377 | 14 | 12 | **105.8** | 11.49 | **1.04** |
| V4 | DSC_0085 | 315 | 12 | 10 | **105.5** | 9.40 | **1.06** |
| V4 | DSC_0121 | 320 | 11 | 10 | **131.6** | 9.42 | **1.06** |
| V5 | DSC_0059 | 374 | **31** | **25** | **28.3** ⚠️ | 15.66 | **1.60** ⚠️ |
| V5 | DSC_0118 | 365 | **26** | **21** | **47.1** ⚠️ | 13.68 | **1.53** ⚠️ |
| V5 | DSC_0177 | 5 | 18 | 16 | 69.3 | 17.20 | 0.93 |
| V5 | **DSC_0030** | 453 | **57** | **49** 🔴 | **37.6** 🔴 | 12.91 | **3.80** 🔴 |

- **corr(`seat_pitch_px`, `n_track_ids`) = −0.670** over the 10 videos. Pitch should be a property
  of the camera placement; it is instead a function of how badly the tracker fragmented.
- **A 28–38 px pitch is physically impossible** on footage whose students are measured >100 px wide
  (Phase 1.1: V5 boxes ~190×175, smallest 5% ~96 px tall).
- `DSC_0030`: **49 seats and 57 track ids for ~13 students.** Its corroborating fingerprint is in
  the same metrics — `occupancy_frac_median` **0.10** and `max_gap_frames` **452 of 453** — i.e.
  most "seats" are occupied a tenth of the time, which is what a phantom seat looks like.
- **V3 and V4 are fine** (ratios 1.00–1.06). The collapse is confined to V5, the crowded /
  smallest-students phase that Phase 1.1 already flagged as the stress case.
- **The visible symptom that started the hunt:** `merge_frac_selected` came back **`None` for 6 of
  10 videos** — no swept value was collision-free.

### 3. The fix — use the one piece of ground truth unlabelled footage contains

**Two tracks detected in the SAME frame are necessarily two different people.** `pipeline/seats.py`
now builds on that and nothing else:

- **(a)** seat pitch is measured **only between tracks that share a frame**, so fragments of one
  seat can never enter the estimate;
- **(b)** every such co-occurring pair gets a **cannot-link veto** — a large sentinel distance
  (`_BIG = 1e9`, not `inf`: average linkage averages merged rows and `inf−inf` is `nan`) inserted
  before average-linkage agglomeration, so **no distance threshold can ever fuse two people.**

Verified on a hardened synthetic self-test (`python pipeline/seats.py`: 12 seats, row/col pitch
140/200 px, an 80 px re-acquisition displacement, a 15-frame dropout, a 15-frame lean to a
neighbour) at 1, 2 and 4 tracks per seat — **4 being the fragmentation rate measured on `DSC_0030`**:

| tracks/seat | **co-occurrence pitch (new)** | naive-NN pitch (old) | truth |
|---|---|---|---|
| 1 | **135.7 px** | 135.7 px | 140 |
| 2 | **135.8 px** | **16.4 px** | 140 |
| 4 | **134.4 px** | **15.6 px** | 140 |

**The old estimator collapses 8.7× the moment tracks fragment; the new one is flat.** Also
measured across the whole sweep: `sid_collisions` is **0 at every `merge_frac` from 0.2 to 1.5 in
all three regimes** (the old code collapsed whole rows at `merge_frac ≥ 1.1`), `n_seats` converges
to **exactly the true 12**, and `seats/peak` converges to **1.00 and never drops below the physical
bound**. At 4 tracks/seat, `merge_frac` 0.9: seat-centre error vs ground truth **max 58.4 px / mean
14.9 px**, **264 cannot-link pairs** enforced, `Student_ID`s contiguous 0..n−1.

### 4. New permanent audit metric — `seats_per_peak`

`id_metrics` now returns **`peak_concurrent`, `seats_over_peak`, `seats_per_peak`**. A classroom
cannot have more occupied seats than the most people ever visible at once, so this is a
**label-free absolute upper bound on over-splitting** — and it is what exposed the bug
(**3.80 on `DSC_0030` vs 1.00–1.06 on every V3/V4 video**). ➜ **Report it for every video from now
on.** Run 1's JSON predates it; the ratios in §2 were reconstructed from `n_dets / n_frames`.

### 5. `merge_frac` selection rule changed — and run 1 ignored its own sweep

Run 1's rule was *"largest collision-free `merge_frac`"*. With cannot-link constraints, collisions
**no longer vary with `merge_frac` at all**, so that rule can no longer select anything. New rule:
**the smallest `merge_frac` that already reaches the sweep's minimum `n_seats`** — the elbow of the
plateau. On the synthetic case that lands on **0.2 / 0.75 / 0.9** for 1 / 2 / 4 tracks per seat and
gives **exactly 12 seats each time**. Taking the *smallest sufficient* value rather than the largest
bounds the one risk cannot-link does not cover: **two fragments of different seats whose lifetimes
never overlap.** Collisions are retained as a **hard veto**, so a leak would still be caught.

⚠️ **Separately, run 1's sweep informed nothing downstream** — it swept `merge_frac`, then built the
reported seats, metrics and overlays from a hardcoded **0.5** regardless. Proof from the JSON:
`DSC_0231` selected 0.4 (→ 10 seats, 0 collisions) but **reported 9 seats / 58 collisions**;
`DSC_0085` selected 0.4 (→ 11 seats, 0 collisions) but **reported 10 seats / 18 collisions**. Fixed
— seats are now built at the selected value. The sweep also now runs to **1.1** (was capped at 0.9),
which is only safe *because* cannot-link stops a large `merge_px` fusing neighbours.

### 6. Visual evidence held up — `reports/k_track/ovl_V3_DSC_0071_00398.jpg`

**8 students, each with exactly one `Student_ID`**, correct row-major reading order (back row
`s0..s4` left→right, front row `s5..s7`), front-mounted elevated oblique view with **the desk edge
between every student and the lens**. Visible phones in hand on **s5, s4 and s1**, plus one lying on
the front desk — an **independent visual reconfirmation of the tier-1 contamination** already
quantified in Phase 1.1 §3, on a video nobody picked for phones.

⚠️ **The gap in run 1's evidence:** overlays were produced only for the two *clean* V3 videos and
**none for `DSC_0030`, the video that actually failed.** Run 2 reorders the picks so the drift case
is overlaid first — the failing case must always be the one you can look at.

### Status and open questions

🔴 **Run 2 of `astralks/examcheat-track` is in flight with all of the above.** Every run-1 number
in `STREAM2_IMPLEMENTATION_PLAN.md` §2.2 is **superseded pending it** — including the A/B verdict,
every `seat_pitch_px`, every `n_seats`, and every selected `merge_frac`.

- ⚠️ **Two videos read far fewer frames than requested:** `DSC_0151` **30 frames** and `DSC_0177`
  **5 frames**, against 252–453 for the other eight (`max_frames=600`, `stride=2`). At stride 2 that
  is 1.0 s and 0.17 s of source. V3's measured minimum duration is 1.0 s so `DSC_0151` may simply be
  the shortest V3 file, but **V5's measured minimum is 3.6 s**, so `DSC_0177` reading 0.17 s does not
  match its own phase. **Open question — check the reader against the verified per-file durations
  before trusting any short-video metric.** `DSC_0177`'s `seats/persons-per-frame` of 0.93 is
  computed on 5 frames and means nothing.
- The four videos where the seat map is *not* trustworthy are all V5. **Nothing in this run says
  the seat anchor works on the crowded phase yet** — run 2 has to show it.
- 🔴 `DSC_0030` remains the acceptance case for 2.2: 57 tracks, `switch_rate` 0.346,
  `occupancy_frac_median` 0.10 in run 1. If run 2 does not bring `seats_per_peak` near 1 on this
  video, seat anchoring is not done.

---

## 2026-08-21 — Phase 2.2 moves to Modal: GPU vs CPU probed, and my "~15×" claim is **RETRACTED**

`pipeline_app.py::probe` runs the *same* pipeline twice over one video (`V4/DSC_0054.MOV`,
**120 frames**) on a **Tesla T4 (sm_75), torch 2.13.0+cu130** — once on the GPU, once with CUDA off:

| pass | s/frame | dets | track ids |
|---|---|---|---|
| **GPU (T4)** | **0.1936** | 1449 | 13 |
| **CPU** | **0.2497** | 1449 | 13 |
| speedup | **1.29×** | byte-identical | byte-identical |

🔴 **Retraction.** I claimed the Kaggle CUDA workaround (`CUDA_VISIBLE_DEVICES=""`, Phase 1.1) was
costing us **~15×**. **That claim was mine, and it was wrong** — the measured cost of running this
pipeline without a GPU is **1.29×**, not 15×. Retracted; do not cite it anywhere.

**Why 1.29× and not 15×:** per-frame cost is dominated by **video decode + `phaseCorrelate`
stabilisation + Python overhead**, not by YOLO11n inference, so putting the same serial job on a GPU
cannot buy much. ➜ **Modal's value at this stage is PARALLEL FAN-OUT, not per-video speed.**
`max_containers` raised **20 → 50** for exactly that reason: the win is 50 videos at once, not one
video faster. The byte-identical **1449 dets / 13 track ids** on both passes is the other useful
result — the pipeline is device-independent, so a CPU-only fallback changes no reported number.

---

## 2026-08-21 — Phase 2.2 Modal smoke runs 1 & 2: 🔴 `seats_per_peak ≈ 1` is **NOT met on V5**

Nine videos, **phase-interleaved V3/V4/V5** (so a phase-wide failure cannot hide behind an ordering),
`STRIDE=2`, `MAX_FRAMES=900`. Two runs over the identical nine, differing **only** in the
`MERGE_FRACS` sweep ceiling.

### 1. Run 1 — sweep max `1.1`: every video completes, and the sweep clips
**9/9 ok, 0 errored, 0 raised.** s/frame **median 0.088**. `seats_per_peak` **median 1.17, max 1.95**.

| phase / video | seats | peak | **seats/peak** | selected `mf` |
|---|---|---|---|---|
| V3 / DSC_0034 | 9 | 9 | **1.000** | 0.4 |
| V3 / DSC_0033 | 11 | 10 | **1.100** | 0.4 |
| V4 / DSC_0033 | 11 | 11 | **1.000** | 0.4 |
| V3 / DSC_0032 | 10 | 10 | **1.000** | 0.4 |
| V5 / DSC_0032 | 20 | 17 | **1.176** | 0.4 |
| V4 / DSC_0032 | 16 | 13 | **1.231** | **1.1** ⚠️ |
| V4 / DSC_0034 | 14 | 12 | **1.167** | 0.4 |
| V5 / DSC_0030 | 29 | 18 | **1.611** 🔴 | **1.1** ⚠️ |
| V5 / DSC_0031 | 37 | 19 | **1.947** 🔴 | **1.1** ⚠️ |

🔴 **Key finding: the three worst videos all selected `mf = 1.1`, the TOP of the sweep.** A
plateau-elbow rule that returns the sweep boundary **has not found an elbow** — it has run out of
sweep. The selection rule cannot be trusted on any video where it lands on the ceiling.

**`DSC_0030` improved but did not pass.** The fragmentation-immune (co-occurrence) pitch estimator
took it from the Kaggle run-1 value of **`seats_per_peak` 3.80 → 1.611**. That is the fix working, and
it is **still nowhere near the ~1.0 acceptance target.**

### 2. Run 2 — sweep extended to max `2.0`: better, still clipped
**9/9 ok.** s/frame **median 0.075**. `seats_per_peak` **median 1.12, max 1.53**.

| phase / video | run 1 | **run 2** | selected `mf` |
|---|---|---|---|
| V5 / DSC_0031 | 1.947 | **1.526** | **2.0** ⚠️ |
| V5 / DSC_0030 | 1.611 | **1.222** | **2.0** ⚠️ |
| V5 / DSC_0032 | 1.176 | **1.118** | **2.0** ⚠️ |
| V3 / DSC_0033 | 1.100 | **1.000** | **2.0** ⚠️ |
| V4 / DSC_0032 | 1.231 | **1.231 (unchanged)** | 1.1 |

**4 of 9 videos are still clipped at the sweep maximum.** Raising the ceiling moved every clipped
video's score, which is the signature of a boundary solution, not a converged one — the sweep is
still the binding constraint rather than the data.

🔴 **VERDICT: task 2.2's acceptance criterion (`seats_per_peak` ≈ 1.0) is NOT met on V5.** Best V5
value is **1.118** and the worst is **1.526** — i.e. the seat map still invents roughly **1.1–1.5
seats per real student** on the crowded phase. Seat anchoring is **not done**. V3 and V4 are at or
near 1.0 (except `V4/DSC_0032` at 1.231, which is also the one video the extended sweep did not
move). Do not describe 2.2 as passing.

---

## 2026-08-21 — Phase 4.3 pre-work: B2 normality self-test — 🔴 **B2 is DEMOTED to a diagnostic signal**

`models/b2_normality.py` self-test: synthetic, **600 train / 400 test windows**, **30-dim** descriptor,
**train contamination 22.5%**, **chance AP 0.247**.

### 1. Trimming works — it beats the naive fit on every metric
| fit | AP | AUC | mean rel. error vs clean-subset mean |
|---|---|---|---|
| naive `q = 0` | 0.558 | 0.751 | **0.6906** |
| **trimmed `q = 0.30`** | **0.808** | **0.873** | **0.1797** |

The parameter-recovery column is the load-bearing one: trimming cuts the error against the
clean-subset mean by **3.8×** (0.6906 → 0.1797). The contamination-robust formulation locked in §1.2
does what it was chosen to do.

### 2. But the `q` sweep is not stable — and the pre-committed rule fires
| `q` | 0.05 | 0.10 | 0.20 | 0.30 | 0.40 |
|---|---|---|---|---|---|
| **AUC** | 0.782 | 0.819 | 0.846 | 0.873 | **0.892** |

**Spread = 0.110 > the 0.10 stability threshold.** §1.2's honest guard — *"if held-out AUC is not
stable across that sweep, B2 has not earned the title of detector and gets demoted to a
novelty/diagnostic input to 4.4"* — was written down precisely so it could not be skipped here.
➜ **B2 is DEMOTED. It is a diagnostic / novelty signal into 4.4, NOT a detector.**

**Honest qualifier, stated in both directions:**
- The sweep is **monotone increasing in `q`** with no interior optimum. That is exactly what
  **under-trimming a 22.5%-contaminated training set** looks like — it is *not* the signature of an
  arbitrary knob whose setting cannot be justified. So the demotion is plausibly reversible.
- **The threshold was NOT relaxed to obtain a nicer verdict.** 0.110 > 0.10 was called as a failure
  at the number, and it gets **re-measured on real windows** (real contamination ~3.9/6.3/0.7%
  phones-per-person, not 22.5%) before B2 is reinstated as anything. Until that measurement exists,
  the demotion holds.

### 3. Personalisation **costs** accuracy at small n — this constrains 4.4
| model | AUC |
|---|---|
| global | **0.873** |
| per-student | **0.848** |

At **50 windows/group** with **12/12 groups qualifying**, per-student normality is **worse** than one
global model. ➜ 4.4 must not assume per-student baselines are free upside; at this window count they
are a measured regression.

### 4. Controls — both required, both passed
- **Negative control:** AUC **0.480** against random labels on anomaly-free data (must be ≈0.5). ✅
  Without this, a good AP proves nothing about the scorer.
- **Mask ablation:** blanking **20 of 50** cells moved the mean score **39.64 → 84.99**. ✅ The
  descriptor reacts to the thing it is supposed to react to.

### 5. The self-test caught a real bug in the M-step — the test was right and the model was wrong
The first run **failed** with *"trimmed objective increased by 1.52e-04"*. A concentration step must
never increase the objective, so either the test or the model was broken. **It was the model:** the
M-step used `np.cov(..., rowvar=False)`, whose default **`ddof = 1` is not the Gaussian MLE**. Fixed
to **`ddof = 0`**.

| check, after the fix | value |
|---|---|
| M-step violation at `shrink = 0` | **exactly +0.00e+00** |
| regularisation cost at production `shrink = 0.10` | ~**1e-15** of the total objective decrease |
| C-step violations | ≤ **3.64e-12** (float noise) |
| bookkeeping identity, all **10** configurations | **exactly 0.00e+00** |

➜ Worth recording because the instinct on a `1.52e-04` violation is to widen the tolerance. Widening
it would have shipped a covariance estimator that is not the MLE the trimmed-likelihood proof assumes.

---

## 2026-08-21 — Two pipeline bugs fixed, and two self-tests that **could not fail**

### 1. 🔴 The corrupt-file gate was keyed on the bare filename — and was discarding a HEALTHY video
`pipeline/track.py`'s `CORRUPT` set matched on **bare filename**, so `DSC_0163.MOV` was skipped in
*every* phase. Measured, not assumed:

| file | decode | fps | size | verdict |
|---|---|---|---|---|
| **V3/DSC_0163.MOV** | **342 / 342 frames** | 59.9401 | 26.3 MB | ✅ **healthy — was being thrown away** |
| V5/DSC_0163.MOV | `isOpened()` False, **0 frames** | 0 | 42.5 MB | 🔴 genuinely dead |

Fixed with a **phase-keyed** set plus an `is_corrupt()` matcher that tolerates **both** the nested
Kaggle mount and the flat Modal volume — the two path layouts are why a naive fix would have failed
on one of them. Verified **6/6 cases**: V5 flat **True** · V3 flat **False** · V5 nested **True** ·
V3 nested **False** · both `DSC_0032` copies **False**. **Propagated to both Kaggle runners and the
Modal app.**

**Separate fact, deliberately kept separate:** the **83 V5 files measured to truncate early (47.2% of
V5) are NOT in `CORRUPT`, and must not be.** The frame loop stops cleanly at the first failed
`retrieve()` and yields the frames they really have. A short read is a short video, not a dead file —
conflating the two would delete nearly half of V5.

### 2. 🔴 Two self-tests were unfalsifiable: **both B1 and B2 synthetic tasks scored AP 1.000**
A metric pinned at its ceiling **cannot detect the regression the test exists to detect**. Both were
passing for free.

**B1 was fixed by arithmetic, not by taste.** `dx` noise is **sd 0.06**, so a burst of length `L` is
detected against a floor of **0.06/√L**:

| setting | signal-to-floor | verdict |
|---|---|---|
| original `amp 0.55`, `L = 15` | **35 σ** | saturates — AP 1.000 is guaranteed |
| `amp 0.10`, `L = 15` | **6.5 σ** | *still* saturates |
| **final `amp ~ U(0.04, 0.12)`, `L = 10`** | **2.1 – 6.3 σ** | detectable, not free |

➜ Note the middle row: the obvious "just shrink the amplitude" fix would **not** have been enough. The
difficulty had to be computed from the noise floor.

✅ **A hard upper-bound assert was added — `test AP < 0.999`** — so **re-saturation now FAILS the
test instead of passing it.** Without that assert, any future change that accidentally makes the
synthetic task trivial again would look like a green run.

---

## 2026-08-21 — Backlog: measured facts from earlier sessions that were never logged here

Recorded now so nothing survives only in a transcript.

- ✅ **Duration audit corrected — the earlier double-count was the nested Kaggle mount.** The inflated
  figures came from the same `…/<owner>/<slug>/V3/V3/…` layout that broke `phase_of()` in §0.5b.
  **Measured path multiplicity is exactly 1 per phase, not 2.**
- ⚠️ **V5 truncation: 83 of 176 V5 files (47.2%) truncate early.** Not corruption — see the corrupt-gate
  entry above. Any V5 coverage figure must come from frames actually read, not from nominal duration.
- 🔴 **Kaggle GPU roulette, recorded as its own fact** (§1.1 buried it in a preamble). Kaggle allocates
  a **P100 (sm_60) or a T4 (sm_75) nondeterministically**, while its preinstalled torch is built
  **sm_70+**. On a P100, `torch.cuda.is_available()` returns **True** and then **every launch dies with
  `cudaErrorNoKernelImageForDevice`**. **Two runs were lost this way.** ➜ **Every Kaggle runner now
  hard-disables CUDA.** (And per the Modal probe above, that costs 1.29×, not 15×.)
- 🔴 **Head pose was measured UNRELIABLE on this footage.** Recording the verdict; the supporting
  numbers were not carried into this log, so **do not quote a figure for it** until they are.
- 🔴 **OPEN — `reports\k_headpose\yolo11n.pt` is 0 bytes.** Cause: `headpose.py:108` has **no existence
  check**. Not yet fixed.
- 🔴 **OPEN — `phase3_pose.json` reports `n_frames` 80 when 90 actually ran.** `pose.py:293` dedupes by
  `(file, frac)` **without phase**, so identically-named files in different phases collapse into one
  another. Same root cause as the corrupt-gate bug: a key that omits the phase. Not yet fixed.

---

# 2026-08-22 — Phases 2.3, 3.5, 4.2-real, 6.1, 6.4 landed; the live seat map was broken and is now fixed

Everything below is measured. Where a number could not be measured it is marked as such.

## 0. The single most important defect found this session — and it was only visible LIVE

Phase 2.2 was accepted offline, where `build_seats` sees every track in the video. The live
orchestrator cannot: it builds the seat map once at the end of warm-up, from a **prefix** of the
session. Nobody had compared the two maps. They are not the same map.

Three real corpus videos, same detector, same `merge_frac`, same frames (`n_dets` identical to the
detection: 6978 / 8113 / 12799), Modal T4, `reseat_s=120` so the periodic reseat never fired:

| video | offline seats | LIVE seats (prefix) | offline `sid_collisions` | LIVE collision frames |
|---|---|---|---|---|
| V4/DSC_0040 (warm 5 s of 19.65 s) | 14 | **12** | 0 | **96 (16.3%)** |
| V5/DSC_0136 (warm 5 s of 21.39 s) | 19 | 19 | 0 | **115 (17.9%)** |
| V5/DSC_0031 (warm 10 s of 30.0 s) | 26 | **22** | 0 | **464 (51.6%)** |

A `sid_collision` is two detections in ONE frame carrying one `Student_ID` — a **cannot-link
violation**, i.e. two different people merged into one identity. The offline pipeline had zero by
construction. The live pipeline had them in 16–52% of frames. Mechanism: a seat whose occupant first
appears **after** warm-up has no cluster, so their detections snap onto an already-occupied
neighbour.

🔴 **`switch_rate` would have hidden this.** It FELL when the map got worse — V5/DSC_0031 live 0.126
vs offline 0.376 — because fewer seats means fewer labels to switch between. Any acceptance based on
`switch_rate` alone would have scored the broken live map as the *better* one.

### The fix, and its measured effect

`pipeline/orchestrator.py`: a **cannot-link-triggered reseat**. The violation is its own trigger — two
people in one frame proves the map is under-covered — debounced by `reseat_min_s=5.0`, and on reseat
the **whole buffer is re-assigned** under the new map (without that, `build_windows` gets new seats
while buffered detections keep sids from an older map, and overlapping windows `hop_s < win_s`
make that unavoidable by ordering alone). Re-runs, same three videos, same everything else:

| video | seats before → after | final `sid_collisions` | reduction | reseats fired |
|---|---|---|---|---|
| V4/DSC_0040 | 12 → **14** (= offline) | 96 → **0** | −100% | 1 (`collisions` @15.5 s, 12→14) |
| V5/DSC_0136 | 19 → 19 | 115 → **2 (0.31%)** | −98.3% | 3 (all 19→19) |
| V5/DSC_0031 | 22 → **26** (= offline) | 464 → **37 (4.1%)** | −92.0% | 4 (22→22→26→26) |

✅ **The live seat map now converges to the offline map on all three: 14/19/26 vs offline 14/19/26,**
and live `switch_rate` converges too (0.0100 vs 0.0115 · 0.0456 vs 0.0513 · 0.3629 vs 0.3762).
Residual collisions total **39 vs 675, a 94.2% reduction.**

⚠️ Honest limits: (a) V5/DSC_0031 still shows 291 in-flight collision frames (32.3%) — the transient
between a person appearing and the next allowed reseat, which `reseat_min_s` bounds at 5 s by design;
(b) `observed_frac` FELL (0.905→0.847, 0.717→0.668) — more seats means more roster rows and more
`mask==0` cells, which is arithmetic, not degradation; (c) every reseat is an **identity
discontinuity** and is now reported as one: `n_sid_changed` (a detection that was student 3 is now
student 7 — any alert already filed against 3 is misattributed) is reported separately from
`n_sid_backfilled` (a warm-up detection that had no identity and now has one; harmless, nothing was
emitted for it). V5/DSC_0031's second reseat changed **6252** buffered sids. A live deployment must
surface that to the operator.

## 1. Phase 3.5 — the thin vertical slice works end to end

`pipeline/demo.py` (~250 lines) drives the real `Orchestrator` and paints from inside its frame loop,
so the mp4 shows what a live operator would see, startup transient included. An offline
re-render would have been a different system: no warm-up, no cadence, no transient.

**Self-test, synthetic clip + injected detector (all 5 checks pass):**
- csv rows **600 = 12 windows × T=50**, observed 570 (0.950), 6 sids, `t_s` span [4.0, 18.8]
- **30/600 unobserved rows written with `observed=0` and 0 non-zero features among them** — the
  injected 3 s dropout survives as absence. A CSV that dropped these would delete the signal: a
  student bent fully double is invisible to the detector, and that IS the cheating posture.
- **CSV re-read vs the tensor the scorer was actually handed: 570 rows vs 570, observed-feature sum
  1663.7500 vs 1663.7502.** "The CSV is the model input" is now a checkable claim, not a docstring.
- **first frame with a `Student_ID` 120 (warm-up 4.0 s) vs first frame with a score 420
  (`first_score_s` 14.0 s)** — the transient is real and visible.
- categories `{'unscored': 12}` — no fabricated scores.

**Real footage, local CPU, V4/DSC_0098.MOV** (8.44 s, 254 frames): seats **10 — exactly the corpus
sweep's 10** — peak 10, `s/pk` 1.0, csv 450 rows / 30 windows / 10 sids, observed 0.969, first sid
f120, first score f300, overlay 16.1 MB + 6 stills.

**Real footage, Modal T4, three videos** (artifacts in `reports/demo35_modal/`): 38.1 / 44.7 /
137.6 MB overlays, 6/6/8 stills, feature CSVs 1110 / 1840 / 2200 rows.

### 🔴 The plan's demo geometry is arithmetically impossible on this corpus
`first_score_s = warmup_s + win_s`, so the plan's 20 s warm-up + 10 s window needs a **30 s** clip.
Measured over the 521 ok corpus videos: duration median **7.21 s**, p25 5.27, p75 10.41, max
**30.03 s**, **2 videos ≥ 20 s, 0 videos ≥ 35 s**. So plan geometry is unreachable on **519/521**
videos. Only the warm-up was scaled down (5/5/10 s), and every demo records the constraint in its
`note`. This is not a tuning preference.

### 🔴 The 10 s latency ceiling is hardware-dependent, and the local box FAILS it
| host | frame p50 | detect p50 | worst alert delay | ceiling 10 s |
|---|---|---|---|---|
| Modal T4 | **0.049–0.057 s** | 0.025 s | 3.1–5.1 s | ✅ met |
| this local CPU (loaded) | **3.709 s** | **3.627 s** | **12.591 s** | 🔴 **FAILED**, dominant term "compute" |

The 2–3 s target remains unreachable on either: it is bounded by `hop_s`, not by hardware.

## 2. Phase 4.2 on REAL data — B1's honest capability is marginal and NOT significant

`reports/b1_tier2.json`, 83 real tier-2 bags / 139 windows / 28 positive bags, 5 appearance-grouped
folds, 765.6 s:

| metric | value |
|---|---|
| pooled out-of-fold **AP** | **0.4735** |
| bootstrap 95% CI (2000) | **0.308 – 0.652** ← **includes chance** |
| chance (positive fraction) | 0.3373 |
| pooled OOF AUC | 0.6552 |
| **permutation-null p** | **0.0515** ← **not significant at 0.05** |
| train − test AP gap | 0.174 |
| negative control (labels shuffled) | AP **0.349** vs chance 0.337 ✅ collapses correctly |

➜ **The honest statement is: B1 shows a weak signal on real footage that does not reach
significance.** Every downstream demo must be labelled that way. The harness is sound (the shuffle
control lands on chance), so this is a statement about the data and the model, not about the code.

Ablations: `dominant` (highest-coverage window per bag only) **AP 0.564** beats using all windows
(0.473); `cov>=0.3` collapses to **0.344 ≈ chance**; capacity 8 ch ≈ 24 ch (0.481 vs 0.473), so
there is **no capacity headroom to buy** — the ceiling is the data.

## 3. Phase 2.2's residual over-split — the plan's own test was circular

`reports/oversplit_diagnosis.json` / `.py`. 71/521 videos (13.6%) selected `merge_frac` at the sweep
maximum 4.0. The plan asked "does `n_seats` stop falling between 2.0 and 4.0?" — but the elbow rule
selects the boundary **if and only if** `n_seats(3.0) > n_seats(4.0)`, so the answer is fixed by the
definition of the set. Measured: **71/71 clipped drop at 3.0→4.0; 0/450 non-clipped do.** Direction
carries zero information; only magnitude does.

- median drop `n_seats(3.0) − n_seats(4.0)` = **1 seat**; `n_seats(2.0) − n_seats(4.0)` median 1, max 4
- **26 of 71 clipped videos land exactly on the physical floor** `n_seats == peak_concurrent`
- **only 6/71 clipped (and 10/521 = 1.9% of the corpus) exceed the plan's `s/pk > 1.2` threshold** —
  so the real over-split rate is **1.9%, not 13.6%**
- for those 6, doubling the radius 2.0→4.0 closed only 0.17–0.33 of the excess; extrapolating needs
  `merge_frac` **16–128**. ➜ **Radius is asymptotically hopeless there; extending the sweep is not
  the fix.**
- duplicate-detection hypothesis **not supported**: raw AUCs (`n_track_ids/peak` 0.756,
  `switch_rate` 0.716, `dets_per_frame` 0.715) are matched by bare `peak_concurrent` (0.721), and
  once stratified by track count both duplicate signatures go null (p 0.32–0.78).

### 🔴 Two metric defects this exposed, which change how earlier numbers read
1. **`peak_concurrent` is a DETECTION count, not a people count.** `pipeline/seats.py:id_metrics`
   builds `per_frame` as a list of sids, so duplicate boxes **inflate** it. Therefore `seats_per_peak`
   is biased **DOWN** by duplicates: a room where every student got two boxes would read `s/pk` 1.0
   and look perfect. The reassuring "26/71 at the floor" is partly protected by that same inflation.
   ➜ **`seats_per_peak` is a weaker audit than §2.2 claimed.** It is still an upper bound only if the
   detector never double-boxes, which is unverified.
2. **The `sid_collisions == 0` hard veto never fired once — 0 of 5731 sweep rows.** Offline it is
   decorative, and for a precise reason: `build_seats` sees the whole video, so every seat exists and
   no collision is possible. **Live it fires constantly (§0).** The veto was not useless; it was
   testing a condition only the live path can violate.

## 4. Phase 2.3, 6.1, 6.4 — landed with measured evidence

**2.3 `pipeline/crops.py`** (378 lines, target was ~245 — over, and reported rather than hidden).
Coordinate correctness is the point and it is pixel-level, not shape-level: **`xyxy_raw` vs
`ref + off` agree to 0 px while synthetic drift ramps 0 → 110 px**. Crop purity degrades
**monotonically 0.632 → 0.257** as the offset is progressively withheld (0 → 110 px miss), and the
self-test's guards were verified to fire in **both** directions (a stronger signal trips the 0.9
ceiling, a weaker one trips the 0.5 floor) — so it cannot silently saturate. One decode pass proven
by monkey-patching `cv2.VideoCapture`: **opens = 1** for a 37-crop run. `head_px = 44.0 =
min(0.42·160, 0.55·80)`, output exactly 224×224. Edge student `clip_frac` 0.308–0.471 with zero-fill
at the occupied position so a truncated student stays geometrically registered.

⚠️ **Never run on a real tier-1 .MOV** (24 GiB download is forbidden), so **44.4 ms/frame is a
640×360 synthetic figure and will not transfer.** The one-decode-pass property is structural and will.

🔴 **Finding that contradicts a plan assumption:** `pose.py` records cropping measured *worse* for
pose than whole-frame inference (V5 wrist conf **0.813** per-crop@320 vs **0.900** whole-frame@1280,
2.6× slower). ➜ 3.3 should consume whole frames + boxes, not crops.

**6.1 `pipeline/ingest.py`** (246 lines). `POS_MSEC` vs `i/fps` worst deviation **0.161 ms** over 11
clips at 7 distinct fps. 🔴 **The "fps lies in this corpus" prior was NOT reproducible locally:
declared vs PTS fps disagree on 0/25 files.** Truncation surfaces as `grab()` returning False, not a
failed `retrieve()` — so the retrieve-branch guard is documented as **unexercised**.
`V5/DSC_0177.MOV` declares 231 frames and yields **10 (4.3%)**. Cost **0.0394 s per yielded frame**
at stride 2 on 1080p; `grab()` alone is 14.6 ms and `retrieve()` adds ~9.8 ms, so **skipping
retrieve saves ~40%, not ~100%** — the earlier intuition was wrong. 10/10 mutation tests behaved.

**6.4 `pipeline/overlay.py`** (344 lines, target ~245 — over, reported). **Drawing 19 students costs
3.49–3.70 ms**; the rest is the frame copy, and a fresh 1080p buffer costs 3.3–4.3 ms more to
allocate than to `copyto` into a recycled one — hence the `out=` parameter. Four sample PNGs in
`reports/overlay/`, three of them on a **real** 1920×1080 classroom frame with **real** `yolo11n.pt`
detections (n=13); every image burns its provenance into a footer, including `SCORES SYNTHETIC`.

🔴 **Pre-existing bug fixed:** the header was drawn last over labels placed with no knowledge of it,
so a top-row student's ID landed in bounds and was then painted over — legal, and unreadable. Found
by looking at the image, not by reasoning.

⚠️ `notebooks/kaggle/examcheat_track/track_kernel.py:~370-500` carries an **inlined snapshot** of the
pre-6.4 overlay. It still runs but is now out of sync and lacks all four new kwargs.

## 5. The two OPEN Phase-3 bugs are now CLOSED

- ✅ **`headpose.py` weights guard.** The recorded artefact claim was **stale** (`reports\k_headpose\
  yolo11n.pt` is now 5,613,764 B) but **the code defect was real**: `load_yolo()` called `YOLO(c)`
  inside a bare `except Exception` and printed `loaded weights: {c}` naming a file it may never have
  opened. `pose.py:117-131` already carried the sibling fix; headpose.py never got it. Fixed at
  `headpose.py:49/107/132/140` — raises `FileNotFoundError`/`OSError`, deliberately **outside** the
  `try` so the existing catch-all cannot swallow the guard. Verified against a stub reproducing the
  real `YOLO`'s measured behaviour (a missing path is not an error; it resolves the basename in cwd;
  a 0-byte `.pt` constructs fine): 0 B raises, 4,999,999 B raises, missing raises, real 5,613,764 B
  returns a model.
- ✅ **`pose.py` phase-blind dedupe.** Real: `pose.py:293` keyed `(file, frac)`. Re-evaluating the old
  key over the shipped artefact's 1007 person rows **reproduces the reported 80 exactly**, while the
  phase-keyed version gives **90**. The 10 lost frames are fully accounted for: `DSC_0032.MOV`
  (V3+V4) and `DSC_0117.MOV` (V4+V5), 5 `FRACS` each. Fixed to `(phase, file, frac)` at `pose.py:299`.
  **The head-pose metrics themselves stay retracted** — only the bug status changed.

### 🔴 NEW OPEN — the phase-keyed CORRUPT fix was NOT propagated as the plan claims
Only `pipeline/track.py:32`, `notebooks/modal/pipeline_app.py:54` and
`examcheat_tier2/tier2_kernel.py:107` are phase-keyed. Still bare `{"DSC_0163.MOV"}`, each therefore
still discarding the **healthy** `V3/DSC_0163.MOV`: `pose.py:34`, `headpose.py:43`, `detect.py:44`,
`gpu_probe.py:24`, `phone_kernel.py:276`, `duration_kernel.py:46`, `track_kernel.py:99`/`:532`,
`windows_kernel.py:98`/`:584`.

## 6. Corpus record correction
`reports/modal_corpus.json` holds **522 records, of which 1 is an error** (`V5/DSC_0179.MOV` opens
but yields zero frames) ➜ **521 analysable videos.** Earlier logs saying 635 count files, not
successful pipeline runs. `merge_frac_used` distribution: `0.4:241, 0.5:8, 0.6:15, 0.75:11, 0.9:14,
1.1:9, 1.35:15, 1.6:22, 2.0:37, 3.0:78, 4.0:71`.

## 7. Later on 2026-08-22 — 4.2/4.4 fitted on real data, the scored demo, and a crash bug found while fixing a "dead" key

### 7.1 B1 on real tier-2 data: not shown to work, and the reference point I had been quoting was wrong

`models/b1_tier2.py` (261 lines) + `reports/b1_tier2.json`. **Ran twice, every number bit-identical**,
so determinism holds. Grouping reproduced the extraction exactly: **76 groups at cosine 0.95, largest
4, 72 singletons**; folds 17/17/17/16/16 bags with 6/6/6/5/5 positives; **no bag straddles a split —
asserted on windows, not assumed.**

| | pooled OOF AP | CI95 | AUC | perm p | train AP | gap |
|---|---|---|---|---|---|---|
| all 139 windows, ch=24 | **0.473** | 0.308–0.652 | 0.655 | **0.0515** | 0.648 | +0.174 |
| dominant-sid only (83) | 0.564 | 0.380–0.724 | 0.674 | 0.0027 | — | +0.115 |
| coverage ≥ 0.3 (87) | 0.344 | 0.233–0.488 | 0.554 | 0.586 | — | +0.313 |
| all, ch=8 (1,001 params) | 0.481 | 0.317–0.651 | 0.627 | 0.0393 | 0.579 | +0.099 |

🔴 **I had been quoting the positive fraction (0.337) as "chance". It is the wrong reference.** A
10,000-draw label-permutation null on the OOF scores has **mean 0.370 and p95 = 0.475** — so the
point estimate **0.473 sits below the null's own 95th percentile**, and p = 0.0515 falls on the wrong
side of 0.05. Correct reading: *weakly above chance, not statistically separable from it at n=83.*

✅ **The harness does not leak.** Negative control (train labels shuffled, scored against true test
labels), 3 seeds: **0.349 / 0.333 / 0.331, mean 0.338, spread 0.018**, AUC ≈ 0.5, perm p 0.60–0.73 —
while still fitting the garbage labels to train AP 0.69–0.79. So this is a real but marginal signal,
only **+0.135** above the control.

⚠️ **The best-looking row must not be promoted.** `dominant`-only (0.564, p = 0.0027) has per-fold APs
0.404 / 0.489 / 0.407 / 0.563 / **0.967** — the advantage lives almost entirely in one fold of 16 bags.
The subset-overlap diagnostic settles it: `cov ≥ 0.3` keeps 82 of those same 83 windows plus 5 others,
so **a 6-window difference out of ~85 moves AP by 0.22** (0.564 → 0.344). All three CIs overlap
heavily; by the pre-committed rule the comparison is inconclusive.

⚠️ **Capacity: 6,841 → 1,001 params narrowed the gap +0.174 → +0.099 and bought no test AP.** The
synthetic harness had warned of a +0.652 gap; the real gap is +0.174, same shape, far smaller.

⚠️ **Operating point stated plainly:** at F1-max (0.591) the confusion is **tp 26 / fp 34 / fn 2 /
tn 21** — precision 0.433, recall 0.929, i.e. **it flags 60 of 83 clips to catch 26 of 28**. And
**42 of 83 bags hold exactly one window** (`{1:42, 2:30, 3:8, 4:2, 5:1}`), so for half the data "MIL"
is plain instance classification and top-K pooling can only act on the other 41.

🔴 **Largest unmeasured threat, and it pushes the number DOWN:** appearance grouping is the *only*
leakage barrier, because **`phase` is constant across all 83 tier-2 crops** — the usual phase holdout
was unavailable. Cosine 0.95 over a 16×16 thumbnail leaves 72 of 76 groups as singletons; two crops
of the same student differing by >0.05 cosine land in different folds. **Whether 0.95 separates
identities is unmeasured; only the group-size distribution is known.**

### 7.2 B2 re-measured on real windows: chance. The 4.3 demotion is now confirmed, not reversible

4.3 promised a re-measurement before any reinstatement, and recorded a hope that the demotion was
"plausibly reversible" because the synthetic sweep rose monotonically in `q`. **It is not.** On the 139
real tier-2 windows the `q`-sweep AP is **0.3367 / 0.3453 / 0.3410 / 0.3394 / 0.3403** at q = 0.05 /
0.10 / 0.20 / 0.30 / 0.40, against a window-level positive fraction of **47/139 = 0.338**. Every value
is chance to within ±0.008. The synthetic rise (0.782 → 0.892) was a property of that harness's 22.5%
contamination, not of the method. **B2 stays a novelty/diagnostic channel. The hope is retracted.**

### 7.3 4.4 fusion: measured no gain, and the veto is what said so

`models/fit_all.py` (230 lines) → `models/anomaly/{b1_topkmil.pt, b2_trimmed_gaussian.npz,
fusion_cal.npz, scorer.json}`, `load_scorer()` rebuilds `make_score_fn(...)`. Fit in 36.0 s on 83
bags / 139 windows / 47 positive windows.

The raw `W_GRID` search **did** peak at `w = 0.2` (window AP **0.5466** vs 0.5394). The **bootstrap
veto passed only 0.75 of 200 resamples against the required 0.95**, so the pre-committed fallback held:
**`w_selected = 0.0`, `b2_used = False`, `gain_over_b1 = 0.0`.** The fused score is exactly B1's
tier-2 percentile. "Fused ≥ each alone" is satisfied (0.5394 = B1 > B2's 0.3410) **by discarding B2** —
that is the honest outcome, not a fusion result. **The veto worked as designed and I did not override it.**

⚠️ In-sample, labelled as such and not a capability estimate: bag AP **0.6613** / AUC **0.7909**,
window AP **0.5394**. ⚠️ The `precision 0.8` ("cheating") threshold rests on **2 calibration windows**
(`fused ≥ 0.9928`, P 1.000, R 0.043) — **not a real operating point**. The usable one is `precision
0.5` → `fused ≥ 0.4892` (P 0.500, R 0.766, 72 of 139 flagged).

✅ **Persistence round-trip: 24 windows × 13 fields identical after reload** (exact `!=`, not
tolerance). It **failed first**, because `json` had stringified the numeric precision-target keys
(`0.5` → `"0.5"`) in the saved threshold dict — exactly the class of silent threshold corruption the
check exists to catch. Fixed by comparing JSON-canonically, with the reason recorded in the file.

### 7.4 The scored demo — real footage, real weights, real categories

`reports/demo35_scored/` on V4/DSC_0098, real YOLO11n dets at imgsz 1280, real seat-anchored ids:
**`scored = true`, `categories = {"normal": 15, "suspicious": 5}`** — no `unscored`, and **zero
`cheating`**, because the demo's max fused is **0.8345** against the 0.9928 cut. 5 of 20 windows alert
at `alert_thr = 0.5` across 4 distinct students (t0=2.01: sids 4/6/7 at 0.734/0.676/0.504; t0=4.01:
sids 6/4 at 0.835/0.791), **confidences 0.507–0.600 — barely above a coin flip, which is what an OOF
AP of 0.473 should look like.** Nothing was tuned to produce them; `alert_thr` stayed 0.5 and the
thresholds came off the calibration set. 254 frames, 10 seats (matching the corpus sweep's 10),
**`live_collisions` 0**, `first_score_s` 6.0, first Student_ID at frame 120 vs first score at frame 360.
CSV 400 rows = 20 windows × T=20, 387 observed, **13 unobserved rows written with 0 non-zero features**.
Overlay 15,900,238 B, 6 stills; red alert outlines and `! ID 4 suspicio 0.73` visually confirmed on
`V4_DSC_0098_f00420.jpg`.

🔴 **Unquantified and it bounds every number above: the calibration→deployment domain shift.**
Calibration is tier-2 **224×224 single-student crops, T=50 (10 s @ 5 Hz), imgsz 640**; the demo is the
**full 1920×1080 hall, T=20 (4 s @ 5 Hz), imgsz 1280**. A percentile means "where this sits among
*tier-2 crop* windows"; how far that moves the operating point on hall footage is not measured.
Recorded in the scorer docstring and every demo's `note=`. Also: **local CPU cost ~4.3 s/frame,
~9 min wall clock for 254 frames.** And sid 8 hit coverage 0.45 and shows as `s8?` in the stills — a
detector dropout on a bent-forward student, unlabelled, so whether that absence is signal is uncheckable.

### 7.5 The "dead" CORRUPT keys were live, and would have crashed two kernels

§5's NEW OPEN is closed, but not the way it was written. Eleven sites (not ten) still keyed on the bare
filename and so each discarded the **healthy** `V3/DSC_0163.MOV`. **Five of them are `# GENERATED`
files** with a `build_kernel.py`, so they were fixed **at their sources and rebuilt** (`phone_kernel.py`
566 lines, `track_kernel.py` 890, `windows_kernel.py` 804) — hand-editing them would have been reverted
on the next build. The 11th site was `examcheat_phone/runner.py:56`, which could not simply import
`pipeline.track.is_corrupt`: its `build_kernel.py` has `MODULES = ("phones",)`, so the import would be
stripped as local while `track.py`'s body is never inlined → a silent `NameError` on Kaggle.

🔴 **And the two sets this project had labelled "DEAD KEY — unused" were not dead.** `build_kernel.py`
concatenates `pipeline/track.py` and `runner.py` into **one flat module**, so `runner.py`'s
module-level `CORRUPT = {"DSC_0163.MOV"}` **rebinds** the phase-keyed set defined ~500 lines earlier,
after which `is_corrupt`'s `k.split("/", 1)` returns a 1-element list. Measured:
`before the second assignment: True` → `after: ValueError: not enough values to unpack (expected 2,
got 1)`. **Every `is_corrupt()` call in the rebuilt `track_kernel.py` / `windows_kernel.py` would have
died on the first video.** Both shadowing sets removed. ➜ **"Assigned but never read in this file" is
not "unused" when a build step flattens files into one module.**

✅ **Verified by execution, kept as a permanent check: `eval/check_corrupt.py`** (128 lines,
re-run independently here: `ALL GOOD`, exit 0). It AST-extracts every module-level `CORRUPT` binding
and `is_corrupt` def from **13 files**, execs them in an isolated namespace, and runs 6 cases —
`V5/DSC_0163.MOV`, nested Kaggle `.../V5/V5/…`, flat Modal `/data/examcheat/V5/…` → **True**;
`V3/DSC_0163.MOV`, nested V3, `V5/DSC_0032.MOV` → **False** — while also flagging leftover
`in CORRUPT` membership tests and any file with >1 binding. **Negative control:** the same checker
against the three pre-fix backups flags all three bad (`XXXXXX`, plus
`2 CORRUPT bindings (later SHADOWS earlier)`), exit 1 — so it is not passing vacuously. Plus an
end-to-end consumer test on a real temp mount tree, and `ast.parse` OK on all 13 files.

⚠️ **Impact was not uniform:** the 9 sites in `pose`/`headpose`/`detect`/`gpu_probe`/`duration`/
`track`/`windows` were **actively** dropping a healthy video; the two `phone` sites were **latent
only**, because `PHASES = ("V4", "V5")` there means V3 is never scanned. ✅ **Side effect worth having:**
regenerating `track_kernel.py` also closed §4's overlay-drift warning — the checked-in kernel had
predated the `pipeline/overlay.py` rewrite and now matches its sources.

### 7.6 Migration to a new machine — what is in the repo and what is not

Pushed to a **private** GitHub repo (`cvsample2`). `requirements.txt` was generated from the working
venv (**120 packages**, CPU-only torch). `MIGRATION.md` lists every excluded path with its measured
size and a restore command, because "everything" cannot mean literally everything: local total is
**13 GB / 4011 files**, the repo is **~1.2 GB / 614 files**.

Excluded, all either reconstructible or over GitHub's **100 MB per-file hard limit**: `.venv/`
(1.7 GB), `.cache/` (2.8 GB — **and it holds `kaggle.json`, so it must never be committed**),
`raw/examcheat/*.zip` (5.20 GB, a corpus that is never read locally),
`Dataset_labelled.zip` (908 MB), `BACK CAMERA.zip` (597 MB), `weights/clip/ViT-B-32.pt` (354 MB),
`reports/demo35_modal` (138 MB, **over the hard limit**), `reports/demo35_synth.mp4` (78.7 MB of
regenerable random noise). **Largest file actually committed is 39 MB** (`samples/speedtest/DSC_0098.MOV`),
so nothing needed Git LFS. Secret scan over the committed set found **no** token pattern and **no**
stray credential file.
