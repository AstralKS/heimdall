# HEIMDALL — Exam-hall behaviour detection using behavioural patterns and VLM model

A fixed overhead camera watches an exam hall. This repo turns that feed into a **ranked queue of
moments a human should look at** — each one anchored to a seat, timestamped, explained in a
sentence, cut to a 20 s evidence clip, and given a second opinion by a vision-language model
running locally on a 6 GB laptop GPU.

The design premise is that **nothing in this system is allowed to say "cheating"**. A pose model
cannot know intent, and a 2 B VLM on CCTV is not an authority on misconduct. What the system can do
is measure that a student deviated from *their own* normal, say by how much and for how long, show
the pixels it measured, and put the strongest cases at the top of a human's queue. Every layer
below is built to that constraint.

---

## See it running

![the behaviour overlay, 9 s of the hero clip](docs/assets/behaviour_demo.gif)

Nine seconds of real output — no hand-editing, produced by `ui/prepare_demo.py` and sliced by
`tools/readme_assets.py`. What you are looking at:

- **Coloured boxes** are seat-anchored student IDs. The ID belongs to the *seat*, not to the
  detection, so it survives occlusion and re-entry.
- **A box turns red** while that student has an active event. The chips under it are the live
  patterns and their tier-1 confidence.
- **The top strip** names every active event with the sentence pass B wrote for it — deviation in
  MAD units, how long it held, and the coverage of the window it was measured over.
- **The bottom strip** is the whole clip on one timeline, HIGH / MED / LOW lanes, with the playhead.

### The same clip in full, with the perception layers drawn live

<video src="https://github.com/DrishtiAI-DJSCE/DI1_25_HEIMDALL/raw/main/docs/assets/perception_proof.mp4" controls muted playsinline width="100%"></video>

[`docs/assets/perception_proof.mp4`](docs/assets/perception_proof.mp4) — the whole 76.4 s hero clip,
rendered with `--proof`, which composites the perception stack **on top of** the behaviour overlay
above. Four models on every frame, keyed on one detection row:

| layer | what it is | model |
|---|---|---|
| L1 | person box + persistent `Student_ID` | YOLO11n-pose + ByteTrack |
| L2 | head box | keypoint-derived, geometric fallback |
| L3 | gaze arrow + yaw/pitch | 6DRepNet (RepVGG-B1g2) |
| L4 | 17-joint skeleton + wrists + 3 s motion trail | RTMPose-s (ONNX Runtime) |

**There are no matching steps between layers.** Every layer reads the same detection row, so no
layer can attach to the wrong student — the usual failure mode when a detector, a head model and a
pose model are run independently and joined by IoU afterwards.

The HUD along the bottom is deliberately self-incriminating: it names the weights actually loaded,
reports per-frame agreement between the two independent head-direction estimators, and marks
disagreement inline — `?=kp` on an axis disagreement, `!` on a side flip, `~y` where 6DRepNet fails
its own mirror check, dimmed text on heads under 40 px. It also prints `phone_v8n_indusv.pt
scanned=5 drawn=0 (size-gated) UNVERIFIED`, which is the phone detector declining to draw anything
it cannot stand behind. A frame where two methods disagree **looks** like disagreement.

One frame at full resolution: [`docs/assets/behaviour_frame.jpg`](docs/assets/behaviour_frame.jpg).

On this clip — 76.4 s decoded, 18 seats tracked — pass B raised **21 events** and tier 2 answered all
21, corroborating **4** and contradicting **17**.

---

## The reasoning chain: pixels to a ranked alert

Five stages. Each one narrows the data, and each one is cheaper than the thing it protects.

| # | stage | module | in → out | cost |
|---|---|---|---|---|
| 1 | **Feature extraction** (pass A) | `signals.py` | video → one row per `(Student_ID, t)` at 5 Hz: head, torso, hand, box and neighbour geometry | 18.3 ms/frame, GPU |
| 2 | **Behaviour pattern engine** (pass B) | `baseline.py` → `patterns.py` | rows → z-scores against each student's *own* causal baseline → 13 rule detectors → raw events | 879 ms/clip, CPU |
| 3 | **Temporal correlation** | `correlate.py` | raw events → merged, co-fired, staff-adjusted, rescored events | included above |
| 4 | **VLM second opinion** (tier 2) | `vlm_review.py` | each surviving event → 3 crops + one targeted question → a short explainable verdict | 1.02 s/event, GPU |
| 5 | **Human dashboard** | `ui/serve.py` | events → a ranked queue: evidence clip, marked still, tier-1 sentence, tier-2 verdict beside the crop it came from | live |

**Stage 1 is the only expensive one, and it runs exactly once per clip.** Everything downstream
reads `signals.jsonl` and runs in seconds, which is what makes threshold tuning a sub-second edit
rather than an 18-minute re-scan. [`pipeline/BEHAVIOUR_CONTRACT.md`](pipeline/BEHAVIOUR_CONTRACT.md)
freezes the schema between them so pass B can never quietly re-open the video.

### Why every threshold is relative, and none is absolute

This is the single most important architectural decision in the repo, and it was forced by a
measurement rather than chosen.

`head_dir` labels **91–97 %** of all observations LEFT or RIGHT on this footage, and `|yaw|` medians
1.27–1.60 against a clip ceiling of 1.60. The cameras are corner-mounted while candidates face a
monitor, so **a profile view is the resting state**. A global "head turned more than N degrees" rule
flags a perfectly still student on essentially every sample.

So no rule anywhere in pass B reads an absolute pixel or an absolute angle. Every detector returns a
deviation in **MAD units of that student's own trailing causal baseline** (`baseline.zscores`), with
a floor of `max(15 % of the pooled cross-student scale, 5 % of the signal's own magnitude)` so a
student who never moves cannot manufacture a 500-sigma event out of one pixel of jitter. Absolute
values are still carried in the row, explicitly marked **audit only**, and are never rule inputs.

Two consequences worth stating:

- **The baseline is causal; the seat map is not.** `seats.build_seats` clusters track anchors over
  the whole clip, so seat identity is an offline product. `warmup_s = min(20 s, 25 % of the clip)`
  is the boundary before which no rule may fire, because both the seat map and the baseline are
  still forming.
- **A trailing baseline adapts**, which is the right bias for events and the wrong one for drift.
  Measured: the same 0.5 total change in head pitch gives peak `|z|` 2.7 when spread over 80 s
  (absorbed, never fires) and peak `|z|` 50 when delivered in 2 s (fires).

### Absence is a feature, not a gap

A missing sample is a **missing row** — never interpolated, never zero-filled. A hold is broken by a
gap longer than `max_gap_s` rather than bridged, and every event reports `coverage`: how much of its
own window was actually observed. A student bent fully double is missed by the detector, and *that
is itself a posture*.

The same rule governs wrists. Measured in `reports/behaviour/c01_phone/coverage.json`: `wl_head` is
null 6 % of the time but `wr_head` is null **49.7 %** — the far wrist is simply not visible from a
corner mount. Every rule reads the **near** wrist, never both, because a rule requiring both wrists
would be measuring camera geometry rather than behaviour.

### Correlation is what turns a threshold crossing into a behaviour

A single glance is a false positive; a glance *and* a lean at the same moment is a behaviour.
`correlate.py` makes four passes over the event list:

1. **Merge** — same rule, same student, overlapping or closer together than that rule's own
   refractory. One behaviour reported twice is one behaviour.
2. **Co-firing** — every event learns which *other* patterns were live on the same student within
   1.0 s. This is the highest-value pass: co-firing carries weight 0.25 in the confidence score and
   is the only term a second independent rule can move.
3. **Staff** — an invigilator is not a candidate. Clips 01 and 02 each contain a walking invigilator
   leaning over a candidate, which fires `PROXIMITY_PAIR` and `LEAN_INTO_NEIGHBOUR` on sight. A
   track that never anchors to a seat, or that stands tall while crossing two or more seat pitches,
   is tagged staff and **downgraded x0.35 — never dropped**, because an invigilator behaving oddly
   is still worth showing a human. Both thresholds are in seat pitches and in multiples of the
   clip's own median person height, so they carry to a camera this code has never seen.
4. **Rescore** — because passes 2 and 3 both feed the formula.

```
confidence = clip(0.25*dev + 0.30*hold + 0.20*coverage + 0.25*co_firing, 0, 1)
```

It is a **triage score, not a probability**. It answers "which of these 21 should a human open
first", and nothing else.

---

## The 44 Gaokao patterns: what is covered, and what is not

The behaviour engine is specified against the 44 numbered exam-malpractice patterns used in Gaokao
invigilation, which group into five technical detection domains. **13 detectors cover 22 of the 44.**
All 13 fired at least once across the five test clips, and the mapping below is read straight out of
`RULES` in [`pipeline/patterns.py`](pipeline/patterns.py), where every rule carries its `gaokao`
tuple.

The rule for what ships: **a detector no test clip can exercise is omitted rather than shipped
untested.** An untested detector is not a covered behaviour, and counting it as one is how coverage
claims become fiction.

Tier **A** = built on shoulder / hip / box geometry, expected to transfer. Tier **B** = depends on
wrists or the pitch cue, and needs calibration against its own baseline distribution first.

### Domain 1 — Head pose and gaze (1–10) · **8 of 10**

| # | pattern | detector | tier |
|---|---|---|---|
| 1 | Repeated sideward glance, left, > 3 s | `HEAD_TURN_SUSTAINED` | A |
| 2 | Repeated sideward glance, right, > 3 s | `HEAD_TURN_SUSTAINED` | A |
| 3 | Sustained backward head rotation | — *no test clip contains it* | |
| 4 | Frequent gaze shifting (left-right-left within 5 s) | `GAZE_SHIFT_REPEATED` | A |
| 5 | Head bowed down > 5 s | `HEAD_DOWN_SUSTAINED` | B |
| 6 | Head tilted abnormally toward an adjacent desk | `LEAN_INTO_NEIGHBOUR` | A |
| 7 | Sudden head jerk | `POSTURE_SHIFT_ABRUPT` | B |
| 8 | Gaze fixed on ceiling or wall | — *no calibration target for an absolute gaze direction* | |
| 9 | Head orientation mismatched with body orientation | `TORSO_ROTATION` | A |
| 10 | Hidden-earpiece check | `HAND_TO_HEAD` | B |

Pattern 10 is covered on its **earpiece-check arm only**. Eyelid state and blink rate are below the
resolution of this footage and are not measured; claiming otherwise would be inventing a signal.

### Domain 2 — Body posture and spatial movement (11–20) · **7 of 10**

| # | pattern | detector | tier |
|---|---|---|---|
| 11 | Standing up without authorisation | `STAND_UP` | A |
| 12 | Leaving the assigned seat | `SEAT_VACATED` | A |
| 13 | Excessive body rotation toward a neighbour | `TORSO_ROTATION` | A |
| 14 | Leaning over the desk boundary into an adjacent zone | `LEAN_INTO_NEIGHBOUR` | A |
| 15 | Lying face down on the desk | — *no test clip contains it* | |
| 16 | Slouching with the torso hidden behind the monitor | — *no test clip contains it* | |
| 17 | Sudden, unnatural postural shift | `POSTURE_SHIFT_ABRUPT` | B |
| 18 | Rocking or rhythmic body movement | — *5 Hz sampling aliases the frequencies this needs* | |
| 19 | Two bodies in a single seat bounding box | `PROXIMITY_PAIR` | A |
| 20 | Abnormal proximity between two seated skeletons | `PROXIMITY_PAIR` | A |

### Domain 3 — Hand and gesture (21–30) · **6 of 10**

| # | pattern | detector | tier |
|---|---|---|---|
| 21 | Hand reaching into a pocket or bag | `HAND_CONCEALED` | B |
| 22 | Hand concealed under the desk > 5 s | `HAND_CONCEALED` | B |
| 23 | Passing motion toward another desk | `REACH_TO_NEIGHBOUR` | B |
| 24 | Receiving motion from another desk | `REACH_TO_NEIGHBOUR` | B |
| 25 | Unusual finger-tapping pattern | — *below the resolution of 640x480 at 8 fps* | |
| 26 | Both hands hidden simultaneously | `HAND_CONCEALED` (visibility-collapse branch) | B |
| 27 | Hand-to-ear gesture | `HAND_TO_HEAD` | B |
| 28 | Holding an unrecognised small object near the face | — *object identity, see Domain 4* | |
| 29 | Writing before the start signal | — *needs bell metadata the clips do not carry* | |
| 30 | Writing after the end signal | — *needs bell metadata the clips do not carry* | |

`REACH_TO_NEIGHBOUR` is why `wl_dx` / `wr_dx` are z-scored at all: a reach is a **horizontal** wrist
displacement, while every other wrist signal in the default tuple is vertical or radial. The
deviation is multiplied by `nn_side` (+1 when the neighbour sits to viewer-right), which turns "moved
right" into "moved *toward them*" regardless of which side they are on. Without that flip the rule
would fire on every reach *away* from the neighbour too.

`HAND_CONCEALED` has two branches, and they are not the same measurement: the wrist drops below the
hip line (a real deviation on `w*_hip`), **or** its keypoint confidence collapses while the torso
stays confident. Measured: `hands_vis == 0` on 5.1 % of c01 rows while `torso_len` is null on only
4.5 %, so the two are decoupled — the second branch is the behaviour "hands hidden", not a detector
failure. Which branch fired is recorded in `attrs.branch`.

### Domain 4 — Object and prohibited item detection (31–38) · **0 of 8 in tier 1**

Not a gap that was overlooked — a **deliberate architectural boundary**, and the reason tier 2 exists
at all.

The bundled phone detector fires 0.94 on a monitor and 0.50 on a cubicle wall while missing the
candidate actually holding a phone, and clip 03 — a clip whose own title is "CCTV Mobile Usage" —
scores **zero** COCO phones. So **tier 1 never names an object. It detects the posture.**
`HAND_TO_HEAD` means "the near wrist closed on the head", not "phone at ear".

Object identity is instead asked as a **question** at tier 2, where a wrong answer is a recorded
claim next to its crop rather than a detection in the event log. Pattern **31 (phone visible)** is the
one that has actually been measured — test T5, **+0.319** separation, below. Patterns 32–38 (smart
glasses, chits, earpieces, smartwatches, calculators, bottles, secondary devices) are **unmeasured**:
the VLM will answer if asked, and there is no evidence here that the answer means anything.

### Domain 5 — Temporal, acoustic and rule-based (39–44) · **1 of 6**

| # | pattern | detector | tier |
|---|---|---|---|
| 39 | Early answering, before the start bell | — *needs start/end bell metadata* | |
| 40 | Delayed stopping, after the end bell | — *needs start/end bell metadata* | |
| 41 | Acoustic anomaly (speech correlated with a head turn) | — *Stream 3; there is no audio in this pass* | |
| 42 | Rhythmic acoustic pattern | — *Stream 3* | |
| 43 | Identity / seat-count mismatch | — *needs a registered roster; seats here are inferred from motion* | |
| 44 | Camera occlusion or tampering | `TRACKING_LOSS` (clip-level, not per-student) | A |

### The one threshold that is not like the others

`POSTURE_SHIFT_ABRUPT` enters at **8.0 MAD**, not the 2.0–3.0 every other rule uses, because `speed`
is a *derivative* and is measurably spikier than any positional signal. Pooled over all five test
clips and all students, `|z_speed|` has p99 = 7.29 and p99.5 = 9.53, against p99 = 4.16 for `yaw_raw`
and 4.40–5.26 for the wrist signals. At 4.0 it sat near p97 for this signal and fired **50 of 123
events**, drowning every other rule. At 8.0 it sits just above its own p99 and yields 10 events
spread evenly across all five clips (2/3/1/2/2).

Its `min_hold_s` stays at 0.4 s deliberately: an abrupt shift **is** brief, and raising the hold
instead filters out the target behaviour — at 0.8 s, clips 03 and 04 both drop to zero.

---

## Tier 2: how the VLM is used, and how it was made 6.6x faster

`Qwen/Qwen3.5-2B`, 2.21 B parameters in bf16, running locally. It never sees frames — only the
handful of events tier 1 already flagged.

### What it is allowed to do

The verdict is written to `vlm_review.json` and attached under `ev["vlm"]`. It **never** edits
`pattern`, `confidence`, `severity`, or deletes an event. Tier 1 remains the record of what was
measured; this is a second opinion recorded *next to* it. Wiring a 2 B model in as the authority on
whether a student cheated would be the single easiest way to make this pipeline worse while appearing
more sophisticated.

### The prompt is built to allow "no"

Show a model a crop and say "tier 1 flagged this as cheating, do you agree" and it agrees. A reviewer
that always says yes carries exactly zero information. Three countermeasures, all in `_build_prompt`:

- it must **describe what is visible before it judges**,
- it is told explicitly that most flagged moments are innocent and that "no" is the common answer,
- it must return `not_visible` when the crop cannot settle the question — which on this footage is
  often the truthful answer.

**Every pattern gets its own question**, phrased so "no" is natural. `HAND_TO_HEAD` asks *"is the
student concealing something at their ear or mouth, or is this an ordinary gesture (resting head,
scratching, rubbing eyes)?"* — not "is this cheating".

**The screen caveat, which cost a rewrite.** This is a computer-based exam: every candidate faces a
monitor, so "looking at a screen" is the normal state and cannot be evidence of anything. The first
wording of the three gaze and lean questions did not say so, and the model duly answered *"yes —
candidate looking at screen"* on flagged **and** calm control crops alike, which is the clearest way
to make a reviewer useless while sounding correct. Every question about gaze now names **another
person's** screen as the thing that matters, and states that the candidate's own screen is normal.

### Five optimisations, 6.9 s → 1.02 s per event

All five measured on this box (RTX 4050 Laptop, 6 GB), not estimated.

| # | optimisation | why it works | effect |
|---|---|---|---|
| 1 | **Terse output schema** | Decode is the whole cost. Prefill of 3 images + prompt is only ~340 ms; each generated token costs ~66 ms. The verbose schema spent 91 tokens on prose and got **truncated mid-JSON** at the 110-token cap — the slowest possible answer was also an unparseable one. `answer` first, a 10-word limit on free text, no code fence → ~44 tokens. | 6.9 s → **3.4 s**, and valid JSON |
| 2 | **Batch 4 events per `generate`** | Decode at batch 1 is bandwidth-bound on *weights*, so four prompts cost barely more than one. | 3.35 s → **1.02 s** (3.3x) for +0.24 GB VRAM |
| 3 | **Crop to the flagged student** | A 1280x720 frame of nine people buries the subject among eight distractors. One padded crop is cheaper **and** more accurate — the same lever for speed and quality. | both |
| 4 | **`max_pixels` cap on the processor** | A hard ceiling on vision tokens per image regardless of crop size. Verified to bind: a 1280x720 frame becomes 720 patches instead of 3600. | 5x fewer vision tokens |
| 5 | **Three frames per event** (early / peak / late) | Enough for a temporal read, at a fraction of the cost of the whole 20 s window. | 3 images, not ~100 |

Greedy decoding (`do_sample=False`) throughout: an audit trail that changes its wording on re-run is
not an audit trail.

**The batching caveat, stated rather than buried.** Batching is *not* bit-identical to batch 1.
Left-padding changes the numerics slightly, so free-text wording sometimes drifts — one run matched
8/8 replies, a second matched 3/4. What is checked, and what is recorded, is the `answer` field:
re-asking the same crop twice at the same batch size is exactly reproducible. Batch 8 (0.60 s/event)
drifts more and is available but not the default. For byte-reproducible transcripts rather than
reproducible verdicts, set `batch=1` and pay the 3.3x.

### What did not work, recorded so nobody re-tries it

- `torch.compile` and `cache_implementation="static"` both raise `TritonMissing`. **There is no
  Triton build for Windows in this environment**, so the usual ~2x decode win is unavailable. That is
  a platform limit, not an unfinished optimisation.
- `attn_implementation` (`sdpa` vs `eager`) and fp16-vs-bf16 are both within noise, because batch-1
  decode is bandwidth-bound rather than attention-bound.
- `stop_strings=["}"]` made it **slower** (4.2 s vs 3.6 s) — it decodes to text on every step to test
  the string — and saved nothing, since the model already stops on its own.
- `mamba_ssm_dtype="bfloat16"` gave a real but small ~9 % gain with identical text, and is **not
  adopted**: deviating from the shipped numerical config of an audit component is not worth 9 %.

### What tier 2 actually buys, and where it fails

Five tests, full outputs in [`reports/latency/`](reports/latency/). Two results matter.

**T5 passed.** "Is a phone visible?" is a *static object* question and pose geometry cannot answer it
at all — that is the entire reason this layer exists. Phone-labelled clips scored 0.444 against 0.125
for non-phone clips, a **+0.319** gap, and the paper-passing hero clip came back clean at **0/8**,
which is the correct answer.

**T3 failed, and the diagnosis is the useful part.** Asked to discriminate a student's flagged moments
from their own calm moments, the model said "yes" *no more often* on real event peaks (0.19) than on
controls (0.286) — a gap of **−0.096**. Taken alone that reads as a rubber stamp; T1 proves it is not,
since static perception is perfect on these same crops (8/8 and 8/8). **The evidence is wrong for the
question.** Tier 1 fires on *kinematics*, and three still crops carry no kinematics: a still of a
student mid-lean and a still of the same student leaning calmly 40 s later are, as pixels, nearly the
same image. One event returned byte-identical text for both arms.

**Do not use this layer to confirm posture or movement.** That is a boundary on the layer, not a
prompt to tune harder. Video input or a temporal signal would be a design change, not a fix.

And on the prose it writes: across 38 reviewed events the model said "unclear" **zero** times, despite
the prompt explicitly asking for it on blurry or occluded crops. Of 6 positives inspected by hand,
roughly half cite an object that cannot be confirmed at this resolution — including a confident
*"orange phone in the candidate's left hand"* that is in fact an **orange seat card**, sitting in the
same spot on the desk partition across all three frames while the student moves. So:

- `visible` and `reason` are **claims, not findings**. The UI always renders them next to the crop
  they came from, never as standalone assertions.
- `confidence` is **not a probability**. Every positive scored 0.8–0.95, including the seat card.

What tier 2 buys is **triage** — which of 38 events to open first. On this test set it put a real
phone user at the top of the list. What it does not buy is a verdict.

---

## The review UI

```
.venv/Scripts/python.exe ui/serve.py --open
```

Two tabs, one shared render path:

- **Demo** replays the hero run, streaming each verdict in sync with playback.
- **Test** takes an upload and runs the *same function* live — pass A, pass B, tier 2, annotated
  H.264 render — streaming progress over SSE as it goes.

The demo is that job pre-run rather than hand-built, deliberately: a hand-built demo would stop being
evidence for what an upload actually does, which is the only claim it makes.

Each alert in the queue carries its 20 s evidence clip (centred on `peak_t`), the marked still at
`peak_f`, the tier-1 sentence with its MAD deviation and coverage, and the tier-2 verdict beside the
crop that verdict was formed from.

`--open` warms both models first (39 s) so the first visitor does not pay for it. `--cold` opts out.
The page's **Close UI** button shuts the server down and frees the GPU.

---

## Performance

Full method, every caveat and every raw number in [`docs/LATENCY.md`](docs/LATENCY.md). Headline:

| | measured | verdict |
|---|---|---|
| Pass A per frame (p50 / p95) | 18.3 ms / **25.2 ms** | **real-time, 7.9x headroom** at 5 Hz sampling |
| Sustained throughput | 54.7 fps, 9–11 people, `imgsz=960` | ~7 concurrent cameras (arithmetic ceiling, not measured) |
| Pass B, whole clip | 879 ms | ~100x faster than real time, pure numpy |
| Tier 2 per event | **1.02 s** at batch 4 | asynchronous by design |
| Both models resident | **4.46 GB of 6.0** | fits, measured, no quantization |

**Tier 1 is real-time on this hardware. Tier 2 is not, and is not supposed to be** — it never sees
frames, only the handful of events tier 1 already flagged.

**Loading is not warming.** `VlmReviewer.load()` returns as soon as the weights are on the card, but
the model has not *run* — CUDA picks kernels and the vision tower builds its graph on the first real
`generate`, so a server that has "loaded" both models still bills its first visitor for all of it.
Same 35 s clip, same code: **49.5 s cold vs 13.7 s warm**, a 3.6x difference. `ui/warmup.py` closes
it by calling both models at the shapes production uses — pose at `imgsz=960` exactly as `scan()`
does, and the VLM at batch 4 *and* batch 1, because cuDNN autotune is keyed on input shape and
`review_events` runs a ragged tail.

```
.venv/Scripts/python.exe ui/warmup.py     # warm, report, exit — a self-test
```

> The `doc.md` section 7 table (0.136–0.296 s/frame) is **CPU-only on an ARM64 laptop with no GPU**,
> from before the machine migration. Do not quote it for a real-time claim.

---

## What works, and what does not

Being blunt, because the numbers are in the repo and anyone can read them.

**Solid.** Detection, tracking, seat-anchored ID stability, head direction, the 13 pattern detectors,
correlation, and the composited overlay. The head-direction thresholds are *measurements* from this
footage, not guesses — `EAR_CONF = 0.45` sits in a genuinely empty gap between visible ears
(0.63–0.97) and occluded ears (0.16–0.35) on `DSC_0098` f252.

**Coverage is partial by construction** — 22 of 44, mapped rule by rule above. The other 22 need
audio, a second view, bell metadata, a registered roster, or object detection this pipeline does not
do.

**No frame-level ground truth exists for these clips**, which `pipeline/events.py` says in its own
docstring. So nothing here measures whether a flagged moment was *actually* misconduct — T3 could only
measure discrimination and T5 only clip-level separation. **Any precision number quoted for this
system would be invented.**

**Not validated: the anomaly scorer.** `models/anomaly/scorer.json` self-reports it, verbatim:

> `"verdict": "NOT validated: the 95% CI includes chance and permutation p = 0.0515"`

Grouped 5-fold CV (83 bags / 139 windows / 47 positive): pooled OOF AP **0.473** against a chance
floor of **0.337**, CI95 **[0.308, 0.652]** — which contains chance — and permutation **p = 0.0515**.
Branch B2 was demoted (`w = 0.0`), so fusion delivers exactly **zero** gain over B1 alone. Treat the
score as a triage hint, not a verdict.

**Rejected on its own evidence: 6DRepNet's angles.** Its mirror self-check disagreed by a 25.5° median,
and 44.0° on sub-40 px heads. It is drawn in the perception-proof render because the arrow is legible,
but **no threshold depends on its degrees**. `yaw` elsewhere in this pipeline is a signed *score*,
never an angle.

**A live deployment needs two changes, both design rather than speed.** `seats.build_seats` is
offline, so a live stream needs a registered seat map or a rolling re-cluster. And baselines need
history: thresholds are in MAD units of each student's own rolling baseline, so a live stream is
uninformative until `warmup_s` has elapsed.

**Container headers lie.** The hero clip's header declares 2210 frames / 88.4 s; only **1914 frames
actually decode**, about 12 s short. The UI reports `covered_s` from the last decoded timestamp and
says so on the page when the two disagree by more than 2 s, because a timeline laid out on the
declared length puts every marker ~13 % left of the frame it describes.

---

## Quickstart

Python 3.11+ (3.13 here) with `torch`, `ultralytics`, `opencv-python`, `transformers`, `onnxruntime`,
`rtmlib`. `yolo11n.pt` and `yolo11n-pose.pt` are committed, so no first-run download.

```bash
pip install -r requirements.txt
```

**The UI** — warms both models, then serves both tabs:

```bash
.venv/Scripts/python.exe ui/serve.py --open
```

**One clip, end to end** — pass A, pass B, events, evidence clips, annotated render. `--proof` draws
the perception layers live over the render; `--reuse` skips pass A if `signals.jsonl` is already
cached, which is what makes threshold tuning a sub-second edit:

```bash
.venv/Scripts/python.exe tools/analyze_clip.py path/to/clip.mkv --out reports/behaviour/myclip --proof
```

**Tier 2 on a finished run**, on its own:

```bash
.venv/Scripts/python.exe tools/vlm_verify.py --out-dir reports/behaviour/myclip --video path/to/clip.mkv
```

**Rebuild the demo tab** (writes the gitignored 60 MB of render into `ui/media/demo/`), then the
README figures:

```bash
.venv/Scripts/python.exe ui/prepare_demo.py
.venv/Scripts/python.exe tools/readme_assets.py
```

Two traps worth knowing before you run anything:

- `warmup_s + win_s` **must fit inside the clip**. The tracker emits no `Student_ID` until warm-up
  completes, so a clip shorter than that yields an empty report.
- **Do not `source env.sh`.** It redirects eight cache variables to a `D:` drive that only existed on
  the original build machine, and it fails silently rather than loudly.

---

## Repo map

| path | contents |
|---|---|
| `pipeline/signals.py` | pass A — the perception sweep and the per-student signal timeline |
| `pipeline/baseline.py` | causal per-student baseline, MAD z-scores, the MAD floor |
| `pipeline/patterns.py` | the 13 rule detectors, their Gaokao mapping, and the confidence formula |
| `pipeline/correlate.py` | merge, co-firing, staff downgrade, rescore |
| `pipeline/events.py`, `alert_overlay.py` | evidence cutting and the composited render |
| `pipeline/vlm_review.py` | tier 2 — prompts, crops, batching, the five optimisations |
| `pipeline/proof_overlay.py` | the `--proof` perception render (L1–L4 and the self-incriminating HUD) |
| `ui/` | the two-tab review UI, the job runner, and `warmup.py` |
| `tools/` | `analyze_clip.py` (one clip end to end), the latency and VLM benchmarks, `readme_assets.py` |
| `docs/LATENCY.md` | every timing claim in this README, with the method that produced it |
| `pipeline/BEHAVIOUR_CONTRACT.md` | the frozen schema between pass A and pass B |
| `models/` | anomaly scorer + its fitted state and self-reported validation verdict |
| `weights/phone/` | phone detector checkpoints (the pose checkpoints sit at the repo root) |
| `reports/` | every metric backing every claim above |
| `eval/`, `splits/` | evaluation harness and data splits |
| `data/` | corpus audit / probe / scene-split scripts (**code, not data**) |
| `notebooks/` | Kaggle and Modal run notebooks |

**Not in this repo:** the exam-hall clips themselves (external dataset), the 60 MB demo render and any
Test-tab uploads (`ui/media/`, rebuildable), and the VLM crop dumps under `reports/_verify/`. The
cached *scan* of the hero clip **is** committed, so every number survives a clone even though the
pixels do not.

**Docs:** [`docs/LATENCY.md`](docs/LATENCY.md) is the measurement record.
[`pipeline/BEHAVIOUR_CONTRACT.md`](pipeline/BEHAVIOUR_CONTRACT.md) is the event schema.
[`RUNNING.md`](RUNNING.md) is the operational log — every command, result and dead end, in order.
[`STREAM2_IMPLEMENTATION_PLAN.md`](STREAM2_IMPLEMENTATION_PLAN.md) is the architecture and phase plan.
[`MIGRATION.md`](MIGRATION.md) explains what is deliberately absent and how to reconstruct it.
