# HEIMDALL — Stream 2: exam-hall behaviour detection

A fixed overhead camera watches an exam hall. This repo turns that feed into a **ranked list of
moments a human should look at**, each one anchored to a seat, timestamped, explained in a sentence,
and — for the ones that matter — given a second opinion by a vision-language model running locally
on a 6 GB laptop GPU.

Three layers, cheapest first:

| | layer | what it does | cost |
|---|---|---|---|
| **Pass A** | pose + tracking | per-frame skeletons → a per-student signal timeline, seat-anchored | 18.3 ms / frame, GPU |
| **Pass B** | 13 rule detectors | signals → events, in MAD units of each student's own baseline | 879 ms / clip, CPU |
| **Tier 2** | `Qwen/Qwen3.5-2B` | looks at the crops behind an event and answers one question about it | 1.0 s / event, GPU |

The expensive layer only ever runs on what the cheap layers already flagged. That is the whole
design, and [`docs/LATENCY.md`](docs/LATENCY.md) is the measured defence of it.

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

One frame at full resolution: [`docs/assets/behaviour_frame.jpg`](docs/assets/behaviour_frame.jpg).

On this clip — 76.4 s, 18 seats tracked — pass B raised **21 events** and tier 2 answered all 21,
corroborating 4 and contradicting 17.

### The UI

```
.venv/Scripts/python.exe ui/serve.py --open
```

Two tabs, one shared render path:

- **Demo** replays the run above, streaming each verdict in sync with playback.
- **Test** takes an upload and runs the *same function* live — pass A, pass B, tier 2, annotated
  H.264 render — streaming progress over SSE as it goes.

The demo is that job pre-run rather than hand-built, deliberately: a hand-built demo would stop
being evidence for what an upload actually does, which is the only claim it makes.

`--open` warms both models first (39 s) so the first visitor does not pay for it — see
[Warm start](#warm-start-because-loading-is-not-warming). `--cold` opts out. The page's **Close UI**
button shuts the server down and frees the GPU.

---

## What tier 2 actually adds, and where it fails

The VLM was verified in five tests (`tools/vlm_verify.py`, `tools/vlm_object_check.py`; full
outputs in [`reports/latency/`](reports/latency/)). Two results matter:

**T5 passed.** "Is a phone visible?" is a *static object* question and pose geometry cannot answer
it at all — that is the entire reason this layer exists. Phone-labelled clips scored 0.444 against
0.125 for non-phone clips, a **+0.319** gap, and the paper-passing hero clip came back clean at
0/8, which is the correct answer.

**T3 failed, and the diagnosis is the useful part.** Asked to discriminate a student's flagged
moments from their own calm moments, the model said "yes" *no more often* on real event peaks
(0.19) than on controls (0.286) — a gap of **−0.096**. The evidence is wrong for the question: tier 1
fires on *kinematics*, and three still crops carry no kinematics. One event returned byte-identical
text for both arms. **Do not use this layer to confirm posture or movement.** That is a boundary,
not a prompt to tune harder.

And the prose has to be read next to the pixels it came from:

![two tier-2 positives, one defensible and one not](docs/assets/vlm_evidence.png)

Same student, same clip, same 0.95 confidence — one verdict holds up and one invents a phone out of
a stationary orange card. Across all 38 reviewed events the model said "unclear" **zero** times,
despite the prompt explicitly asking for it on blurry or occluded crops. So:

- `visible` and `reason` are **claims, not findings**. The UI always shows them next to the crop.
- `confidence` is **not a probability**. Every positive above scored 0.8–0.95, including the card.

What tier 2 buys is **triage** — which of 38 events to open first. On this test set it put a real
phone user at the top of the list. What it does not buy is a verdict.

---

## Latency: could this run on a live camera?

Full method and every caveat in [`docs/LATENCY.md`](docs/LATENCY.md). Headline:

| | measured | verdict |
|---|---|---|
| Pass A per frame (p50 / p95) | 18.3 ms / **25.2 ms** | **real-time, 7.9× headroom** at 5 Hz sampling |
| Sustained throughput | 54.7 fps, 9–11 people, `imgsz=960` | ~7 concurrent cameras (arithmetic ceiling, not measured) |
| Pass B, whole clip | 879 ms | ~100× faster than real time, pure numpy |
| Tier 2 per event | **1.02 s** at batch 4 | asynchronous by design — 50× slower per event than pass A is per frame |
| Both models resident | **4.46 GB of 6.0** | fits, measured, no quantization |

**Tier 1 is real-time on this hardware.** Tier 2 is not, and is not supposed to be — it never sees
frames, only the handful of events tier 1 already flagged.

Tier 2 got **6.6× faster** without touching the model: a terser output schema (91 tokens →
44, which also fixed truncated unparseable JSON) plus batching 4 events per `generate` call.
`torch.compile` and static caches are **impossible here** — Triton has no Windows build. That is a
platform limit, not an unfinished optimisation.

> The `doc.md` section 7 table (0.136–0.296 s/frame) is **CPU-only on an ARM64 laptop with no GPU**,
> from before the machine migration. Do not quote it for a real-time claim.

### Warm start, because loading is not warming

`VlmReviewer.load()` returns as soon as 2.21 B bf16 parameters are on the card. **The model has not
run.** CUDA picks kernels and the vision tower builds its graph on the first real `generate`, so a
server that has "loaded" both models still bills its first visitor for all of it:

| the same 35 s clip, one upload | cold server | warm server |
|---|---|---|
| Pass A | 12.9 s | **5.6 s** |
| Pass B | 0.3 s | **0.1 s** |
| Tier 2 (3 events) | 31.0 s | **4.5 s** |
| Render + crops + H.264 | 2.3 s | **1.4 s** |
| **Total** | **49.5 s** | **13.7 s** |

A 3.6× difference, same code, same clip. `ui/warmup.py` closes it by calling both models at the
shapes production uses — pose at `imgsz=960` exactly as `scan()` does, and the VLM at batch 4 *and*
batch 1, because cuDNN autotune is keyed on input shape and `review_events` runs a ragged tail.

```
.venv/Scripts/python.exe ui/warmup.py     # warm, report, exit — a self-test
```

---

## What works, and what does not

Being blunt, because the numbers are in the repo and anyone can read them.

**Solid.** Detection, tracking, seat-anchored ID stability, head direction, the 13 pattern
detectors, and the composited overlay. The head-direction thresholds are *measurements* from this
footage, not guesses — `EAR_CONF = 0.45` sits in a genuinely empty gap between visible ears
(0.63–0.97) and occluded ears (0.16–0.35) on `DSC_0098` f252.

**Coverage is partial by construction.** 13 detectors tagged against **22 of the 44** numbered
Gaokao exam-malpractice patterns. All 13 fired at least once across the five test clips. The other
22 patterns need audio, a second view, or object detection this pipeline does not do.

**No frame-level ground truth exists for these clips**, which `pipeline/events.py` says in its own
docstring. So nothing here measures whether a flagged moment was *actually* misconduct — T3 could
only measure discrimination and T5 only clip-level separation. **Any precision number quoted for
this system would be invented.**

**Not validated: the anomaly scorer.** `models/anomaly/scorer.json` self-reports it, verbatim:

> `"verdict": "NOT validated: the 95% CI includes chance and permutation p = 0.0515"`

Grouped 5-fold CV (83 bags / 139 windows / 47 positive): pooled OOF AP **0.473** against a chance
floor of **0.337**, CI95 **[0.308, 0.652]** — which contains chance — and permutation **p = 0.0515**.
Branch B2 was demoted (`w = 0.0`), so fusion delivers exactly **zero** gain over B1 alone. Treat the
score as a triage hint, not a verdict.

**Rejected on its own evidence: 6DRepNet's angles.** Its mirror self-check disagreed by a 25.5°
median, and 44.0° on sub-40 px heads. It is drawn in the perception-proof render because the arrow
is legible, but **no threshold depends on its degrees**. `yaw` elsewhere in this pipeline is a signed
*score*, never an angle.

**Pass A is causal; the seat map is not.** `seats.build_seats` clusters track anchors over the whole
clip, so seat identity is an offline product. A live deployment needs a registered seat map or a
rolling re-cluster — a design change, not a speed one. Baselines also need history: thresholds are in
MAD units of each student's own rolling baseline, so a live stream is uninformative until `warmup_s`
has elapsed.

**Container headers lie.** The hero clip's header declares 2210 frames / 88.4 s; only **1914 frames
actually decode**, about 12 s short. The UI reports `covered_s` from the last decoded timestamp and
says so on the page when the two disagree by more than 2 s, because a timeline laid out on the
declared length puts every marker ~13 % left of the frame it describes.

---

## The perception layer, one frame

![all-in-one overlay](reports/demo35_combined/hero58_DSC_0058_HERO_f00340.jpg)

[`reports/demo35_combined/hero58_DSC_0058_HERO_f00340.jpg`](reports/demo35_combined/hero58_DSC_0058_HERO_f00340.jpg)
— four models composited onto one frame, drawn to prove the perception stack rather than to look
good:

| layer | what it is | model |
|---|---|---|
| L1 | person box + persistent `Student_ID` | YOLO11n-pose + ByteTrack |
| L2 | head box | keypoint-derived, geometric fallback |
| L3 | gaze arrow + yaw/pitch | 6DRepNet (RepVGG-B1g2) |
| L4 | 17-joint skeleton + wrists | RTMPose-s (ONNX Runtime) |

**There are no matching steps between layers.** Every layer is keyed on the same detection row, so
no layer can attach to the wrong student — the usual failure mode when a detector, a head model and
a pose model are run independently and joined by IoU afterwards.

The HUD is deliberately self-incriminating: it reports per-frame agreement between the two
independent head-direction estimators and marks disagreement inline — `?=kp` on an axis
disagreement, `!` on a side flip, `~y` where 6DRepNet fails its own mirror check, dimmed text on
heads under 40 px. A frame where the two methods disagree **looks** like disagreement.

---

## Quickstart

Python 3.11+ (3.13 here) with `torch`, `ultralytics`, `opencv-python`, `transformers`,
`onnxruntime`, `rtmlib`. `yolo11n.pt` and `yolo11n-pose.pt` are committed, so no first-run download.

```bash
pip install -r requirements.txt
```

**The UI** — warms both models, then serves both tabs:

```bash
.venv/Scripts/python.exe ui/serve.py --open
```

**One clip, end to end**, from the command line — pass A, pass B, events, evidence clips, annotated
render. `--proof` draws the models live over the render; `--reuse` skips pass A if `signals.jsonl`
is already cached, which is what makes threshold tuning a sub-second edit:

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

## Android proof-of-concept

`android/` is a native Kotlin + CameraX app running person detection, a 17-joint skeleton and
head-direction inference **on-device from the phone camera**, no server. It builds
(`gradle assembleDebug` → 143 MB debug APK on Windows ARM64) but **has not been run on physical
hardware**, and it is **not under active development** — the GPU pipeline above is where the work is.

- [`android/BUILD.md`](android/BUILD.md) — toolchain and the exact build command
- [`android/MODELS.md`](android/MODELS.md) — the model I/O contract, every constant read off the real
  `.onnx` files. Documents the letterbox-offset trap, the SimCC mean-vs-min score bug, and why two of
  the five harvested models cannot be decoded by this app at all.

---

## Repo map

| path | contents |
|---|---|
| `pipeline/` | pass A signals, seat anchoring, the 13 pattern detectors, correlate, overlays, `vlm_review.py` |
| `ui/` | the two-tab review UI, the job runner, and `warmup.py` |
| `tools/` | `analyze_clip.py` (one clip end to end), the latency and VLM benchmarks, `readme_assets.py` |
| `docs/LATENCY.md` | every timing claim in this README, with the method that produced it |
| `models/` | anomaly scorer + its fitted state and self-reported validation verdict |
| `weights/phone/` | phone detector checkpoints (the pose checkpoints sit at the repo root) |
| `reports/` | every metric backing every claim above |
| `android/` | on-device PoC (Kotlin, CameraX, ONNX Runtime) — dormant |
| `eval/`, `splits/` | evaluation harness and data splits |
| `data/` | corpus audit / probe / scene-split scripts (**code, not data**) |
| `notebooks/` | Kaggle and Modal run notebooks |

**Not in this repo:** the exam-hall clips themselves (external dataset), the 60 MB demo render and
any Test-tab uploads (`ui/media/`, rebuildable), and the VLM crop dumps under `reports/_verify/`.
The cached *scan* of the hero clip **is** committed, so every number survives a clone even though
the pixels do not.

**Docs:** [`docs/LATENCY.md`](docs/LATENCY.md) is the measurement record.
[`pipeline/BEHAVIOUR_CONTRACT.md`](pipeline/BEHAVIOUR_CONTRACT.md) is the event schema.
[`RUNNING.md`](RUNNING.md) is the operational log — every command, result and dead end, in order.
[`STREAM2_IMPLEMENTATION_PLAN.md`](STREAM2_IMPLEMENTATION_PLAN.md) is the architecture and phase
plan. [`MIGRATION.md`](MIGRATION.md) explains what is deliberately absent and how to reconstruct it.
