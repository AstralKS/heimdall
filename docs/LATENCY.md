# LATENCY

Measured wall-clock cost of every stage, and the one question that matters: **could this run on a
live camera instead of a recorded file?**

Every number here was measured on **this** machine, by four tools: `tools/latency_bench.py`
(tier 1, section 2), `tools/vlm_verify.py` (tier 2 cost and T1–T4, section 3),
`tools/vlm_object_check.py` (T5, section 5) and `ui/warmup.py` (cold-vs-warm, section 6).
Reproduce tier 1 with:

```bash
.venv/Scripts/python.exe tools/latency_bench.py "../Test_dataset/Seat No. 12 was seen taking a piece of paper from the desk.mkv" --imgsz 960 --frames 120 --pass-b-dir reports/behaviour/hero_seat12
```

and the warm-up report with:

```bash
.venv/Scripts/python.exe ui/warmup.py
```

**Machine:** NVIDIA GeForce RTX 4050 Laptop GPU, **6.0 GB VRAM**, driver 573.05, torch 2.13.0+cu126.
The 6 GB is the binding constraint on this whole document — it is what decides which VLM can run
(section 3), not the GPU's speed.

> **Do not quote the numbers in `doc.md` section 7 for a real-time claim.** That table (0.136–0.296
> s/frame) was measured **CPU-only on an ARM64 laptop with no GPU**, before the machine migration.
> It describes a different computer and is ~10x slower than what this box does. It is kept there as
> a record of the test-set scan, not as a latency figure.

---

## 1. How these numbers were taken

Three traps make VLM/GPU latency easy to overstate. All three are handled in `latency_bench.py`:

1. **CUDA is asynchronous.** `model.track(...)` returns when kernels are *queued*, not when the GPU
   finishes. Timing without `torch.cuda.synchronize()` measures queueing and reports several times
   less than reality. Every GPU timer synchronises before stopping the clock.
2. **The first inference is not representative** — it pays model load, CUDA context creation and
   cuDNN autotune. Measured at **4889 ms** here versus ~18 ms steady state. Warmup frames are
   discarded, never averaged in.
3. **A mean hides the frame that misses the deadline.** Real-time is decided by the tail, so the
   verdict below is taken on **p95**, never the median.

Two further deliberate choices: the benchmark starts a quarter into the clip (the first frames of
these CCTV files are near-black, and an empty frame is the cheapest possible input — benchmarking it
would flatter the result), and **decode is timed separately from inference**, because a live RTSP
camera delivers frames on its own clock with decode overlapping compute, so folding them together
would misrepresent both.

**A measurement artefact worth knowing about.** Whichever `imgsz` runs *first* in a session measures
~4 ms slower, even after 30 warmup frames — GPU clock ramp persists that long. Running `960 1280`
gives 22.6 / 19.2 ms; running `1280 960` gives 21.7 / 18.3 ms. The second-position figures are the
true steady state, which is also the only ordering that puts 960 faster than 1280 as physics
requires. **All numbers below are second-position (steady-state).** If you re-run and see the
smaller size come out slower, this is why — run it twice.

---

## 2. Tier 1: the ML layer (pose → signals → rules)

### 2.1 Pass A — per frame, GPU

`yolo11n-pose` + ByteTrack, **9–11 people in frame**, 1280x720 source.

| Stage | p50 | p95 | max | What it is |
|---|---|---|---|---|
| decode | 1.0 ms | 1.8 ms | 3.1 ms | `cap.read()` — replaced by the camera in a live feed |
| **pose + track (GPU)** | **17.3 ms** | **24.2 ms** | 31.1 ms | the only real cost |
| row build (CPU) | 0.9 ms | 1.6 ms | 3.9 ms | `body_signals` geometry → contract row |
| **pass A total / frame** | **18.3 ms** | **25.2 ms** | 32.1 ms | |

Sustained throughput: **54.7 fps** on one stream. At `imgsz=1280` it is 21.7 / 30.1 ms (46 fps) —
a 3.4 ms p50 penalty for the larger input.

One-time startup: **4.9 s** for the first inference (load + autotune). Amortised away by frame ~15.

### 2.2 Pass B — whole clip, CPU

Baseline → 13 pattern detectors → correlate → event ids, over 3489 cached rows of an 88.4 s clip:

| | p50 | p95 |
|---|---|---|
| Pass B, whole clip | **879 ms** | 886 ms |
| Normalised | **9.9 ms per second of video** | — |

That is ~**100x faster than real-time** and pure numpy on the CPU, so it never competes with pass A
for the GPU. This is the entire point of the two-pass split: re-tuning a threshold costs under a
second, not a re-scan.

**The 88.4 s is the container's declared duration, and it is wrong.** The hero mkv's header claims
2210 frames / 88.4 s; only **1914 frames / 76.6 s actually decode**. Every clip-length figure in this
document is the declared number, because that is what the tooling reported at the time. The
normalisation is therefore mildly pessimistic — 879 ms over the content that really exists is
**11.5 ms per second of video**, not 9.9 — and nothing else in the table moves, since the per-frame
numbers are per *row* and the row count (3489) is measured, not derived from the duration. The UI
takes the stricter line: `ui/job.py` reports `covered_s` from the last decoded timestamp and says so
on the page when the two disagree by more than 2 s, because a timeline laid out on the declared length
puts every marker ~13% left of the frame it describes.

### 2.3 The real-time verdict

Sampling runs at `sig_hz = 5`, so the budget is **200 ms per sampled frame**.

| | value |
|---|---|
| Budget at 5 Hz | 200 ms |
| Actual p50 / p95 | 18.3 / **25.2 ms** |
| Headroom on p95 | **7.9x** |
| **Real-time, 1 camera** | **Yes** — comfortably |
| Concurrent cameras at 5 Hz (p95) | **~7** |

**Yes, tier 1 is real-time on this hardware**, with room for about seven camera feeds on one laptop
GPU before the 5 Hz budget is spent. Caveats that are not optimisation problems but honest scope
limits:

- **~7 cameras is an arithmetic ceiling** (`200 / 25.2`), not a measured multi-stream result. Real
  multi-stream adds contention for decode, PCIe and VRAM. Treat it as an upper bound.
- **Pass A is causal; the seat map is not.** `seats.build_seats` clusters track anchors over the
  whole clip, so seat identity is an offline product (`signals.py` says so in its docstring). A live
  deployment needs a registered seat map or a rolling re-cluster — a design change, not a speed one.
- **Baselines need history.** Thresholds are in MAD units of each student's own baseline, so a live
  stream is uninformative until `warmup_s` has elapsed.

---

## 3. Tier 2: the VLM layer (`Qwen/Qwen3.5-2B`)

Measured with `tools/vlm_verify.py` (T1–T4) and `tools/vlm_object_check.py` (T5). Section 5 is
whether it actually helps — read that before quoting any of this.

```bash
.venv/Scripts/python.exe tools/vlm_verify.py --out-dir reports/behaviour/hero_seat12 --video "../Test_dataset/Seat No. 12 was seen taking a piece of paper from the desk.mkv" --n-disc 21
```

### 3.1 It fits in 6 GB, which was the open question

| | value |
|---|---|
| Params | 2.21 B (`Qwen3_5ForConditionalGeneration`, natively multimodal) |
| dtype | bfloat16 — **no quantization needed** |
| **Peak VRAM** | **4.53–4.66 GB** of 6.0 |
| Model load | 16.4–18.7 s (once per process) |

The 4-bit path was investigated and **abandoned as unnecessary** — bf16 fits with ~1.4 GB spare, so
`bitsandbytes` / `autoawq` are deliberately *not* installed. Load time is one-off; it does not
belong in any per-event figure.

### 3.2 Where the time actually goes

Decode dominates and prefill is nearly free — the opposite of the intuition that images are the
expensive part:

| | value | note |
|---|---|---|
| Prefill (3 crops + prompt) | ~330 ms | 469 input tokens, paid once per call |
| **Per output token** | **24.8 ms** (batch 4) / ~66 ms (batch 1) | this is the whole cost |
| Output length | 44 tokens (p50) | `MAX_NEW_TOKENS=110` is a cap, never reached |
| Crop prep (CPU) | 9.6 ms | decode + crop, negligible |

Batch-1 decode is memory-bandwidth bound on the weights, not compute bound. That single fact
explains everything below: shortening the output helps enormously, batching is nearly free, and
attention-implementation / dtype tweaks are noise.

### 3.3 Per-event cost, and the 6.6x

| Configuration | ms / event | vs baseline |
|---|---|---|
| Verbose schema, batch 1 | 6906 | baseline |
| Terse schema, batch 1 | 3350 | 2.1x |
| Terse schema, batch 2 | 1765 | 3.9x |
| **Terse schema, batch 4** | **1017–1043** | **6.6x** |

Two levers did all of it:

1. **Shorten the output.** The verbose JSON schema spent 91 tokens and still got **truncated
   mid-object** — unparseable, i.e. the slow config was also the broken one. The terse schema
   finishes in ~44 tokens: 6.9 s → 3.4 s *and* valid JSON.
2. **Batch 4 events per `generate` call.** 3.35 s → 1.02 s per event for +0.24 GB.

**The batching caveat, stated because it is a real limitation.** Batch 4 is *not* bit-identical to
batch 1 — left-padding perturbs the numerics, so free-text wording sometimes drifts (one run matched
8/8 replies, another 3/4). The `answer` field was stable at 4/4. Wording drift is acceptable because
the verdict is what gets recorded; `batch=1` remains available for byte-reproducible transcripts.

Steady-state generate latency over 42 real calls: **p50 1042.9 ms, p95 1193.7 ms, max 1841 ms.**

### 3.4 What did not work — measured, so nobody re-tries it

| Attempt | Result |
|---|---|
| `torch.compile` | **Impossible here** — `TritonMissing`; Triton has no Windows build |
| `cache_implementation="static"` | **Impossible here** — same reason |
| sdpa vs eager attention | within noise |
| fp16 vs bf16 | within noise |
| `stop_strings=["}"]` | **slower** — 4249 vs 3607 ms; it decodes to text every step and the model already stops on its own |
| `mamba_ssm_dtype="bfloat16"` | ~9% faster, identical text, **not adopted** — deviating from the shipped numerical config of an audit component is not worth 9% |

The usual ~2x decode win from compiling is simply unavailable on this platform. That is a
platform limit, not an unfinished optimisation.

### 3.5 Is tier 2 real-time? No — and it is not supposed to be

At ~1.0 s per event this is **~50x slower per event than tier 1 is per frame**, and that is fine:
the VLM never sees frames. It sees the handful of events tier 1 already decided were worth a second
opinion. The relevant budget is not 200 ms — it is how long a reviewer waits for a clip's worth of
verdicts.

| Clip | Events reviewed | Wall clock |
|---|---|---|
| hero_seat12 (88.4 s) | 8 | ~8 s |
| All 5 test clips | 38 | **53.1 s** |

So a whole clip's review lands in under ten seconds, and the five-clip test set in under a minute,
on top of a 16 s one-time model load. Tier 2 is an **asynchronous review stage**, and a live
deployment would queue it behind tier 1 rather than inline it.

---

## 4. What each layer costs, end to end

Per 88.4 s clip (`hero_seat12`, 3489 rows, 9–11 people, 8 events reviewed):

| Stage | Cost | Where it runs | Real-time? |
|---|---|---|---|
| Pass A — pose + track | 18.3 ms / frame (p50), 25.2 ms (p95) | GPU | **Yes**, 7.9x headroom at 5 Hz |
| Pass B — 13 detectors + correlate | 879 ms / clip (9.9 ms per s of video) | CPU, numpy | Yes, ~100x faster than real-time |
| Tier 2 — VLM review | ~1.0 s / event (~8 s for 8 events) | GPU, bf16, 4.5 GB | No — asynchronous by design |

Read down that column and the architecture justifies itself: the expensive layer only ever runs on
what the cheap layers already flagged. Pass A is the only stage on the live clock; pass B is free;
tier 2 is bounded by *event count*, not clip length, so a calm clip costs almost nothing to review.

**Both models fit on the card at once — measured, not assumed.** yolo11n-pose and Qwen3.5-2B loaded
into one process peak at **4.2 GB of 6.0, leaving 1.8 GB free** (pose contributes only ~0.07 GB;
the VLM weights are essentially the whole footprint). So a server can hold both resident and skip the
16 s reload per job. What is still *not* measured is sustained concurrent load — pass A tracking 11
people while a `generate` is in flight — so the UI runs them **sequentially within a job**, which is
what has actually been tested.

---

## 5. Does tier 2 actually help? Verified, with one clear negative

Full outputs: `reports/latency/vlm_verify.json`, `reports/latency/vlm_object_check.json`.
The crops behind every positive are dumped to `reports/_verify/phone_yes/`.

| Test | Question | Result |
|---|---|---|
| **T1** | Can it see at all? (person vs empty crops, ground truth = tier 1's pose detections) | **Pass** — recall 1.0, specificity 1.0, accuracy **8/8 and 8/8** |
| **T2** | Is it reproducible? | **Pass** — same crop twice identical; batch-4 vs batch-1 **answers 4/4**, text 3/4 |
| **T3** | Does it discriminate flagged vs calm moments of the same student? | **FAIL** — flagged yes 0.19 vs control yes 0.286, gap **−0.096** (n=21 per arm) |
| **T4** | What does it cost? | p50 1042.9 ms, p95 1193.7 ms, 469 in / 44 out tokens |
| **T5** | Can it see an object tier 1 cannot? (phone, cross-clip) | **Pass** — phone clips 0.444 vs non-phone 0.125, gap **+0.319**, `any_yes` 3/3 vs 1/2 |

### 5.1 T3 failed, and the diagnosis is the useful part

Given identical suggestive prompts, the model said "yes" *no more often* on real event peaks than on
calm moments of the same student. Taken alone that reads as a rubber stamp. It is not, and T1 proves
it is not: static perception is perfect on these same crops.

**The evidence is wrong for the question.** Tier 1 fires on *kinematics* — a deviation in MAD units
against that student's own rolling baseline. Three still crops carry no such information: a still of
a student mid-lean and a still of the same student leaning calmly 40 s later are, as pixels, nearly
the same image. T3 asks the model to confirm something its input does not contain. `ev0016` returned
*byte-identical text* for both arms, which is exactly the signature of that.

**So: do not use the VLM to confirm posture or movement patterns.** It cannot, from stills, and this
is a genuine boundary on the layer — not a prompt to be tuned harder. Video input or a temporal
signal would be a design change, not a fix.

### 5.2 T5 passed, which is where the layer earns its place

"Is a phone visible?" is a *static object* question, and pose geometry **cannot answer it at all** —
that is the whole reason this layer exists. Ground truth here is external (the dataset's own
filenames), not another model's output. It separates: 3/3 phone clips surfaced a phone, and
`hero_seat12` came back clean at **0/8** — the correct answer for a paper-passing clip.

### 5.3 But I opened the crops, and the reasons are weaker than the verdicts

I inspected 6 of the 12 positives. Roughly half cite an object I could not confirm at this
resolution, including a confident *"orange phone in candidate's left hand"* that is an **orange seat
card**. One genuine phone (c03 sid6, dark object held low, head down over it) is clearly right.

Two consequences that constrain the UI:

- **`visible` and `reason` are claims, not findings.** They must be shown *next to the crop they came
  from*, never as standalone assertions, so the human checks the pixels. A sentence like "phone on
  desk surface" printed alone on a report is an invented fact.
- **`confidence` is not a probability.** Every positive above scored 0.8–0.95, including the seat card.
- **It never says "unclear".** Across all 38 events: **zero** — despite the prompt explicitly asking
  for it when hands are hidden or the crop is blurry. It always commits. On CCTV this poor, that is
  miscalibration.

### 5.4 The honest summary

Tier 2 **helps**, on a narrow and now-known axis: **static object presence**, which tier 1 is
structurally blind to. It does **not** help confirm posture or movement from stills, and its prose
must be treated as a pointer to evidence rather than as evidence. What it buys is triage — it tells
a human which of 38 events to look at first, and on this test set it put a real phone user at the
top of the list.

What none of this measures: whether the flagged moments were *actually misconduct*. There is no
frame-level ground truth on these clips (`pipeline/events.py` says so), so T3 could only ever measure
discrimination and T5 only clip-level separation. Any precision number quoted here would be invented.

---

## 6. What a user actually waits for: the UI, cold vs warm

Sections 2–4 time the layers. This section times the *product* — one upload through
`ui/job.py::run_job`, which is the identical function the Test page calls. Clip: 35.0 s, 1280x720,
25 fps, 5 seats tracked, 3 events, all 3 reviewed.

| Stage | Cold server | Warm server |
|---|---|---|
| Pass A — pose + track | 12.9 s | **5.6 s** |
| Pass B — 13 detectors | 0.3 s | **0.1 s** |
| Tier 2 — 3 events | 31.0 s | **4.5 s** |
| Render + crops + H.264 + faststart | 2.3 s | **1.4 s** |
| **Total** | **49.5 s** | **13.7 s** |

**A 3.6x difference, and none of it is optimisation.** It is the same code on the same clip. The cold
column is paying one-time costs that the warm column already paid: the ~2 s `ultralytics` import, CUDA
context creation, cuDNN's convolution autotune at `imgsz=960`, and — the big one — the first
`generate`, where CUDA selects kernels and the vision tower builds its graph.

### 6.1 Loading is not warming

This is the trap, and it is worth stating flatly because the API invites the mistake:
`VlmReviewer.load()` returns as soon as 2.21B bf16 parameters are on the card. The model has not run.
A server that loads at startup and calls itself ready still charges its first visitor for every
kernel choice. Measured on the same 3-event clip, same process, same resident reviewer — the only
difference being whether a `generate` had happened yet:

| Tier 2, 3 events | |
|---|---|
| first call in the process | 129.6 s |
| model already exercised | 29.6 s |

(Those two were taken while the box was contended, so read the ~100 s *gap*, not the absolutes. The
warm table above is the uncontended figure.)

`ui/warmup.py` closes that gap by actually calling both models at the shapes production uses:

```
pose  yolo11n-pose.pt @ imgsz=960: first call 2.91s, warm 0.03s   (one-time cost paid: 2.89s)
vlm   Qwen/Qwen3.5-2B weights resident in 23.8s
vlm   generate at batch=4: 4.03s (1.01s per event)
vlm   generate at batch=1: 2.56s
gpu   peak 4.46 GB of 6.0 GB with both models resident
warm in 39.0s
```

Two details that are easy to get wrong. **Autotune is keyed on input shape**, so warming pose at
`imgsz=1280` and then serving at 960 warms nothing — the warm-up has to mirror `scan()`'s call
exactly. And **`review_events` batches in groups of `BATCH=4` with a ragged tail**, so a 5-event clip
issues one batch of 4 and one of 1; those are two shapes and each autotunes separately, which is why
`warm_vlm` calls both.

`--warm` is therefore the default in `ui/serve.py`, and `--cold` opts out. It confirms the section 4
co-tenancy claim as a side effect: both models resident peak at **4.46 GB of 6.0**.

### 6.2 What warming does *not* fix

`pipeline.signals.scan` constructs its own `YOLO(weights)` on every call and there is no module-level
cache, so each job still re-reads the 6 MB pose checkpoint. That is the small part; the process-wide
autotune is the expensive part and it does carry over. Threading a pre-built model into `scan()`
would remove the remainder and is deliberately not done — pass A is what every number in this
document rests on, and it is not worth touching for a UI convenience.

Also unfixed, and more important: **the 39 s warm-up is paid per server start, not per job.** If the
process dies, the next visitor pays it again. There is no persistence of CUDA autotune state across
processes on this setup (Triton is unavailable on Windows, so `torch.compile`'s cache is not an
option either — see section 3).

