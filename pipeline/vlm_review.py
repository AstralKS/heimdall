"""pipeline/vlm_review.py -- layer 4: a VLM second opinion on each tier-1 event.

    from pipeline.vlm_review import VlmReviewer, review_events
    rev = VlmReviewer()                      # loads Qwen/Qwen3.5-2B once
    out = review_events(events, rows, video, reviewer=rev)   # -> list of verdict dicts

WHAT THIS IS FOR. `doc.md` section 1 sets the architecture: tier 1 (pose + rules) is cheap, runs
over everything, and is deliberately NOT the thing that makes the final claim. It flags a window;
this layer looks at that window and gives a short, explainable verdict. Tier 1 answers "is this
student's posture a statistical outlier against their own baseline"; it cannot answer "is a phone
visible" or "are these two people looking at each other's screens". That is what a VLM can see.

WHAT IT IS NOT ALLOWED TO DO. The verdict is written to `vlm_review.json` and attached under
`ev["vlm"]`; it NEVER edits `pattern`, `confidence`, `severity`, or deletes an event. Tier 1 remains
the record of what was measured, and this remains a second opinion recorded next to it. A 2B model
running on a laptop is not the authority on whether a student cheated, and wiring it in as one would
be the single easiest way to make this pipeline worse while appearing more sophisticated.

THE PROMPT IS BUILT TO ALLOW "NO". If you show a model a crop and tell it "tier 1 flagged this as
cheating, do you agree", it agrees -- that is confirmation bias, and a reviewer that always says yes
carries exactly zero information. Three countermeasures, all in `_build_prompt`:
  - it must DESCRIBE what is visible before it judges,
  - it is told explicitly that most flagged moments are innocent and that "no" is the common answer,
  - it must return `not_visible` when the crop cannot settle the question (occlusion, back to camera,
    too few pixels), which on this footage is often the truthful answer.
`tools/vlm_verify.py` then tests whether "no" actually ever comes out, against control crops. If it
does not, this layer is worthless and the test is what says so.

FIVE OPTIMISATIONS. All five were MEASURED on this box (RTX 4050 Laptop, 6 GB) by
`tools/vlm_bench.py`; the numbers below are that tool's output, not estimates. Together they take a
review from 6.9 s to 1.0 s per event, a 6.6x speedup, with byte-identical replies.

  1. DECODE IS THE WHOLE COST, so shorten the OUTPUT. Prefill of 3 cropped images plus the prompt is
     only ~340 ms; each generated token costs ~66 ms. The verbose schema this file used first spent
     91 tokens on prose and got TRUNCATED mid-JSON at the 110-token cap -- unparseable, i.e. the
     slowest possible answer was also a wasted one. The terse schema (`answer` FIRST, 10-word limit
     on the free-text fields, no code fence) finishes in ~44 tokens: 6.9 s -> 3.4 s AND valid JSON.
  2. BATCH FOUR EVENTS PER `generate` CALL. Decode at batch 1 is bandwidth-bound on WEIGHTS, so four
     prompts cost barely more than one: 3.35 s -> 1.02 s per event (3.3x) for +0.24 GB of VRAM.
     CAVEAT, MEASURED, DO NOT OVERSTATE THIS: batching is NOT bit-identical to batch 1. Left-padding
     changes the numerics slightly, so the free-text wording sometimes drifts (one run matched 8/8
     replies, a second matched 3/4). What T2 in `tools/vlm_verify.py` checks is the thing that is
     actually recorded -- the `answer` field -- and re-asking the SAME crop twice at the same batch
     size is exactly reproducible. Batch 8 (0.60 s/event) drifts more and is available but not the
     default. If you need byte-reproducible transcripts rather than reproducible verdicts, set
     `batch=1` and pay the 3.3x. See `BATCH`.
  3. CROP TO THE FLAGGED STUDENT (`crop_student`), not the whole hall. A 1280x720 frame of nine
     people buries the subject among eight distractors; a padded crop of one student is cheaper AND
     more accurate. Same lever for both speed and quality.
  4. `max_pixels` CAP on the processor -- a hard ceiling on tokens per image regardless of crop size.
     Verified to bind: a 1280x720 frame becomes 720 patches instead of 3600 (5x fewer vision tokens).
  5. THREE FRAMES per event (early / peak / late), not the whole 20 s window. Enough for a temporal
     read, a fraction of the cost. Greedy (`do_sample=False`) throughout: reproducible, and an audit
     trail that changes wording on re-run is not one.

WHAT DID NOT WORK, so nobody re-tries it: `torch.compile` and `cache_implementation="static"` both
raise `TritonMissing` -- there is no Triton for Windows in this env, so the usual 2x decode win is
simply unavailable here. `attn_implementation` ("sdpa" vs "eager") and fp16-vs-bf16 are both within
noise, because batch-1 decode is bandwidth-bound rather than attention-bound. `stop_strings=["}"]`
made it SLOWER (4.2 s vs 3.6 s) since it decodes to text on every step to test the string, and it
saved nothing: the model already stops on its own. Setting `mamba_ssm_dtype="bfloat16"` gave a real
but small ~9% gain with identical text, and is NOT adopted -- deviating from the shipped numerical
config of an audit component is not worth 9%.

Model loads ONCE per process; `review_events` batches events against the loaded model.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

MODEL_ID = "Qwen/Qwen3.5-2B"

# 448*448. Ceiling on vision tokens per image; the crop is usually well under this anyway.
MAX_PIXELS = 200_704
MIN_PIXELS = 50_176                      # 224*224 -- below this Qwen upsamples, wasting tokens
N_FRAMES = 3                             # early / peak / late
CROP_PAD = 0.45                          # box padding: neighbour's desk must stay in view
MAX_NEW_TOKENS = 110                     # a CAP, not a target: the terse schema stops at ~44
MIN_CROP_PX = 48                         # a crop smaller than this cannot settle anything
BATCH = 4                                # 3.3x faster than 1; verdicts stable, wording may drift

# What each pattern actually needs a human (or VLM) to check. Tier 1 measured the geometry; these
# are the questions the geometry cannot answer, phrased so "no" is a natural reply.
#
# THE SCREEN CAVEAT. This is a COMPUTER-BASED exam: every candidate faces a monitor, so "looking at
# a screen" is the normal state and cannot be evidence of anything. The first wording of the three
# gaze/lean questions below did not say so, and the VLM duly answered "yes -- candidate looking at
# screen" on both flagged AND calm control crops, which is the single clearest way to make a reviewer
# useless while sounding correct. Every question about gaze now names ANOTHER PERSON'S screen as the
# thing that matters and says the candidate's own screen is normal.
PATTERN_QUESTION = {
    "HAND_CONCEALED": "Is the student holding or looking at an object (phone, notes, paper) in their "
                      "lap or below the desk, or is the hand empty / just resting?",
    "PHONE_SUSPECTED": "Is a phone or similar device actually visible in this student's hands?",
    "REACH_TO_NEIGHBOUR": "Is the student passing, taking, or reaching for an object from a "
                          "neighbour, or just reaching for their own belongings?",
    "LEAN_INTO_NEIGHBOUR": "Is the student leaning far enough to see ANOTHER PERSON'S monitor or "
                           "paper? Leaning while facing their OWN monitor is normal and is 'no'.",
    "PROXIMITY_PAIR": "Are these two people interacting or sharing information, or merely seated "
                      "close together and working independently?",
    "GAZE_SHIFT_REPEATED": "Is the student looking sideways at ANOTHER PERSON'S monitor or paper? "
                           "This is a computer-based exam, so looking at their OWN monitor straight "
                           "ahead is normal and is 'no'.",
    "HEAD_TURN_SUSTAINED": "Is the student's head turned towards ANOTHER PERSON'S desk or monitor? "
                           "Facing their OWN monitor, or turning to an invigilator, is 'no'.",
    "HAND_TO_HEAD": "Is the student concealing something at their ear or mouth, or is this an "
                    "ordinary gesture (resting head, scratching, rubbing eyes)?",
    "HEAD_DOWN_SUSTAINED": "Is the student looking at something hidden in their lap, or simply "
                           "writing on their paper?",
    "POSTURE_SHIFT_ABRUPT": "Did the student conceal or pass something, or just shift position?",
    "SEAT_VACATED": "Has the student left the seat, and is anything being carried or exchanged?",
    "OBJECT_EXCHANGE": "Is an object visibly passing between two people?",
    "WRIST_CONF_COLLAPSE": "Are the student's hands hidden from the camera, and if so by what?",
}
DEFAULT_QUESTION = ("Does the visible behaviour suggest exam misconduct, or is it ordinary exam "
                    "behaviour?")


# ---------------------------------------------------------------- frame + crop selection


def index_rows_by_sid(rows: Sequence[dict]) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    for r in rows:
        out.setdefault(int(r["sid"]), []).append(r)
    for v in out.values():
        v.sort(key=lambda r: float(r["t"]))
    return out


def pick_frames(ev: dict, sid_rows: Sequence[dict], n: int = N_FRAMES) -> list[dict]:
    """The n cached rows for this student that best cover early / peak / late of the event.

    Rows, not timestamps, because a row is what carries the box needed to crop. Absence is real
    here: a student with no row at that instant simply yields fewer frames, never an invented box.
    """
    if not sid_rows:
        return []
    t0, t1 = float(ev["t0"]), float(ev["t1"])
    peak = float(ev.get("peak_t") or (t0 + t1) / 2)
    if n <= 1:
        targets = [peak]
    else:
        targets = [t0, peak, t1] if n == 3 else list(np.linspace(t0, t1, n))
    picked: list[dict] = []
    used: set[int] = set()
    for tt in targets:
        best, bd = None, 1e18
        for i, r in enumerate(sid_rows):
            if i in used:
                continue
            d = abs(float(r["t"]) - tt)
            if d < bd:
                best, bd, bi = r, d, i
        if best is not None and bd <= 3.0:          # don't reach outside the window for a frame
            picked.append(best)
            used.add(bi)
    return picked


def crop_student(frame: np.ndarray, row: dict, pad: float = CROP_PAD) -> tuple[np.ndarray, list[int]]:
    """Padded crop around this student's box. -> (crop, [x0,y0,x1,y1]).

    Padding is generous (0.45) on purpose: half these questions are about a NEIGHBOUR's desk or a
    passed object, so a tight box would crop away the evidence that decides the answer.
    """
    H, W = frame.shape[:2]
    cx, cy = float(row["cx_px"]), float(row["cy_px"])
    bh = float(row.get("box_h_px") or 0.0)
    bw = bh * float(row.get("aspect") or 0.6)
    if bh <= 0:
        return frame, [0, 0, W, H]
    hw, hh = bw * (1 + pad) / 2, bh * (1 + pad) / 2
    x0, y0 = max(0, int(cx - hw)), max(0, int(cy - hh))
    x1, y1 = min(W, int(cx + hw)), min(H, int(cy + hh))
    if x1 - x0 < MIN_CROP_PX or y1 - y0 < MIN_CROP_PX:
        return frame, [0, 0, W, H]
    return frame[y0:y1, x0:x1], [x0, y0, x1, y1]


# ---------------------------------------------------------------- prompt


def _schema_line() -> str:
    """The output contract. Terse ON PURPOSE -- see optimisation 1 in the module docstring.

    `visible` comes FIRST so the model must DESCRIBE before it JUDGES. That ordering is one of the
    three anti-confirmation-bias measures named in the module docstring, and dropping it is not free:
    an answer-first variant of this schema produced verdicts that contradicted their own reason
    ("answer": "yes" ... "reason": "hand is visible near mouth, not concealed") on the exam footage.
    The SPEED came from the 10-word limits and dropping the code fence, not from the field order, so
    describe-first costs nothing measurable. `parse_verdict` has a fallback that recovers `answer`
    from a reply the token cap cuts off before the closing brace.
    """
    return ('Reply with ONLY one line of JSON, no markdown and no code fence. '
            'Keep "visible" and "reason" under 10 words each:\n'
            '{"visible": "<what you actually see, <=10 words>", '
            '"answer": "yes"|"no"|"unclear", "confidence": 0.0-1.0, '
            '"reason": "<=10 words"}')


def _build_prompt(ev: dict, n_imgs: int) -> str:
    q = PATTERN_QUESTION.get(ev.get("pattern", ""), DEFAULT_QUESTION)
    return (
        f"You are reviewing CCTV from a computer-based exam hall. {n_imgs} cropped images of the "
        f"same candidate are shown in time order (earliest first), spanning about "
        f"{float(ev['t1']) - float(ev['t0']):.0f} seconds.\n\n"
        f"An automated motion-analysis system flagged this moment as '{ev.get('pattern')}'. "
        f"That system only measures body geometry -- it cannot see objects, and it is often wrong. "
        f"Your job is to CHECK it against what is actually visible, not to agree with it.\n\n"
        f"Question: {q}\n\n"
        'Most flagged moments turn out to be innocent exam behaviour, so "no" is the most common '
        'correct answer. If the images are too blurry, too small, occluded, or the candidate faces '
        'away, the honest answer is "unclear" -- do not guess.\n\n'
        + _schema_line()
    )


_JSON_RE = re.compile(r"\{.*\}", re.S)
# Fallback for a reply the token cap cut off before the closing brace. Recovering the `answer` the
# model DID emit is honest; inventing one would not be. See optimisation 1.
_ANS_RE = re.compile(r'"answer"\s*:\s*"?(yes|no|unclear)"?', re.I)
_CONF_RE = re.compile(r'"confidence"\s*:\s*(\d*\.?\d+)')
_FIELD_RE = re.compile(r'"(visible|reason)"\s*:\s*"([^"]*)"', re.I)


def parse_verdict(text: str) -> dict:
    """Pull the JSON object out of the reply. Malformed output is reported, never silently defaulted.

    A parse failure that quietly became `answer="no"` would look like a working reviewer that
    exonerates everyone, which is the worst possible failure mode for this component.
    """
    text = text or ""
    m = _JSON_RE.search(text)
    if m:
        try:
            d = json.loads(m.group(0))
        except Exception:
            d = None
        if isinstance(d, dict):
            ans = str(d.get("answer", "")).strip().lower()
            if ans not in ("yes", "no", "unclear"):
                ans = "parse_error"
            try:
                conf = min(1.0, max(0.0, float(d.get("confidence"))))
            except Exception:
                conf = None
            return {"answer": ans, "confidence": conf,
                    "visible": str(d.get("visible", ""))[:300],
                    "reason": str(d.get("reason", ""))[:300]}

    am = _ANS_RE.search(text)                       # truncated object -- salvage what was emitted
    if am:
        cm = _CONF_RE.search(text)
        fields = {k.lower(): v for k, v in _FIELD_RE.findall(text)}
        try:
            conf = min(1.0, max(0.0, float(cm.group(1)))) if cm else None
        except Exception:
            conf = None
        return {"answer": am.group(1).lower(), "confidence": conf,
                "visible": fields.get("visible", "")[:300],
                "reason": fields.get("reason", "")[:300], "truncated": True}
    return {"answer": "parse_error", "raw": text[:400]}


# ---------------------------------------------------------------- the model


class VlmReviewer:
    """Qwen3.5-2B, loaded once. Lazy: nothing touches the GPU until the first `ask`."""

    def __init__(self, model_id: str = MODEL_ID, device: str = "cuda",
                 max_pixels: int = MAX_PIXELS, min_pixels: int = MIN_PIXELS,
                 dtype: str = "bfloat16", max_new_tokens: int = MAX_NEW_TOKENS) -> None:
        self.model_id = model_id
        self.device = device
        self.max_pixels = int(max_pixels)
        self.min_pixels = int(min_pixels)
        self.dtype_name = dtype
        self.max_new_tokens = int(max_new_tokens)
        self._model = None
        self._proc = None
        self.load_s: float | None = None

    def load(self) -> None:
        if self._model is not None:
            return
        import time

        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        t = time.perf_counter()
        self._proc = AutoProcessor.from_pretrained(
            self.model_id, max_pixels=self.max_pixels, min_pixels=self.min_pixels)
        # Left padding is REQUIRED for batched decoder-only generation: right padding would put pad
        # tokens between the prompt and the first generated token and quietly corrupt every reply.
        self._proc.tokenizer.padding_side = "left"
        dt = getattr(torch, self.dtype_name)
        self._model = AutoModelForImageTextToText.from_pretrained(
            self.model_id, dtype=dt, device_map=self.device)
        self._model.eval()
        self.load_s = round(time.perf_counter() - t, 2)

    def vram_gb(self) -> float | None:
        try:
            import torch
            if torch.cuda.is_available():
                return round(torch.cuda.max_memory_allocated() / 1024**3, 2)
        except Exception:
            pass
        return None

    def ask_batch(self, items: Sequence[tuple[Sequence[np.ndarray], str]]) -> list[tuple[str, dict]]:
        """Answer several (images, prompt) pairs in ONE `generate` call. -> [(text, timing), ...].

        This is optimisation 2 and the reason a 21-event clip takes 21 s instead of 70 s. `timing`
        reports the whole batched call under `batch_ms` and the amortised share under `gen_ms`, so a
        per-event figure taken from either stays honest about which one it is.
        """
        import time

        import torch
        from PIL import Image
        self.load()
        if not items:
            return []

        t = time.perf_counter()
        msgs = []
        for images, prompt in items:
            content = [{"type": "image", "image": Image.fromarray(im[:, :, ::-1])}  # BGR -> RGB
                       for im in images]
            content.append({"type": "text", "text": prompt})
            msgs.append([{"role": "user", "content": content}])
        inputs = self._proc.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
            return_tensors="pt", processor_kwargs={"padding": True})
        inputs = {k: (v.to(self._model.device) if hasattr(v, "to") else v)
                  for k, v in inputs.items()}
        prep_ms = (time.perf_counter() - t) * 1e3

        n_in = int(inputs["input_ids"].shape[-1])
        t = time.perf_counter()
        with torch.inference_mode():
            out = self._model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                       do_sample=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        batch_ms = (time.perf_counter() - t) * 1e3

        res: list[tuple[str, dict]] = []
        b = len(items)
        for j in range(b):
            new = out[j][n_in:]
            text = self._proc.decode(new, skip_special_tokens=True)
            n_out = int((new != self._proc.tokenizer.pad_token_id).sum()) if b > 1 else int(new.shape[-1])
            res.append((text, {"prep_ms": round(prep_ms / b, 1), "gen_ms": round(batch_ms / b, 1),
                               "batch_ms": round(batch_ms, 1), "batch": b,
                               "n_input_tokens": n_in, "n_output_tokens": n_out,
                               "ms_per_output_token": round(batch_ms / b / max(1, n_out), 1),
                               "n_images": len(items[j][0])}))
        return res

    def ask(self, images: Sequence[np.ndarray], prompt: str) -> tuple[str, dict]:
        """-> (reply_text, timing/token dict). `images` are BGR numpy frames (OpenCV order)."""
        return self.ask_batch([(images, prompt)])[0]


# ---------------------------------------------------------------- the layer


def review_events(events: Sequence[dict], rows: Sequence[dict], video_path: str | Path,
                  reviewer: VlmReviewer | None = None, *, n_frames: int = N_FRAMES,
                  severities: Sequence[str] | None = None, limit: int | None = None,
                  batch: int = BATCH, attach: bool = True, progress: bool = True,
                  on_verdict: Callable[[dict, int, int], None] | None = None) -> list[dict]:
    """Ask the VLM about each event. -> list of verdict dicts (also attached as ev["vlm"]).

    `severities` restricts which events are worth the GPU time (e.g. ("high","med")) -- the cheapest
    optimisation available, since tier 1's low-severity tail is both the largest group and the least
    likely to reward a look. `batch` groups events into one `generate` call (optimisation 2).

    `on_verdict(verdict, done, total)` fires as each verdict lands, so a caller can stream results
    instead of waiting for the whole set. It exists because at ~1 s per event a 30-event clip is 30
    seconds of silence otherwise, and a reviewer watching a blank screen cannot tell a slow model
    from a hung one.
    """
    import cv2
    reviewer = reviewer or VlmReviewer()
    by_sid = index_rows_by_sid(rows)

    todo = [e for e in events
            if severities is None or e.get("severity") in severities]
    todo.sort(key=lambda e: -float(e.get("confidence") or 0))
    if limit:
        todo = todo[:limit]

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {video_path}")

    # Crop every event first (cheap, CPU, one sequential pass over the file), then batch the GPU
    # work. Interleaving decode with generate would serialise the two for no benefit.
    out: list[dict] = []
    pending: list[tuple[dict, list, list]] = []
    for ev in todo:
        imgs, boxes = [], []
        for r in pick_frames(ev, by_sid.get(int(ev["sid"]), []), n=n_frames):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(r.get("f", 0)))
            ok, frame = cap.read()
            if not ok:
                continue
            c, box = crop_student(frame, r)
            if c.size and min(c.shape[:2]) >= MIN_CROP_PX:
                imgs.append(c)
                boxes.append(box)
        if not imgs:
            v = {"id": ev["id"], "answer": "no_frames",
                 "note": "no cached row with a usable box inside the event window"}
            out.append(v)
            if attach:
                ev["vlm"] = v
            continue
        pending.append((ev, imgs, boxes))
    cap.release()

    done = 0
    for i in range(0, len(pending), max(1, batch)):
        chunk = pending[i:i + max(1, batch)]
        replies = reviewer.ask_batch([(imgs, _build_prompt(ev, len(imgs)))
                                      for ev, imgs, _ in chunk])
        for (ev, imgs, boxes), (text, tm) in zip(chunk, replies):
            v = parse_verdict(text)
            v.update({"id": ev["id"], "pattern": ev.get("pattern"), "sid": ev.get("sid"),
                      "tier1_confidence": ev.get("confidence"), "severity": ev.get("severity"),
                      "n_frames": len(imgs), "crop_boxes": boxes, "timing": tm})
            out.append(v)
            if attach:
                ev["vlm"] = {k2: v[k2] for k2 in ("answer", "confidence", "visible", "reason")
                             if k2 in v}
            done += 1
            if on_verdict is not None:
                on_verdict(v, done, len(pending))
            if progress:
                print(f"  [{done}/{len(pending)}] {ev['id']} {ev.get('pattern','?'):22} "
                      f"-> {str(v.get('answer')):9} conf={v.get('confidence')} "
                      f"({tm['gen_ms']:.0f} ms amortised, {tm['n_input_tokens']} in / "
                      f"{tm['n_output_tokens']} out)")
    return out


def agreement_summary(verdicts: Sequence[dict]) -> dict:
    """How often the VLM backed tier 1 up. Descriptive only -- this is not an accuracy measure,
    because neither layer is ground truth (see events.py on the absence of frame-level labels)."""
    from collections import Counter
    c = Counter(v.get("answer") for v in verdicts)
    n = sum(c.values()) or 1
    return {"n": sum(c.values()), "by_answer": dict(c),
            "frac_yes": round(c.get("yes", 0) / n, 3),
            "frac_no": round(c.get("no", 0) / n, 3),
            "frac_unclear": round(c.get("unclear", 0) / n, 3),
            "frac_unusable": round((c.get("parse_error", 0) + c.get("no_frames", 0)) / n, 3)}
