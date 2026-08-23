"""tools/vlm_verify.py -- does the VLM layer actually help, and what does it cost?

    python tools/vlm_verify.py --out-dir reports/behaviour/hero_seat12 \
        --video "../Test_dataset/Seat No. 12 was seen taking a piece of paper from the desk.mkv"

FOUR TESTS, IN INCREASING ORDER OF WHAT THEY WOULD COST US TO GET WRONG.

  T1  CAN IT SEE AT ALL?  Person-present vs person-absent crops, where the ground truth is tier 1's
      OWN pose detections. Absent crops are sampled from regions that intersect NO detected person
      box on that frame. If a 2B model on a 6 GB laptop GPU cannot answer "is there a person here"
      on these crop sizes, then nothing else it says about posture or objects is worth reading, and
      every later test would be measuring noise. This test is first because it can invalidate the
      other three.

  T2  IS IT REPRODUCIBLE?  The same crop asked twice must return the same answer, because decoding
      is greedy -- and the batch-4 fast path must return the same answer as batch 1, because that is
      the only thing that makes the speedup free. An audit trail whose wording changes on re-run, or
      changes depending on how many events happened to be queued alongside it, is not an audit trail.

  T3  DOES IT DISCRIMINATE?  THE TEST THAT DECIDES WHETHER THIS LAYER IS WORTH SHIPPING. Flagged
      crops (event peaks) versus CONTROL crops -- the same students, at times when no event is open.
      Both arms get the REAL production prompt, `_build_prompt`, byte for byte: the control arm is
      told the same pattern was flagged over the same span, which is false for that moment. That is
      deliberate. It asks the only question that matters -- given identical suggestive framing, does
      the model's answer follow the PIXELS? A reviewer that answers "yes" at the same rate on both is
      a rubber stamp that adds zero information no matter how fluent its reasoning reads. The
      separation between the two rates IS the value of the layer.

  T4  WHAT DOES IT COST?  Per-event latency, token counts and peak VRAM, for docs/LATENCY.md.

WHAT THIS CANNOT MEASURE, STATED PLAINLY. There is no frame-level ground truth for cheating on these
clips (the filenames name a violation but not the second it happens -- events.py says so). So T3
measures DISCRIMINATION, not accuracy: it shows the VLM responds to the difference between flagged
and calm moments, and it cannot show that the flagged moments were really misconduct. Reporting a
precision number here would be inventing one. T1 is the only test with hard ground truth, and that
ground truth is a pose model, not a human.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics as st
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import cv2                                                              # noqa: E402
import numpy as np                                                      # noqa: E402

from pipeline.signals import read_signals                               # noqa: E402
from pipeline.vlm_review import (BATCH, MIN_CROP_PX, VlmReviewer,       # noqa: E402
                                 _build_prompt, _schema_line,
                                 agreement_summary, crop_student,
                                 index_rows_by_sid, parse_verdict,
                                 review_events, PATTERN_QUESTION, DEFAULT_QUESTION)

PRESENCE_PROMPT = (
    "Look at this cropped CCTV image from an exam hall.\n\n"
    "Is there at least one PERSON visible in this image?\n\n"
    "Answer honestly -- many of these crops show only empty desks, chairs, monitors or floor, and "
    '"no" is a common correct answer.\n\n'
    + _schema_line()
)


def _boxes_at_frame(rows, f: int) -> list[tuple[float, float, float, float]]:
    out = []
    for r in rows:
        if int(r.get("f", -1)) != f:
            continue
        bh = float(r.get("box_h_px") or 0)
        if bh <= 0 or r.get("cx_px") is None:
            continue
        bw = bh * float(r.get("aspect") or 0.6)
        cx, cy = float(r["cx_px"]), float(r["cy_px"])
        out.append((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))
    return out


def _overlaps(a, boxes, margin: float = 0.10) -> bool:
    """Any intersection at all, with the person boxes grown by `margin`, counts as overlap."""
    ax0, ay0, ax1, ay1 = a
    for bx0, by0, bx1, by1 in boxes:
        w, h = bx1 - bx0, by1 - by0
        bx0, by0, bx1, by1 = bx0 - w * margin, by0 - h * margin, bx1 + w * margin, by1 + h * margin
        if ax0 < bx1 and bx0 < ax1 and ay0 < by1 and by0 < ay1:
            return True
    return False


def t1_can_it_see(rev: VlmReviewer, rows, video: str, n_each: int = 6) -> dict:
    """Person-present vs person-absent crops, ground truth = tier 1's pose detections."""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frames = sorted({int(r.get("f", -1)) for r in rows if int(r.get("f", -1)) >= 0})
    frames = frames[len(frames) // 5: -1] or frames                    # skip the near-black lead-in

    present: list[np.ndarray] = []
    absent: list[np.ndarray] = []
    rng = np.random.RandomState(0)                                     # fixed: test must be re-runnable

    for f in frames[::max(1, len(frames) // (n_each * 4))]:
        if len(present) >= n_each and len(absent) >= n_each:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, frame = cap.read()
        if not ok:
            continue
        boxes = _boxes_at_frame(rows, f)
        if not boxes:
            continue

        if len(present) < n_each:
            r = next((r for r in rows if int(r.get("f", -1)) == f and r.get("box_h_px")), None)
            if r is not None:
                c, _ = crop_student(frame, r)
                if c.size and min(c.shape[:2]) >= MIN_CROP_PX:
                    present.append(c)

        # absent: a crop of typical person size that touches no detected person box
        if len(absent) < n_each:
            bh = float(np.median([b[3] - b[1] for b in boxes]))
            bw = bh * 0.6
            for _ in range(60):
                x0 = rng.randint(0, max(1, int(W - bw)))
                y0 = rng.randint(0, max(1, int(H - bh)))
                cand = (x0, y0, x0 + bw, y0 + bh)
                if not _overlaps(cand, boxes):
                    c = frame[int(y0):int(y0 + bh), int(x0):int(x0 + bw)]
                    if c.size and min(c.shape[:2]) >= MIN_CROP_PX:
                        absent.append(c)
                    break
    cap.release()

    rec = []
    todo = [("person", c) for c in present] + [("empty", c) for c in absent]
    for i in range(0, len(todo), BATCH):
        chunk = todo[i:i + BATCH]
        for (label, c), (txt, tm) in zip(chunk, rev.ask_batch([(([c]), PRESENCE_PROMPT)
                                                              for _, c in chunk])):
            v = parse_verdict(txt)
            rec.append({"truth": label, "answer": v.get("answer"), "conf": v.get("confidence"),
                        "visible": v.get("visible"), "crop_hw": list(c.shape[:2]),
                        "gen_ms": tm["gen_ms"]})

    p = [r for r in rec if r["truth"] == "person"]
    e = [r for r in rec if r["truth"] == "empty"]
    tp = sum(1 for r in p if r["answer"] == "yes")
    tn = sum(1 for r in e if r["answer"] == "no")
    n = len(p) + len(e)
    return {
        "n_person": len(p), "n_empty": len(e),
        "person_said_yes": tp, "empty_said_no": tn,
        "recall_person": round(tp / len(p), 3) if p else None,
        "specificity_empty": round(tn / len(e), 3) if e else None,
        "accuracy": round((tp + tn) / n, 3) if n else None,
        "records": rec,
    }


def t2_determinism(rev: VlmReviewer, rows, video: str, reps: int = 2) -> dict:
    """Greedy must repeat itself, AND the batch-4 fast path must agree with batch 1.

    The second half is what licenses `BATCH=4` in vlm_review.py. If batching changed answers, the
    3.3x would be bought with silent corruption, which is not a trade worth making for a component
    whose output goes in front of a human reviewer.
    """
    cap = cv2.VideoCapture(video)
    fs = sorted({int(r.get("f", -1)) for r in rows if int(r.get("f", -1)) >= 0})
    crops: list[np.ndarray] = []
    for f in fs[len(fs) // 4::max(1, len(fs) // 8)]:
        if len(crops) >= 4:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, frame = cap.read()
        if not ok:
            continue
        r = next((r for r in rows if int(r.get("f", -1)) == f and r.get("box_h_px")), None)
        if r is None:
            continue
        c, _ = crop_student(frame, r)
        if c.size and min(c.shape[:2]) >= MIN_CROP_PX:
            crops.append(c)
    cap.release()
    if not crops:
        return {"error": "could not read a usable crop"}

    outs = [rev.ask([crops[0]], PRESENCE_PROMPT)[0].strip() for _ in range(reps)]
    single = [rev.ask([c], PRESENCE_PROMPT)[0].strip() for c in crops]
    batched = [t.strip() for t, _ in rev.ask_batch([([c], PRESENCE_PROMPT) for c in crops])]
    same_text = sum(1 for a, b in zip(single, batched) if a == b)
    # The ANSWER is what gets recorded and shown to a reviewer; the wording is commentary. Report
    # both, because conflating them would either overstate reproducibility or condemn a usable
    # speedup for cosmetic drift.
    same_ans = sum(1 for a, b in zip(single, batched)
                   if parse_verdict(a).get("answer") == parse_verdict(b).get("answer"))
    return {"reps": reps, "identical": len(set(outs)) == 1,
            "n_crops": len(crops), "batch": len(crops),
            "batch_text_matches": f"{same_text}/{len(crops)}",
            "batch_text_identical": same_text == len(crops),
            "batch_answer_matches": f"{same_ans}/{len(crops)}",
            "batch_answer_identical": same_ans == len(crops),
            "first_80_chars": outs[0][:80]}


def _calm_rows(rows, sid: int, events, by_sid) -> list[dict]:
    """Rows for this student at times when NO event of theirs is open (+/-2 s guard band)."""
    spans = [(float(e["t0"]) - 2.0, float(e["t1"]) + 2.0)
             for e in events if int(e["sid"]) == sid]
    out = []
    for r in by_sid.get(sid, []):
        t = float(r["t"])
        if not any(a <= t <= b for a, b in spans) and r.get("box_h_px"):
            out.append(r)
    return out


def t3_discrimination(rev: VlmReviewer, rows, events, video: str, n: int = 8,
                      n_frames: int = 3) -> dict:
    """Flagged peaks vs calm controls for the SAME students, identical prompt. The decisive test."""
    from pipeline.vlm_review import pick_frames
    by_sid = index_rows_by_sid(rows)
    cap = cv2.VideoCapture(video)

    ranked = sorted(events, key=lambda e: -float(e.get("confidence") or 0))
    chosen = ranked[:n]

    def crops_from(rws):
        imgs = []
        for r in rws:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(r.get("f", 0)))
            ok, fr = cap.read()
            if not ok:
                continue
            c, _ = crop_student(fr, r)
            if c.size and min(c.shape[:2]) >= MIN_CROP_PX:
                imgs.append(c)
        return imgs

    # Crop both arms first (sequential file reads), then batch the GPU work.
    jobs: list[tuple[dict, list]] = []
    for ev in chosen:
        sid = int(ev["sid"])
        fi = crops_from(pick_frames(ev, by_sid.get(sid, []), n=n_frames))
        if fi:
            jobs.append(({"arm": "flagged", "id": ev["id"], "ev": ev,
                          "pattern": ev.get("pattern"), "sid": sid}, fi))

        calm = _calm_rows(rows, sid, events, by_sid)
        if len(calm) >= n_frames:
            idx = np.linspace(0, len(calm) - 1, n_frames).astype(int)
            ci = crops_from([calm[i] for i in idx])
            if ci:
                # SAME event dict -> `_build_prompt` renders byte-identically for both arms. Only
                # the pixels differ, which is the entire point of the control.
                jobs.append(({"arm": "control", "id": ev["id"] + "_ctrl", "ev": ev,
                              "pattern": ev.get("pattern"), "sid": sid}, ci))
    cap.release()

    flagged, control = [], []
    for i in range(0, len(jobs), BATCH):
        chunk = jobs[i:i + BATCH]
        replies = rev.ask_batch([(imgs, _build_prompt(meta["ev"], len(imgs)))
                                 for meta, imgs in chunk])
        for (meta, imgs), (txt, tm) in zip(chunk, replies):
            v = parse_verdict(txt)
            v.update({k: meta[k] for k in ("arm", "id", "pattern", "sid")})
            v.update({"n_frames": len(imgs), "timing": tm})
            (flagged if meta["arm"] == "flagged" else control).append(v)

    def rate(arr, key):
        return round(sum(1 for a in arr if a.get("answer") == key) / len(arr), 3) if arr else None

    fy, cy = rate(flagged, "yes"), rate(control, "yes")
    paired = {f["id"]: f.get("answer") for f in flagged}
    flips = sum(1 for c in control
                if paired.get(c["id"][:-5]) == "yes" and c.get("answer") != "yes")
    # HEURISTIC, and labelled as one: a verdict of "yes" whose own reason contains a negation is
    # self-contradictory. This is a keyword test, so treat it as a smell detector, not a metric --
    # but it is what surfaced 'answer: yes / reason: "hand is visible near mouth, not concealed"'.
    neg = re.compile(r"\b(not|no|nothing|isn't|aren't)\b", re.I)
    conflicts = [r["id"] for r in flagged + control
                 if r.get("answer") == "yes" and neg.search(r.get("reason") or "")]
    return {
        "n_flagged": len(flagged), "n_control": len(control),
        "flagged": {"yes": rate(flagged, "yes"), "no": rate(flagged, "no"),
                    "unclear": rate(flagged, "unclear")},
        "control": {"yes": rate(control, "yes"), "no": rate(control, "no"),
                    "unclear": rate(control, "unclear")},
        "yes_rate_gap": round(fy - cy, 3) if (fy is not None and cy is not None) else None,
        "discriminates": bool(fy is not None and cy is not None and fy > cy),
        "paired_yes_to_not_yes_flips": flips,
        "heuristic_answer_reason_conflicts": conflicts,
        "records": flagged + control,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", required=True, help="dir with cached signals + events.json")
    ap.add_argument("--video", required=True)
    ap.add_argument("--n-see", type=int, default=6)
    ap.add_argument("--n-disc", type=int, default=8)
    ap.add_argument("--n-frames", type=int, default=3)
    ap.add_argument("--json-out", type=Path, default=Path("reports/latency/vlm_verify.json"))
    a = ap.parse_args()

    rows, meta = read_signals(a.out_dir)
    events = json.loads((Path(a.out_dir) / "events.json").read_text(encoding="utf-8"))["events"]
    print(f"{len(rows)} rows, {len(events)} events, video={Path(a.video).name}")

    rev = VlmReviewer()
    t = time.perf_counter()
    rev.load()
    print(f"model loaded in {rev.load_s}s  (peak VRAM {rev.vram_gb()} GB)")

    print("\n--- T1 can it see (person vs empty crops, ground truth = pose detections) ---")
    r1 = t1_can_it_see(rev, rows, a.video, n_each=a.n_see)
    print(f"  person crops: {r1['person_said_yes']}/{r1['n_person']} answered yes "
          f"(recall {r1['recall_person']})")
    print(f"  empty  crops: {r1['empty_said_no']}/{r1['n_empty']} answered no  "
          f"(specificity {r1['specificity_empty']})")
    print(f"  accuracy {r1['accuracy']}")
    for rec in r1["records"][:4]:
        print(f"    [{rec['truth']:6}] -> {rec['answer']:8} '{(rec['visible'] or '')[:60]}'")

    print("\n--- T2 determinism (greedy: same crop twice; batch-4 vs batch-1) ---")
    r2 = t2_determinism(rev, rows, a.video)
    print(f"  same crop twice identical: {r2.get('identical')}")
    print(f"  batch-4 vs batch-1  answer: {r2.get('batch_answer_matches')} "
          f"-> {r2.get('batch_answer_identical')}")
    print(f"  batch-4 vs batch-1  text:   {r2.get('batch_text_matches')} "
          f"-> {r2.get('batch_text_identical')}")

    print(f"\n--- T3 discrimination (top {a.n_disc} events vs calm controls, same students) ---")
    r3 = t3_discrimination(rev, rows, events, a.video, n=a.n_disc, n_frames=a.n_frames)
    print(f"  flagged  n={r3['n_flagged']:2}  yes={r3['flagged']['yes']} "
          f"no={r3['flagged']['no']} unclear={r3['flagged']['unclear']}")
    print(f"  control  n={r3['n_control']:2}  yes={r3['control']['yes']} "
          f"no={r3['control']['no']} unclear={r3['control']['unclear']}")
    print(f"  yes-rate gap: {r3['yes_rate_gap']}   discriminates: {r3['discriminates']}")
    print(f"  paired flips (flagged yes -> control not-yes): {r3['paired_yes_to_not_yes_flips']}")
    for rec in [x for x in r3["records"] if x["arm"] == "flagged"][:5]:
        print(f"    [flagged] {rec['id']} {str(rec.get('pattern'))[:20]:20} -> "
              f"{str(rec.get('answer')):8} '{(rec.get('visible') or '')[:48]}'")
    for rec in [x for x in r3["records"] if x["arm"] == "control"][:5]:
        print(f"    [control] {rec['id']} {str(rec.get('pattern'))[:20]:20} -> "
              f"{str(rec.get('answer')):8} '{(rec.get('visible') or '')[:48]}'")

    # T4: latency from every call made above
    all_t = [r["timing"] for r in r3["records"] if r.get("timing")]
    gen = [t_["gen_ms"] for t_ in all_t]
    prep = [t_["prep_ms"] for t_ in all_t]
    tin = [t_["n_input_tokens"] for t_ in all_t]
    tout = [t_["n_output_tokens"] for t_ in all_t]
    r4 = {
        "n_calls": len(all_t), "n_frames_per_call": a.n_frames,
        "prep_ms": {"p50": round(st.median(prep), 1)} if prep else {},
        "gen_ms": {"p50": round(st.median(gen), 1),
                   "p95": round(sorted(gen)[int(0.95 * (len(gen) - 1))], 1),
                   "max": round(max(gen), 1)} if gen else {},
        "input_tokens_p50": int(st.median(tin)) if tin else None,
        "output_tokens_p50": int(st.median(tout)) if tout else None,
        "ms_per_output_token_p50": round(st.median([t_["ms_per_output_token"] for t_ in all_t]), 1)
        if all_t else None,
        "model_load_s": rev.load_s, "peak_vram_gb": rev.vram_gb(),
    }
    print("\n--- T4 cost per event ---")
    print(f"  {r4['n_calls']} calls, {a.n_frames} frames each")
    print(f"  generate p50 {r4['gen_ms'].get('p50')} ms  p95 {r4['gen_ms'].get('p95')} ms")
    print(f"  tokens: {r4['input_tokens_p50']} in / {r4['output_tokens_p50']} out  "
          f"({r4['ms_per_output_token_p50']} ms per output token)")
    print(f"  load {r4['model_load_s']}s   peak VRAM {r4['peak_vram_gb']} GB")

    doc = {"model": rev.model_id, "video": Path(a.video).name,
           "t1_can_it_see": r1, "t2_determinism": r2, "t3_discrimination": r3, "t4_cost": r4}
    a.json_out.parent.mkdir(parents=True, exist_ok=True)
    a.json_out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(f"\nwrote {a.json_out}")


if __name__ == "__main__":
    main()
