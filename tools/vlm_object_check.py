"""tools/vlm_object_check.py -- T5: does the VLM see the thing tier 1 is blind to?

    python tools/vlm_object_check.py --video-dir ../Test_dataset

WHY THIS TEST EXISTS. `tools/vlm_verify.py` T3 compares flagged moments against calm moments of the
SAME student inside ONE clip, and on this footage it finds no separation. That result is real, but it
cannot distinguish two very different explanations:

  (a) the model cannot see anything useful, or
  (b) the model sees fine, and the EVIDENCE it is handed does not contain tier 1's signal.

(b) is the likely one. Tier 1 fires on KINEMATICS -- a deviation in MAD units against that student's
own rolling baseline. Three still crops taken at t0 / peak / t1 of a 3-second window do not carry
"this movement was unusual for this person": a still of a student mid-lean and a still of the same
student leaning calmly 40 seconds later are, as pixels, nearly the same image. So T3 asks the model
to confirm something its input does not contain, and the honest reading of a null result there is
"wrong evidence for the question", not "blind model".

WHAT THIS TEST DOES INSTEAD. It asks a question whose answer IS in a still frame, and which tier 1
provably cannot answer at all: IS A PHONE VISIBLE? Pose geometry cannot see objects -- that is stated
in `pipeline/vlm_review.py` as the entire reason this layer exists -- so any signal here is signal
tier 1 could never have produced.

THE GROUND TRUTH IS EXTERNAL, WHICH IS WHAT MAKES THIS WORTH RUNNING. It is not another model's
output. The dataset's own filenames say which clips contain a phone:

    01.Candidate was found using a mobile phone ...   -> phone
    02.Candidate was found using a mobile phone ...   -> phone
    03.CCTV Mobile Usage                             -> phone
    04.CCTV Candidate Talking                        -> no phone
    Seat No. 12 was seen taking a piece of paper ...  -> no phone

Clip-level labels are the only labels this dataset has; `pipeline/events.py` records that no
frame-level ground truth exists. So the measurement is clip-level: is the phone-yes rate higher on
the three phone clips than on the two non-phone clips?

TWO REASONS THE PER-EVENT RATE IS DILUTED, BOTH EXPECTED, NEITHER A BUG:
  1. ONE candidate in a hall of nine has the phone, but tier 1 flags events for MANY students. Most
     crops we ask about are of innocent people, and "no" is the correct answer for them.
  2. Tier 1's events need not coincide with the seconds the phone is actually out of a pocket.
So a per-event rate near 1.0 is not the target and would be a red flag. The operational question is
the clip-level one -- does ANY reviewed crop in this clip surface a phone -- which is reported
separately as `any_yes`. Both are printed; neither is presented as accuracy.

WHAT A HUMAN AUDIT OF THE POSITIVES FOUND, AND IT MATTERS MORE THAN THE AGGREGATE. The run separates
(phone clips 0.444 vs non-phone 0.125, `any_yes` 3/3 vs 1/2, hero_seat12 clean at 0/8). But `--dump-yes`
saves the crops, and I opened 6 of the 12 positives. The verdicts hold up better than the REASONS do:

  c03_mobile ev0002  sid6   dark object held in hand, head down over it       -> looks like a real phone
  c02_phone  ev0021  sid11  hand raised to ear/face, small dark object        -> plausible, phone posture
  c04_talking ev0035 sid3   light rectangular object in hand, frame 3         -> genuinely ambiguous
  c03_mobile ev0005  sid6   "orange phone in left hand" is an ORANGE CARD     -> WRONG OBJECT
  c01_phone  ev0002  sid10  "phone on desk surface" -- desk looks empty       -> not confirmable
  c04_talking ev0027 sid4   "small rectangular object" -- hands merely cupped -> looks like a miss

Two consequences, and neither is optional:

1. THE `reason` AND `visible` TEXT IS A CLAIM, NOT A FINDING. Half of what I checked cites an object
   I could not confirm at this resolution, including one confident "orange phone" that is a seat card.
   So no UI may print that sentence as if it were established. It has to appear next to the crop it
   came from, so the human checks the pixels -- which is also why this tool dumps them.
2. THE CLIP-LEVEL SIGNAL IS PARTLY RIGHT-FOR-THE-WRONG-REASON. sid6 is the phone user in c03 and the
   model flags him 5 times, but at least one of those five rests on a card. Separation this real is
   still worth having; "0.319 gap" as a headline accuracy number would not be honest.

AND ONE FLAT DEFECT: across all 38 events the model answered "unclear" ZERO times, despite the prompt
telling it to when the hands are hidden or the crop is blurry. It always commits. On CCTV this poor,
that is miscalibration, and it is the reason `confidence` (0.8-0.95 on every positive above,
including the card) should not be surfaced as a probability.
"""

from __future__ import annotations

import argparse
import json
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
                                 _schema_line, crop_student,
                                 index_rows_by_sid, parse_verdict, pick_frames)

# out_dir -> has a phone in it, per the dataset filename (see module docstring)
CLIPS = [
    ("c01_phone", True),
    ("c02_phone", True),
    ("c03_mobile", True),
    ("c04_talking", False),
    ("hero_seat12", False),
]

# Patterns where a phone would plausibly be in frame if one were in use. Asking the phone question of
# a SEAT_VACATED or PROXIMITY_PAIR event would just add crops in which nobody expects a phone, which
# would dilute the rate without testing anything.
HAND_PATTERNS = ("HAND_CONCEALED", "HAND_TO_HEAD", "HEAD_DOWN_SUSTAINED",
                 "POSTURE_SHIFT_ABRUPT", "WRIST_CONF_COLLAPSE", "PHONE_SUSPECTED")

def phone_prompt(n_imgs: int) -> str:
    """The question. A function, not a `.format` template -- `_schema_line()` is literal JSON, so
    braces in it would collide with `str.format`. Build the text, then append the schema."""
    return (
        f"You are reviewing CCTV from a computer-based exam hall. {n_imgs} cropped image"
        f"{'s' if n_imgs != 1 else ''} of the same candidate are shown in time order.\n\n"
        "Question: Is a MOBILE PHONE visible -- in the candidate's hand, on the desk, or in their "
        "lap?\n\n"
        "Look carefully at the hands and the lap. Do NOT count the exam computer's monitor, "
        "keyboard, mouse, papers or pens -- those are all normal equipment and are 'no'. Most "
        'candidates do not have a phone, so "no" is the most common correct answer. If the crop is '
        'too blurry or the hands are hidden, answer "unclear" -- do not guess.\n\n'
        + _schema_line()
    )


def review_clip(rev: VlmReviewer, out_dir: Path, video: Path, *, limit: int,
                n_frames: int = 3, batch: int = BATCH, dump_dir: Path | None = None) -> dict:
    """Ask the phone question of this clip's hand-related events. -> per-clip summary.

    `dump_dir` writes the crops behind every "yes" to disk. That is not a debugging nicety: a
    clip-level label says WHICH violation was recorded, not that nothing else is in the hall, so a
    "yes" on a clip labelled otherwise cannot be scored as a false positive without looking at the
    pixels. Dumping them is what makes that check possible instead of assumed.
    """
    rows, meta = read_signals(str(out_dir))
    events = json.loads((out_dir / "events.json").read_text(encoding="utf-8"))["events"]
    by_sid = index_rows_by_sid(rows)

    todo = [e for e in events if e.get("pattern") in HAND_PATTERNS]
    todo.sort(key=lambda e: -float(e.get("confidence") or 0))
    todo = todo[:limit]

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    jobs = []
    for ev in todo:
        imgs = []
        for r in pick_frames(ev, by_sid.get(int(ev["sid"]), []), n=n_frames):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(r.get("f", 0)))
            ok, fr = cap.read()
            if not ok:
                continue
            c, _ = crop_student(fr, r)
            if c.size and min(c.shape[:2]) >= MIN_CROP_PX:
                imgs.append(c)
        if imgs:
            jobs.append((ev, imgs))
    cap.release()

    recs, gen = [], []
    for i in range(0, len(jobs), max(1, batch)):
        chunk = jobs[i:i + max(1, batch)]
        replies = rev.ask_batch([(imgs, phone_prompt(len(imgs))) for _, imgs in chunk])
        for (ev, imgs), (txt, tm) in zip(chunk, replies):
            v = parse_verdict(txt)
            rec = {"id": ev["id"], "pattern": ev.get("pattern"), "sid": ev.get("sid"),
                   "t0": ev.get("t0"), "answer": v.get("answer"),
                   "confidence": v.get("confidence"), "visible": v.get("visible"),
                   "reason": v.get("reason"), "n_frames": len(imgs)}
            if dump_dir is not None and v.get("answer") == "yes":
                dump_dir.mkdir(parents=True, exist_ok=True)
                h = max(c.shape[0] for c in imgs)
                strip = np.hstack([cv2.resize(c, (int(c.shape[1] * h / c.shape[0]), h))
                                   for c in imgs])
                p = dump_dir / f"{out_dir.name}_{ev['id']}_sid{ev.get('sid')}.png"
                cv2.imwrite(str(p), strip)
                rec["crop_png"] = str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)
            recs.append(rec)
            gen.append(tm["gen_ms"])

    n = len(recs) or 1
    yes = [r for r in recs if r["answer"] == "yes"]
    return {
        "out_dir": out_dir.name, "clip": video.name,
        "n_events_asked": len(recs), "n_hand_events_available": len(todo),
        "yes": len(yes), "no": sum(1 for r in recs if r["answer"] == "no"),
        "unclear": sum(1 for r in recs if r["answer"] == "unclear"),
        "unusable": sum(1 for r in recs if r["answer"] in ("parse_error", None)),
        "yes_rate": round(len(yes) / n, 3),
        "any_yes": bool(yes),
        "gen_ms_p50": round(st.median(gen), 1) if gen else None,
        "records": recs,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reports-dir", type=Path, default=REPO / "reports" / "behaviour")
    ap.add_argument("--video-dir", type=Path, default=REPO.parent / "Test_dataset")
    ap.add_argument("--limit", type=int, default=8, help="hand-related events per clip")
    ap.add_argument("--json-out", type=Path, default=REPO / "reports/latency/vlm_object_check.json")
    ap.add_argument("--dump-yes", type=Path, default=REPO / "reports/_verify/phone_yes",
                    help="save the crops behind every yes so a human can check them")
    a = ap.parse_args()

    rev = VlmReviewer()
    rev.load()
    print(f"model loaded in {rev.load_s}s")
    print(f"asking: is a phone visible?  (top {a.limit} hand-related events per clip)\n")

    t0 = time.perf_counter()
    out = []
    for name, has_phone in CLIPS:
        d = a.reports_dir / name
        if not (d / "events.json").exists():
            print(f"  {name}: no events.json, skipped")
            continue
        clip = json.loads((d / "manifest.json").read_text(encoding="utf-8"))["clip"]
        r = review_clip(rev, d, a.video_dir / clip, limit=a.limit, dump_dir=a.dump_yes)
        r["ground_truth_phone"] = has_phone
        out.append(r)
        tag = "PHONE" if has_phone else "no phone"
        print(f"  {name:14} [{tag:8}] {r['yes']:2}/{r['n_events_asked']:2} yes "
              f"(rate {r['yes_rate']:.2f})  any_yes={r['any_yes']}")
        for rec in [x for x in r["records"] if x["answer"] == "yes"]:
            print(f"       yes: {rec['id']} {str(rec['pattern'])[:20]:20} "
                  f"conf={rec['confidence']} '{(rec.get('visible') or '')[:52]}'")

    ph = [r for r in out if r["ground_truth_phone"]]
    no = [r for r in out if not r["ground_truth_phone"]]
    pr = round(st.fmean([r["yes_rate"] for r in ph]), 3) if ph else None
    nr = round(st.fmean([r["yes_rate"] for r in no]), 3) if no else None
    summary = {
        "phone_clips": len(ph), "non_phone_clips": len(no),
        "mean_yes_rate_phone": pr, "mean_yes_rate_non_phone": nr,
        "yes_rate_gap": round(pr - nr, 3) if (pr is not None and nr is not None) else None,
        "clip_level_any_yes_phone": f"{sum(1 for r in ph if r['any_yes'])}/{len(ph)}",
        "clip_level_any_yes_non_phone": f"{sum(1 for r in no if r['any_yes'])}/{len(no)}",
        "separates": bool(pr is not None and nr is not None and pr > nr),
        "wall_s": round(time.perf_counter() - t0, 1),
        "peak_vram_gb": rev.vram_gb(), "model_load_s": rev.load_s,
    }
    print(f"\n  phone clips     mean yes-rate {summary['mean_yes_rate_phone']}  "
          f"any_yes {summary['clip_level_any_yes_phone']}")
    print(f"  non-phone clips mean yes-rate {summary['mean_yes_rate_non_phone']}  "
          f"any_yes {summary['clip_level_any_yes_non_phone']}")
    print(f"  gap {summary['yes_rate_gap']}   separates: {summary['separates']}")
    print(f"  {summary['wall_s']}s wall, peak VRAM {summary['peak_vram_gb']} GB")

    a.json_out.parent.mkdir(parents=True, exist_ok=True)
    a.json_out.write_text(json.dumps({"model": rev.model_id, "summary": summary, "clips": out},
                                     indent=1), encoding="utf-8")
    print(f"\nwrote {a.json_out}")


if __name__ == "__main__":
    main()
