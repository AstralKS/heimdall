"""tools/analyze_clip.py -- the single entrypoint: one video in, a reviewable alert set out.

    python tools/analyze_clip.py <video> --out reports/behaviour/<tag>
    python tools/analyze_clip.py <video> --out <dir> --reuse      # skip pass A if cached

    from tools.analyze_clip import analyze
    result = analyze("clip.mkv", "out/")   # -> {"events_json", "annotated", "stills", ...}

This is deliberately ONE function with no notebook steps in the middle, because the upload UI that
comes later must be able to call exactly this and get back a finished directory.

    video -> [pass A] signals.jsonl -> [pass B] baseline -> patterns -> correlate
          -> events.json + evidence clips + marked stills + annotated.mp4

Pass A is the only expensive step (~0.14-0.30 s/frame) and the only one that needs the GPU. Pass B
is about a second. `--reuse` skips pass A when a `signals.jsonl` is already cached in the output
directory, which is what makes threshold iteration on a finished clip effectively free.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from pipeline.baseline import zscores                                  # noqa: E402
from pipeline.correlate import correlate                               # noqa: E402
from pipeline.events import (EVIDENCE_POST_S, EVIDENCE_PRE_S, assign_ids,  # noqa: E402
                             cut_evidence, cv2_available, mark_still,
                             write_events_json)
from pipeline.patterns import required_signals, scan_all               # noqa: E402
from pipeline.signals import coverage_report, read_signals, scan, write_signals  # noqa: E402


def best_device() -> str:
    """'0' for the first CUDA GPU, else 'cpu'.

    Worth choosing rather than defaulting: the README measures local CPU p50 at 3.709 s and p95 at
    12.591 s per window against a 10 s ceiling -- CPU FAILS that ceiling, GPU does not. signals.scan
    defaults to 'cpu', so leaving this to the default would silently pick the slow path on a machine
    that has a GPU.
    """
    try:
        import torch
        return "0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def analyze(video: str | Path, out_dir: str | Path, *, sig_hz: float = 5.0, imgsz: int = 960,
            device: str | None = None, reuse: bool = False, evidence: bool = True,
            annotate: bool = True, stills: int = 8, progress: int = 200,
            proof: bool = False, phone_weights: str | None = None) -> dict:
    """Run the whole front-camera pipeline on one clip. -> manifest dict of what was produced.

    `proof=True` swaps the two rendered artefacts -- annotated.mp4 and the per-event evidence clips
    -- for their proof-overlay variants: the same output, but with the perception models (pose
    skeleton, head box, gaze, size-gated object layer, motion trails) drawn live underneath the
    alert layer. That is the difference between a clip that asserts a finding and one that shows the
    model output the finding was read from. It costs a second GPU pass over the rendered frames, so
    it is off by default and the plain cv2-only path stays the default for a fast run.
    """
    video = Path(video)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not video.exists():
        raise FileNotFoundError(video)

    timings: dict[str, float] = {}

    # ---- pass A (expensive, cacheable) -------------------------------------------------
    cached = (out / "signals.jsonl").exists() and (out / "signals_meta.json").exists()
    if reuse and cached:
        rows, meta = read_signals(str(out))
        timings["pass_a_s"] = 0.0
        print(f"pass A reused from {out}")
    else:
        dev = device or best_device()
        print(f"pass A: scanning {video.name} on device={dev} imgsz={imgsz} sig_hz={sig_hz}")
        t = time.time()
        rows, meta = scan(str(video), sig_hz=sig_hz, imgsz=imgsz, device=dev, progress=progress)
        timings["pass_a_s"] = round(time.time() - t, 2)
        write_signals(rows, meta, str(out))
        (out / "coverage.json").write_text(
            json.dumps(coverage_report(rows, meta), indent=1), encoding="utf-8")
        print(f"pass A: {len(rows)} rows in {timings['pass_a_s']:.1f}s -> {out}")

    # ---- pass B (cheap, where all iteration happens) ------------------------------------
    t = time.time()
    zs = zscores(rows, meta, signals=required_signals())
    events = scan_all(rows, zs, meta)
    events = correlate(events, meta, rows)
    assign_ids(events)
    timings["pass_b_s"] = round(time.time() - t, 2)

    # ---- evidence + log ------------------------------------------------------------------
    # One PerceptionRunner, shared by the evidence clips and the annotated render below, so the
    # models load once for the whole proof pass rather than once per artefact.
    proof_runner = None
    proof_stats: dict = {}
    if proof and cv2_available():
        from pipeline.proof_overlay import PerceptionRunner
        proof_runner = PerceptionRunner(REPO, phone_weights=phone_weights, imgsz=imgsz, device=device)

    n_clips = n_stills = 0
    if evidence and cv2_available():
        t = time.time()
        if proof:
            from pipeline.proof_overlay import cut_evidence_proof
            est: dict = {}
            n_clips = cut_evidence_proof(events, video, out, rows, meta, runner=proof_runner,
                                         phone_weights=phone_weights, imgsz=imgsz,
                                         pre_s=EVIDENCE_PRE_S, post_s=EVIDENCE_POST_S, stats=est)
            proof_stats["evidence"] = est
        else:
            n_clips = cut_evidence(events, video, out)
        n_stills = mark_still(events, rows, video, out)
        timings["evidence_s"] = round(time.time() - t, 2)

    events_json = write_events_json(events, meta, out, clip_name=video.name, rows=rows)

    # ---- annotated video + image slides ---------------------------------------------------
    annotated = None
    slide_paths: list[str] = []
    if annotate and cv2_available():
        try:
            from pipeline.alert_overlay import render, render_stills
        except ImportError:
            print("annotate skipped: pipeline/alert_overlay.py not available yet")
        else:
            t = time.time()
            if proof:
                # annotated.mp4 gets the same live-model treatment as the evidence clips, via the
                # one function that renders both. Stills stay on the cv2-only alert overlay -- the
                # user asked for the models on the video and the clips, and stills are a later nicety.
                from pipeline.proof_overlay import render_proof
                pst: dict = {}
                annotated = str(render_proof(video, rows, events, meta, out / "annotated.mp4",
                                             runner=proof_runner, stats=pst))
                proof_stats["annotated"] = pst
            else:
                annotated = str(render(video, rows, events, meta, out / "annotated.mp4"))
            slide_paths = [str(p) for p in
                           render_stills(video, rows, events, meta, out / "stills", top_n=stills)]
            timings["render_s"] = round(time.time() - t, 2)

    manifest = {
        "clip": video.name,
        "out_dir": str(out),
        "n_events": len(events),
        "events_json": str(events_json),
        "annotated": annotated,
        "stills": slide_paths,
        "evidence_clips": n_clips,
        "evidence_stills": n_stills,
        "evidence_proof": bool(proof),
        "timings_s": timings,
        "device": device or best_device(),
    }
    if proof_stats:
        manifest["proof_stats"] = proof_stats
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("video", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sig-hz", type=float, default=5.0)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--device", default=None, help="'0' for GPU, 'cpu'. Default: auto.")
    ap.add_argument("--reuse", action="store_true", help="skip pass A if signals.jsonl is cached")
    ap.add_argument("--no-evidence", action="store_true")
    ap.add_argument("--no-annotate", action="store_true")
    ap.add_argument("--stills", type=int, default=8)
    ap.add_argument("--proof", action="store_true",
                    help="draw the perception models (pose/gaze/objects/motion) live on the "
                         "annotated render AND the evidence clips. Costs a second GPU pass.")
    ap.add_argument("--phone-weights", default="weights/phone/phone_v8n_indusv.pt",
                    help="object detector for the proof layer (repo-relative). Shown dashed and "
                         "size-gated, never trusted by a rule. Ignored without --proof.")
    a = ap.parse_args()

    phone_weights = a.phone_weights if a.proof else None
    if a.proof and not (REPO / phone_weights).exists():
        print(f"note: --phone-weights {phone_weights} not found; proof layer runs pose-only")
        phone_weights = None

    m = analyze(a.video, a.out, sig_hz=a.sig_hz, imgsz=a.imgsz, device=a.device, reuse=a.reuse,
                evidence=not a.no_evidence, annotate=not a.no_annotate, stills=a.stills,
                proof=a.proof, phone_weights=phone_weights)

    print("\n" + "=" * 70)
    print(f"clip        {m['clip']}")
    print(f"events      {m['n_events']}")
    print(f"log         {m['events_json']}")
    print(f"annotated   {m['annotated']}{'  (proof overlay)' if m['evidence_proof'] else ''}")
    print(f"stills      {len(m['stills'])}")
    print(f"evidence    {m['evidence_clips']} clips, {m['evidence_stills']} stills"
          f"{'  (proof overlay)' if m['evidence_proof'] else ''}")
    print(f"device      {m['device']}")
    print(f"timings     {m['timings_s']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
