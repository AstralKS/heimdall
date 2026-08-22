"""Phase 2 ON KAGGLE: detect -> track -> stabilise -> seats -> Student_ID -> overlay.

Runs the whole persistent-ID chain on real ExamCheat videos, because the 24 GiB dataset only
exists here. Three questions, one kernel:

  A. A/B STABILISATION -- the same video tracked with stabilize=True and stabilize=False, metrics
     side by side. Phase 2.2 spent its budget on drift compensation on the strength of a measured
     p95 42.8 px / max 138 px first->last-frame drift. If the A/B shows no reduction in ID breaks
     the honest answer is "the drift work bought nothing", and this kernel must say so.

  B. merge_frac SWEEP -- the full table plus the selected value, now including seat_pitch_px and
     seats_per_peak per row. It is the design's only free parameter and real footage has no
     ground-truth seat count. Selection rule: smallest merge_frac reaching the n_seats plateau
     (see sweep_merge_frac for why the run-1 collision rule was replaced).

  C. VISUAL EVIDENCE -- yellow box + Student_ID overlays, drift case first. id_metrics can only
     show that IDs are stable, never that an ID stayed on the same human. Only the stills show that.

RUN 2. Run 1 (10 videos, 30.5 min) found the seat-pitch estimator collapsing under track
fragmentation: `DSC_0030` built 49 seats for ~13 students because pitch was measured as the median
nearest-neighbour distance over track anchors, and at ~4 fragments per student most of those pairs
are two fragments of one seat. corr(pitch, n_track_ids) was -0.670. seats.py now measures pitch only
between tracks that share a frame, and vetoes merging any such pair. Run 1's A/B verdict
("stabilisation hurts by 4.90/video") was also entirely one video -- DSC_0059 contributed +49 and
the other nine were identical -- and was computed on top of those broken seat maps, so it is void
and re-measured here.

`DSC_0030.MOV` is always included when present: 136 px of vertical drift over 906 frames, ~0.7 of
a seat pitch, i.e. the exact case a naive fixed-pixel seat anchor gets wrong.

Outputs: ovl_*.mp4, ovl_*.jpg, phase2_track.json
"""
import json, os, subprocess, sys, time
from pathlib import Path

# Kaggle hands out a T4 (sm_75) or a P100 (sm_60) nondeterministically and its preinstalled torch
# is built sm_70+, so on a P100 every CUDA launch dies with cudaErrorNoKernelImageForDevice while
# torch.cuda.is_available() still returns True. Two runs already died this way. Hide the device.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import cv2
import numpy as np

from pipeline.overlay import write_overlay
from pipeline.seats import assign_student_ids, build_seats, id_metrics
from pipeline.track import is_corrupt, track_video

cv2.setNumThreads(4)
OUT = Path("/kaggle/working")
VID_EXT = {".mov", ".mp4"}
# NO local CORRUPT set here on purpose. build_kernel.py concatenates this file into ONE flat module
# with pipeline/track.py, so a module-level `CORRUPT = ...` here does not sit in a separate namespace
# -- it REBINDS track.py's phase-keyed set, and is_corrupt() then reads the bare name and dies with
# "ValueError: not enough values to unpack" on its first call. Measured, not theorised. The single
# authority is pipeline.track.CORRUPT / is_corrupt, imported above.
PHASES = ("V3", "V4", "V5")
DRIFT_CASE = "DSC_0030.MOV"               # measured worst case: 136 px vertical over 906 frames
MAX_FRAMES, STRIDE = 600, 2               # Kaggle CPU measured 0.297 s/frame for YOLO11n @1280 in
                                          # Phase 1.1, so 10 videos x 2 passes x 300 inferences is
                                          # ~30 min. 600 keeps that safe even if Kaggle runs slower.
# 0.4-0.6 UNDER-merges on the 12-seat / 140 px-pitch stress case; at 4 tracks-per-seat (the
# fragmentation rate measured on DSC_0030) the correct answer is 0.9, and 1.1/1.5 are now safe
# because cannot-link stops a big merge_px from fusing neighbours. Sweep has to reach past 0.9.
MERGE_FRACS = (0.4, 0.5, 0.6, 0.75, 0.9, 1.1)
DEFAULT_MF = 0.9                          # fallback only; the synthetic elbow at 4 frags/seat
N_OVERLAY = 3                             # IO budget: mp4 writing dominates the tail of the run


def bootstrap() -> None:
    """lap is what ultralytics' ByteTrack uses for linear assignment; without it ultralytics
    tries to pip-install itself mid-run, which has no internet guarantee at that point."""
    for mod, pkg in (("ultralytics", "ultralytics"), ("lap", "lap")):
        try:
            __import__(mod)
        except ImportError:
            print(f"installing {pkg} ...", flush=True)
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)


def find_root() -> Path:
    """The mount is NOT /kaggle/input/<slug>: it nests as .../<owner>/<slug>/V3/V3/..."""
    for p in Path("/kaggle/input").rglob("V3"):
        if p.is_dir() and any(q.suffix.lower() in VID_EXT for q in p.rglob("*")):
            return p.parent
    sys.exit("could not locate dataset root")


def vids_of(root: Path, ph: str) -> list[Path]:
    """All videos for a phase, deduped by filename. (The duration audit measured a path multiplicity
    of exactly 1 per phase, so the dedupe is belt-and-braces, not load-bearing -- an earlier comment
    here claimed the nesting yields each file twice, and that was wrong.)

    is_corrupt() is phase-aware: V3/DSC_0163.MOV is healthy (342/342 frames) and only the V5 copy is
    dead, so the old bare-filename skip was throwing away a good video."""
    seen, out = set(), []
    for p in sorted((root / ph).rglob("*")):
        if p.suffix.lower() in VID_EXT and not is_corrupt(p) and p.name not in seen:
            seen.add(p.name)
            out.append(p)
    return out


def sample(per_phase: dict) -> list[tuple[str, Path]]:
    """3 per phase at 1/6, 1/2, 5/6 of the sorted list (spans the range the way detect.py did),
    plus the known worst-case mover wherever it lives."""
    picks = []
    for ph in PHASES:
        v = per_phase[ph]
        picks += [(ph, v[i]) for i in dict.fromkeys(
            [len(v) // 6, len(v) // 2, 5 * len(v) // 6]) if v]
    have = {p.name for _, p in picks}
    if DRIFT_CASE not in have:
        # phases reuse filenames, so stop at the first copy -- one extra video is 2 more passes
        for ph in PHASES:
            hit = [p for p in per_phase[ph] if p.name == DRIFT_CASE]
            if hit:
                picks.append((ph, hit[0]))
                break
    return picks


def sweep_merge_frac(dets: list[dict], n_frames: int) -> tuple[list[dict], float | None]:
    """Full auditable merge_frac table + the selected value.

    Selection rule: the SMALLEST merge_frac that already reaches the sweep's minimum n_seats --
    the elbow of the plateau. Rationale, and why it replaced "largest collision-free value":

    Run 1 used sid_collisions as the selector, on the strength of the synthetic case where it went
    cleanly 0 -> 60 at the onset of over-merging. On real footage it returned None for 6/10 videos
    (no value was collision-free) and `DSC_0030` built 49 seats for ~13 students. Root cause was the
    seat-pitch estimator, now fixed (pipeline/seats.py). With co-occurrence cannot-link constraints,
    two people who share a frame can never be merged at any distance, so collisions no longer vary
    with merge_frac and cannot select it. n_seats does: it falls, then plateaus once every mergeable
    fragment has been absorbed. Verified on the synthetic case at 1/2/4 tracks-per-seat, where the
    elbow lands on 0.2/0.75/0.9 and each gives exactly the true 12 seats.

    Taking the smallest sufficient value rather than the largest also bounds the one risk cannot-link
    does not cover: two fragments of *different* seats whose lifetimes happen never to overlap.
    Collisions are still applied as a hard veto, so if the constraint ever leaks it is caught.
    """
    table = []
    for mf in MERGE_FRACS:
        s = build_seats(dets, merge_frac=mf)
        m = id_metrics(dets, s, n_frames)
        table.append({"merge_frac": mf, "n_seats": s["n_seats"],
                      "seat_pitch_px": round(s["seat_pitch_px"], 1),
                      "sid_collisions": m["sid_collisions"],
                      "peak_concurrent": m["peak_concurrent"],
                      "seats_per_peak": m["seats_per_peak"],
                      "student_id_switches": m["student_id_switches"],
                      "switch_rate": round(m["switch_rate"], 4)})
    ok = [r for r in table if r["sid_collisions"] == 0]
    if not ok:
        return table, None
    floor = min(r["n_seats"] for r in ok)
    return table, min(r["merge_frac"] for r in ok if r["n_seats"] == floor)


def one_pass(p: Path, stabilize: bool) -> tuple[dict, dict, list, dict]:
    tr = track_video(str(p), imgsz=1280, conf=0.25, stride=STRIDE, max_frames=MAX_FRAMES,
                     stabilize=stabilize, device="cpu")
    table, selected = sweep_merge_frac(tr["dets"], tr["n_frames_read"])
    # build the reported seats at the SELECTED merge_frac, not a hardcoded 0.5: run 1 swept the
    # parameter and then reported metrics and overlays from 0.5 anyway, so the sweep informed
    # nothing downstream. DEFAULT_MF only applies when every value collided (selected is None).
    seats = build_seats(tr["dets"], merge_frac=selected if selected is not None else DEFAULT_MF)
    dets = assign_student_ids(tr["dets"], seats)
    side = {"n_frames_read": tr["n_frames_read"], "fps": tr["fps"], "size": tr["size"],
            "n_dets": len(tr["dets"]), "n_track_ids": tr["n_track_ids"],
            "n_seats": seats["n_seats"], "seat_pitch_px": seats["seat_pitch_px"],
            "peak_concurrent": seats["peak_concurrent"],
            "cannot_link_pairs": seats["cannot_link_pairs"],
            "merge_frac_used": selected if selected is not None else DEFAULT_MF,
            "latency_s": tr["latency_s"],
            "metrics": id_metrics(dets, seats, tr["n_frames_read"]),
            "merge_sweep": table, "merge_frac_selected": selected}
    return tr, seats, dets, side


def ab_summary(recs: list[dict]) -> dict:
    """Mean of every numeric id_metrics key, stabilised vs not. No cherry-picking of keys."""
    keys: set = set()
    for r in recs:
        for s in ("stab", "nostab"):
            keys |= {k for k, v in r[s]["metrics"].items()
                     if isinstance(v, (int, float)) and not isinstance(v, bool)}
    out = {}
    for k in sorted(keys):
        a = [r["stab"]["metrics"][k] for r in recs if k in r["stab"]["metrics"]]
        b = [r["nostab"]["metrics"][k] for r in recs if k in r["nostab"]["metrics"]]
        if not a or not b:
            continue
        out[k] = {"stab_mean": round(float(np.mean(a)), 3),
                  "nostab_mean": round(float(np.mean(b)), 3),
                  "delta_stab_minus_nostab": round(float(np.mean(a) - np.mean(b)), 3)}
    return out


def verdict(summ: dict) -> str:
    hits = [k for k in ("track_id_breaks", "sid_collisions") if k in summ]
    if not hits:
        return "id_metrics exposed no track_id_breaks/sid_collisions key -- see ab_summary"
    d = sum(summ[k]["delta_stab_minus_nostab"] for k in hits)
    if d < -0.05:
        return f"stabilisation REDUCES {'+'.join(hits)} by {abs(d):.2f} per video (helps)"
    if d > 0.05:
        return f"stabilisation INCREASES {'+'.join(hits)} by {d:.2f} per video (hurts)"
    return f"stabilisation makes NO measurable difference to {'+'.join(hits)} on this sample"


def main() -> None:
    t0 = time.time()
    bootstrap()
    root = find_root()
    per_phase = {ph: vids_of(root, ph) for ph in PHASES}
    print(f"root={root}", flush=True)
    for ph, v in per_phase.items():
        print(f"  {ph}: {len(v)} videos", flush=True)

    picks = sample(per_phase)
    # drift case first so it is guaranteed an overlay: run 1 produced visual evidence only for the
    # two clean V3 videos, and the video that actually failed (49 seats) had none to inspect.
    picks.sort(key=lambda pv: pv[1].name != DRIFT_CASE)
    print(f"\n[A/B] {len(picks)} videos, max_frames={MAX_FRAMES} stride={STRIDE} cpu", flush=True)
    rep = {"config": {"max_frames": MAX_FRAMES, "stride": STRIDE, "merge_fracs": MERGE_FRACS,
                      "merge_frac_rule": "smallest merge_frac reaching the n_seats plateau; "
                                          "sid_collisions == 0 retained as a hard veto",
                      "drift_case": DRIFT_CASE, "root": str(root)},
           "videos": [], "overlays": []}
    recs = []
    for i, (ph, p) in enumerate(picks):
        rec = {"phase": ph, "file": p.name, "is_drift_case": p.name == DRIFT_CASE}
        t = time.time()
        try:
            tr, seats, dets, rec["stab"] = one_pass(p, True)
            _, _, _, rec["nostab"] = one_pass(p, False)
        except Exception as e:                                       # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}"
            rep["videos"].append(rec)
            print(f"  {ph}/{p.name}: FAILED {rec['error']}", flush=True)
            continue
        recs.append(rec)
        rec["merge_frac_selected"] = rec["stab"]["merge_frac_selected"]
        rep["videos"].append(rec)
        ms, mn = rec["stab"]["metrics"], rec["nostab"]["metrics"]
        br = (ms.get("track_id_breaks"), mn.get("track_id_breaks"))
        co = (ms.get("sid_collisions"), mn.get("sid_collisions"))
        # seats/collisions per merge_frac, not seats alone: collisions are what selects it
        sw = " ".join(f"{r['merge_frac']}:{r['n_seats']}/{r['sid_collisions']}"
                      for r in rec["stab"]["merge_sweep"])
        pk = f"peak={ms['peak_concurrent']} s/pk={ms['seats_per_peak']}"
        print(f"  {ph}/{p.name}: tids={rec['stab']['n_track_ids']} "
              f"seats={rec['stab']['n_seats']}/{rec['nostab']['n_seats']} "
              f"pitch={rec['stab']['seat_pitch_px']:.0f} {pk} "
              f"sweep[{sw}] sel={rec['merge_frac_selected']} breaks={br[0]}/{br[1]} "
              f"coll={co[0]}/{co[1]} lat={rec['stab']['latency_s'].get('median')}s "
              f"{time.time()-t:.0f}s", flush=True)

        if len(rep["overlays"]) < N_OVERLAY:
            ov = write_overlay(p, dets, seats, OUT / f"ovl_{ph}_{p.stem}.mp4",
                               offsets=tr["offsets"], stride=STRIDE, max_frames=MAX_FRAMES,
                               sample_jpgs=4)
            ov["file"] = p.name
            rep["overlays"].append(ov)
            print(f"    overlay {Path(str(ov['out'])).name} {ov['n_frames']}f "
                  f"jpgs={len(ov['jpgs'])}", flush=True)

    rep["ab_summary"] = ab_summary(recs)
    rep["verdict"] = verdict(rep["ab_summary"])
    rep["n_ok"], rep["elapsed_s"] = len(recs), round(time.time() - t0, 1)
    (OUT / "phase2_track.json").write_text(json.dumps(rep, indent=1, default=str))
    print("\n[summary]", flush=True)
    for k, v in rep["ab_summary"].items():
        print(f"  {k}: stab={v['stab_mean']} nostab={v['nostab_mean']} "
              f"delta={v['delta_stab_minus_nostab']}", flush=True)
    print(f"\nVERDICT: {rep['verdict']}", flush=True)
    sel = [r["merge_frac_selected"] for r in recs]
    print(f"merge_frac_selected per video: {sel}", flush=True)
    print(f"done {rep['n_ok']}/{len(picks)} videos in {rep['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
