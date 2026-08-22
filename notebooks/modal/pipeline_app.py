"""Whole-corpus Stream 2 pipeline on Modal, fanned out per video.

WHY THIS EXISTS -- and what the probe measured, which is NOT what this file originally claimed.

Every throughput number in this project used to be CPU-only because Kaggle hands out a P100 (sm_60)
or a T4 (sm_75) nondeterministically while its preinstalled torch is built sm_70+, so on a P100 every
CUDA launch dies with cudaErrorNoKernelImageForDevice *while `torch.cuda.is_available()` still returns
True*. Two runs died that way; every Kaggle runner now hard-disables CUDA. This file was written
asserting that workaround cost ~15x.

MEASURED (`probe`, V4/DSC_0054.MOV, 120 frames, Tesla T4 sm_75, torch 2.13.0+cu130):
    GPU 0.1936 s/frame | CPU 0.2497 s/frame | speedup 1.29x
    identical output both ways: 1449 dets, 13 track ids.

So the 15x claim was WRONG and is retracted. Per-frame cost here is dominated by decode +
phaseCorrelate stabilisation + Python, not by YOLO11n inference, so a GPU can only compress the
small part. **Modal's real value for this stage is parallel fan-out, not per-video speed**: `.map`
runs one container per video instead of a serial loop, so wall-clock stops scaling with corpus size.
Kaggle's ceiling was ~10-15 videos per 30-minute run; the corpus is 635. The GPU is kept because at
1.29x it is still free time on a container we are already paying for, and because the arch is pinned
by us so there is no capability roulette -- not because it transforms the throughput.

THREE ENTRYPOINTS, in the order they must be run:

  1. `modal run pipeline_app.py::seed`     -- one-time: pull the 24 GiB Kaggle dataset into a Volume.
                                              After this, no run ever re-downloads it.
  2. `modal run pipeline_app.py::probe`    -- MEASURE gpu-vs-cpu s/frame and the real device arch.
                                              This is what falsified the docstring above; re-run it
                                              before trusting any performance claim made here.
  3. `modal run pipeline_app.py`           -- fan out: track -> seats -> Student_ID -> windows,
                                              one .npz + one metrics row per video, into the out Volume.

Nothing here re-implements pipeline logic. `pipeline/{stabilize,track,seats,windows}.py` are mounted
verbatim and are the same files the Kaggle kernels run, so a Modal result and a Kaggle result are
comparable by construction. That is the point -- a second compute backend that disagrees with the
first is worse than no second backend.
"""

import modal

APP_NAME = "signal2"
DATASET = "rimmajeed/examcheating-multiv-video-based-dataset"   # 786 files / 24.00 GiB, verified
WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"
LOCAL_PIPELINE = "D:/Signal2/pipeline"

DATA = modal.Volume.from_name("signal2-data", create_if_missing=True)
OUT = modal.Volume.from_name("signal2-out", create_if_missing=True)
KAGGLE = modal.Secret.from_name("signal2-kaggle")               # KAGGLE_USERNAME + KAGGLE_KEY

VID_EXT = {".mov", ".mp4", ".avi", ".mkv"}
# (phase, filename), never filename alone: V3/DSC_0163.MOV decodes 342/342 frames at 59.94 fps and
# only the V5 copy is unopenable (isOpened() false, fps 0). The bare-name version of this set was
# measured to be discarding a healthy video. Matches pipeline.track.is_corrupt.
CORRUPT = {("V5", "DSC_0163.MOV")}
PHASES = ("V3", "V4", "V5")         # tier 1: the three real-hall camera placements
GPU = "T4"                          # cheapest sm_75; the arch Kaggle could not guarantee
STRIDE, MAX_FRAMES = 2, 900
# Extended TWICE, both times on measured grounds, and the second extension is a DIAGNOSTIC.
#   run 2 (max 1.1): the three worst videos all selected mf=1.1, the top of the sweep. An elbow rule
#     that returns the boundary has not found an elbow -- n_seats was still falling.
#   run 3 (max 2.0): V5/DSC_0031 1.947->1.526, V5/DSC_0030 1.611->1.222, median 1.17->1.12. Real
#     improvement, but 4/9 videos STILL clipped at 2.0.
# So this run goes to 4.0, which is 4x the seat pitch -- far wider than any plausible seat spacing.
# If n_seats STOPS falling between 2.0 and 4.0, the leftover fragments are not a merge-radius problem
# at all: they are pairs the cannot-link constraint is VETOING, which happens when one person gets
# two boxes in a single frame (a duplicate/split detection). Co-occurrence then "proves" two
# fragments of the SAME person are different people and no radius can ever merge them. That is a
# different bug with a different fix, and this sweep is what distinguishes the two cases.
# Large values are safe to *offer*: cannot-link still vetoes any pair that ever shares a frame.
MERGE_FRACS = (0.4, 0.5, 0.6, 0.75, 0.9, 1.1, 1.35, 1.6, 2.0, 3.0, 4.0)
DEFAULT_MF = 0.9
FEAT_HZ, WIN_S = 5.0, 10.0

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0", "ffmpeg", "unzip", "curl")
    .pip_install("ultralytics==8.3.155", "lap", "opencv-python-headless",
                 "scipy", "numpy<2.3", "kaggle")
    # weights baked at build time, fetched by URL not by ultralytics' auto-download: a container
    # that downloads its own weights at runtime is a container that can fail 600 times in parallel.
    .run_commands(f"curl -sSL -o /root/yolo11n.pt {WEIGHTS_URL}",
                  "python -c \"import os;assert os.path.getsize('/root/yolo11n.pt')>5_000_000\"")
    .add_local_dir(LOCAL_PIPELINE, "/root/pipeline")
)

app = modal.App(APP_NAME, image=image)


# ---------------------------------------------------------------- 1. seed the dataset volume

@app.function(volumes={"/data": DATA}, secrets=[KAGGLE], timeout=7200)
def seed(force: bool = False) -> dict:
    """Pull the dataset into the Volume once. Idempotent: skips if videos are already there.

    Downloaded into the Volume mount itself rather than to container disk, so peak usage is the
    zip plus the extraction (~48 GiB) on the Volume instead of needing 48 GiB of ephemeral disk.
    """
    import json
    import os
    import subprocess
    from pathlib import Path

    root = Path("/data/examcheat")
    have = [p for p in root.rglob("*") if p.suffix.lower() in VID_EXT] if root.exists() else []
    if have and not force:
        out = {"skipped": True, "n_videos": len(have), "root": str(root),
               "bytes": sum(p.stat().st_size for p in have),
               "per_phase": {ph: sum(1 for p in have if ph in p.parts) for ph in PHASES}}
        print("SEED " + json.dumps(out), flush=True)
        return out

    root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("KAGGLE_CONFIG_DIR", "/tmp/.kaggle")
    cmd = ["kaggle", "datasets", "download", "-d", DATASET, "-p", str(root), "--unzip", "--force"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    vids = sorted(p for p in root.rglob("*") if p.suffix.lower() in VID_EXT)
    DATA.commit()
    out = {"skipped": False, "returncode": r.returncode, "n_videos": len(vids),
           "stderr_tail": r.stderr[-800:], "bytes": sum(p.stat().st_size for p in vids),
           "sample": [str(p.relative_to(root)) for p in vids[:5]]}
    print("SEED " + json.dumps(out), flush=True)
    return out


def _find_videos(root) -> list:
    """Videos per phase, deduped by (phase, filename). The Kaggle layout nests phase dirs and can
    yield each file twice; and DSC_0032.MOV exists in BOTH V3 and V4, so the phase must be part of
    the key or two different videos silently overwrite each other's outputs (this exact collision
    already caused a frame-count undercount in the pose kernel)."""
    from pathlib import Path

    seen, out = set(), []
    for p in sorted(Path(root).rglob("*")):
        if p.suffix.lower() not in VID_EXT:
            continue
        ph = next((q for q in p.parts if q in PHASES), None)
        if ph is None or (ph, p.name) in CORRUPT or (ph, p.name) in seen:
            continue
        seen.add((ph, p.name))
        out.append((ph, str(p)))
    return out


# ---------------------------------------------------------------- 2. probe: measure, do not assume

@app.function(volumes={"/data": DATA}, gpu=GPU, timeout=1800)
def probe(n_frames: int = 120) -> dict:
    """GPU vs CPU on the SAME video and the same frames, plus the device's real arch.

    This is the file's own premise under test. If the measured speedup is small, the honest answer
    is that Modal's value here is parallel fan-out only, not per-video speed -- and this returns the
    numbers to say so.
    """
    import json
    import time

    import torch

    from pipeline.track import track_video

    vids = _find_videos("/data/examcheat")
    if not vids:
        return {"error": "no videos in volume; run seed first"}
    ph, path = vids[len(vids) // 2]
    cap = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None
    dev = {"name": torch.cuda.get_device_name(0) if cap else None,
           "capability": f"sm_{cap[0]}{cap[1]}" if cap else None,
           "torch": torch.__version__, "cuda": torch.version.cuda}
    out = {"video": f"{ph}/{path.rsplit('/', 1)[-1]}", "device": dev}
    for tag, d in (("gpu", "cuda:0"), ("cpu", "cpu")):
        try:
            t = time.time()
            tr = track_video(path, weights="/root/yolo11n.pt", imgsz=1280, conf=0.25,
                             stride=STRIDE, max_frames=n_frames, stabilize=True, device=d)
            out[tag] = {"s_per_frame": round((time.time() - t) / max(tr["n_frames_read"], 1), 4),
                        "n_frames_read": tr["n_frames_read"], "n_dets": len(tr["dets"]),
                        "n_track_ids": tr["n_track_ids"], "wall_s": round(time.time() - t, 1)}
        except Exception as e:                                              # noqa: BLE001
            out[tag] = {"error": f"{type(e).__name__}: {e}"}
    if "s_per_frame" in out.get("gpu", {}) and "s_per_frame" in out.get("cpu", {}):
        out["speedup_cpu_over_gpu"] = round(out["cpu"]["s_per_frame"] / out["gpu"]["s_per_frame"], 2)
    # printed, not just returned: `modal run app.py::fn` does NOT echo a remote function's return
    # value, so a probe that only returned its numbers measured them into a void. Two runs did that.
    print("PROBE " + json.dumps(out, indent=1), flush=True)
    return out


# ---------------------------------------------------------------- 3. fan out the real pipeline

@app.function(volumes={"/data": DATA, "/out": OUT}, gpu=GPU, timeout=3600, retries=1,
              max_containers=50)
def process(job: tuple) -> dict:
    """One video: detect -> track -> stabilise -> seats -> Student_ID -> window tensors.

    Same modules, same parameters as the Kaggle runners, so results are directly comparable.
    `merge_frac` selection is the plateau elbow (smallest value reaching the sweep's minimum
    n_seats) with sid_collisions retained as a hard veto -- see examcheat_track/runner.py's
    sweep_merge_frac for why the run-1 collision rule was replaced.
    """
    import json
    import time
    from pathlib import Path

    import numpy as np

    from pipeline.seats import assign_student_ids, build_seats, id_metrics
    from pipeline.track import track_video
    from pipeline.windows import build_windows, coverage_report, stack

    ph, path = job
    stem = Path(path).stem
    rec = {"phase": ph, "file": Path(path).name}
    t0 = time.time()
    try:
        tr = track_video(path, weights="/root/yolo11n.pt", imgsz=1280, conf=0.25, stride=STRIDE,
                         max_frames=MAX_FRAMES, stabilize=True, device="cuda:0")
        table = []
        for mf in MERGE_FRACS:
            s = build_seats(tr["dets"], merge_frac=mf)
            m = id_metrics(tr["dets"], s, tr["n_frames_read"])
            table.append({"merge_frac": mf, "n_seats": s["n_seats"],
                          "seat_pitch_px": round(s["seat_pitch_px"], 1),
                          "sid_collisions": m["sid_collisions"],
                          "peak_concurrent": m["peak_concurrent"],
                          "seats_per_peak": m["seats_per_peak"]})
        ok = [r for r in table if r["sid_collisions"] == 0]
        if ok:
            floor = min(r["n_seats"] for r in ok)
            mf = min(r["merge_frac"] for r in ok if r["n_seats"] == floor)
        else:
            mf = DEFAULT_MF
        seats = build_seats(tr["dets"], merge_frac=mf)
        dets = assign_student_ids(tr["dets"], seats)
        met = id_metrics(dets, seats, tr["n_frames_read"])
        built = build_windows(dets, seats, tr["fps"], win_s=WIN_S, hop_s=WIN_S / 2,
                              feat_hz=FEAT_HZ, video=Path(path).name, phase=ph)
        x, msk, meta = stack(built)
        # phase in the filename, not just the stem: DSC_0032.MOV exists in V3 and V4 both.
        f = Path("/out") / f"windows_{ph}_{stem}.npz"
        np.savez_compressed(f, x=x, mask=msk, meta=json.dumps(meta),
                            feats=np.array(built["feats"]))
        # Two honesty flags, both from mistakes already made in this project:
        # hit_max_frames -- duration_s is then a LOWER BOUND, not the duration. A capped video reads
        #   as exactly 900*STRIDE/fps (30.03 s at 59.94 fps) and looks like a measurement.
        # mf_at_boundary -- the plateau-elbow rule returned the largest value it was offered, which
        #   means n_seats had not plateaued and the selection is an artefact of the sweep's range.
        capped = tr["n_frames_read"] >= MAX_FRAMES
        rec.update({"n_frames_read": tr["n_frames_read"], "fps": tr["fps"],
                    "duration_s": round(tr["n_frames_read"] * STRIDE / max(tr["fps"], 1e-6), 2),
                    "hit_max_frames": capped,
                    "mf_at_boundary": mf == max(MERGE_FRACS),
                    "n_dets": len(tr["dets"]), "n_track_ids": tr["n_track_ids"],
                    "merge_frac_used": mf, "n_seats": seats["n_seats"],
                    "seat_pitch_px": round(seats["seat_pitch_px"], 1),
                    "peak_concurrent": met["peak_concurrent"],
                    "seats_per_peak": met["seats_per_peak"],
                    "seats_over_peak": met["seats_over_peak"],
                    "student_id_switches": met["student_id_switches"],
                    "switch_rate": round(met["switch_rate"], 4),
                    "sid_collisions": met["sid_collisions"],
                    "occupancy_frac_median": round(met["occupancy_frac_median"], 3),
                    "cannot_link_pairs": seats["cannot_link_pairs"],
                    "merge_sweep": table, "coverage": coverage_report(built),
                    "npz": str(f), "shape": list(x.shape),
                    "s_per_frame": round((time.time() - t0) / max(tr["n_frames_read"], 1), 4)})
        OUT.commit()
    except Exception as e:                                                  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"
    rec["wall_s"] = round(time.time() - t0, 1)
    return rec


@app.function(volumes={"/data": DATA})
def list_jobs(limit: int = 0) -> list:
    """All jobs, or a PHASE-INTERLEAVED prefix when limited. Path-sorted order puts every V3 video
    before the first V4, so a plain `jobs[:limit]` smoke run would exercise one camera placement and
    tell us nothing about the other two -- and V5 is the phase with the measured pathologies (47.2%
    truncation, the crowded/small-student stress case)."""
    jobs = _find_videos("/data/examcheat")
    if not limit:
        return jobs
    by_phase = {ph: [j for j in jobs if j[0] == ph] for ph in PHASES}
    out = []
    for i in range(max(len(v) for v in by_phase.values())):
        for ph in PHASES:
            if i < len(by_phase[ph]) and len(out) < limit:
                out.append(by_phase[ph][i])
    return out


@app.local_entrypoint()
def main(limit: int = 0):
    """Fan out over the corpus. `--limit N` for a smoke run before spending the whole thing."""
    import json

    jobs = list_jobs.remote(limit)
    print(f"{len(jobs)} videos to process on {GPU}, up to 50 in parallel")
    if not jobs:
        print("no videos: run `modal run pipeline_app.py::seed` first")
        return
    recs, bad = [], []
    for rec in process.map(jobs, order_outputs=False, return_exceptions=True):
        if isinstance(rec, Exception):
            bad.append(repr(rec))
            continue
        recs.append(rec)
        if "error" in rec:
            print(f"  FAIL {rec['phase']}/{rec['file']}: {rec['error']}")
        else:
            print(f"  {rec['phase']}/{rec['file']}: {rec['duration_s']:6.1f}s "
                  f"seats={rec['n_seats']} peak={rec['peak_concurrent']} "
                  f"s/pk={rec['seats_per_peak']} mf={rec['merge_frac_used']} "
                  f"win={rec['shape']} {rec['s_per_frame']:.3f}s/f {rec['wall_s']}s")
    ok = [r for r in recs if "error" not in r]
    print(f"\n{len(ok)}/{len(jobs)} ok, {len(recs) - len(ok)} errored, {len(bad)} raised")
    if ok:
        spf = sorted(r["s_per_frame"] for r in ok)
        spk = sorted(r["seats_per_peak"] for r in ok)
        n_bd = sum(r["mf_at_boundary"] for r in ok)
        n_cap = sum(r["hit_max_frames"] for r in ok)
        over = [r for r in ok if r["seats_per_peak"] > 1.2]
        print(f"s/frame median {spf[len(spf) // 2]:.3f}  "
              f"seats_per_peak median {spk[len(spk) // 2]:.2f} max {spk[-1]:.2f}")
        # These three are the acceptance numbers for 2.2, so they are printed unconditionally rather
        # than left in the json: s/pk > 1.2 means over-splitting, and an mf at the sweep boundary
        # means the value was not selected, it was clipped.
        print(f"seats_per_peak > 1.2 in {len(over)}/{len(ok)} videos | "
              f"merge_frac clipped at sweep max in {n_bd}/{len(ok)} | "
              f"duration capped by max_frames in {n_cap}/{len(ok)} (their duration_s is a lower bound)")
        for r in sorted(over, key=lambda r: -r["seats_per_peak"])[:10]:
            print(f"  WORST {r['phase']}/{r['file']}: s/pk {r['seats_per_peak']} "
                  f"seats {r['n_seats']} peak {r['peak_concurrent']} mf {r['merge_frac_used']}")
    with open("reports/modal_corpus.json", "w") as fh:
        json.dump({"n_jobs": len(jobs), "gpu": GPU, "stride": STRIDE, "max_frames": MAX_FRAMES,
                   "win_s": WIN_S, "feat_hz": FEAT_HZ, "videos": recs, "raised": bad},
                  fh, indent=1, default=str)
    print("wrote reports/modal_corpus.json")


# ---------------------------------------------------------------- 4. Phase 3.5 vertical slice

# THE MEASURED CONSTRAINT THAT PICKS THESE PARAMETERS. The plan's live geometry is warmup 20 s +
# win 10 s, so the first score exists at t=30 s. Corpus durations (reports/modal_corpus.json, 521
# videos): median 7.21 s, p75 10.41 s, max 30.03 s, and only 2 videos reach 20 s. **519/521 corpus
# videos are too short to contain a single plan-geometry warm-up**, so the demo cannot be run at
# plan parameters on this dataset at all -- not a tuning choice, an arithmetic one. These three jobs
# keep win_s/hop_s at the plan's 10/5 where the clip allows it and shorten only the warm-up, and
# every number below is the value the corpus sweep already selected for that video.
DEMO_JOBS = (
    # clean case: s/pk 1.077, switch_rate 0.0115, coverage median 1.00 -- what the slice looks like
    # when seat anchoring works.
    {"phase": "V4", "file": "DSC_0040.MOV", "dur_s": 19.69, "merge_frac": 0.4,
     "warmup_s": 5.0, "win_s": 6.0, "hop_s": 3.0},
    # crowded case: 19 seats, peak 16 concurrent students, s/pk 1.188.
    {"phase": "V5", "file": "DSC_0136.MOV", "dur_s": 21.42, "merge_frac": 3.0,
     "warmup_s": 5.0, "win_s": 8.0, "hop_s": 4.0},
    # the plan's own win/hop (10/5) on the only clip long enough to hold them, and deliberately the
    # WORST video in the corpus: s/pk 1.368 (26 seats against 19 concurrent people = over-split),
    # switch_rate 0.376, coverage median 0.72, merge_frac clipped at the sweep maximum. The overlay
    # is how over-splitting becomes visible rather than a number in a table.
    {"phase": "V5", "file": "DSC_0031.MOV", "dur_s": 30.03, "merge_frac": 4.0,
     "warmup_s": 10.0, "win_s": 10.0, "hop_s": 5.0},
)


@app.function(volumes={"/data": DATA, "/out": OUT}, gpu=GPU, timeout=1800)
def demo_one(job: dict) -> dict:
    """3.5 end-to-end on ONE real corpus video: detect -> track -> Student_ID -> features ->
    overlay, in a single live pass through pipeline.demo.run_demo. Writes the mp4, the stills and
    the per-student feature CSV into the out Volume."""
    import json
    from pathlib import Path

    from pipeline.demo import run_demo

    hits = [p for ph, p in _find_videos("/data/examcheat")
            if ph == job["phase"] and Path(p).name == job["file"]]
    if not hits:
        return {"error": f"{job['phase']}/{job['file']} not in volume", **job}
    try:
        r = run_demo(hits[0], out_dir="/out/demo35", phase=job["phase"],
                     warmup_s=job["warmup_s"], win_s=job["win_s"], hop_s=job["hop_s"],
                     feat_hz=FEAT_HZ, stride=STRIDE, merge_frac=job["merge_frac"],
                     max_frames=MAX_FRAMES, imgsz=1280, conf=0.25, weights="/root/yolo11n.pt",
                     device="cuda:0", sample_jpgs=8,
                     note=(f"REAL {job['phase']}/{job['file']} ({job['dur_s']}s) on Modal {GPU}; "
                           f"merge_frac {job['merge_frac']} is the value the corpus sweep selected "
                           f"for this video. Window geometry {job['win_s']}/{job['hop_s']} with a "
                           f"{job['warmup_s']}s warm-up: the plan's 20s warm-up + 10s window needs "
                           f"a 30s clip and 519/521 corpus videos are shorter. SCORER UNTRAINED -- "
                           f"every category is 'unscored' and no anomaly numbers are drawn."))
    except Exception as e:                                                  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}", **job}
    OUT.commit()
    out = {k: v for k, v in r.items() if k != "events"}
    print("DEMO " + json.dumps(out, default=str)[:2000], flush=True)
    return out


@app.local_entrypoint()
def demo():
    """`modal run pipeline_app.py::demo` then
    `modal volume get signal2-out demo35 reports/` to pull the artifacts down."""
    import json

    recs = list(demo_one.map(list(DEMO_JOBS), order_outputs=True, return_exceptions=True))
    rows = []
    for job, rec in zip(DEMO_JOBS, recs):
        if isinstance(rec, Exception):
            print(f"  RAISED {job['phase']}/{job['file']}: {rec!r}")
            continue
        rows.append(rec)
        if "error" in rec:
            print(f"  FAIL {job['phase']}/{job['file']}: {rec['error']}")
            continue
        run, ft, ov, lv = rec["run"], rec["features"], rec["overlay"], rec["live"]
        sm = run["seat_metrics"] or {}
        lc = run.get("live_collisions") or {}
        print(f"  {rec['stem']}: {run['video_s']}s {run['n_frames']}f seats {run['n_seats']} "
              f"peak {sm.get('peak_concurrent')} s/pk {sm.get('seats_per_peak')} | "
              f"csv {ft['n_rows']} rows / {ft['n_windows']} windows / {ft['n_sids']} sids "
              f"obs {ft['observed_frac']} | first sid f{lv['first_frame_with_student_id']} "
              f"first score f{lv['first_frame_with_score']} ticks {lv['n_score_calls']} | "
              f"mp4 {ov['bytes'] / 1e6:.1f} MB {len(ov['jpgs'])} stills | "
              f"frame p50 {run['frame_latency_s']['p50']}s p95 {run['frame_latency_s']['p95']}s")
    with open("reports/demo35_modal.json", "w") as fh:
        json.dump({"gpu": GPU, "stride": STRIDE, "feat_hz": FEAT_HZ, "jobs": list(DEMO_JOBS),
                   "results": rows}, fh, indent=1, default=str)
    print(f"{len(rows)} demos -> reports/demo35_modal.json ; "
          f"artifacts in Volume signal2-out:/demo35")
