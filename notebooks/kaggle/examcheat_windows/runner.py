"""Phase 4.1 verification ON KAGGLE: detect -> track -> seats -> Student_ID -> windows -> tensors.

Produces the actual training artefact for 4.2/4.3 (one .npz per video) and answers the one design
question 4.1 cannot answer locally: how long should a window be.

Three things this measures:

  A. WINDOW LENGTH SWEEP -- win_s over {5, 10, 15, 20} s on the same videos, reporting window count
     and coverage for each. The plan fixed <=10 s on the strength of "only 2.9% of tier-1 videos
     reach 15 s", but the Phase 2 frame counts imply 8 of 10 sampled videos run 17-30 s
     (n_frames_read * stride / fps, and max_frames was never hit so every video reached EOF). A
     separate kernel is auditing the true duration distribution; this one settles the question the
     way that actually matters regardless of who is right, by measuring the trade-off directly:
     longer windows see more context but yield fewer, sparser windows per video.

  B. COVERAGE AND CLEANLINESS DISTRIBUTIONS per phase, which is 4.1's stated verify step.
     `cleanliness` cannot be measured yet -- the phone detector (3.4) is still being built, and
     COCO cell-phone is measured unusable at ~40-50% recall -- so it is reported as
     `cleanliness_available: false` rather than as zero. A window with no phone detector must never
     be recorded as a window measured to be clean.

  C. VISUAL EVIDENCE -- feature-tensor heatmaps for the highest- and lowest-motion windows, which
     is 4.1's "copy-vs-normal sequence visualized". There are no behaviour labels on tier 1, so
     these are candidates ranked by lateral displacement, not confirmed copying. Labelled as such.

Outputs: windows_*.npz, win_*.png, phase41_windows.json
"""
import json, os, subprocess, sys, time
from pathlib import Path

# Kaggle hands out a T4 (sm_75) or a P100 (sm_60) nondeterministically and its preinstalled torch
# is built sm_70+, so on a P100 every CUDA launch dies with cudaErrorNoKernelImageForDevice while
# torch.cuda.is_available() still returns True. Two runs already died this way. Hide the device.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import cv2
import numpy as np

from pipeline.seats import assign_student_ids, build_seats, id_metrics
from pipeline.track import is_corrupt, track_video
from pipeline.windows import build_windows, coverage_report, stack

cv2.setNumThreads(4)
OUT = Path("/kaggle/working")
VID_EXT = {".mov", ".mp4"}
# NO local CORRUPT set here on purpose. build_kernel.py concatenates this file into ONE flat module
# with pipeline/track.py, so a module-level `CORRUPT = ...` here does not sit in a separate namespace
# -- it REBINDS track.py's phase-keyed set, and is_corrupt() then reads the bare name and dies with
# "ValueError: not enough values to unpack" on its first call. Measured, not theorised. The single
# authority is pipeline.track.CORRUPT / is_corrupt, imported above.
PHASES = ("V3", "V4", "V5")
MAX_FRAMES, STRIDE = 600, 2               # Kaggle CPU measured 0.297 s/frame for YOLO11n @1280
PER_PHASE = 5                             # 15 single passes ~= run 1's 20 passes / 30 min
WIN_SWEEP = (5.0, 10.0, 15.0, 20.0)
FEAT_HZ = 5.0
KEEP_WIN_S = 10.0                         # the length whose tensors get saved for 4.2/4.3
MERGE_FRACS = (0.4, 0.5, 0.6, 0.75, 0.9, 1.1)
DEFAULT_MF = 0.9
N_FIG = 2                                 # videos that get feature-heatmap figures


def bootstrap() -> None:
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
    """All videos for a phase, deduped by filename. is_corrupt() is phase-aware: only V5/DSC_0163.MOV
    is dead; the V3 copy decodes 342/342 frames and the old bare-name skip discarded it."""
    seen, out = set(), []
    for p in sorted((root / ph).rglob("*")):
        if p.suffix.lower() in VID_EXT and not is_corrupt(p) and p.name not in seen:
            seen.add(p.name)
            out.append(p)
    return out


def pick_merge_frac(dets: list[dict], n_frames: int) -> tuple[float, list[dict]]:
    """Smallest merge_frac reaching the n_seats plateau; collisions kept as a hard veto. Same rule
    as the Phase 2 runner -- see its sweep_merge_frac docstring for why it replaced the collision
    rule (cannot-link makes collisions constant in merge_frac, so they can no longer select it)."""
    table = []
    for mf in MERGE_FRACS:
        s = build_seats(dets, merge_frac=mf)
        m = id_metrics(dets, s, n_frames)
        table.append({"merge_frac": mf, "n_seats": s["n_seats"],
                      "seat_pitch_px": round(s["seat_pitch_px"], 1),
                      "sid_collisions": m["sid_collisions"],
                      "peak_concurrent": m["peak_concurrent"],
                      "seats_per_peak": m["seats_per_peak"]})
    ok = [r for r in table if r["sid_collisions"] == 0]
    if not ok:
        return DEFAULT_MF, table
    floor = min(r["n_seats"] for r in ok)
    return min(r["merge_frac"] for r in ok if r["n_seats"] == floor), table


def figure(built: dict, path: Path, title: str) -> str | None:
    """Feature heatmaps: the 2 highest- and 2 lowest-lateral-motion windows. Ranked candidates, NOT
    labels -- tier 1 has no behaviour annotations."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:                                                     # noqa: BLE001
        return None
    ws = [w for w in built["windows"] if w["n_obs"] >= 5]
    if len(ws) < 2:
        return None
    ws.sort(key=lambda w: float(np.abs(w["x"][:, 0]).max()), reverse=True)
    sel = ws[:2] + ws[-2:]
    fig, axes = plt.subplots(1, len(sel), figsize=(4 * len(sel), 3.4))
    for ax, w in zip(np.atleast_1d(axes), sel):
        ax.imshow(w["x"].T, aspect="auto", interpolation="nearest", cmap="coolwarm",
                  vmin=-2, vmax=2)
        ax.set_yticks(range(built["D"]))
        ax.set_yticklabels(built["feats"], fontsize=7)
        ax.set_xlabel(f"sid{w['sid']} t{w['t0']:.0f}s  cov {w['coverage']:.2f}\n"
                      f"max|dx| {float(np.abs(w['x'][:, 0]).max()):.2f}", fontsize=8)
    fig.suptitle(f"{title} -- 2 highest / 2 lowest lateral motion (candidates, unlabelled)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return str(path)


def main() -> None:
    t0 = time.time()
    bootstrap()
    root = find_root()
    per_phase = {ph: vids_of(root, ph) for ph in PHASES}
    print(f"root={root}", flush=True)
    for ph, v in per_phase.items():
        print(f"  {ph}: {len(v)} videos", flush=True)

    picks = []
    for ph in PHASES:
        v = per_phase[ph]
        idx = dict.fromkeys(int(round(i * (len(v) - 1) / max(PER_PHASE - 1, 1)))
                            for i in range(PER_PHASE))
        picks += [(ph, v[i]) for i in idx if v]
    print(f"\n[4.1] {len(picks)} videos, win_sweep={WIN_SWEEP}s feat_hz={FEAT_HZ} "
          f"max_frames={MAX_FRAMES} stride={STRIDE} cpu", flush=True)

    rep = {"config": {"per_phase": PER_PHASE, "max_frames": MAX_FRAMES, "stride": STRIDE,
                      "win_sweep": WIN_SWEEP, "feat_hz": FEAT_HZ, "keep_win_s": KEEP_WIN_S,
                      "merge_fracs": MERGE_FRACS, "root": str(root),
                      "cleanliness_available": False,
                      "cleanliness_note": "phone detector (3.4) not built yet; COCO cell-phone is "
                                          "measured unusable at ~40-50% recall. Windows carry "
                                          "cleanliness_available=false, NOT cleanliness=0."},
           "videos": [], "figures": [], "npz": []}

    for ph, p in picks:
        rec = {"phase": ph, "file": p.name}
        t = time.time()
        try:
            tr = track_video(str(p), imgsz=1280, conf=0.25, stride=STRIDE, max_frames=MAX_FRAMES,
                             stabilize=True, device="cpu")
            mf, table = pick_merge_frac(tr["dets"], tr["n_frames_read"])
            seats = build_seats(tr["dets"], merge_frac=mf)
            dets = assign_student_ids(tr["dets"], seats)
            m = id_metrics(dets, seats, tr["n_frames_read"])
            # duration measured by decoding, not from CAP_PROP_FRAME_COUNT which is unreliable on
            # these .MOV files: n_frames_read counts stride-filtered frames and max_frames was not
            # hit, so the video ran to EOF.
            rec.update({"n_frames_read": tr["n_frames_read"], "fps": tr["fps"],
                        "duration_s": round(tr["n_frames_read"] * STRIDE / max(tr["fps"], 1e-6), 2),
                        "n_dets": len(tr["dets"]), "n_track_ids": tr["n_track_ids"],
                        "merge_frac_used": mf, "n_seats": seats["n_seats"],
                        "seat_pitch_px": round(seats["seat_pitch_px"], 1),
                        "peak_concurrent": m["peak_concurrent"],
                        "seats_per_peak": m["seats_per_peak"],
                        "cannot_link_pairs": seats["cannot_link_pairs"],
                        "merge_sweep": table, "sweep": {}})
            for ws_ in WIN_SWEEP:
                b = build_windows(dets, seats, tr["fps"], win_s=ws_, hop_s=ws_ / 2,
                                  feat_hz=FEAT_HZ, video=p.name, phase=ph)
                rec["sweep"][str(ws_)] = coverage_report(b)
                if ws_ == KEEP_WIN_S:
                    x, msk, meta = stack(b)
                    f = OUT / f"windows_{ph}_{p.stem}.npz"
                    np.savez_compressed(f, x=x, mask=msk, meta=json.dumps(meta),
                                        feats=np.array(b["feats"]))
                    rep["npz"].append({"file": str(f), "shape": list(x.shape)})
                    rec["kept_shape"] = list(x.shape)
                    if len(rep["figures"]) < N_FIG:
                        g = figure(b, OUT / f"win_{ph}_{p.stem}.png", f"{ph}/{p.name}")
                        if g:
                            rep["figures"].append(g)
        except Exception as e:                                            # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}"
            rep["videos"].append(rec)
            print(f"  {ph}/{p.name}: FAILED {rec['error']}", flush=True)
            continue
        rep["videos"].append(rec)
        sw = " ".join(f"{k}s:{v['n_windows']}/{v['coverage_mean']:.2f}"
                      for k, v in rec["sweep"].items())
        print(f"  {ph}/{p.name}: {rec['duration_s']:5.1f}s seats={rec['n_seats']} "
              f"peak={rec['peak_concurrent']} s/pk={rec['seats_per_peak']} mf={mf} "
              f"pitch={rec['seat_pitch_px']:.0f} win[{sw}] {time.time()-t:.0f}s", flush=True)

    ok = [v for v in rep["videos"] if "error" not in v]
    # per-(phase, win_s) aggregate: the window-length trade-off, which is the point of the sweep
    agg = {}
    for ws_ in WIN_SWEEP:
        k = str(ws_)
        for ph in list(PHASES) + ["ALL"]:
            sel = [v for v in ok if ph in (v["phase"], "ALL")]
            if not sel:
                continue
            nw = [v["sweep"][k]["n_windows"] for v in sel]
            cv = [v["sweep"][k]["coverage_mean"] for v in sel]
            lo = [v["sweep"][k]["frac_coverage_below_0.5"] for v in sel]
            agg[f"{ph}@{k}s"] = {"n_videos": len(sel), "windows_total": int(np.sum(nw)),
                                 "windows_per_video": round(float(np.mean(nw)), 2),
                                 "coverage_mean": round(float(np.mean(cv)), 3),
                                 "frac_windows_coverage_below_0.5": round(float(np.mean(lo)), 3)}
    rep["window_length_tradeoff"] = agg
    rep["duration_s_measured"] = sorted(round(v["duration_s"], 1) for v in ok)
    rep["n_ok"], rep["elapsed_s"] = len(ok), round(time.time() - t0, 1)
    (OUT / "phase41_windows.json").write_text(json.dumps(rep, indent=1, default=str))

    print("\n[window length trade-off]  windows/video and mean coverage", flush=True)
    for k, v in agg.items():
        print(f"  {k:10s} n={v['n_videos']:2d} total={v['windows_total']:4d} "
              f"per_video={v['windows_per_video']:6.2f} cov={v['coverage_mean']:.3f} "
              f"low_cov_frac={v['frac_windows_coverage_below_0.5']:.3f}", flush=True)
    print(f"\ndurations measured: {rep['duration_s_measured']}", flush=True)
    print(f"npz saved: {len(rep['npz'])}, figures: {len(rep['figures'])}", flush=True)
    print(f"done {rep['n_ok']}/{len(picks)} videos in {rep['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
