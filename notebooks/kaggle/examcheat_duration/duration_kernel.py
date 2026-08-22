"""Tier-1 (V3/V4/V5) TRUE duration distribution: metadata pass + decode verification.

Settles a hard contradiction in the project's recorded facts:

  CLAIM A (STREAM2_IMPLEMENTATION_PLAN.md 4.1, and the basis for the "windows must be <=10 s"
  decision): tier 1 = 522 videos / 74.9 min (8.6 s mean); 35.1% reach 10 s, 2.9% reach 15 s,
  0.8% reach 20 s. Source: reports/examcheat_verify_report.json, a METADATA-only probe
  (CAP_PROP_FRAME_COUNT / CAP_PROP_FPS).

  MEASUREMENT B (reports/k_track/phase2_track.json, phase-2 tracking run 1): duration computed as
  n_frames_read * stride / fps over 10 videos gives a mean of 18.6 s, extrapolating to ~162 min.

Three ways B could be right and A wrong, all measured here:
  1. CAP_PROP_FRAME_COUNT lies on .MOV (the usual suspect) -> decode-verify a sample and, budget
     permitting, every video, comparing metadata frames against real cap.grab() frames.
  2. A double-counted the corpus via the doubly-nested mount (.../<slug>/V3/V3/...) -> report raw
     path count vs filename-deduped count per phase explicitly.
  3. Arithmetic: these files are 59.94 fps, and using 29.97 doubles every duration -> B's ten
     videos are re-derived here from both metadata and a real decode and compared to B's numbers.

Also required: the status of DSC_0151 (B: 2.0 s) and DSC_0177 (B: 0.3 s) -- genuinely short clips,
or files that silently stop decoding early? A video that dies mid-decode would corrupt every
downstream training-window statistic, so metadata-vs-decoded is reported per sampled video.

cv2 only: no torch import, so no need for the CUDA_VISIBLE_DEVICES guard that killed two runs --
but it is set anyway, before anything else, in case a future edit pulls torch in transitively.

Output: /kaggle/working/duration_report.json
"""
import json
import os
import sys
import time
from itertools import zip_longest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""   # see module doc: cheap insurance, not needed by cv2

import cv2
import numpy as np

cv2.setNumThreads(4)
OUT = Path("/kaggle/working")
VID_EXT = {".mov", ".mp4"}
PHASES = ("V3", "V4", "V5")
# Keyed on PHASE/FILENAME, never on filename alone. Phases reuse filenames, and the bare-filename
# version of this set was measured to discard a healthy video: V3/DSC_0163.MOV decodes 342/342
# frames at 59.94 fps (26.3 MB), while only V5/DSC_0163.MOV is dead (isOpened() false, 0 frames,
# 42.5 MB). Nothing here is skipped -- these are measured anyway and reported apart -- so a
# bare-name match would have moved a good video out of the duration distribution entirely.
CORRUPT = {"V5/DSC_0163.MOV"}
THRESHOLDS = (5, 10, 15, 20, 30)          # the plan quotes >=10/15/20/30 s; 5 s added for shape
DECODE_BUDGET_S = 110 * 60                # extended decode stops here; the sample is exempt
N_SPAN = 6                                # spanning decode picks per phase (>=18 sampled total)
# The ten videos of measurement B, with the durations it reported. Hardcoded so the kernel log
# contains the comparison rather than requiring a second manual join afterwards.
B_REPORTED = {("V3", "DSC_0071.MOV"): 20.2, ("V3", "DSC_0151.MOV"): 2.0,
              ("V3", "DSC_0231.MOV"): 16.8, ("V4", "DSC_0049.MOV"): 25.2,
              ("V4", "DSC_0085.MOV"): 21.0, ("V4", "DSC_0121.MOV"): 21.4,
              ("V5", "DSC_0059.MOV"): 25.0, ("V5", "DSC_0118.MOV"): 24.4,
              ("V5", "DSC_0177.MOV"): 0.3, ("V5", "DSC_0030.MOV"): 30.2}
MUST_DECODE = {"DSC_0151.MOV", "DSC_0177.MOV"} | {n for _, n in B_REPORTED}


def is_corrupt(path) -> bool:
    """True if `path` is a known-unopenable file. Matches filename plus phase appearing anywhere in
    the path, because this mount nests (.../<slug>/V5/V5/DSC_0163.MOV) while a Modal volume does
    not (/data/examcheat/V5/DSC_0163.MOV)."""
    p = Path(path)
    parts = {q.upper() for q in p.parts}
    return any(p.name == name and ph in parts
               for ph, name in (k.split("/", 1) for k in CORRUPT))


def find_root() -> Path:
    """The mount is NOT /kaggle/input/<slug>: it nests as .../<owner>/<slug>/V3/V3/..."""
    for p in Path("/kaggle/input").rglob("V3"):
        if p.is_dir() and any(q.suffix.lower() in VID_EXT for q in p.rglob("*")):
            return p.parent
    sys.exit("could not locate dataset root")


def scan(root: Path, ph: str) -> tuple[list[Path], dict]:
    """Videos for one phase deduped by filename, plus the raw-vs-deduped counts.

    The dedupe is load-bearing: the mount nests every file twice, so a probe that forgot it would
    report a 2x corpus -- which alone could explain an A-vs-B factor of 2. `dupes` makes that
    hypothesis checkable instead of assumed.
    """
    raw = [p for p in sorted((root / ph).rglob("*")) if p.suffix.lower() in VID_EXT]
    seen: dict[str, Path] = {}
    mult: dict[str, int] = {}
    for p in raw:
        mult[p.name] = mult.get(p.name, 0) + 1
        seen.setdefault(p.name, p)
    return list(seen.values()), {"n_paths": len(raw), "n_unique_names": len(seen),
                                 "path_multiplicity": {str(k): sum(1 for v in mult.values() if v == k)
                                                       for k in sorted(set(mult.values()))}}


def meta(p: Path) -> dict:
    """Metadata only -- exactly what claim A's probe had access to. Seconds for the whole corpus."""
    cap = cv2.VideoCapture(str(p))
    ok = cap.isOpened()
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    return {"file": p.name, "opened": bool(ok), "fps": round(fps, 4), "meta_frames": n,
            "w": w, "h": h, "bytes": p.stat().st_size,
            "meta_dur_s": round(n / fps, 3) if fps > 0 else None}


def decode(p: Path) -> dict:
    """Real frame count: grab() to EOF, no retrieve(). Same read path track.py stops on, so a
    truncated file stops here at the same frame it stops there."""
    t = time.time()
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        return {"dec_frames": 0, "decode_s": round(time.time() - t, 2), "dec_opened": False}
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return {"dec_frames": n, "decode_s": round(time.time() - t, 2), "dec_opened": True}


def pctiles(xs: list[float]) -> dict:
    a = np.asarray(xs, float)
    q = np.percentile(a, [5, 25, 50, 75, 95])
    return {"n": len(xs), "total_min": round(float(a.sum()) / 60, 2),
            "mean": round(float(a.mean()), 2), "median": round(float(np.median(a)), 2),
            "p05": round(float(q[0]), 2), "p25": round(float(q[1]), 2),
            "p50": round(float(q[2]), 2), "p75": round(float(q[3]), 2),
            "p95": round(float(q[4]), 2), "min": round(float(a.min()), 2),
            "max": round(float(a.max()), 2),
            "reach": {f">={t}s": {"n": int((a >= t).sum()),
                                  "pct": round(100 * float((a >= t).mean()), 1)}
                      for t in THRESHOLDS}}


def pick_core(recs: list[dict]) -> list[tuple[str, str]]:
    """Guaranteed decode set: N_SPAN spanning picks per phase + each phase's metadata-shortest and
    -longest (the extremes are where a frame-count lie would hide) + every video of measurement B."""
    core: list[tuple[str, str]] = []
    for ph in PHASES:
        rs = sorted((r for r in recs if r["phase"] == ph and r["meta_dur_s"] is not None),
                    key=lambda r: r["file"])
        if not rs:
            continue
        idx = sorted({round(i * (len(rs) - 1) / (N_SPAN - 1)) for i in range(N_SPAN)})
        by_dur = sorted(rs, key=lambda r: r["meta_dur_s"])
        core += [(ph, rs[i]["file"]) for i in idx]
        core += [(ph, by_dur[0]["file"]), (ph, by_dur[-1]["file"])]
        core += [(ph, r["file"]) for r in rs if r["file"] in MUST_DECODE]
    return list(dict.fromkeys(core))


def main() -> None:
    t0 = time.time()
    root = find_root()
    print(f"root={root}", flush=True)

    # ---- pass 1: metadata for every tier-1 video -------------------------------------------
    per_phase: dict[str, list[Path]] = {}
    dupes: dict[str, dict] = {}
    recs: list[dict] = []
    for ph in PHASES:
        vids, dp = scan(root, ph)
        per_phase[ph], dupes[ph] = vids, dp
        for p in vids:
            r = meta(p)
            r["phase"] = ph
            r["path"] = str(p)
            recs.append(r)
        print(f"  {ph}: {dp['n_paths']} paths -> {dp['n_unique_names']} unique names "
              f"(multiplicity {dp['path_multiplicity']})", flush=True)

    by_key = {(r["phase"], r["file"]): r for r in recs}
    # is_corrupt() reads r["path"] (the full mount path, set above), NOT r["file"]: the phase is what
    # distinguishes the dead V5 copy from the healthy V3 one, and only the path carries it.
    corrupt = [r for r in recs if is_corrupt(r["path"])]
    good = [r for r in recs if not is_corrupt(r["path"]) and r["meta_dur_s"] is not None]
    bad_meta = [r for r in recs if not is_corrupt(r["path"]) and r["meta_dur_s"] is None]
    print(f"metadata pass: {len(recs)} videos in {time.time()-t0:.1f}s "
          f"({len(good)} usable, {len(corrupt)} corrupt-listed, {len(bad_meta)} no-metadata)",
          flush=True)

    # ---- pass 2: decode verification -------------------------------------------------------
    core = pick_core(recs)
    done = set(core)
    rest = [(r["phase"], r["file"]) for r in recs if (r["phase"], r["file"]) not in done]
    # round-robin the remainder so a budget cut-off still leaves all three phases represented
    order = core + [k for grp in zip_longest(*[[k for k in rest if k[0] == ph] for ph in PHASES])
                    for k in grp if k is not None]
    n_core = len(core)
    print(f"\n[decode] {n_core} core videos (always) then the rest under a "
          f"{DECODE_BUDGET_S/60:.0f} min budget", flush=True)
    n_dec = 0
    for i, k in enumerate(order):
        if i >= n_core and time.time() - t0 > DECODE_BUDGET_S:
            print(f"  budget reached after {n_dec} decodes", flush=True)
            break
        r = by_key[k]
        r.update(decode(Path(r["path"])))
        r["is_core"] = i < n_core
        if r["meta_frames"] > 0:
            r["err_frames"] = r["dec_frames"] - r["meta_frames"]
            r["err_pct"] = round(100 * r["err_frames"] / r["meta_frames"], 2)
        if r["fps"] > 0:
            r["dec_dur_s"] = round(r["dec_frames"] / r["fps"], 3)
        n_dec += 1
        if r["is_core"] or r.get("err_frames", 0) != 0:
            print(f"  {k[0]}/{k[1]}: fps={r['fps']} meta={r['meta_frames']}f "
                  f"dec={r['dec_frames']}f err={r.get('err_frames')} "
                  f"({r.get('err_pct')}%) meta_dur={r['meta_dur_s']}s "
                  f"dec_dur={r.get('dec_dur_s')}s {r['decode_s']}s", flush=True)

    dec = [r for r in recs if "dec_frames" in r and not is_corrupt(r["path"]) and r["fps"] > 0]
    errs = [r for r in dec if r.get("err_frames") is not None]
    mism = [r for r in errs if r["err_frames"] != 0]

    # ---- report ----------------------------------------------------------------------------
    rep = {
        "root": str(root),
        "counts": {"per_phase": {ph: len(per_phase[ph]) for ph in PHASES},
                   "total_unique": len(recs),
                   "usable": len(good),
                   "corrupt_listed": [r["file"] for r in corrupt],
                   "claim_A_total": 522,
                   "dedupe": dupes},
        "resolutions": {f"{r['w']}x{r['h']}": 0 for r in recs},
        "fps_values": {},
        "metadata_duration": {"overall": pctiles([r["meta_dur_s"] for r in good]),
                              **{ph: pctiles([r["meta_dur_s"] for r in good if r["phase"] == ph])
                                 for ph in PHASES}},
        "decode_check": {
            "n_decoded": len(dec), "n_core": n_core,
            "coverage_pct": round(100 * len(dec) / max(len(good), 1), 1),
            "n_frame_count_mismatch": len(mism),
            "max_abs_err_frames": max([abs(r["err_frames"]) for r in errs], default=0),
            "mean_abs_err_frames": round(float(np.mean([abs(r["err_frames"]) for r in errs])), 3)
            if errs else 0.0,
            "mean_abs_err_pct": round(float(np.mean([abs(r["err_pct"]) for r in errs])), 3)
            if errs else 0.0,
            "mismatches": [{k: r[k] for k in ("phase", "file", "fps", "meta_frames", "dec_frames",
                                              "err_frames", "err_pct", "meta_dur_s", "dec_dur_s")}
                           for r in sorted(mism, key=lambda r: -abs(r["err_frames"]))[:40]],
            "core_table": [{k: r.get(k) for k in ("phase", "file", "fps", "meta_frames",
                                                  "dec_frames", "err_frames", "err_pct",
                                                  "meta_dur_s", "dec_dur_s", "bytes")}
                           for r in recs if r.get("is_core")],
        },
        "decoded_duration": ({"overall": pctiles([r["dec_dur_s"] for r in dec]),
                              **{ph: pctiles([r["dec_dur_s"] for r in dec if r["phase"] == ph])
                                 for ph in PHASES if any(r["phase"] == ph for r in dec)}}
                             if dec else None),
        "short_videos": [{k: r.get(k) for k in ("phase", "file", "fps", "meta_frames",
                                                "dec_frames", "err_frames", "meta_dur_s",
                                                "dec_dur_s", "bytes")}
                         for r in recs if r["file"] in ("DSC_0151.MOV", "DSC_0177.MOV")],
        "measurement_B": [],
        "corrupt_detail": [{k: r.get(k) for k in ("phase", "file", "opened", "fps", "meta_frames",
                                                  "dec_frames", "w", "h", "bytes")}
                           for r in corrupt],
    }
    for r in recs:
        rep["resolutions"][f"{r['w']}x{r['h']}"] += 1
        key = str(r["fps"])
        rep["fps_values"][key] = rep["fps_values"].get(key, 0) + 1

    for k, b in B_REPORTED.items():
        r = by_key.get(k)
        if r is None:
            rep["measurement_B"].append({"phase": k[0], "file": k[1], "B_reported_s": b,
                                         "note": "not found in this phase"})
            continue
        m = r["meta_dur_s"]
        rep["measurement_B"].append({
            "phase": k[0], "file": k[1], "B_reported_s": b, "fps": r["fps"],
            "meta_dur_s": m, "dec_dur_s": r.get("dec_dur_s"),
            "B_over_meta": round(b / m, 3) if m else None,
            # B's own JSON records fps=59.94 yet its stated durations are ~2x meta: this column
            # tests the hypothesis that B divided kept*stride by 29.97 instead of 59.94.
            "meta_dur_at_half_fps_s": round(m * 2, 3) if m else None})

    # smallest bound that would keep >=95% of the corpus, i.e. what the window rule should be
    if good:
        d = np.asarray([r["meta_dur_s"] for r in good], float)
        rep["window_implications"] = {
            f"videos_shorter_than_{t}s_pct": round(100 * float((d < t).mean()), 1)
            for t in THRESHOLDS}
    rep["elapsed_s"] = round(time.time() - t0, 1)
    (OUT / "duration_report.json").write_text(json.dumps(rep, indent=1, default=str))

    # ---- log summary -----------------------------------------------------------------------
    print("\n[counts]", rep["counts"]["per_phase"], "total", rep["counts"]["total_unique"],
          "usable", rep["counts"]["usable"], flush=True)
    print("[fps]", rep["fps_values"], "[res]", rep["resolutions"], flush=True)
    for scope, s in rep["metadata_duration"].items():
        print(f"[meta {scope}] n={s['n']} total={s['total_min']}min mean={s['mean']} "
              f"med={s['median']} p05={s['p05']} p25={s['p25']} p75={s['p75']} p95={s['p95']} "
              f"min={s['min']} max={s['max']} "
              + " ".join(f"{t}={v['pct']}%" for t, v in s["reach"].items()), flush=True)
    if rep["decoded_duration"]:
        for scope, s in rep["decoded_duration"].items():
            print(f"[dec  {scope}] n={s['n']} total={s['total_min']}min mean={s['mean']} "
                  f"med={s['median']} p05={s['p05']} p95={s['p95']} min={s['min']} "
                  f"max={s['max']} "
                  + " ".join(f"{t}={v['pct']}%" for t, v in s["reach"].items()), flush=True)
    c = rep["decode_check"]
    print(f"\n[decode check] {c['n_decoded']}/{len(good)} videos ({c['coverage_pct']}%), "
          f"{c['n_frame_count_mismatch']} metadata!=decoded, mean|err|={c['mean_abs_err_frames']}f "
          f"({c['mean_abs_err_pct']}%), max|err|={c['max_abs_err_frames']}f", flush=True)
    print("\n[measurement B]", flush=True)
    for r in rep["measurement_B"]:
        print(f"  {r['phase']}/{r['file']}: B={r['B_reported_s']}s meta={r.get('meta_dur_s')}s "
              f"dec={r.get('dec_dur_s')}s ratio_B/meta={r.get('B_over_meta')} "
              f"meta_at_half_fps={r.get('meta_dur_at_half_fps_s')}", flush=True)
    print("\n[short videos]", flush=True)
    for r in rep["short_videos"]:
        print(f"  {r['phase']}/{r['file']}: meta={r['meta_frames']}f/{r['meta_dur_s']}s "
              f"dec={r.get('dec_frames')}f/{r.get('dec_dur_s')}s err={r.get('err_frames')} "
              f"{r['bytes']}B", flush=True)
    print("\n[corrupt]", rep["corrupt_detail"], flush=True)
    print(f"\ndone in {rep['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
