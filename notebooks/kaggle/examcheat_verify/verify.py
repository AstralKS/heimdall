"""ExamCheat-MultiV verification, run ON KAGGLE where the dataset is already mounted.

Local download measured 0.38 MiB/s (14 h ETA) so verification moved to the data instead of
moving the data to verification. Nothing is downloaded here: Kaggle attaches the dataset at
/kaggle/input/ and only a few MB of JSON + contact sheets come back.

Answers, with numbers:
  1. INTEGRITY  - are all 786 files present, readable, and the expected size?
  2. PROPERTIES - real resolution / fps / duration / codec per video, from the decoder.
  3. DURATION   - can 10-20 s behaviour windows and 20 s evidence clips be cut at all?
  4. SCENES     - how many DISTINCT scenes/sessions do the 636 videos contain? This decides
                  whether a scene-disjoint split is possible. Dataset_labelled claimed 1100
                  images and delivered 2 scenes with a 100%-leaked split; assume nothing here.

IO optimisation: one thread per file via ThreadPoolExecutor with cv2.setNumThreads(0) inside
each worker (otherwise OpenCV's own thread pool fights the executor and throughput collapses);
metadata-only pass first, frame decoding only for the signature pass.
"""
import collections, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(0)                      # parallelise across files, not inside one decode

INPUT_ROOT = Path("/kaggle/input")
OUT = Path("/kaggle/working")
VID_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
THUMB = 16                                # same signature grid as data/audit.py
SCENE_T = 0.90                            # same threshold, so numbers are comparable
WORKERS = max(4, (os.cpu_count() or 4) * 2)

CROPS = "sample_of_our_preprocessed_data_224x224_cropped_clips"


def find_root() -> Path:
    """Locate the mounted dataset instead of assuming its path (v1 assumed wrong and found 0)."""
    print("=== /kaggle/input tree (2 levels) ===", flush=True)
    for d in sorted(INPUT_ROOT.iterdir()) if INPUT_ROOT.exists() else []:
        print(f"  {d.name}/", flush=True)
        for s in sorted(d.iterdir())[:12] if d.is_dir() else []:
            n = len(list(s.iterdir())) if s.is_dir() else ""
            print(f"     {s.name}{'/' if s.is_dir() else ''}  {n}", flush=True)
    cands = [d for d in INPUT_ROOT.iterdir() if d.is_dir()] if INPUT_ROOT.exists() else []
    if not cands:
        sys.exit("no dataset mounted under /kaggle/input -- check dataset_sources")
    # the dir holding the most video files wins
    best = max(cands, key=lambda d: sum(1 for p in d.rglob("*") if p.suffix.lower() in VID_EXT))
    print(f"=== using root: {best} ===", flush=True)
    return best


def phase_of(rel: str) -> str:
    top = rel.split("/")[0]
    return "crops224" if top.startswith("sample_of_our") else top


def fourcc(v: int) -> str:
    return "".join(chr((v >> (8 * i)) & 0xFF) for i in range(4)).strip() or "?"


def probe(p: Path) -> dict:
    """Properties + a 3-frame perceptual signature, in one open."""
    rel = p.relative_to(IN).as_posix()
    rec = {"name": rel, "phase": phase_of(rel), "size": p.stat().st_size}
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        rec["error"] = "cv2 could not open"
        return rec
    try:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        rec.update(w=w, h=h, fps=round(fps, 3), frames=nf,
                   duration_s=round(nf / fps, 3) if fps > 0 else None,
                   codec=fourcc(int(cap.get(cv2.CAP_PROP_FOURCC))),
                   portrait=bool(h > w))
        sigs, got = [], 0
        for k in range(3):
            if nf > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(nf * (k + 0.5) / 3))
            ok, fr = cap.read()
            if not ok:
                continue
            g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            sigs.append(cv2.resize(g, (THUMB, THUMB),
                                   interpolation=cv2.INTER_AREA).astype(np.float32).ravel())
            got += 1
        rec["frames_decoded"] = got
        if sigs:
            v = np.mean(sigs, 0)
            v -= v.mean()
            v /= v.std() + 1e-6
            rec["sig"] = [round(float(x), 4) for x in v]
        rec["readable"] = got > 0
    finally:
        cap.release()
    return rec


def union_find(n: int, pairs) -> dict:
    par = list(range(n))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            par[rb] = ra
    out = collections.defaultdict(list)
    for i in range(n):
        out[find(i)].append(i)
    return out


def stats(xs):
    a = np.array([x for x in xs if x is not None], float)
    if not len(a):
        return None
    return {"n": int(len(a)), "min": round(float(a.min()), 2),
            "p05": round(float(np.percentile(a, 5)), 2),
            "median": round(float(np.median(a)), 2),
            "p95": round(float(np.percentile(a, 95)), 2),
            "max": round(float(a.max()), 2), "sum": round(float(a.sum()), 1)}


def main() -> None:
    global IN
    t0 = time.time()
    IN = find_root()
    vids = sorted(p for p in IN.rglob("*") if p.suffix.lower() in VID_EXT)
    print(f"found {len(vids)} video files under {IN}", flush=True)
    if not vids:
        sys.exit("no video files found -- aborting before the stats pass")
    print(f"probing with {WORKERS} workers ...", flush=True)

    recs = []
    with ThreadPoolExecutor(WORKERS) as ex:
        for i, r in enumerate(ex.map(probe, vids), 1):
            recs.append(r)
            if i % 100 == 0:
                print(f"  {i}/{len(vids)}  ({time.time()-t0:.0f}s)", flush=True)
    print(f"probe done in {time.time()-t0:.0f}s", flush=True)

    # ---------------- 1. integrity -----------------------------------------
    bad = [r["name"] for r in recs if r.get("error") or not r.get("readable")]
    print(f"\n[1] INTEGRITY: {len(recs)} files, unreadable={len(bad)}")
    if bad:
        print("    unreadable:", bad[:20])

    # ---------------- 2/3. properties + duration ---------------------------
    print(f"\n[2] PER-PHASE PROPERTIES")
    per_phase = {}
    for ph in sorted({r["phase"] for r in recs}):
        sub = [r for r in recs if r["phase"] == ph]
        res = collections.Counter(f"{r.get('w')}x{r.get('h')}" for r in sub)
        fpsc = collections.Counter(round(r.get("fps") or 0) for r in sub)
        d = stats([r.get("duration_s") for r in sub])
        per_phase[ph] = {"n": len(sub), "resolutions": dict(res.most_common(6)),
                         "fps": dict(sorted(fpsc.items())), "duration_s": d,
                         "gib": round(sum(r["size"] for r in sub) / 2**30, 2),
                         "portrait": sum(1 for r in sub if r.get("portrait"))}
        print(f"  {ph:10s} n={len(sub):4d} {per_phase[ph]['gib']:6.2f}GiB "
              f"res={dict(res.most_common(3))} fps={dict(sorted(fpsc.items()))}")
        print(f"             duration_s {d}")

    alld = [r.get("duration_s") for r in recs if r["phase"].startswith("V")]
    print(f"\n[3] DURATION FEASIBILITY (V1-V5, the real videos)")
    print(f"    total corpus: {sum(x for x in alld if x)/60:.1f} min over {len(alld)} videos")
    for lim in (10, 15, 20, 30):
        k = sum(1 for x in alld if x and x >= lim)
        pct = f"{k/len(alld)*100:.1f}%" if alld else "n/a"
        print(f"    videos >= {lim:2d}s : {k:4d} / {len(alld)}  ({pct})")

    # ---------------- 4. scenes -------------------------------------------
    sig_idx = [i for i, r in enumerate(recs) if r.get("sig")]
    V = np.array([recs[i]["sig"] for i in sig_idx], np.float32)
    S = (V @ V.T) / (THUMB * THUMB)
    np.fill_diagonal(S, -1.0)
    ii, jj = np.where(np.triu(S >= SCENE_T, 1))
    clusters = sorted(union_find(len(sig_idx), zip(ii.tolist(), jj.tolist())).values(),
                      key=len, reverse=True)
    print(f"\n[4] DISTINCT SCENES @cos>={SCENE_T}: {len(clusters)} over {len(sig_idx)} videos")
    scene_report = []
    for k, cl in enumerate(clusters[:25]):
        ph = collections.Counter(recs[sig_idx[i]]["phase"] for i in cl)
        ex = [recs[sig_idx[i]]["name"].split("/")[-1] for i in cl[:3]]
        scene_report.append({"scene": k, "n": len(cl), "phases": dict(ph), "examples": ex})
        print(f"    scene {k:3d}: {len(cl):4d} vids  phases={dict(ph)}  e.g. {ex}")
    singles = sum(1 for c in clusters if len(c) == 1)
    print(f"    clusters of size 1: {singles}")

    # do phases share scenes?  (matters for a phase-held-out split)
    shared = [c for c in clusters
              if len({recs[sig_idx[i]]["phase"] for i in c if recs[sig_idx[i]]["phase"].startswith("V")}) > 1]
    print(f"    clusters spanning >1 phase: {len(shared)}  "
          f"-> phase-held-out split is {'LEAKY' if shared else 'clean'} at the scene level")

    # ---------------- contact sheets --------------------------------------
    for ph in ("V3", "V4", "V5", "V1"):
        sub = [r for r in recs if r["phase"] == ph and r.get("readable")]
        if not sub:
            continue
        pick = sub[:: max(1, len(sub) // 24)][:24]
        cell, cols = 320, 6
        rows = (len(pick) + cols - 1) // cols
        sheet = np.zeros((rows * cell, cols * cell, 3), np.uint8)
        for m, r in enumerate(pick):
            cap = cv2.VideoCapture(str(IN / r["name"]))
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, (r.get("frames") or 2) // 2))
            ok, fr = cap.read()
            cap.release()
            if not ok:
                continue
            s = cell / max(fr.shape[:2])
            fr = cv2.resize(fr, (int(fr.shape[1] * s), int(fr.shape[0] * s)),
                            interpolation=cv2.INTER_AREA)
            y, x = (m // cols) * cell, (m % cols) * cell
            sheet[y:y + fr.shape[0], x:x + fr.shape[1]] = fr
            cv2.putText(sheet, r["name"].split("/")[-1], (x + 4, y + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        f = OUT / f"sheet_{ph}.jpg"
        cv2.imwrite(str(f), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"    wrote {f.name}  ({len(pick)} of {len(sub)} {ph} videos)")

    # ---------------- save -------------------------------------------------
    slim = [{k: v for k, v in r.items() if k != "sig"} for r in recs]
    (OUT / "examcheat_verify.json").write_text(json.dumps(
        {"n_files": len(recs), "unreadable": bad, "per_phase": per_phase,
         "scene_threshold": SCENE_T, "n_scenes": len(clusters),
         "scene_sizes": [len(c) for c in clusters], "scenes": scene_report,
         "clusters_spanning_multiple_phases": len(shared),
         "duration_feasibility": {f">={l}s": sum(1 for x in alld if x and x >= l)
                                  for l in (10, 15, 20, 30)},
         "videos": slim}, indent=1))
    np.save(OUT / "examcheat_sigs.npy", V)
    (OUT / "examcheat_sig_names.json").write_text(json.dumps(
        [recs[i]["name"] for i in sig_idx]))
    print(f"\nwrote examcheat_verify.json  (total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
