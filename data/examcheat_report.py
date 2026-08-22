"""Re-analyse the ExamCheat-MultiV Kaggle probe locally (no re-download, no re-run).

The Kaggle job (notebooks/kaggle/examcheat_verify/verify.py) measured every one of the 786
files with the decoder and returned per-file properties + a 16x16 perceptual signature.
Its own per-phase grouping was wrong -- the dataset mounts at /kaggle/input/datasets/<owner>/
<slug>/V3/V3/... so `phase_of()` read the owner name, collapsing all six directories into one
row and zeroing the "V*" duration filter. The raw measurements are unaffected, so everything
is recomputed here from the returned JSON + signatures instead of burning another cloud run.

Answers, all from measured numbers:
  1. INTEGRITY  - readable / unreadable per phase.
  2. PROPERTIES - resolution / fps / duration per phase.
  3. DURATION   - can 10-20 s windows and the 20 s evidence clip be cut from one video?
  4. SCENES     - how many distinct recording scenes, and do the LABELLED clips (V1/V2/crops)
                  share a scene with the UNLABELLED V3-V5 pool? A shared scene means B1's
                  supervised clips and B2's normality training see the same footage = leakage.
  5. SOURCES    - V2 filenames embed DSC_#### ids. Do those source videos exist in V3-V5?
                  If so V2 is labelled real-hall footage cut from the unlabelled pool.

Usage:
    python data/examcheat_report.py
"""
from __future__ import annotations
import collections, json, re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "kaggle" / "examcheat_verify" / "out"
REPORTS = ROOT / "reports"
THUMB, SCENE_T = 16, 0.90
WINDOWS = (10, 15, 20, 30)


def phase_of(name: str) -> str:
    """<owner>/<slug>/<PHASE>/... -- index 2, the only reliable position."""
    p = name.split("/")[2]
    return "crops224" if p.startswith("sample_of_our") else p


def stats(xs) -> dict | None:
    a = np.array([x for x in xs if x is not None], float)
    if not len(a):
        return None
    return {"n": int(len(a)), "min": round(float(a.min()), 2),
            "p05": round(float(np.percentile(a, 5)), 2),
            "median": round(float(np.median(a)), 2),
            "p95": round(float(np.percentile(a, 95)), 2),
            "max": round(float(a.max()), 2),
            "total_min": round(float(a.sum()) / 60, 1)}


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
    g = collections.defaultdict(list)
    for i in range(n):
        g[find(i)].append(i)
    return g


def main() -> None:
    probe = json.loads((OUT / "examcheat_verify.json").read_text())
    recs = probe["videos"]
    for r in recs:
        r["phase"] = phase_of(r["name"])
        r["stem"] = Path(r["name"]).name
    by_phase = collections.defaultdict(list)
    for r in recs:
        by_phase[r["phase"]].append(r)
    rep: dict = {"n_files": len(recs), "source": "kaggle probe, re-grouped locally"}

    # -- 1. integrity -------------------------------------------------------
    bad = [r for r in recs if not r.get("readable")]
    print(f"[1] INTEGRITY  {len(recs)} files probed, unreadable = {len(bad)}")
    for r in bad:
        print(f"      {r['name']}  ({r['size']/2**20:.1f} MB, fps={r.get('fps')})")
    rep["unreadable"] = [r["name"] for r in bad]

    # -- 2. properties ------------------------------------------------------
    print(f"\n[2] PER-PHASE PROPERTIES (decoder-measured)")
    print(f"    {'phase':10s} {'n':>4s} {'GiB':>6s}  {'resolution':>12s} {'fps':>7s}  "
          f"{'dur min/med/max (s)':>22s}")
    rep["per_phase"] = {}
    for ph in sorted(by_phase):
        sub = by_phase[ph]
        res = collections.Counter(f"{r.get('w')}x{r.get('h')}" for r in sub)
        fps = collections.Counter(round(r.get("fps") or 0) for r in sub)
        d = stats([r.get("duration_s") for r in sub])
        rep["per_phase"][ph] = {
            "n": len(sub), "gib": round(sum(r["size"] for r in sub) / 2**30, 2),
            "resolutions": dict(res.most_common()), "fps": dict(sorted(fps.items())),
            "duration_s": d, "portrait": sum(1 for r in sub if r.get("portrait")),
            "unreadable": sum(1 for r in sub if not r.get("readable"))}
        e = rep["per_phase"][ph]
        print(f"    {ph:10s} {len(sub):4d} {e['gib']:6.2f}  "
              f"{res.most_common(1)[0][0]:>12s} {max(fps, key=fps.get):7d}  "
              f"{d['min']:6.1f}/{d['median']:6.1f}/{d['max']:7.1f}   total {d['total_min']:.1f} min")

    # -- 3. duration feasibility -------------------------------------------
    real = [r for r in recs if r["phase"] != "crops224"]
    hall = [r for r in real if r["phase"] in ("V3", "V4", "V5")]
    print(f"\n[3] DURATION FEASIBILITY  (one window must fit inside ONE source video)")
    rep["duration_feasibility"] = {}
    for tag, sub in (("V1-V5 all", real), ("V3-V5 real hall", hall)):
        ds = [r.get("duration_s") for r in sub if r.get("duration_s")]
        row = {}
        line = []
        for w in WINDOWS:
            k = sum(1 for x in ds if x >= w)
            row[f">={w}s"] = {"n": k, "pct": round(k / len(ds) * 100, 1)}
            line.append(f">={w}s {k:4d} ({k/len(ds)*100:5.1f}%)")
        row["total_min"] = round(sum(ds) / 60, 1)
        rep["duration_feasibility"][tag] = row
        print(f"    {tag:16s} n={len(ds):4d} {sum(ds)/60:6.1f} min   " + "  ".join(line))

    # -- 4. scenes ----------------------------------------------------------
    names = json.loads((OUT / "examcheat_sig_names.json").read_text())
    V = np.load(OUT / "examcheat_sigs.npy")
    ph_of = {r["name"]: r["phase"] for r in recs}
    phases = [ph_of[n] for n in names]
    stems = [Path(n).name for n in names]
    S = (V @ V.T) / (THUMB * THUMB)
    np.fill_diagonal(S, -1.0)
    ii, jj = np.where(np.triu(S >= SCENE_T, 1))
    clusters = sorted(union_find(len(names), zip(ii.tolist(), jj.tolist())).values(),
                      key=len, reverse=True)
    print(f"\n[4] SCENES @cos>={SCENE_T}: {len(clusters)} clusters over {len(names)} videos "
          f"({sum(1 for c in clusters if len(c)==1)} singletons)")
    print(f"    {'#':>3s} {'n':>4s}  phase mix")
    rep["n_scenes"] = len(clusters)
    rep["scenes"] = []
    mixed = []
    for k, c in enumerate(clusters):
        mix = collections.Counter(phases[i] for i in c)
        ent = {"scene": k, "n": len(c), "phases": dict(mix),
               "examples": [stems[i] for i in c[:4]]}
        rep["scenes"].append(ent)
        if len(mix) > 1:
            mixed.append(ent)
        if k < 12:
            print(f"    {k:3d} {len(c):4d}  {dict(mix)}  e.g. {ent['examples'][:3]}")
    # scenes per phase (can each phase be split scene-disjointly on its own?)
    print(f"\n    scenes per phase (a phase with 1 scene cannot be split internally):")
    rep["scenes_per_phase"] = {}
    for ph in sorted(by_phase):
        ks = {k for k, c in enumerate(clusters) if any(phases[i] == ph for i in c)}
        sizes = sorted((sum(1 for i in clusters[k] if phases[i] == ph) for k in ks),
                       reverse=True)
        rep["scenes_per_phase"][ph] = {"n_scenes": len(ks), "sizes": sizes}
        print(f"      {ph:10s} {len(ks):3d} scenes, largest {sizes[:6]}")

    print(f"\n    clusters mixing >1 phase: {len(mixed)}  <-- cross-phase LEAKAGE risk")
    rep["mixed_phase_scenes"] = mixed
    for e in mixed:
        print(f"      scene {e['scene']:3d} n={e['n']:3d} {e['phases']}  e.g. {e['examples']}")

    # -- 5. V2 filename -> V3-V5 source linkage ----------------------------
    print(f"\n[5] LABELLED-CLIP SOURCE LINKAGE (filenames embed the source id)")
    dsc = {}
    for r in recs:
        if r["phase"] in ("V3", "V4", "V5"):
            m = re.search(r"DSC_(\d+)", r["stem"])
            if m:
                dsc.setdefault(m.group(1), []).append(f"{r['phase']}/{r['stem']}")
    hits = []
    for r in recs:
        if r["phase"] in ("V3", "V4", "V5"):
            continue
        m = re.search(r"DSC[_-](\d+)", r["stem"], re.I)
        if m and m.group(1) in dsc:
            hits.append({"clip": f"{r['phase']}/{r['stem']}", "dur": r.get("duration_s"),
                         "source": dsc[m.group(1)]})
    print(f"    labelled clips whose filename names an existing V3-V5 video: {len(hits)}")
    for h in hits:
        print(f"      {h['clip']:34s} {h['dur']:6.2f}s  <- {h['source']}")
    rep["labelled_clip_sources"] = hits

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "examcheat_verify_report.json").write_text(json.dumps(rep, indent=1))
    print(f"\nwrote {(REPORTS/'examcheat_verify_report.json').as_posix()}")


if __name__ == "__main__":
    main()
