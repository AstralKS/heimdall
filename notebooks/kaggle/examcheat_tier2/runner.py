"""Plan 4.2's training set: ExamCheat tier 2 (83 real-hall 224x224 crops) -> labelled tensors.

This is the ONLY labelled behaviour data the project has, so this kernel's job is to turn it into
the exact artefact 4.2 trains on: one `.npz` per crop holding `[N, T, D]` window tensors, a `[N, T]`
mask, and a binary label per row.

Four things decide whether that artefact is worth anything, and all four are MEASURED here.

  A. WHICH 83 FILES. The dataset ships 150 crops in one flat directory and the promised CSV
     annotations do not exist -- labels live only in the filename prefix. The 67 crops that must be
     excluded (one actor, one outfit, one red chair, and all of them cheating) are separated from
     the 83 real-hall ones by FPS ALONE: measured in reports/examcheat_crop_confound.json, the
     real-hall crops are 59.94 fps (same camera as tier 1) and every staged crop is 25/29/30 fps.
     So selection is `fps >= FPS_REAL_HALL_MIN`, re-measured from the decoder here, and the
     resulting class histogram is diffed against EXPECT. A mismatch is printed as a DISCREPANCY,
     not silently absorbed.

  B. DOES THE DETECTOR SEE ANYTHING AT 224x224. This is the headline risk. Every downstream number
     is void if YOLO11n finds ~0 persons in a 224 px frame, so `probe_imgsz` measures
     persons-per-frame and the fraction of frames containing a person at three inference sizes
     before the full pass runs, and the pass runs at whichever size actually detected the most.

  C. ONE SEAT IS NOT A SEAT MAP. A 224x224 crop is one student filling the frame, so seats.py's
     "seat position = identity" degenerates. Concretely: with no frame holding two tracks its pitch
     estimator returns 0.0 -> merge_px 0.0 -> every ByteTrack fragment of the ONE student becomes
     its own seat, which would shatter a single crop into several fake students each holding a
     partial window. `seats_for_crop` measures that case and collapses it, and reports what the
     unmodified estimator would have produced (`n_seats_raw`) so the collapse is auditable.
     windows.py already normalises absolute position and scale out of the tensor, so with one seat
     `dx`/`dy` simply become displacement from the student's own median position -- still meaningful
     (that is what leaning to a neighbour looks like), just no longer inter-seat.

  D. HOW 4.2 SPLITS IT. `phase` cannot: all 83 crops are the same phase, and the source video per
     crop is unknown (plan, open items). So each crop also carries an appearance `group` -- the
     connected components of a 0.90 cosine over 16x16 thumbnail signatures, the same grid and
     threshold data/audit.py and the verify kernel used -- so 4.2 can hold out whole groups instead
     of leaking near-duplicate crops of one student across the split.

`cleanliness` stays unavailable: the phone detector (3.4) is not wired in, so `phones` is never
passed and every window carries `cleanliness_available=False`. A window with no phone detector must
never be recorded as a window measured to be clean.

Outputs: tier2_<stem>.npz per crop (x [N,T,D], mask [N,T], label, group, dominant, meta) +
phase42_tier2.json
"""
import collections, itertools, json, os, subprocess, sys, time
from pathlib import Path

# Kaggle hands out a T4 (sm_75) or a P100 (sm_60) nondeterministically and its preinstalled torch is
# built sm_70+, so on a P100 every CUDA launch dies with cudaErrorNoKernelImageForDevice while
# torch.cuda.is_available() still returns True and lies. Two runs already died this way.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import cv2
import numpy as np

from pipeline.seats import assign_student_ids, build_seats, id_metrics
from pipeline.track import track_video
from pipeline.windows import build_windows, coverage_report, stack

cv2.setNumThreads(4)
# Overridable so the SHIPPED code is what gets smoke-tested locally, not a copy of it.
IN_ROOT = Path(os.environ.get("TIER2_IN", "/kaggle/input"))
OUT = Path(os.environ.get("TIER2_OUT", "/kaggle/working"))
LIMIT = int(os.environ.get("TIER2_LIMIT", "0"))       # >0: cap crops (smoke test only)

CROP_DIR = "sample_of_our"          # <root>/sample_of_our..._224x224_cropped_clips/224x224_.../*.mp4
PHASE = "crops224_real_hall"        # constant across tier 2 -- see (D): use `group`, not `phase`
FPS_REAL_HALL_MIN = 45.0            # real hall 59.94 vs staged 25/29/30 -- the only separator
CHEAT_CLS, NORMAL_CLS = ("c", "g", "m"), ("n", "nor")
EXPECT = {"c": 4, "g": 9, "m": 15, "n": 28, "nor": 27}     # examcheat_crop_confound.json, n=83
WIN_S, HOP_S, FEAT_HZ = 10.0, 5.0, 5.0                     # plan 4.1: windows are <=10 s
WIN_SWEEP = (5.0, 10.0)             # reported only; costs nothing (pure numpy, no re-decode)
SAMPLE_HZ = 10.0                    # 2 frames per 5 Hz cell to take a median over
CONF = 0.25
# 400 = guard only; the longest tier-2 crop is 11.95 s, i.e. 120 frames at SAMPLE_HZ. Overridable
# so the local smoke test can run the shipped code over a couple of seconds per crop.
MAX_FRAMES = int(os.environ.get("TIER2_MAXF", "400"))
IMGSZ_PROBE = (224, 640, 1280)
N_PROBE = 4
DEFAULT_MF = 0.9                    # only used when a crop provably shows >=2 people at once
SCENE_T, SIG_N, SIG_G = 0.90, 3, 16                        # group clustering; see (D)
SCENE_T_SWEEP = (0.90, 0.95, 0.98)  # reported: 0.90 chains transitively, so the choice needs numbers
# The crop is a per-STUDENT window, not a camera view: phase correlation would lock onto the
# student (the dominant moving content) and subtract exactly the motion the behaviour head needs.
# probe_imgsz measures what the stabiliser reports here so this is a number, not an opinion.
STABILIZE = False


def bootstrap() -> None:
    for mod in ("ultralytics", "lap"):
        try:
            __import__(mod)
        except ImportError:
            print(f"installing {mod} ...", flush=True)
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", mod], check=False)


def find_crops() -> list[Path]:
    """The mount is NOT /kaggle/input/<slug>; it nests, and yields each file more than once. Dedupe
    by filename (crop names are unique across the flat crop directory)."""
    seen, out = set(), []
    for p in sorted(IN_ROOT.rglob("*.mp4")):
        if not any(part.startswith(CROP_DIR) for part in p.parts) or p.name in seen:
            continue                 # V1/V2 also hold .mp4 files: match on the crop directory
        seen.add(p.name)
        out.append(p)
    if not out:
        sys.exit(f"no 224x224 crops found under {IN_ROOT} (looked for a '{CROP_DIR}*' directory)")
    return out


def label_of(stem: str) -> tuple[str, int]:
    """Prefix is the leading ALPHABETIC run, so `nor42` -> `nor` and not `n`. Both happen to be
    normal, but the class histogram that verifies the selection needs the real prefix."""
    cls = "".join(itertools.takewhile(str.isalpha, stem))
    return cls, 1 if cls in CHEAT_CLS else (0 if cls in NORMAL_CLS else -1)


def probe(p: Path) -> dict:
    """Decoder truth, not filename truth: fps is what selects tier 2, so it must be measured."""
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        return {"file": p.name, "error": "cv2 could not open"}
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps, nf = float(cap.get(cv2.CAP_PROP_FPS) or 0.0), int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    sig, idx = [], np.linspace(0, max(nf - 1, 0), SIG_N).astype(int)
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if ok else np.zeros((h or 1, w or 1), np.uint8)
        sig.append(cv2.resize(g, (SIG_G, SIG_G), interpolation=cv2.INTER_AREA).ravel())
    cap.release()
    cls, lab = label_of(p.stem)
    return {"file": p.name, "cls": cls, "label": lab, "w": w, "h": h, "fps": round(fps, 2),
            "n_frames": nf, "dur_s": round(nf / fps, 2) if fps else 0.0,
            "sig": np.concatenate(sig).astype(np.float32)}


def groups_of(metas: list[dict], thr: float = SCENE_T) -> list[int]:
    """Connected components of cosine >= thr over the thumbnail signatures -> group id per crop.
    Union-find, not clustering: leakage is transitive (a ~ b, b ~ c means all three are one group).
    That transitivity is also the risk -- measured on the real 83, thr=0.90 chains 30 crops into one
    component -- so the threshold is swept in the report and each crop's raw signature is saved in
    its .npz, letting 4.2 regroup without re-decoding anything."""
    s = np.stack([m["sig"] for m in metas])
    s = s / np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-9)
    parent = list(range(len(s)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in zip(*np.where(np.triu(s @ s.T >= thr, 1))):
        parent[find(int(i))] = find(int(j))
    root = {}
    return [root.setdefault(find(i), len(root)) for i in range(len(s))]


def stride_for(fps: float) -> int:
    """Sample on a PHYSICAL grid: ~SAMPLE_HZ regardless of the file's fps, so a feature cell always
    aggregates the same amount of real time (windows.py design decision 2)."""
    return max(1, int(round(fps / SAMPLE_HZ))) if fps > 0 else 1


def _cen(b) -> tuple[float, float]:
    return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0


def probe_imgsz(metas: list[dict], paths: dict) -> tuple[int, list[dict]]:
    """(B) + the STABILIZE evidence. 224x224 is 5.7x below the 1280 px the tier-1 detector was
    measured at, so whether a person is found at all is an open question -- answered here at three
    inference sizes, on crops spread across the classes. `stabilize=True` ONLY here, to measure the
    translation phase correlation reports on a crop whose dominant content is the student."""
    table = []
    for imgsz in IMGSZ_PROBE:
        ppf, lat, off, nz = [], [], [], 0
        for m in metas:
            tr = track_video(str(paths[m["file"]]), imgsz=imgsz, conf=CONF,
                             stride=stride_for(m["fps"]), max_frames=MAX_FRAMES,
                             stabilize=True, device="cpu")
            per = collections.Counter(d["f"] for d in tr["dets"])
            ppf += [per.get(f, 0) for f in tr["offsets"]]        # frames with 0 dets count as 0
            lat.append(tr["latency_s"]["median"])
            off += [max(abs(o[0]), abs(o[1])) for o in tr["offsets"].values()]
            nz += int(len(tr["dets"]) == 0)
        a = np.array(ppf, dtype=float)
        table.append({"imgsz": imgsz, "n_crops": len(metas), "n_frames": len(a),
                      "persons_per_frame_mean": round(float(a.mean()), 3),
                      "persons_per_frame_max": int(a.max()) if len(a) else 0,
                      "frac_frames_with_person": round(float((a > 0).mean()), 3),
                      "frac_frames_multi_person": round(float((a > 1).mean()), 3),
                      "crops_with_zero_dets": nz,
                      "latency_median_s": round(float(np.median(lat)), 3),
                      "stab_offset_px_p95": round(float(np.percentile(off, 95)), 1),
                      "stab_offset_px_max": round(float(np.max(off)), 1)})
        r = table[-1]
        print(f"  imgsz {imgsz:4d}: persons/frame {r['persons_per_frame_mean']:.3f} "
              f"frames_with_person {r['frac_frames_with_person']:.3f} "
              f"zero_det_crops {nz}/{len(metas)} {r['latency_median_s']:.3f}s/frame "
              f"stab_off p95/max {r['stab_offset_px_p95']}/{r['stab_offset_px_max']}px", flush=True)
    best = max(table, key=lambda r: (r["frac_frames_with_person"], -r["imgsz"]))
    return best["imgsz"], table


def seats_for_crop(dets: list[dict]) -> tuple[dict, dict, bool]:
    """(C). Build the seat map normally for its diagnostics, then collapse to ONE seat when the crop
    provably never shows two people at once. `peak_concurrent >= 2` is a hard physical fact (two
    tracks in one frame are two people), so those crops keep the real multi-seat map."""
    s = build_seats(dets, merge_frac=DEFAULT_MF)
    diag = {"n_tracks": s["n_tracks"], "n_seats_raw": s["n_seats"],
            "peak_concurrent": s["peak_concurrent"], "pitch_px_raw": round(s["seat_pitch_px"], 1)}
    if not dets or s["peak_concurrent"] >= 2:
        return s, diag, False
    c = np.median(np.array([_cen(d["xyxy"]) for d in dets]), axis=0)
    return ({"seats": [c.tolist()], "track_to_seat": {t: 0 for t in s["track_to_seat"]},
             "seat_pitch_px": 0.0, "merge_px": 0.0, "n_tracks": s["n_tracks"], "n_seats": 1,
             "peak_concurrent": s["peak_concurrent"], "cannot_link_pairs": 0}, diag, True)


def main() -> None:
    t0 = time.time()
    bootstrap()
    paths = {p.name: p for p in find_crops()}
    metas = [probe(p) for p in paths.values()]
    bad = [m for m in metas if "error" in m]
    sel = sorted((m for m in metas if "error" not in m
                  and m["fps"] >= FPS_REAL_HALL_MIN and m["label"] >= 0),
                 key=lambda m: m["file"])
    for gid, m in zip(groups_of(sel) if sel else [], sel):
        m["group"] = gid
    counts = collections.Counter(m["cls"] for m in sel)
    n_ch = sum(1 for m in sel if m["label"] == 1)
    disc = {k: {"expected": EXPECT.get(k, 0), "found": counts.get(k, 0)}
            for k in set(EXPECT) | set(counts) if EXPECT.get(k, 0) != counts.get(k, 0)}
    print(f"root={IN_ROOT}  crops found={len(paths)} unreadable={len(bad)}  "
          f"tier-2 selected={len(sel)} (fps>={FPS_REAL_HALL_MIN})", flush=True)
    print(f"labels from filename prefix: {dict(sorted(counts.items()))} -> "
          f"cheat={n_ch} normal={len(sel) - n_ch}", flush=True)
    if disc or len(sel) != 83 or n_ch != 28:
        print(f"\n*** DISCREPANCY *** expected 83 crops / 28 cheat / 55 normal and "
              f"{EXPECT}; got {len(sel)} / {n_ch} / {len(sel) - n_ch}. Per-class: {disc}\n",
              flush=True)
    sizes = collections.Counter((m["w"], m["h"]) for m in sel)
    gsz = collections.Counter(collections.Counter(m["group"] for m in sel).values())
    gsweep = {}
    for thr in SCENE_T_SWEEP:
        g = groups_of(sel, thr) if sel else []
        c = collections.Counter(g)
        gsweep[str(thr)] = {"n_groups": len(c), "largest_group": max(c.values(), default=0),
                            "singletons": sum(1 for v in c.values() if v == 1)}
    print(f"resolutions={dict(sizes)}  groups@{SCENE_T}={len({m['group'] for m in sel})} "
          f"(size->count {dict(sorted(gsz.items()))})", flush=True)
    print(f"  group threshold sweep: {gsweep}", flush=True)
    if LIMIT:
        # evenly spaced, not the first N, so a smoke run still sees both labels and both prefixes
        sel = [sel[i] for i in dict.fromkeys(np.linspace(0, len(sel) - 1, LIMIT).astype(int))]
        print(f"LIMIT={LIMIT}: smoke run on {[m['file'] for m in sel]}", flush=True)

    pidx = np.linspace(0, len(sel) - 1, min(N_PROBE, len(sel))).astype(int)
    print(f"\n[B] detector on 224x224, imgsz sweep {IMGSZ_PROBE} on "
          f"{[sel[i]['file'] for i in dict.fromkeys(pidx)]}", flush=True)
    imgsz, itab = probe_imgsz([sel[i] for i in dict.fromkeys(pidx)], paths)
    print(f"  -> running the full pass at imgsz={imgsz}", flush=True)

    rep = {"config": {"in_root": str(IN_ROOT), "phase": PHASE, "win_s": WIN_S, "hop_s": HOP_S,
                      "feat_hz": FEAT_HZ, "win_sweep": WIN_SWEEP, "sample_hz": SAMPLE_HZ,
                      "conf": CONF, "imgsz_selected": imgsz, "imgsz_probe": IMGSZ_PROBE,
                      "stabilize": STABILIZE, "default_merge_frac": DEFAULT_MF,
                      "fps_real_hall_min": FPS_REAL_HALL_MIN, "scene_t": SCENE_T,
                      "cleanliness_available": False,
                      "cleanliness_note": "phone detector (3.4) not built; COCO cell-phone measured "
                                          "unusable at ~40-50% recall. Windows carry "
                                          "cleanliness_available=false, NOT cleanliness=0."},
           "selection": {"n_crops_in_dir": len(paths), "unreadable": [m["file"] for m in bad],
                         "n_selected": len(sel), "cheat": n_ch, "normal": len(sel) - n_ch,
                         "per_class": dict(sorted(counts.items())), "expected_per_class": EXPECT,
                         "discrepancy": disc, "resolutions": {f"{k[0]}x{k[1]}": v
                                                              for k, v in sizes.items()},
                         "files": [m["file"] for m in sel],
                         "n_groups": len({m["group"] for m in sel}),
                         "group_size_hist": {str(k): v for k, v in sorted(gsz.items())},
                         "group_threshold_sweep": gsweep},
           "imgsz_probe": itab, "crops": [], "npz": []}

    xs, ys, ds, feats = [], [], [], []
    for m in sel:
        rec = {k: m[k] for k in ("file", "cls", "label", "fps", "dur_s", "n_frames", "group")}
        t = time.time()
        try:
            tr = track_video(str(paths[m["file"]]), imgsz=imgsz, conf=CONF,
                             stride=stride_for(m["fps"]), max_frames=MAX_FRAMES,
                             stabilize=STABILIZE, device="cpu")
            per = collections.Counter(d["f"] for d in tr["dets"])
            ppf = np.array([per.get(f, 0) for f in tr["offsets"]], dtype=float)
            seats, diag, collapsed = seats_for_crop(tr["dets"])
            dets = assign_student_ids(tr["dets"], seats)
            rec.update({"n_frames_read": tr["n_frames_read"], "stride": tr["stride"],
                        "n_dets": len(tr["dets"]), "n_track_ids": tr["n_track_ids"],
                        "persons_per_frame_mean": round(float(ppf.mean()), 3),
                        "persons_per_frame_max": int(ppf.max()) if len(ppf) else 0,
                        "frac_frames_with_person": round(float((ppf > 0).mean()), 3),
                        "seat_diag": diag, "seats_collapsed_to_one": collapsed,
                        "n_seats": seats["n_seats"], "sweep": {}})
            if dets and seats["seats"]:
                rec["id_metrics"] = {k: id_metrics(dets, seats, tr["n_frames_read"])[k]
                                     for k in ("sid_collisions", "occupancy_frac_median",
                                               "max_gap_frames", "seats_per_peak")}
            for ws in WIN_SWEEP:
                # phones deliberately NOT passed -> cleanliness_available=False on every window
                b = build_windows(dets, seats, tr["fps"], win_s=ws, hop_s=ws / 2, feat_hz=FEAT_HZ,
                                  video=m["file"], phase=PHASE)
                rec["sweep"][str(ws)] = coverage_report(b)
                if ws != WIN_S:
                    continue
                x, msk, meta = stack(b)
                # A crop is ONE labelled bag (the label is crop-level, from the filename), and
                # measured on the real crops some crops yield 2 sids -- a neighbour's body edges
                # into the 224 px window. Those rows inherit the crop's label, which is label noise
                # on the wrong person, so the sid holding the most observations is flagged: 4.2 can
                # either drop the rest or rely on MIL over the bag, but it must be able to tell.
                dom = max(((md["sid"], md["n_obs"]) for md in meta), key=lambda r: r[1],
                          default=(-1, 0))[0]
                for md in meta:
                    md.update({k: m[k] for k in ("cls", "label", "group", "fps", "dur_s")})
                    md["source_file"] = m["file"]
                    md["is_dominant_sid"] = bool(md["sid"] == dom)
                f = OUT / f"tier2_{Path(m['file']).stem}.npz"
                np.savez_compressed(f, x=x, mask=msk, meta=json.dumps(meta),
                                    feats=np.array(b["feats"]),
                                    label=np.full(len(meta), m["label"], np.int64),
                                    group=np.full(len(meta), m["group"], np.int64),
                                    dominant=np.array([md["is_dominant_sid"] for md in meta]),
                                    sig=m["sig"])       # so 4.2 can regroup at any threshold
                rec["kept_shape"] = list(x.shape)
                rep["npz"].append({"file": str(f), "shape": list(x.shape), "label": m["label"],
                                   "group": m["group"]})
                feats = b["feats"]
                xs += [w for w in x]
                ys += [m["label"]] * len(x)
                ds += [md["is_dominant_sid"] for md in meta]
        except Exception as e:                                                # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}"
            print(f"  {m['file']}: FAILED {rec['error']}", flush=True)
        rep["crops"].append(rec)
        if "error" not in rec:
            c10 = rec["sweep"][str(WIN_S)]
            print(f"  {m['file']:11s} y={m['label']} g{m['group']:<3d} {m['dur_s']:5.2f}s "
                  f"ppf={rec['persons_per_frame_mean']:.2f} seen={rec['frac_frames_with_person']:.2f} "
                  f"tracks={rec['n_track_ids']} seats={rec['n_seats']}"
                  f"{'(collapsed from ' + str(rec['seat_diag']['n_seats_raw']) + ')' if rec['seats_collapsed_to_one'] else ''} "
                  f"win={c10['n_windows']} cov={c10.get('coverage_mean', 0):.2f} "
                  f"{time.time() - t:.0f}s", flush=True)

    ok = [c for c in rep["crops"] if "error" not in c]
    ppf = np.array([c["persons_per_frame_mean"] for c in ok]) if ok else np.zeros(0)
    seen = np.array([c["frac_frames_with_person"] for c in ok]) if ok else np.zeros(0)
    agg = {"n_ok": len(ok), "n_failed": len(rep["crops"]) - len(ok),
           "crops_with_zero_dets": int((ppf == 0).sum()),
           "persons_per_frame_mean": round(float(ppf.mean()), 3) if len(ppf) else None,
           "persons_per_frame_median": round(float(np.median(ppf)), 3) if len(ppf) else None,
           "persons_per_frame_min": round(float(ppf.min()), 3) if len(ppf) else None,
           "persons_per_frame_max": round(float(ppf.max()), 3) if len(ppf) else None,
           "frac_frames_with_person_mean": round(float(seen.mean()), 3) if len(seen) else None,
           "frac_frames_with_person_min": round(float(seen.min()), 3) if len(seen) else None,
           "n_crops_seats_collapsed": sum(1 for c in ok if c["seats_collapsed_to_one"]),
           "n_crops_multi_seat": sum(1 for c in ok if c["n_seats"] > 1),
           "seats_raw_gt_1": sum(1 for c in ok if c["seat_diag"]["n_seats_raw"] > 1)}
    for ws in WIN_SWEEP:
        s = [c["sweep"][str(ws)] for c in ok if str(ws) in c["sweep"]]
        nw = [r["n_windows"] for r in s]
        cv = [r["coverage_mean"] for r in s if r["n_windows"]]
        agg[f"win_{ws}s"] = {"windows_total": int(np.sum(nw)),
                             "windows_per_crop": round(float(np.mean(nw)), 2) if nw else 0,
                             "crops_with_zero_windows": int(sum(1 for n in nw if n == 0)),
                             "coverage_mean": round(float(np.mean(cv)), 3) if cv else None,
                             "coverage_min": round(float(np.min(cv)), 3) if cv else None}
    if xs:
        a, yy = np.stack(xs), np.array(ys)
        agg["tensor_shape_all"] = list(a.shape)
        agg["label_counts_windows"] = {"cheat": int((yy == 1).sum()), "normal": int((yy == 0).sum())}
        agg["windows_on_dominant_sid"] = int(np.sum(ds))
        # per-class temporal variability per feature: the cheapest measurable answer to "do the
        # labels correspond to anything in these features", reported as numbers not a claim.
        if (yy == 1).any() and (yy == 0).any():
            agg["per_class_feature_std"] = {
                nm: {"cheat": round(float(a[yy == 1][:, :, i].std()), 4),
                     "normal": round(float(a[yy == 0][:, :, i].std()), 4)}
                for i, nm in enumerate(feats)}
        else:
            agg["per_class_feature_std"] = "not measured: only one class present in this run"
    rep["aggregate"] = agg
    rep["elapsed_s"] = round(time.time() - t0, 1)
    (OUT / "phase42_tier2.json").write_text(json.dumps(rep, indent=1, default=str))

    print(f"\n[HEADLINE] detector on 224x224 crops at imgsz={imgsz}: "
          f"persons/frame mean {agg['persons_per_frame_mean']} "
          f"(min {agg['persons_per_frame_min']}, max {agg['persons_per_frame_max']}), "
          f"frames containing a person {agg['frac_frames_with_person_mean']}, "
          f"crops with ZERO detections {agg['crops_with_zero_dets']}/{len(ok)}", flush=True)
    for k in ("n_crops_seats_collapsed", "n_crops_multi_seat", "seats_raw_gt_1"):
        print(f"  {k}: {agg[k]}", flush=True)
    for ws in WIN_SWEEP:
        print(f"  win_s={ws}: {agg[f'win_{ws}s']}", flush=True)
    print(f"  tensor {agg.get('tensor_shape_all')} labels {agg.get('label_counts_windows')} "
          f"npz={len(rep['npz'])} cleanliness_available=False", flush=True)
    print(f"done {len(ok)}/{len(rep['crops'])} crops in {rep['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
