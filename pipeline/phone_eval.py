"""Join hand labels to the candidate dump from the phone kernel and score, per student.

Deliberately NOT on Kaggle: this reads a JSON of already-computed boxes and does IoU-free centre
containment plus a threshold sweep. There is no model forward pass in here, so the
"heavy compute runs in the cloud" rule is not in play -- re-running the kernel to try a different
operating point would be.

The labels are per (frame_key, student_index) binary "is a phone visible in this student's
region", produced by eye from the kernel's magnified sheet_*.jpg. 1 = visible, 0 = none,
-1 = cannot tell (excluded from precision/recall and reported separately, because silently
scoring a coin flip as a negative is how a recall number gets inflated).

usage:  python -m pipeline.phone_eval <phone_probe.json> <labels.json> [--draw CFG --thr 0.3]
"""
import json
import sys
from pathlib import Path

import numpy as np

from pipeline.phones import average_precision, per_student, pr_sweep

THRS = [0.04, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
BUCKETS = ((0, 150, "far"), (150, 250, "mid"), (250, 10000, "near"))   # by person box height px


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    """95% Wilson score interval. Used because n here is tens, not thousands: a recall of 8/9
    quoted bare would imply a precision this label set cannot support."""
    if n <= 0:
        return (None, None)
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z / d * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return (round(max(0.0, c - h), 3), round(min(1.0, c + h), 3))


def load(probe: Path, labels: Path):
    rep = json.loads(probe.read_text())
    lab = json.loads(labels.read_text())
    return rep, lab


def scores_of(rep: dict, lab: dict) -> tuple[list[str], dict, list[dict]]:
    """-> (config names, {cfg: [score per labelled student]}, [meta per labelled student])."""
    cfgs = [c["name"] for c in rep["config"]["cfgs"]]
    per: dict = {c: [] for c in cfgs}
    meta: list[dict] = []
    for fr in rep["frames"]:
        L = lab.get(fr["key"])
        if not L:
            continue
        regions = fr["regions"]
        ps = {}
        for c in cfgs:
            d = fr["cand"].get(c) or {}
            if "per_student" in d:
                ps[c] = {int(k): v for k, v in d["per_student"].items()}
            else:
                b = np.array(d.get("boxes") or [], float).reshape(-1, 5)
                ps[c] = per_student(b, regions)
        for rg in regions:
            y = L.get(str(rg["i"]))
            if y is None:
                continue
            meta.append({"key": fr["key"], "phase": fr["phase"], "i": rg["i"], "y": int(y),
                         "person_h": rg["person_h"]})
            for c in cfgs:
                per[c].append(float(ps[c].get(rg["i"], 0.0)))
    return cfgs, per, meta


def table(cfgs, per, meta, rep) -> list[dict]:
    y = [m["y"] for m in meta]
    use = [k for k, v in enumerate(y) if v in (0, 1)]
    yy = [y[k] for k in use]
    rows = []
    for c in cfgs:
        s = [per[c][k] for k in use]
        sw = pr_sweep(s, yy, THRS)
        best = max(sw, key=lambda r: (r["f1"], r["recall"]))
        lat = (rep.get("latency") or {}).get(c, {})
        rows.append({"cfg": c, "ap": average_precision(s, yy), "best": best,
                     "latency_s": lat.get("median_s"), "sweep": sw,
                     "recall_ci95": wilson(best["tp"], best["tp"] + best["fn"]),
                     "precision_ci95": wilson(best["tp"], best["tp"] + best["fp"]),
                     "r_at_p50": max([r["recall"] for r in sw if r["precision"] >= 0.5] or [0.0]),
                     "r_at_p70": max([r["recall"] for r in sw if r["precision"] >= 0.7] or [0.0])})
    rows.sort(key=lambda r: -(r["ap"] if r["ap"] == r["ap"] else -1))
    return rows


def strat(cfg: str, per, meta, thr: float) -> dict:
    out = {}
    for lo, hi, nm in BUCKETS:
        idx = [k for k, m in enumerate(meta) if m["y"] in (0, 1) and lo <= m["person_h"] < hi]
        pos = [k for k in idx if meta[k]["y"] == 1]
        hit = [k for k in pos if per[cfg][k] >= thr]
        out[nm] = {"n": len(idx), "pos": len(pos),
                   "recall": round(len(hit) / len(pos), 3) if pos else None}
    for ph in sorted({m["phase"] for m in meta}):
        idx = [k for k, m in enumerate(meta) if m["y"] in (0, 1) and m["phase"] == ph]
        pos = [k for k in idx if meta[k]["y"] == 1]
        hit = [k for k in pos if per[cfg][k] >= thr]
        out[ph] = {"n": len(idx), "pos": len(pos),
                   "recall": round(len(hit) / len(pos), 3) if pos else None}
    return out


def draw_evidence(rep, lab, cfg: str, thr: float, frames_dir: Path, out_dir: Path) -> list[str]:
    """TP green / FN red / FP orange per student, plus the surviving candidate boxes."""
    import cv2
    out_dir.mkdir(parents=True, exist_ok=True)
    made = []
    for fr in rep["frames"]:
        L = lab.get(fr["key"])
        src = frames_dir / f"frame_{fr['key']}.jpg"
        if not L or not src.exists():
            continue
        img = cv2.imread(str(src))
        d = fr["cand"].get(cfg) or {}
        boxes = np.array(d.get("boxes") or [], float).reshape(-1, 5)
        ps = ({int(k): v for k, v in d["per_student"].items()} if "per_student" in d
              else per_student(boxes, fr["regions"]))
        n = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
        for rg in fr["regions"]:
            y = L.get(str(rg["i"]))
            if y is None or int(y) not in (0, 1):
                continue
            p = ps.get(rg["i"], 0.0) >= thr
            tag = ("TP" if p else "FN") if int(y) == 1 else ("FP" if p else "TN")
            n[tag] += 1
            col = {"TP": (0, 220, 0), "FN": (0, 0, 255), "FP": (0, 165, 255),
                   "TN": (120, 120, 120)}[tag]
            x1, y1, x2, y2 = rg["region"]
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 2 if tag != "TN" else 1)
            cv2.putText(img, f"{rg['i']}:{tag}", (x1 + 3, y1 + 24), cv2.FONT_HERSHEY_SIMPLEX,
                        0.62, col, 2, cv2.LINE_AA)
        for x1, y1, x2, y2, sc in boxes:
            if sc >= thr:
                cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 2)
        cv2.rectangle(img, (0, 0), (1200, 44), (0, 0, 0), -1)
        cv2.putText(img, f"{fr['key']}  {cfg} @thr{thr}  "
                    f"TP{n['TP']} FN{n['FN']} FP{n['FP']} TN{n['TN']}", (8, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2, cv2.LINE_AA)
        f = out_dir / f"phoneeval_{fr['key']}_{cfg}.jpg"
        cv2.imwrite(str(f), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        made.append(str(f))
    return made


def main() -> None:
    probe, labels = Path(sys.argv[1]), Path(sys.argv[2])
    rep, lab = load(probe, labels)
    cfgs, per, meta = scores_of(rep, lab)
    n_unsure = sum(1 for m in meta if m["y"] == -1)
    pos = sum(1 for m in meta if m["y"] == 1)
    print(f"labelled students: {len(meta)}  phone={pos}  none={len(meta)-pos-n_unsure}  "
          f"unsure={n_unsure} (excluded)  frames={len({m['key'] for m in meta})}")
    rows = table(cfgs, per, meta, rep)
    print(f"\n{'cfg':14s} {'AP':>6s} {'P':>6s} {'R':>6s} {'F1':>6s} {'@thr':>6s} "
          f"{'R@P50':>6s} {'R@P70':>6s} {'lat_s':>7s}   tp/fp/fn   R 95% CI")
    for r in rows:
        b = r["best"]
        print(f"{r['cfg']:14s} {r['ap']:6.3f} {b['precision']:6.3f} {b['recall']:6.3f} "
              f"{b['f1']:6.3f} {b['thr']:6.2f} {r['r_at_p50']:6.3f} {r['r_at_p70']:6.3f} "
              f"{(r['latency_s'] or 0):7.3f}   {b['tp']}/{b['fp']}/{b['fn']}   "
              f"{r['recall_ci95']}")
    top = rows[0]
    print(f"\nsweep for {top['cfg']}:")
    for s in top["sweep"]:
        print(f"  thr={s['thr']:<5} P={s['precision']:<6} R={s['recall']:<6} F1={s['f1']:<6} "
              f"tp/fp/fn={s['tp']}/{s['fp']}/{s['fn']}")
    print(f"\nstratified recall for {top['cfg']} @thr={top['best']['thr']}:")
    for k, v in strat(top["cfg"], per, meta, top["best"]["thr"]).items():
        print(f"  {k:6s} n={v['n']:3d} pos={v['pos']:3d} recall={v['recall']}")
    out = {"n_labelled": len(meta), "n_pos": pos, "n_unsure": n_unsure, "rows": rows,
           "strat_top": strat(top["cfg"], per, meta, top["best"]["thr"]),
           "labels_used": meta}
    Path("reports/phone_eval.json").write_text(json.dumps(out, indent=1))
    print("\nwrote reports/phone_eval.json")
    if "--draw" in sys.argv:
        cfg = sys.argv[sys.argv.index("--draw") + 1]
        thr = float(sys.argv[sys.argv.index("--thr") + 1]) if "--thr" in sys.argv else \
            next(r["best"]["thr"] for r in rows if r["cfg"] == cfg)
        made = draw_evidence(rep, lab, cfg, thr, probe.parent, Path("results/images/phone"))
        print(f"drew {len(made)} evidence frames for {cfg} @thr{thr}")
        for m in made:
            print("  " + m)


if __name__ == "__main__":
    main()
