"""Local CPU smoke test for the tier-2 kernel, against the REAL crops (all 150 are already on disk
at samples/examcheat_crops_all/ -- 83 MB, so nothing needs downloading).

It runs the GENERATED tier2_kernel.py, not runner.py, because that is the file Kaggle executes.

Builds a fake mount that reproduces the two things about the real one that break naive code:
  * the crops sit under a `sample_of_our...` directory, while V1/V2 hold unrelated .mp4 files that
    must not be picked up -- so a decoy is planted;
  * the mount nests, yielding every file more than once -- so each crop is hardlinked twice.

Run:  .venv/Scripts/python.exe notebooks/kaggle/examcheat_tier2/smoke.py [limit] [max_frames]
"""
import importlib.machinery
import os
import runpy
import shutil
import sys
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SRC = REPO / "samples/examcheat_crops_all"
MOUNT = REPO / ".cache/tier2_smoke/input"
OUT = REPO / ".cache/tier2_smoke/working"
CROPDIR = ("rimmajeed/examcheating-multiv-video-based-dataset/"
           "sample_of_our_preprocessed_data_224x224_cropped_clips/224x224_cropped_videos")

LIMIT = sys.argv[1] if len(sys.argv) > 1 else "6"
MAXF = sys.argv[2] if len(sys.argv) > 2 else "12"


def build_mount() -> None:
    a = MOUNT / CROPDIR
    b = MOUNT / CROPDIR.replace("224x224_cropped_videos", "nested/224x224_cropped_videos")
    decoy = MOUNT / "rimmajeed/examcheating-multiv-video-based-dataset/V1/V1"
    for d in (a, b, decoy):
        d.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(SRC.glob("*.mp4")):
        for d in (a, b):
            q = d / p.name
            if not q.exists():
                os.link(p, q)               # hardlink: same volume, no 83 MB copy
        n += 1
    dq = decoy / "VID_20240101_000000.mp4"  # must NOT be selected: not under sample_of_our*
    if not dq.exists():
        os.link(next(SRC.glob("c1.mp4")), dq)
    print(f"mount: {n} crops x2 nestings + 1 decoy under {MOUNT}")


def main() -> None:
    if not SRC.exists():
        sys.exit(f"missing {SRC} -- the local crop copies are the smoke test's input")
    build_mount()
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    if "lap" not in sys.modules:
        try:
            import lap                                                        # noqa: F401
        except ImportError:
            # `lap` is absent locally; stub lapjv onto scipy so the REAL ByteTrack (Kalman, IoU
            # cascade, id bookkeeping) still runs. Only the assignment solver is substituted.
            # Same stub pipeline/track.py's own self-test uses.
            from scipy.optimize import linear_sum_assignment

            def _lapjv(cost, extend_cost=False, cost_limit=np.inf):
                n, m = cost.shape
                x, y = np.full(n, -1, int), np.full(m, -1, int)
                for i, j in zip(*linear_sum_assignment(cost)):
                    if cost[i, j] <= cost_limit:
                        x[i], y[j] = j, i
                return float(cost[x >= 0, :].sum()), x, y

            sys.modules["lap"] = mod = types.ModuleType("lap")
            mod.__version__, mod.lapjv = "stub", _lapjv
            # track.py calls importlib.util.find_spec("lap") at import time, and find_spec raises
            # on a sys.modules entry whose __spec__ is unset -- so the stub needs a real one.
            mod.__spec__ = importlib.machinery.ModuleSpec("lap", None)
            print("NOTE: 'lap' missing -> scipy lapjv stub in use for this test only")

    os.environ.update(TIER2_IN=str(MOUNT), TIER2_OUT=str(OUT), TIER2_LIMIT=LIMIT,
                      TIER2_MAXF=MAXF, YOLO_AUTOINSTALL="false")
    os.chdir(REPO)                          # track_video's default weights path is relative
    kernel = HERE / "tier2_kernel.py"
    if not kernel.exists():
        sys.exit(f"{kernel} missing -- run build_kernel.py first")
    print(f"\n=== running {kernel.name} limit={LIMIT} max_frames={MAXF} ===\n")
    runpy.run_path(str(kernel), run_name="__main__")

    # The point of the smoke test: the saved artefact must be loadable and shaped as 4.2 expects.
    npz = sorted(OUT.glob("tier2_*.npz"))
    print(f"\n=== artefact check: {len(npz)} npz ===")
    assert npz, "no npz written"
    import json
    labels = set()
    for f in npz:
        z = np.load(f, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        x, m, lab = z["x"], z["mask"], z["label"]
        assert x.shape[0] == m.shape[0] == len(lab) == len(meta), (f.name, x.shape, len(meta))
        assert x.shape[1:] == (int(round(10.0 * 5.0)), len(z["feats"])), x.shape
        assert set(lab.tolist()) <= {0, 1} and len(set(lab.tolist())) <= 1
        assert len(z["dominant"]) == len(meta) and z["dominant"].any(), "no dominant sid flagged"
        assert z["sig"].shape == (3 * 16 * 16,), z["sig"].shape
        assert np.isfinite(x).all() and set(np.unique(m).tolist()) <= {0.0, 1.0}
        for md in meta:
            assert md["cleanliness_available"] is False, "cleanliness must be unavailable"
            assert md["cleanliness"] == 0 and md["source_file"] == f.name[6:-4] + ".mp4"
            assert md["label"] == int(lab[0]) and "group" in md and "phase" in md
        labels |= set(lab.tolist())
        print(f"  {f.name:22s} x{x.shape} mask{m.shape} y={set(lab.tolist())} "
              f"g={meta[0]['group'] if meta else '-'} dom={z['dominant'].tolist()} cov="
              f"{[round(md['coverage'], 2) for md in meta]}")
    assert labels == {0, 1}, f"smoke run saw only labels {labels} -- widen the LIMIT sample"
    print("\nsmoke OK")


if __name__ == "__main__":
    main()
