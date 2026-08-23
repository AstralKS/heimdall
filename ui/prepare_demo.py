"""ui/prepare_demo.py -- build the Demo page's artefacts once, from the cached hero scan.

    .venv/Scripts/python.exe ui/prepare_demo.py

The Demo page is not a special code path: it is `ui/job.py` run ahead of time on the hero clip, so
what it shows is exactly what an upload produces. Pass A is REUSED from
`reports/behaviour/hero_seat12`, so this costs the annotated re-render plus one VLM pass (~1-2 min)
rather than a full GPU re-scan (~19 min).

NOTHING HERE WRITES TO reports/. The cached signals are copied OUT of the report directory into
ui/media/demo/ and everything is produced there. `reports/behaviour/hero_seat12/annotated.mp4` is a
deliverable render with known overlay defects that are tracked separately -- silently overwriting it
from a UI build script would destroy the only copy.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

from ui.job import run_job                                              # noqa: E402

SRC_SIGNALS = REPO / "reports" / "behaviour" / "hero_seat12"
VIDEO = REPO.parent / "Test_dataset" / "Seat No. 12 was seen taking a piece of paper from the desk.mkv"
DEMO_DIR = HERE / "media" / "demo"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--video", type=Path, default=VIDEO)
    ap.add_argument("--signals", type=Path, default=SRC_SIGNALS)
    ap.add_argument("--out", type=Path, default=DEMO_DIR)
    ap.add_argument("--vlm-limit", type=int, default=24)
    ap.add_argument("--rescan", action="store_true",
                    help="ignore the cached pass A and re-scan on the GPU (~19 min)")
    a = ap.parse_args()

    if not a.video.exists():
        raise SystemExit(f"video not found: {a.video}")
    a.out.mkdir(parents=True, exist_ok=True)

    reuse = not a.rescan
    if reuse:
        need = ["signals.jsonl", "signals_meta.json"]
        missing = [n for n in need if not (a.signals / n).exists()]
        if missing:
            raise SystemExit(f"cached pass A incomplete in {a.signals}: missing {missing}. "
                             f"Run tools/run_pass_a.py --only hero, or pass --rescan.")
        for n in need:
            dst = a.out / n
            if not dst.exists() or dst.stat().st_mtime < (a.signals / n).stat().st_mtime:
                shutil.copy2(a.signals / n, dst)
                print(f"copied {n} -> {dst}")

    def emit(kind: str, payload: dict) -> None:
        if kind == "verdict":
            v = payload["verdict"]
            print(f"  [{payload['done']}/{payload['total']}] {v['id']} "
                  f"{str(v.get('pattern'))[:22]:22} -> {str(v.get('answer')):8} "
                  f"'{(v.get('visible') or '')[:44]}'", flush=True)
        elif kind == "error":
            print(f"!! {payload['msg']}", flush=True)
        else:
            print(f"[{payload.get('pct', '--')}%] {payload.get('msg', kind)}", flush=True)

    m = run_job(a.video, a.out, emit, reuse=reuse, vlm_limit=a.vlm_limit)

    print("\n" + "=" * 68)
    print(f"clip      {m['clip']}  ({m['duration_s']}s, {m['n_seats']} seats)")
    print(f"events    {m['n_events']}  ({m['n_reviewed']} reviewed by the VLM)")
    print(f"video     {m['video']}  {m.get('video_info')}")
    print(f"crops     {sum(1 for e in m['events'] if e.get('crop'))} strips")
    print(f"timings   {m['timings_s']}")
    print("=" * 68)
    print(f"\ndemo ready -> {a.out / 'ui_manifest.json'}")
    print("start the server:  .venv/Scripts/python.exe ui/serve.py")


if __name__ == "__main__":
    main()
