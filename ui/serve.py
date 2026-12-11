"""ui/serve.py -- the two-page proof-of-concept UI. Python standard library only.

    .venv/Scripts/python.exe ui/serve.py --open      # warms both models, then opens the demo
    .venv/Scripts/python.exe ui/serve.py --cold      # skip warm-up (first upload pays for it)

Stop it with Ctrl-C, or with the "Close UI" button on the page.

TWO PAGES, ONE PIPELINE.

  DEMO  the hero clip already processed: the annotated video, and each event's VLM verdict shown
        beside the exact crop strip the verdict came from. Verdicts here are CACHED and replayed in
        sync with playback, which the page says out loud -- a precomputed replay presented as a live
        model would be a lie, and the whole point of this layer is that its output is auditable.

  TEST  upload a clip, run the identical `ui/job.py` on it live, and watch the same view assemble.
        Progress and each verdict stream over SSE as they land.

WHY STDLIB AND NOT FLASK. Nothing web-facing is installed in this venv (checked: no flask, fastapi,
uvicorn, starlette), and adding a dependency to a 6 GB-VRAM box for a proof of concept that needs
three routes is not a trade worth making.

WHY A HAND-ROLLED RANGE HANDLER. `SimpleHTTPRequestHandler` answers every GET with 200 and the entire
body. A browser `<video>` opens with `Range: bytes=0-1`, and a 200-with-everything reply makes it give
up -- the element stays black with no useful console error. So `_send_file` implements RFC 7233
(206, Content-Range, Accept-Ranges, 416) which is the single reason this is not a two-line
`http.server` invocation.

WHY ONE JOB AT A TIME. There is one GPU with 6 GB. Two concurrent pass-A scans would contend for it
and both would be slower than running them in sequence, so uploads go through a single worker thread.
The VLM is loaded ONCE and kept resident across jobs -- measured at 4.2 GB peak alongside pose with
1.8 GB free (docs/LATENCY.md section 4), which is what makes the second upload skip the 17 s load.

WHY --warm IS THE DEFAULT. Loading is not warming: `VlmReviewer.load()` moves the weights but CUDA
does not choose its kernels until the first real `generate`, so a merely-loaded server still charges
the first visitor ~100 s of autotune (see ui/warmup.py for the measurement). Warming at startup moves
that cost to before anyone is watching, which is the entire difference between a demo and an excuse.

ThreadingHTTPServer is required, not a nicety: the page fetches a video range and holds an open SSE
stream at the same time, and a single-threaded server would deadlock the two against each other.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import queue
import re
import shutil
import sys
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

STATIC = HERE / "static"
MEDIA = HERE / "media"
DEMO_DIR = MEDIA / "demo"
JOBS_DIR = MEDIA / "jobs"
UPLOADS = MEDIA / "uploads"

MAX_UPLOAD = 600 * 1024 * 1024                  # 600 MB; the test clips are 15-60 MB
ALLOWED_EXT = {".mp4", ".mkv", ".avi", ".mov", ".m4v", ".webm"}


# ------------------------------------------------------------------------------------- job registry

class Job:
    """One upload's lifecycle. Events are append-only so a reconnecting SSE client can replay."""

    def __init__(self, jid: str, video: Path, out: Path) -> None:
        self.id = jid
        self.video = video
        self.out = out
        self.events: list[tuple[str, dict]] = []
        self.done = False
        self.manifest: dict | None = None
        self._cv = threading.Condition()

    def emit(self, kind: str, payload: dict) -> None:
        with self._cv:
            self.events.append((kind, payload))
            if kind == "done":
                self.manifest = payload.get("manifest")
            if kind in ("done", "error"):
                self.done = True
            self._cv.notify_all()

    def follow(self, timeout: float = 0.5):
        """Yield (kind, payload) from index 0, blocking for new ones until the job finishes."""
        i = 0
        while True:
            with self._cv:
                while i >= len(self.events) and not self.done:
                    self._cv.wait(timeout)
                batch = self.events[i:]
                i = len(self.events)
                finished = self.done and i >= len(self.events)
            for e in batch:
                yield e
            if finished:
                return


JOBS: dict[str, Job] = {}
WORK: "queue.Queue[Job]" = queue.Queue()
_REVIEWER = None
_REVIEWER_LOCK = threading.Lock()
WARM: dict | None = None                                  # set by --warm; None means cold


def reviewer():
    """The one resident VlmReviewer. Imported lazily so the server starts without touching CUDA."""
    global _REVIEWER
    with _REVIEWER_LOCK:
        if _REVIEWER is None:
            from pipeline.vlm_review import VlmReviewer
            _REVIEWER = VlmReviewer()
        return _REVIEWER


def worker() -> None:
    """Single GPU consumer. One job at a time, forever."""
    from ui.job import run_job_safe
    while True:
        job = WORK.get()
        try:
            n = WORK.qsize()
            if n:
                job.emit("log", {"msg": f"{n} other job(s) queued behind this one"})
            run_job_safe(job.video, job.out, job.emit, reuse=False, reviewer=reviewer())
        finally:
            WORK.task_done()


# ---------------------------------------------------------------------------------- multipart parse

def parse_multipart_file(body: bytes, content_type: str) -> tuple[str | None, bytes | None]:
    """Pull the first file part out of a multipart/form-data body. -> (filename, data).

    Hand-rolled because `cgi` was removed in Python 3.13 (this box runs 3.13.14) and the alternative
    is a dependency. Only what is needed: find the boundary, take the first part that declares a
    filename, and return its bytes.
    """
    m = re.search(r'boundary=("?)([^";]+)\1', content_type or "", re.I)
    if not m:
        return None, None
    boundary = b"--" + m.group(2).encode("latin-1")
    for part in body.split(boundary):
        head, _, data = part.partition(b"\r\n\r\n")
        if not _ or b"filename=" not in head:
            continue
        fn = re.search(rb'filename="([^"]*)"', head)
        if not fn or not fn.group(1):
            continue
        return fn.group(1).decode("utf-8", "replace"), data.rstrip(b"\r\n-")
    return None, None


# ------------------------------------------------------------------------------------------ handler

class Handler(BaseHTTPRequestHandler):
    server_version = "HeimdallUI/1.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:
        if "/api/job/" in self.path and "/stream" in self.path:
            return                                        # SSE polls; do not spam the console
        sys.stderr.write(f"{self.log_date_time_string()}  {fmt % args}\n")

    # ---- helpers ----------------------------------------------------------------------------
    def _send_bytes(self, data: bytes, ctype: str, status: int = 200,
                    extra: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass

    def _json(self, obj, status: int = 200) -> None:
        self._send_bytes(json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8", status)

    def _err(self, status: int, msg: str) -> None:
        self._json({"error": msg}, status)

    def _send_file(self, path: Path) -> None:
        """Serve a file, honouring RFC 7233 byte ranges. See the module docstring on why."""
        if not path.is_file():
            return self._err(HTTPStatus.NOT_FOUND, f"not found: {path.name}")
        size = path.stat().st_size
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        rng = self.headers.get("Range")

        start, end = 0, size - 1
        partial = False
        if rng:
            m = re.match(r"bytes=(\d*)-(\d*)", rng.strip())
            if m:
                s, e = m.group(1), m.group(2)
                if s == "" and e == "":
                    pass
                elif s == "":                             # suffix range: last N bytes
                    start = max(0, size - int(e))
                else:
                    start = int(s)
                    end = int(e) if e else size - 1
                if start >= size or start > end:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                end = min(end, size - 1)
                partial = True

        length = end - start + 1
        self.send_response(HTTPStatus.PARTIAL_CONTENT if partial else HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        if partial:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        try:
            with path.open("rb") as f:
                f.seek(start)
                left = length
                while left > 0:
                    chunk = f.read(min(256 * 1024, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass                                          # the player seeked away; normal

    @staticmethod
    def _safe(root: Path, rel: str) -> Path | None:
        """Resolve `rel` under `root`, or None if it escapes. Blocks ../ traversal."""
        p = (root / rel.lstrip("/")).resolve()
        try:
            p.relative_to(root.resolve())
        except ValueError:
            return None
        return p

    # ---- GET --------------------------------------------------------------------------------
    def do_GET(self) -> None:                             # noqa: N802
        path = self.path.split("?", 1)[0]

        if path in ("/", "/index.html", "/demo", "/test"):
            return self._send_file(STATIC / "index.html")

        if path.startswith("/static/"):
            p = self._safe(STATIC, path[len("/static/"):])
            return self._send_file(p) if p else self._err(403, "forbidden")

        if path == "/api/demo":
            f = DEMO_DIR / "ui_manifest.json"
            if not f.is_file():
                return self._err(HTTPStatus.SERVICE_UNAVAILABLE,
                                 "demo not built yet -- run: python ui/prepare_demo.py")
            return self._send_bytes(f.read_bytes(), "application/json; charset=utf-8")

        if path == "/api/status":
            from ui.warmup import status_line
            return self._json({
                "warm": bool(WARM),
                "line": status_line(WARM),
                "gpu": (WARM or {}).get("gpu"),
                "demo_ready": (DEMO_DIR / "ui_manifest.json").is_file(),
                "busy": bool(WORK.unfinished_tasks),
                "queued": WORK.qsize(),
            })

        if path.startswith("/media/demo/"):
            p = self._safe(DEMO_DIR, path[len("/media/demo/"):])
            return self._send_file(p) if p else self._err(403, "forbidden")

        m = re.match(r"^/media/job/([\w-]+)/(.+)$", path)
        if m:
            job = JOBS.get(m.group(1))
            if not job:
                return self._err(HTTPStatus.NOT_FOUND, "unknown job")
            p = self._safe(job.out, m.group(2))
            return self._send_file(p) if p else self._err(403, "forbidden")

        m = re.match(r"^/api/job/([\w-]+)/stream$", path)
        if m:
            return self._sse(m.group(1))

        m = re.match(r"^/api/job/([\w-]+)$", path)
        if m:
            job = JOBS.get(m.group(1))
            if not job:
                return self._err(HTTPStatus.NOT_FOUND, "unknown job")
            return self._json({"id": job.id, "done": job.done, "manifest": job.manifest})

        return self._err(HTTPStatus.NOT_FOUND, f"no route for {path}")

    def _sse(self, jid: str) -> None:
        """Stream a job's progress as Server-Sent Events."""
        job = JOBS.get(jid)
        if not job:
            return self._err(HTTPStatus.NOT_FOUND, "unknown job")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            # Retry hint + an immediate comment so the browser fires `onopen` without waiting.
            self.wfile.write(b"retry: 2000\n: connected\n\n")
            self.wfile.flush()
            for kind, payload in job.follow():
                blob = json.dumps({"kind": kind, **payload})
                self.wfile.write(f"event: {kind}\ndata: {blob}\n\n".encode("utf-8"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass                                          # user navigated away mid-job

    # ---- POST -------------------------------------------------------------------------------
    def do_POST(self) -> None:                            # noqa: N802
        route = self.path.split("?", 1)[0]

        if route == "/api/shutdown":
            return self._shutdown()

        if route != "/api/upload":
            return self._err(HTTPStatus.NOT_FOUND, "no route")

        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0:
            return self._err(HTTPStatus.BAD_REQUEST, "empty body")
        if n > MAX_UPLOAD:
            return self._err(HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                             f"upload is {n / 1e6:.0f} MB; limit is {MAX_UPLOAD / 1e6:.0f} MB")

        body = b""
        while len(body) < n:                              # read() can return short
            chunk = self.rfile.read(min(1 << 20, n - len(body)))
            if not chunk:
                break
            body += chunk

        name, data = parse_multipart_file(body, self.headers.get("Content-Type", ""))
        if not name or not data:
            return self._err(HTTPStatus.BAD_REQUEST, "no file part in the upload")
        ext = Path(name).suffix.lower()
        if ext not in ALLOWED_EXT:
            return self._err(HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                             f"{ext or 'that'} is not a video I can read; "
                             f"try {', '.join(sorted(ALLOWED_EXT))}")

        jid = uuid.uuid4().hex[:12]
        UPLOADS.mkdir(parents=True, exist_ok=True)
        safe_name = re.sub(r"[^\w.\- ]", "_", Path(name).name)
        dst = UPLOADS / f"{jid}_{safe_name}"
        dst.write_bytes(data)

        out = JOBS_DIR / jid
        out.mkdir(parents=True, exist_ok=True)
        job = Job(jid, dst, out)
        JOBS[jid] = job
        WORK.put(job)
        job.emit("phase", {"phase": "queued", "pct": 1,
                           "msg": f"{safe_name} received ({len(data) / 1e6:.1f} MB), queued"})
        return self._json({"job_id": jid, "name": safe_name, "mb": round(len(data) / 1e6, 1)})

    def _shutdown(self) -> None:
        """Close the UI from the page. Loopback only, and never mid-job.

        A route that stops a process is a route worth being paranoid about. Two guards:
        LOOPBACK ONLY -- `--host 0.0.0.0` exposes this on the LAN, and anyone who can reach the page
        could otherwise kill it, so a non-loopback client is refused outright. There is no flag to
        turn that off; a demo server does not need a remote kill switch.
        NEVER MID-JOB -- an upload in flight is minutes of GPU work and the user's own file. Dropping
        it to honour a click on a button labelled "close" is not what the click meant.
        """
        peer = (self.client_address or ("",))[0]
        if peer not in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
            return self._err(HTTPStatus.FORBIDDEN,
                             f"shutdown is loopback-only; this request came from {peer}")
        if WORK.unfinished_tasks:
            return self._err(HTTPStatus.CONFLICT,
                             f"a job is still running ({WORK.qsize()} more queued) — "
                             f"let it finish, or stop the server from its own console")
        self._json({"stopping": True})
        # shutdown() blocks until serve_forever returns, and serve_forever is what dispatched this
        # handler, so calling it inline would deadlock the server against itself.
        threading.Thread(target=self.server.shutdown, daemon=True, name="shutdown").start()


def release_gpu() -> None:
    """Drop the resident model and hand the VRAM back. Best-effort by design."""
    global _REVIEWER, WARM
    _REVIEWER = None
    WARM = None
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            print("  released GPU memory")
    except Exception:
        pass                                              # exiting anyway; nothing to salvage


def main() -> None:
    global WARM, _REVIEWER
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8020)
    ap.add_argument("--host", default="127.0.0.1",
                    help="0.0.0.0 to expose on the LAN. Default is loopback only.")
    ap.add_argument("--clean", action="store_true", help="wipe previous uploads and job outputs")
    ap.add_argument("--warm", dest="warm", action="store_true", default=True,
                    help="load AND exercise both models before serving (default)")
    ap.add_argument("--cold", dest="warm", action="store_false",
                    help="skip warm-up; the first upload pays ~2 min of one-time cost")
    ap.add_argument("--open", action="store_true", help="open the demo page in a browser once warm")
    a = ap.parse_args()

    if a.clean:
        for d in (JOBS_DIR, UPLOADS):
            shutil.rmtree(d, ignore_errors=True)
    for d in (MEDIA, DEMO_DIR, JOBS_DIR, UPLOADS):
        d.mkdir(parents=True, exist_ok=True)

    demo_ready = (DEMO_DIR / "ui_manifest.json").is_file()

    # Bind BEFORE warming. Warming takes a minute or two, and discovering the port is already taken
    # after paying for it is a needlessly annoying way to find out.
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    srv.daemon_threads = True

    if a.warm:
        from ui.warmup import warm_all
        WARM = warm_all()
        # Hand the already-exercised model to the worker, or the first upload reloads it from disk.
        if WARM.get("reviewer") is not None:
            _REVIEWER = WARM["reviewer"]

    threading.Thread(target=worker, daemon=True, name="gpu-worker").start()

    url = f"http://{'127.0.0.1' if a.host == '0.0.0.0' else a.host}:{a.port}"
    print(f"\nHeimdall UI   {url}")
    print(f"  demo page : {'ready' if demo_ready else 'NOT BUILT -- run python ui/prepare_demo.py'}")
    print(f"  test page : ready (uploads -> {JOBS_DIR})")
    print(f"  models    : {'warm' if a.warm else 'COLD -- first upload pays the load'}")
    print("  stop      : Ctrl-C here, or the 'Close UI' button on the page")
    if a.open:
        import webbrowser
        webbrowser.open(f"{url}/#demo")
    try:
        srv.serve_forever()                               # returns when /api/shutdown fires
        print("\nclosed from the page")
    except KeyboardInterrupt:
        print("\nstopping")
    finally:
        srv.server_close()
        release_gpu()


if __name__ == "__main__":
    main()
