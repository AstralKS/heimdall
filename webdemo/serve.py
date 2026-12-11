"""Heimdall web demo server -- Python standard library only.

WHY NOT SimpleHTTPRequestHandler. The stdlib's file handler answers every GET
with 200 and the whole body. Mobile Safari will not play an <video> served that
way: it opens with `Range: bytes=0-1`, and if the reply is 200-with-everything
instead of 206-with-one-byte it gives up and the element stays black with no
useful error. So RangeHandler below implements RFC 7233 byte ranges properly --
206, Content-Range, Accept-Ranges, 416 on unsatisfiable -- which is the whole
reason this file exists rather than a two-line http.server invocation.

ThreadingHTTPServer matters too: a phone fetches the poster images, the manifest
and a video range concurrently, and a single-threaded server serialises them into
a visible stall.

Binds 0.0.0.0 so a phone on the same WiFi can reach it.

Run:  python webdemo/serve.py [--port 8000]
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STATIC = HERE / "static"
MEDIA = HERE / "media"
PYTHON = sys.executable

# Directories this server must never write to, under any circumstance. These
# hold the only backups of the rendered overlays.
PROTECTED = {
    (ROOT / "reports" / "demo35_ORIG").resolve(),
    (ROOT / "reports" / "demo35_scored_ORIG").resolve(),
}

mimetypes.init()
MIME = {
    ".mp4": "video/mp4", ".m4v": "video/mp4", ".webm": "video/webm",
    ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
    ".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml", ".ico": "image/x-icon",
    ".webmanifest": "application/manifest+json",
}

RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


# --------------------------------------------------------------------------- #
# pipeline job runner (the "Run pipeline" button)
# --------------------------------------------------------------------------- #
class Job:
    """One background `pipeline.demo` run, polled by the browser.

    Deliberately at most one at a time: the pipeline writes to a hardcoded
    reports/demo35/ output directory, so two concurrent runs would interleave
    frames into the same mp4.
    """

    ARGS = ["-m", "pipeline.demo",
            "samples/examcheat_probe/DSC_0151.MOV", "V4", "0.3", "60"]
    CLIP_ID = "live_0151"
    OUT_DIR = ROOT / "reports" / "demo35"
    EXPECT_MP4 = OUT_DIR / "V4_DSC_0151_overlay.mp4"
    EXPECT_JSON = OUT_DIR / "V4_DSC_0151_demo.json"
    TIMEOUT_S = 300

    def __init__(self):
        self.lock = threading.Lock()
        self.state = "idle"          # idle | running | done | error
        self.started = 0.0
        self.finished = 0.0
        self.log: deque[str] = deque(maxlen=40)
        self.error = ""
        self.proc: subprocess.Popen | None = None
        self.result: dict | None = None
        self.stage = ""

    # -- public API ------------------------------------------------------- #
    def snapshot(self) -> dict:
        with self.lock:
            elapsed = ((self.finished or time.time()) - self.started) if self.started else 0.0
            return {
                "state": self.state,
                "stage": self.stage,
                "elapsed": round(elapsed, 1),
                "log": list(self.log)[-14:],
                "error": self.error,
                "result": self.result,
                "expected_s": 40,
            }

    def start(self) -> tuple[bool, str]:
        with self.lock:
            if self.state == "running":
                return False, "a run is already in progress"
            src = ROOT / "samples" / "examcheat_probe" / "DSC_0151.MOV"
            if not src.is_file():
                return False, f"sample clip missing: {src}"
            # Refuse to proceed if the pipeline's output dir is one of the backups.
            if self.OUT_DIR.resolve() in PROTECTED:
                return False, "refusing to run: output dir is a protected backup"
            self.state = "running"
            self.stage = "starting interpreter"
            self.started = time.time()
            self.finished = 0.0
            self.log.clear()
            self.error = ""
            self.result = None
        threading.Thread(target=self._run, daemon=True).start()
        return True, "started"

    # -- worker ----------------------------------------------------------- #
    def _note(self, line: str, stage: str | None = None):
        with self.lock:
            self.log.append(line)
            if stage:
                self.stage = stage

    def _run(self):
        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        try:
            self._note(f"$ python {' '.join(self.ARGS)}", "detect / track / score")
            proc = subprocess.Popen(
                [PYTHON, *self.ARGS], cwd=str(ROOT), env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
            )
            with self.lock:
                self.proc = proc
            deadline = time.time() + self.TIMEOUT_S
            for line in proc.stdout:            # type: ignore[union-attr]
                line = line.rstrip()
                if line:
                    self._note(line[:220])
                if time.time() > deadline:
                    proc.kill()
                    raise TimeoutError(f"pipeline exceeded {self.TIMEOUT_S}s")
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"pipeline exited {rc}")

            if not self.EXPECT_MP4.is_file():
                raise RuntimeError(f"expected output missing: {self.EXPECT_MP4.name}")

            self._note("re-encoding overlay to H.264 for phone playback",
                       "transcoding for browser")
            info, meta = self._republish()
            with self.lock:
                self.state = "done"
                self.stage = "complete"
                self.finished = time.time()
                self.result = {"clip_id": self.CLIP_ID, "info": info, "meta": meta,
                               "cachebust": int(time.time())}
            self._note("done")
        except Exception as exc:                                  # noqa: BLE001
            with self.lock:
                self.state = "error"
                self.stage = "failed"
                self.finished = time.time()
                self.error = f"{type(exc).__name__}: {exc}"
            self._note(f"ERROR {self.error}")

    def _republish(self) -> tuple[dict, dict]:
        """Re-encode the fresh overlay into media/ and update manifest.json."""
        sys.path.insert(0, str(HERE))
        import build_media as bm                                   # noqa: PLC0415

        dst = MEDIA / f"{self.CLIP_ID}.mp4"
        info = bm.transcode(self.EXPECT_MP4, dst)
        if not info:
            raise RuntimeError("H.264 re-encode of the new overlay failed")

        meta = {}
        if self.EXPECT_JSON.is_file():
            try:
                meta = json.loads(self.EXPECT_JSON.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        badges, stats, cats = bm.clip_facts(meta)
        events = bm.compact_events(meta)

        mpath = HERE / "manifest.json"
        try:
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
            for clip in manifest.get("clips", []):
                if clip.get("id") == self.CLIP_ID:
                    clip.update({k: info[k] for k in
                                 ("w", "h", "fps", "frames", "dur", "bytes",
                                  "src_bytes")})
                    clip["badges"] = badges
                    clip["stats"] = stats
                    clip["categories"] = cats
                    clip["events"] = events
                    clip["note"] = (meta.get("note") or "")[:400]
                    clip["rebuilt_at"] = time.strftime("%H:%M:%S")
                    break
            manifest["generated"] = time.strftime("%Y-%m-%d %H:%M:%S")
            mpath.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        except Exception as exc:                                  # noqa: BLE001
            self._note(f"manifest refresh skipped: {exc}")

        return ({"w": info["w"], "h": info["h"], "frames": info["frames"],
                 "dur": info["dur"], "bytes": info["bytes"]},
                {"badges": badges, "stats": stats, "categories": cats,
                 "events": events})


JOB = Job()


# --------------------------------------------------------------------------- #
# HTTP
# --------------------------------------------------------------------------- #
class RangeHandler(BaseHTTPRequestHandler):
    server_version = "HeimdallDemo/1.0"
    protocol_version = "HTTP/1.1"          # keep-alive; needs exact Content-Length

    # ---- plumbing ------------------------------------------------------- #
    def log_message(self, fmt, *args):
        sys.stderr.write("  %s %s\n" % (self.address_string(), fmt % args))

    def _resolve(self, url_path: str) -> Path | None:
        """Map a URL path to a file inside webdemo/, or None if out of bounds."""
        clean = url_path.split("?", 1)[0].split("#", 1)[0]
        try:
            from urllib.parse import unquote
            clean = unquote(clean)
        except Exception:
            pass
        if clean in ("", "/"):
            clean = "/index.html"
        rel = clean.lstrip("/")
        # static/ is the document root; media/ and manifest.json sit beside it
        candidates = [STATIC / rel, HERE / rel]
        for cand in candidates:
            try:
                r = cand.resolve()
            except OSError:
                continue
            if not (r == HERE or HERE in r.parents):
                continue                       # escape attempt
            if r.is_file():
                return r
        return None

    def _head(self, status: int, ctype: str, length: int | None,
              extra: dict | None = None):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()

    def _json(self, obj, status: int = 200):
        body = json.dumps(obj).encode("utf-8")
        self._head(status, MIME[".json"], len(body),
                   {"Cache-Control": "no-store"})
        if self.command != "HEAD":
            self.wfile.write(body)

    def _text(self, status: int, msg: str):
        body = msg.encode("utf-8")
        self._head(status, "text/plain; charset=utf-8", len(body),
                   {"Cache-Control": "no-store"})
        if self.command != "HEAD":
            self.wfile.write(body)

    # ---- range parsing -------------------------------------------------- #
    @staticmethod
    def _parse_range(header: str, size: int):
        """Return (start, end) inclusive, 'invalid', or None for no/multi range."""
        if not header:
            return None
        header = header.strip()
        if "," in header:
            return None                        # multi-range: serve whole body
        m = RANGE_RE.match(header)
        if not m:
            return None
        s, e = m.group(1), m.group(2)
        if s == "" and e == "":
            return None
        if s == "":                            # suffix: last N bytes
            n = int(e)
            if n == 0:
                return "invalid"
            start = max(0, size - n)
            return start, size - 1
        start = int(s)
        if start >= size:
            return "invalid"
        end = int(e) if e != "" else size - 1
        end = min(end, size - 1)
        if end < start:
            return "invalid"
        return start, end

    # ---- verbs ---------------------------------------------------------- #
    def do_GET(self):
        self._serve(body=True)

    def do_HEAD(self):
        self._serve(body=False)

    def do_POST(self):
        if self.path.split("?")[0] == "/api/analyze":
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n:
                    self.rfile.read(n)
            except Exception:
                pass
            ok, msg = JOB.start()
            return self._json({"ok": ok, "message": msg, **JOB.snapshot()},
                              200 if ok else 409)
        return self._text(HTTPStatus.NOT_FOUND, "no such endpoint")

    # ---- dispatch ------------------------------------------------------- #
    def _serve(self, body: bool):
        path = self.path.split("?", 1)[0]

        if path == "/api/health":
            return self._json({"ok": True, "clips": (HERE / "manifest.json").is_file(),
                               "time": time.strftime("%H:%M:%S")})
        if path == "/api/analyze":
            return self._json(JOB.snapshot())

        target = self._resolve(path)
        if target is None:
            return self._text(HTTPStatus.NOT_FOUND, f"404 not found: {path}")
        return self._send_file(target, body)

    def _send_file(self, path: Path, body: bool):
        try:
            size = path.stat().st_size
        except OSError:
            return self._text(HTTPStatus.NOT_FOUND, "404")

        ctype = MIME.get(path.suffix.lower()) or \
            mimetypes.guess_type(path.name)[0] or "application/octet-stream"

        # HTML/JSON must never be cached or the phone shows a stale dashboard
        # after a pipeline run; media is content-addressed enough to cache.
        if path.suffix.lower() in (".html", ".json"):
            cache = "no-store"
        elif path.suffix.lower() in (".css", ".js"):
            cache = "no-cache"
        else:
            cache = "public, max-age=300"

        rng = self._parse_range(self.headers.get("Range", ""), size)

        if rng == "invalid":
            self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            return

        if rng is None:
            self._head(HTTPStatus.OK, ctype, size, {"Cache-Control": cache})
            if body:
                self._pump(path, 0, size - 1 if size else -1)
            return

        start, end = rng
        length = end - start + 1
        self.send_response(HTTPStatus.PARTIAL_CONTENT)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(length))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", cache)
        self.end_headers()
        if body:
            self._pump(path, start, end)

    def _pump(self, path: Path, start: int, end: int, chunk: int = 128 * 1024):
        if end < start:
            return
        remaining = end - start + 1
        try:
            with path.open("rb") as fh:
                fh.seek(start)
                while remaining > 0:
                    buf = fh.read(min(chunk, remaining))
                    if not buf:
                        break
                    self.wfile.write(buf)
                    remaining -= len(buf)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            # Normal: phones abort ranges constantly while seeking.
            pass


def lan_ip() -> str:
    """Best-effort primary LAN address (no packet is actually sent)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except Exception:
        try:
            return socket.gethostbyname(socket.gethostname())
        except Exception:
            return "127.0.0.1"
    finally:
        s.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="0.0.0.0")
    args = ap.parse_args()

    if not (HERE / "manifest.json").is_file():
        print("manifest.json missing -- run:  python webdemo/build_media.py",
              file=sys.stderr)
        return 2

    srv = ThreadingHTTPServer((args.host, args.port), RangeHandler)
    srv.daemon_threads = True
    ip = lan_ip()
    bar = "=" * 58
    print(bar)
    print("  Heimdall proctoring demo -- serving")
    print(bar)
    print(f"  On this PC : http://localhost:{args.port}")
    print(f"  On a phone : http://{ip}:{args.port}      <-- same WiFi")
    print(bar)
    print("  Ctrl-C to stop")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping")
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
