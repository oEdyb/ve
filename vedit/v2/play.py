"""Live browser director stage: `ve play`."""

import contextlib
import hashlib
import json
import re
import shutil
import threading
import time
from collections.abc import Generator
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import cast
from urllib.parse import parse_qs, urlencode, urlsplit

import msgspec
from msgspec.structs import replace
from PIL import Image

from . import inspect
from .core.map import timeline_map
from .core.ops import FIELDS, options
from .core.schema import ProjectDoc, Refused
from .core.timeline import CompiledTimeline, compile_timeline, resolve
from .ingest import read_words
from .render import render
from .signals import analyze_timeline
from .store import load

PAGE = Path(__file__).with_name("play.html")
POLL_S = 0.4
KEEPALIVE_S = 10.0
CHUNK = 256 * 1024
VISUAL = ("place", "text", "hook", "zoom", "cam", "layout")
# Render and storyboard resolve project-relative asset paths, so they run inside the project folder.
# chdir is process-wide: one worker at a time.
_WORK = threading.RLock()


@contextlib.contextmanager
def _inside(root: Path) -> Generator[None, None, None]:
    with _WORK, contextlib.chdir(root):
        yield


def _absolute(doc: ProjectDoc, root: Path) -> ProjectDoc:
    def fix(value: str | None) -> str | None:
        return value if value is None or Path(value).is_absolute() else str(root / value)

    sources = {
        k: replace(s, path=fix(s.path) or s.path, normalized_path=fix(s.normalized_path), words_path=fix(s.words_path))
        for k, s in doc.sources.items()
    }
    return replace(doc, sources=sources)


def _snapshot(root: Path) -> tuple[ProjectDoc, str]:
    path = root / "ve.json"
    if not path.is_file():
        raise Refused("Not a ve project", "ve init FILE")
    raw = path.read_bytes()
    return msgspec.json.decode(raw, type=ProjectDoc), hashlib.sha256(raw).hexdigest()[:12]


def _compile(root: Path, alt: str | None) -> tuple[CompiledTimeline, ProjectDoc, str]:
    doc, fp = _snapshot(root)
    if alt and alt not in doc.versions:
        raise Refused(f"Unknown version {alt}", "ve show status")
    full = _absolute(doc, root)
    return compile_timeline(full, read_words(full), alt or None), doc, fp


def _name(alt: str | None) -> str:
    return alt or "main"


def _cached(root: Path, fp: str, alt: str | None) -> Path | None:
    path = root / f".ve/play/preview-{_name(alt)}-{fp}.mp4"
    return path if path.is_file() else None


def _query(fp: str, rev: int, alt: str | None) -> str:
    return urlencode({"fp": fp, "rev": rev, "alt": _name(alt)})


def _finding_time(t: CompiledTimeline, at: str) -> float | None:
    if not at:
        return None
    for shot in t.shots:
        if shot.id == at:
            return shot.start_frame / t.fps
    for op, lo, _ in t.pins:
        if op.id == at:
            return lo / t.fps
    target = at.split(":", 1)[-1]
    for shot in t.shots:
        if shot.id == target:
            return shot.start_frame / t.fps
    try:
        return resolve(t, target, read_words(t.doc)) / t.fps
    except (Refused, ValueError, KeyError, IndexError):
        return None


def _label(args: tuple[str, ...]) -> str:
    flags = set(options(args))
    rest = [a for a in args[1:] if a.split("=", 1)[0] not in flags]
    return " ".join(rest)[:48]


def stage_state(root: Path, alt: str | None = None) -> dict[str, object]:
    root = root.resolve()
    t, stored, fp = _compile(root, alt)
    doc, fps = t.doc, t.fps
    cuts = {c.id: c for c in doc.cuts}
    shots: list[dict[str, object]] = [
        dict(
            id=s.id,
            source=s.source,
            start_s=s.start_frame / fps,
            end_s=s.end_frame / fps,
            speed=s.speed,
            audio_lead_s=cuts[s.id].audio_lead_s if s.id in cuts else 0.0,
            audio_trail_s=cuts[s.id].audio_trail_s if s.id in cuts else 0.0,
        )
        for s in t.shots
    ]
    tracks: dict[str, list[dict[str, object]]] = {field: [] for field in dict.fromkeys(FIELDS.values())}
    for op, lo, hi in t.pins:
        tracks[FIELDS[op.name]].append(
            dict(
                id=op.id,
                **({"by": op.by} if op.by else {}),
                kind=op.name,
                lane="visual" if op.name in VISUAL else "audio",
                label=_label(op.args),
                start_s=lo / fps,
                end_s=hi / fps,
            )
        )
    tmap = timeline_map(t, signals=analyze_timeline(t, root), include_signals=True)
    raw = cast(list[dict[str, float]], tmap["visual_droughts"])
    droughts = [dict(start_s=d["from_s"], end_s=d["to_s"], duration_s=d["duration_s"]) for d in raw]
    findings = [dict(code=f.code, sev=f.sev, at=f.at, msg=f.msg, fix=f.fix, time_s=_finding_time(t, f.at)) for f in t.findings]
    query = _query(fp, stored.rev, alt)
    ready = _cached(root, fp, alt) is not None
    return dict(
        rev=stored.rev,
        fp=fp,
        preset=doc.preset,
        alt=alt,
        versions=["main", *stored.versions.keys()],
        fps=fps,
        frames=t.frames,
        duration_s=t.frames / fps,
        canvas=dict(width=doc.canvas.width, height=doc.canvas.height),
        signals=tmap["signals"],
        beats=tmap["beats"],
        cuts_per_min=tmap["cuts_per_min"],
        shots=shots,
        tracks=tracks,
        droughts=droughts,
        findings=findings,
        video_ready=ready,
        video_url=f"/media/preview.mp4?{query}" if ready else None,
        storyboard_url=f"/media/storyboard.jpg?{query}",
    )


def _prune(folder: Path, prefix: str, keep: Path | None = None) -> None:
    if not folder.is_dir():
        return
    for child in folder.iterdir():
        if child.name.startswith(prefix) and child != keep:
            shutil.rmtree(child, ignore_errors=True) if child.is_dir() else child.unlink(missing_ok=True)


def ensure_preview(root: Path, alt: str | None = None) -> tuple[Path, int, str]:
    root = root.resolve()
    with _inside(root):
        t, stored, fp = _compile(root, alt)
        found = _cached(root, fp, alt)
        if found:
            return found, stored.rev, fp
        target = root / f".ve/play/preview-{_name(alt)}-{fp}.mp4"
        rendered = render(t, target, proxy=True)
        _prune(target.parent, f"preview-{_name(alt)}-", rendered)
        return rendered, stored.rev, fp


def ensure_storyboard(root: Path, alt: str | None = None) -> Path:
    root = root.resolve()
    with _inside(root):
        t, _, fp = _compile(root, alt)
        out = root / f".ve/play/storyboard-{_name(alt)}-{fp}.jpg"
        if out.is_file():
            return out
        sb_dir = root / f".ve/play/sb-{_name(alt)}-{fp}"
        png = inspect.storyboard(t, sb_dir)
        with Image.open(png) as im:
            im.convert("RGB").save(out, "JPEG", quality=85)
        shutil.rmtree(sb_dir, ignore_errors=True)
        _prune(out.parent, f"storyboard-{_name(alt)}-", out)
        return out


def _stamp(root: Path) -> tuple[str, int]:
    path = root / "ve.json"
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return "", -1
    fp = hashlib.sha256(raw).hexdigest()[:12]
    try:
        rev = int(json.loads(raw).get("rev", -1))
    except (ValueError, AttributeError):
        rev = -1
    return fp, rev


class StageServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, root: Path, port: int, alt: str | None) -> None:
        self.root = root.resolve()
        self.alt = alt
        self.closing = threading.Event()
        super().__init__(("127.0.0.1", port), Handler)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/"

    def shutdown(self) -> None:
        self.closing.set()
        super().shutdown()


RANGE = re.compile(r"bytes=(\d*)-(\d*)")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    @property
    def stage(self) -> StageServer:
        return cast(StageServer, self.server)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - stdlib signature
        return

    def _alt(self) -> str | None:
        values = parse_qs(urlsplit(self.path).query).get("alt")
        if values is None:
            return self.stage.alt
        return None if values[0] in ("", "main") else values[0]

    def _send(self, status: int, body: bytes, kind: str, extra: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, data: object, status: int = 200) -> None:
        self._send(status, msgspec.json.encode(data), "application/json")

    def _guard(self, action: str) -> None:
        try:
            getattr(self, action)()
        except Refused as e:
            self._json(dict(ok=False, error=str(e), fix=e.fix), HTTPStatus.CONFLICT)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:  # noqa: BLE001 - surface any failure to the browser instead of dropping the socket
            self._json(dict(ok=False, error=f"{type(e).__name__}: {e}", fix="ve show findings"), HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_HEAD(self) -> None:
        self.do_GET()

    def do_GET(self) -> None:
        route = urlsplit(self.path).path
        actions = {
            "/": "_page",
            "/index.html": "_page",
            "/api/state": "_state",
            "/media/preview.mp4": "_preview",
            "/media/storyboard.jpg": "_storyboard",
            "/events": "_events",
        }
        if route not in actions:
            self._json(dict(ok=False, error="Not found"), HTTPStatus.NOT_FOUND)
            return
        self._guard(actions[route])

    def do_POST(self) -> None:
        if urlsplit(self.path).path != "/api/render":
            self._json(dict(ok=False, error="Not found"), HTTPStatus.NOT_FOUND)
            return
        self._guard("_render")

    def _page(self) -> None:
        self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")

    def _state(self) -> None:
        self._json(stage_state(self.stage.root, self._alt()))

    def _render(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            self.rfile.read(length)
        alt = self._alt()
        _, rev, fp = ensure_preview(self.stage.root, alt)
        self._json(dict(ok=True, rev=rev, fp=fp, video_url=f"/media/preview.mp4?{_query(fp, rev, alt)}"))

    def _storyboard(self) -> None:
        path = ensure_storyboard(self.stage.root, self._alt())
        self._send(200, path.read_bytes(), "image/jpeg")

    def _preview(self) -> None:
        alt = self._alt()
        requested = parse_qs(urlsplit(self.path).query).get("fp", [None])[0]
        fp = requested if requested and re.fullmatch(r"[0-9a-f]{12}", requested) else _stamp(self.stage.root)[0]
        path = _cached(self.stage.root, fp, alt) if fp else None
        if path is None:
            self._json(dict(ok=False, error="No preview for this rev", fix="POST /api/render"), HTTPStatus.NOT_FOUND)
            return
        self._file(path, "video/mp4")

    def _file(self, path: Path, kind: str) -> None:
        size = path.stat().st_size
        header = self.headers.get("Range")
        start, end, status = 0, size - 1, 200
        if header:
            m = RANGE.fullmatch(header.strip())
            if m and (m[1] or m[2]):
                if m[1]:
                    start = int(m[1])
                    end = min(int(m[2]), size - 1) if m[2] else size - 1
                else:
                    start = max(0, size - int(m[2]))
                status = 206
            if not m or start > end or start >= size:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Cache-Control", "no-store")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if self.command == "HEAD":
            return
        with path.open("rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(CHUNK, left))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)

    def _events(self) -> None:
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        root, closing = self.stage.root, self.stage.closing
        last = _stamp(root)
        self.wfile.write(f"event: rev\ndata: {json.dumps({'rev': last[1], 'fp': last[0]})}\n\n".encode())
        self.wfile.flush()
        quiet = time.monotonic()
        while not closing.wait(POLL_S):
            now = _stamp(root)
            if now != last:
                last = now
                self.wfile.write(f"event: rev\ndata: {json.dumps({'rev': now[1], 'fp': now[0]})}\n\n".encode())
                self.wfile.flush()
                quiet = time.monotonic()
            elif time.monotonic() - quiet > KEEPALIVE_S:
                self.wfile.write(b": keepalive\n\n")
                self.wfile.flush()
                quiet = time.monotonic()


def create_server(root: Path, port: int = 0, alt: str | None = None) -> StageServer:
    root = root.resolve()
    load(root)
    return StageServer(root, port, alt or None)


def serve(root: Path, port: int = 0, alt: str | None = None) -> None:
    server = create_server(root, port, alt)
    print(json.dumps(dict(ok=True, url=server.url)), flush=True)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.closing.set()
        server.server_close()
