"""Live browser director stage: `ve play`."""

import contextlib
import hashlib
import json
import os
import re
import socket
import sys
import threading
import time
from collections.abc import Generator
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import BinaryIO, Literal, cast
from urllib.parse import parse_qs, urlsplit

import msgspec
from PIL import Image

from vedit import media

from . import comments, inspect, play_cache
from .cache import Cache, RedirectedCache
from .core.comments import MissingComment, Words
from .core.diff import diff_timelines
from .core.map import Signals, timeline_map
from .core.ops import FIELDS, op_label, options, versioned
from .core.schema import Conflict, ProjectDoc, Refused, valid_agent
from .core.timeline import CompiledTimeline, compile_timeline, resolve
from .ingest import read_words
from .layers import matte_for
from .render import auto_klippt, render
from .signals import CurveWorker, analyze_timeline
from .snapshot import Snapshot, StageError, absolute_sources, checked_key, comment_snapshot, load_snapshot
from .store import HistoryCache, decode_project, history, load, read_project_bytes

PAGE = Path(__file__).with_name("play.html")
POLL_S = 0.4
KEEPALIVE_S = 10.0
SOURCES_POLL_S = 2.0  # Checks every file the previews read: about 0.6 ms for 90 sources.
CHUNK = 256 * 1024
VISUAL = ("place", "text", "hook", "zoom", "cam", "layout", "transition")
# Render and storyboard resolve project-relative asset paths, so they run inside the project folder.
# chdir is process-wide: one worker at a time.
_WORK = threading.RLock()


@contextlib.contextmanager
def _inside(root: Path) -> Generator[None, None, None]:
    with _WORK, contextlib.chdir(root):
        yield


def _revision(value: str) -> int | None:
    if value == "current":
        return None
    if not re.fullmatch(r"[1-9][0-9]{0,17}", value):
        raise StageError("BAD_REQUEST", "Invalid revision", "Use current or a positive revision number", 400)
    return int(value)


def _target(value: str) -> tuple[str | None, int | None]:
    match = re.fullmatch(r"([\w-]+)(?:@r([0-9]+))?", value)
    if not match:
        raise StageError("BAD_REQUEST", "Invalid target", "Use main or name@rN", 400)
    return None if match[1] == "main" else match[1], _revision(match[2] or "current")


class Add(msgspec.Struct, forbid_unknown_fields=True):
    frame: int
    text: str
    by: str = "local"
    alt: str | None = None
    rev: int | None = None
    fp: str | None = None
    x: float | None = None
    y: float | None = None


class Reply(msgspec.Struct, forbid_unknown_fields=True):
    text: str
    by: str = "local"
    version: int | None = None


class Patch(msgspec.Struct, forbid_unknown_fields=True):
    status: Literal["open", "resolved", "restore"]
    by: str = "local"
    resolution: str = ""
    version: int | None = None


class Delete(msgspec.Struct, forbid_unknown_fields=True):
    version: int | None = None


def _verify(root: Path, cache: Cache, name: str, sha: str = "") -> None:
    path = root / name
    if not path.is_file():
        raise StageError("MISSING_ASSET", f"Missing {name}", f"Restore {name} and retry")
    if sha and cache.file_fingerprint(path) != sha:
        raise StageError("ASSET_CHANGED", f"Changed {name}", f"Restore the original {name} and retry")


def _preflight(root: Path, cache: Cache, doc: ProjectDoc) -> None:
    for source in doc.sources.values():
        # Ingest fingerprints the original, not the normalized proxy.
        _verify(root, cache, source.media, "" if source.normalized_path else source.sha256)
        if source.words_path:
            _verify(root, cache, source.words_path)
    refs = play_cache.asset_refs(doc)
    for name in sorted(refs):
        asset = doc.assets.get(name)
        _verify(root, cache, asset.path if asset else name, asset.sha256 if asset else "")


def _compile(root: Path, snap: Snapshot, *, check: bool = True) -> tuple[CompiledTimeline, Words]:
    doc = absolute_sources(versioned(snap.doc, snap.alt), root)
    if not check:
        words = read_words(doc)
        return compile_timeline(doc, words), words
    cache = Cache(root)
    with contextlib.closing(cache.db):
        _preflight(root, cache, doc)
        words = read_words(doc)
        timeline = compile_timeline(doc, words)
        for op, lo, hi in timeline.pins:
            opts = options(op.args)
            if opts.get("depth") == "behind":
                path, _ = matte_for(timeline, opts.get("matte", ""), lo, hi)
                item = next(a for a in reversed(list(doc.assets.values())) if a.kind == "alpha" and a.path == path)
                _verify(root, cache, path, item.sha256)
    return timeline, words


def _finding_time(t: CompiledTimeline, at: str, words: Words, pin_starts: dict[str, int]) -> float | None:
    if not at:
        return None
    if shot := t.shot_by_id.get(at):
        return shot.start_frame / t.fps
    if at in pin_starts:
        return pin_starts[at] / t.fps
    # resolve also handles prefixed cut IDs after removing the finding category.
    target = at.split(":", 1)[-1]
    try:
        return resolve(t, target, words) / t.fps
    except (Refused, ValueError, KeyError, IndexError):
        return None


def stage_state(
    root: Path, alt: str | None = None, rev: int | None = None, curves: CurveWorker | None = None, sources: "_Sources | None" = None
) -> dict[str, object]:
    """Describe the stage. With `curves`, never wait for decoding: `signals_pending` marks signals still on the way.

    The live edit also stamps the files its previews read, before reading anything else: a file replaced meanwhile
    then differs from the next stamp the event stream announces.
    """
    root = root.resolve()
    files = (sources or _Sources(root)).stamp(_stamp(root)[0]) if rev is None else None
    snap = load_snapshot(root, alt, rev)
    stored = snap.doc
    t, words = _compile(root, snap, check=rev is not None)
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
    pin_starts: dict[str, int] = {}
    for op, lo, hi in t.pins:
        pin_starts.setdefault(op.id, lo)
        tracks[FIELDS[op.name]].append(
            dict(
                id=op.id,
                **({"by": op.by} if op.by else {}),
                kind=op.name,
                lane="visual" if op.name in VISUAL else "audio",
                label=op_label(op.args),
                start_s=lo / fps,
                end_s=hi / fps,
            )
        )
    try:
        signals, pending = curves.analyze(t) if curves else (analyze_timeline(t, root), None)
    except RedirectedCache:
        # The cache refuses a linked folder. Open the stage without curves rather than fail it: nothing is read, decoded
        # or written there, and renders and `ve show map` still report the refusal and its fix.
        signals, pending = Signals(bucket_s=0.5, audio=[], motion=[]), None
    tmap = timeline_map(t, signals=signals, include_signals=True)
    raw = cast(list[dict[str, float]], tmap["visual_droughts"])
    droughts = [dict(start_s=d["from_s"], end_s=d["to_s"], duration_s=d["duration_s"]) for d in raw]
    count = comments.open_count(root)
    findings = [
        dict(code=f.code, sev=f.sev, at=f.at, msg=f.msg, fix=f.fix, time_s=_finding_time(t, f.at, words, pin_starts))
        for f in (*t.findings, *comments.count_findings(count))
    ]
    query = snap.query()
    ready = play_cache.artifact(root, snap.key).is_file()
    return dict(
        comments_open=count,
        rev=stored.rev,
        fp=snap.fp,
        key=snap.key,
        is_current=rev is None,
        fps_num=doc.canvas.fps_num,
        fps_den=doc.canvas.fps_den,
        preset=doc.preset,
        alt=alt,
        versions=["main", *stored.versions.keys()],
        fps=fps,
        frames=t.frames,
        duration_s=t.frames / fps,
        canvas=dict(width=doc.canvas.width, height=doc.canvas.height),
        signals=tmap["signals"],
        **({} if pending is None else {"signals_pending": pending}),
        beats=tmap["beats"],
        cuts_per_min=tmap["cuts_per_min"],
        shots=shots,
        tracks=tracks,
        droughts=droughts,
        findings=findings,
        video_ready=ready,
        video_url=f"/media/preview.mp4?{query}" if ready else None,
        storyboard_url=f"/media/storyboard.jpg?{query}",
        **({} if files is None else {"sources": files}),
    )


def _ensure(root: Path, snap: Snapshot, *, storyboard: bool = False, curves: CurveWorker | None = None) -> tuple[Path, str]:
    target = play_cache.artifact(root, snap.key, storyboard=storyboard)
    with _inside(root):
        t = _compile(root, snap)[0]
        with play_cache.locked(root):
            cached = target.is_file()
            if cached:
                play_cache.touch(target)
        key = snap.key
        if not cached:

            def publish(path: Path, backend: str) -> None:
                with play_cache.publish(root, path) as out:
                    if storyboard:
                        with Image.open(inspect.storyboard(t, out.parent / "frames", backend=backend)) as im:
                            im.convert("RGB").save(out, "JPEG", quality=85)
                    else:
                        render(t, out, proxy=True, backend=backend)

            with curves.paused() if curves else contextlib.nullcontext():
                if auto_klippt(t, available=snap.native_available):
                    try:
                        publish(target, "klippt")
                    except Refused:
                        # Keep the fallback playable without turning a busy worker into a permanent cache hit.
                        key = hashlib.sha256(f"fallback:{snap.key}".encode()).hexdigest()[:12]
                        target = play_cache.artifact(root, key, storyboard=storyboard)
                        if not target.is_file():
                            publish(target, "ffmpeg")
                else:
                    publish(target, "ffmpeg")
        play_cache.prune(root, keep_keys={snap.key, key})
    return target, key


def ensure_preview(root: Path, alt: str | None = None, rev: int | None = None) -> tuple[Path, int, str]:
    root = root.resolve()
    snap = load_snapshot(root, alt, rev)
    return _ensure(root, snap)[0], snap.doc.rev, snap.fp


def ensure_storyboard(root: Path, alt: str | None = None, rev: int | None = None) -> Path:
    root = root.resolve()
    return _ensure(root, load_snapshot(root, alt, rev), storyboard=True)[0]


class _StampCache:
    """One immutable entry shared by event streams on this server."""

    entry: tuple[bytes, tuple[str, int]] | None = None


def _stamp(root: Path, cache: _StampCache | None = None) -> tuple[str, int]:
    path = root / "ve.json"
    try:
        raw = read_project_bytes(path)
    except (FileNotFoundError, Refused):
        return "", -1
    # Always reopen and compare the actual bytes, even after same-revision restores.
    previous = cache.entry if cache else None
    if previous is not None and previous[0] == raw:
        return previous[1]
    fp = hashlib.sha256(raw).hexdigest()[:12]
    try:
        rev = int(json.loads(raw).get("rev", -1))
    except (ValueError, AttributeError):
        rev = -1
    stamp = fp, rev
    if cache is not None:
        cache.entry = (raw, stamp) if len(raw) <= 8 * 1024 * 1024 else None
    return stamp


class _Sources:
    """Files the previews read. Replacing one leaves ve.json as it was, so its stamp alone would not announce it.

    Shared by the state and the event streams of one server, so a page can tell whether its state saw the same files.
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        self.known: tuple[str, frozenset[str]] | None = None  # replaced as a unit, never mutated

    def stamp(self, fp: str) -> str:
        known = self.known
        found = None if known is not None and known[0] == fp else _media_paths(self.root)
        # Remember only a list read from these exact bytes. A failed or newer read is tried again next time.
        if found is not None and found[0] == fp:
            self.known = found
        paths = (found or known or ("", frozenset[str]()))[1]
        return hashlib.sha256(msgspec.json.encode(play_cache.media_stamps(self.root, paths))).hexdigest()[:12]


def _media_paths(root: Path) -> tuple[str, frozenset[str]] | None:
    """The fingerprint of the ve.json read and the files every branch of it reads, or None if it cannot be read now."""
    path = root / "ve.json"
    try:
        raw = read_project_bytes(path)
        doc = decode_project(raw, path, None)
    except (OSError, Refused):
        return None
    paths: set[str] = set()
    for alt in (None, *doc.versions):
        try:
            paths |= play_cache.media_paths(versioned(doc, alt))
        except Exception:  # noqa: BLE001, S112 - a branch that cannot be built has no preview to refresh
            continue
    return hashlib.sha256(raw).hexdigest()[:12], frozenset(paths)


class StageServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request: socket.socket | tuple[bytes, socket.socket], client_address: object) -> None:
        if not isinstance(sys.exception(), (BrokenPipeError, ConnectionResetError)):
            super().handle_error(request, client_address)

    def __init__(self, root: Path, port: int, alt: str | None) -> None:
        self.root = root.resolve()
        self.alt = alt
        self.stamp_cache = _StampCache()
        self.sources = _Sources(self.root)
        self.history_cache = HistoryCache()
        self.closing = threading.Event()
        self.curves = CurveWorker(self.root, self.closing)
        super().__init__(("127.0.0.1", port), Handler)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/"

    def shutdown(self) -> None:
        self.closing.set()
        super().shutdown()

    def server_close(self) -> None:
        super().server_close()
        self.curves.close()


RANGE = re.compile(r"bytes=(\d*)-(\d*)")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    @property
    def stage(self) -> StageServer:
        return cast(StageServer, self.server)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - stdlib signature
        return

    def _param(self, name: str, default: str = "") -> str:
        return parse_qs(urlsplit(self.path).query, keep_blank_values=True).get(name, [default])[0]

    def _selection(self) -> tuple[str | None, int | None]:
        alt = self._param("alt", self.stage.alt or "main")
        return None if alt in ("", "main") else alt, _revision(self._param("rev", "current"))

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
        except StageError as e:
            self._json(dict(ok=False, code=e.code, error=str(e), fix=e.fix), e.status)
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
            "/api/comments": "_comments",
            "/api/log": "_log",
            "/api/diff": "_diff",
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
        self.close_connection = True
        port = self.stage.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        host = self.headers.get_all("Host", [])
        origins = self.headers.get_all("Origin", [])
        valid_host = len(host) == 1 and host[0] in hosts
        valid_origin = not origins or (len(origins) == 1 and origins[0] in {f"http://{h}" for h in hosts})
        if not valid_host or not valid_origin:
            self._json(dict(ok=False, error="Loopback host and origin required", fix="Use the local ve play URL"), 403)
        elif len(self.headers.get_all("Content-Type", [])) != 1 or self.headers.get_content_type() != "application/json":
            self._json(dict(ok=False, error="Expected application/json", fix="Send Content-Type: application/json"), 415)
        elif urlsplit(self.path).path.split("/")[:3] == ["", "api", "comments"]:
            self._guard("_comments")
        elif self.command != "POST" or urlsplit(self.path).path != "/api/render":
            self._json(dict(ok=False, error="Not found"), 404)
        else:
            self._guard("_render")

    do_PATCH = do_DELETE = do_POST

    def _body(self) -> bytes:
        lengths = self.headers.get_all("Content-Length", [])
        if (
            self.headers.get("Transfer-Encoding") is not None
            or len(lengths) > 1
            or (lengths and not re.fullmatch(r"[0-9]{1,18}", lengths[0]))
        ):
            raise StageError("BAD_REQUEST", "Invalid body length", "Send one Content-Length", 400)
        size = int(lengths[0]) if lengths else 0
        if size > 16384:
            raise StageError("TOO_LARGE", "Body exceeds 16 KiB", "Shorten the request", 413)
        return self.rfile.read(size)

    def _comments(self) -> None:
        try:
            self._comment_request()
        except StageError:
            raise
        except MissingComment as e:
            raise StageError("NOT_FOUND", str(e), e.fix, 404) from e
        except Conflict as e:
            raise StageError("CONFLICT", str(e), e.fix) from e
        except Refused as e:
            raise StageError("BAD_REQUEST", str(e), e.fix, 400) from e
        except (ValueError, msgspec.DecodeError) as e:
            raise StageError("BAD_REQUEST", str(e)[:250], "Check JSON fields, limit and version", 400) from e

    def _comment_request(self) -> None:
        root = self.stage.root
        path = urlsplit(self.path).path
        if self.command in ("GET", "HEAD"):
            alt, rev = self._selection()
            _, timeline, words = comment_snapshot(root, alt, rev, offline=True)
            data = comments.list_comments(
                root, timeline, words, self._param("status", "open"), alt, rev, limit=int(self._param("limit", "100"))
            )
            self._json(dict(ok=True, **data))
            return
        body = self._body()
        if path == "/api/comments" and self.command == "POST":
            add = msgspec.json.decode(body, type=Add)
            alt = None if add.alt == "main" else add.alt
            snap, t, words = comment_snapshot(root, alt, add.rev, add.fp)
            assert t is not None and words is not None
            book, c = comments.create_comment(root, t, words, snap.fp, add.frame, add.text, add.by, alt, add.x, add.y)
            self._json(dict(ok=True, generation=book.generation, comment=comments.response_comment(c, t, words)), 201)
            return
        match = re.fullmatch(r"/api/comments/(n[1-9][0-9]*)(/reply)?", path)
        if not match or bool(match[2]) != (self.command == "POST"):
            raise StageError("NOT_FOUND", "Unknown comment route", "GET /api/comments", 404)
        cid = match[1]
        if self.command == "DELETE":
            delete = msgspec.json.decode(body or b"{}", type=Delete)
            versions = {int(v.strip('"')) for v in self.headers.get_all("If-Match", [])}
            if self._param("version"):
                versions.add(int(self._param("version")))
            if delete.version is not None:
                versions.add(delete.version)
            if len(versions) > 1:
                raise StageError("BAD_REQUEST", "Conflicting versions", "Send one version", 400)
            book, c = comments.mutate_delete(root, cid, next(iter(versions), None))
            self._json(dict(ok=True, generation=book.generation, deleted=c.id))
            return
        if self.command == "POST":
            reply = msgspec.json.decode(body, type=Reply)
            book, c = comments.mutate_reply(root, cid, reply.text, reply.by, reply.version)
        else:
            patch = msgspec.json.decode(body, type=Patch)
            valid_agent(patch.by)
            if patch.status == "restore":
                book, c = comments.mutate_restore(root, cid, patch.version)
            elif patch.status == "open":
                book, c = comments.mutate_reopen(root, cid, patch.version)
            else:
                book, c = comments.mutate_resolve(root, cid, patch.by, patch.resolution, patch.version)
        self._json(dict(ok=True, generation=book.generation, comment=comments.response_comment(c, None)))

    def _page(self) -> None:
        self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")

    def _log(self) -> None:
        query = parse_qs(urlsplit(self.path).query, keep_blank_values=True)
        try:
            limit = int(query.get("limit", ["50"])[0])
            before = int(query["before"][0]) if "before" in query else None
        except ValueError as exc:
            raise Refused("Expected integer limit and before", "ve log --help") from exc
        by = valid_agent(query["by"][0]) if "by" in query else None
        self._json(history(self.stage.root, limit, before, by, query.get("alt", [None])[0], cache=self.stage.history_cache))

    def _state(self) -> None:
        self._json(stage_state(self.stage.root, *self._selection(), self.stage.curves, self.stage.sources))

    def _diff(self) -> None:
        root = self.stage.root
        a, b = (load_snapshot(root, *_target(self._param(name))) for name in ("a", "b"))
        left, right = _compile(root, a)[0], _compile(root, b)[0]

        def info(snap: Snapshot, t: CompiledTimeline) -> dict[str, object]:
            return dict(alt=snap.alt, rev=snap.doc.rev, key=snap.key, duration_s=t.frames / t.fps)

        self._json(dict(ok=True, a=info(a, left), b=info(b, right), identical=a.key == b.key, **diff_timelines(left, right)))

    def _render(self) -> None:
        root = self.stage.root
        expected = parse_qs(urlsplit(self.path).query, keep_blank_values=True).get("fp", [None])[0]
        # Renders take turns. Check the snapshot when this one's turn comes, so a burst of edits renders only the newest.
        with _WORK:
            snap = load_snapshot(root, *self._selection(), expected)
            _, key = _ensure(root, snap, curves=self.stage.curves)
            snap = snap._replace(key=key)
        self._json(dict(ok=True, rev=snap.doc.rev, fp=snap.fp, key=snap.key, video_url=f"/media/preview.mp4?{snap.query()}"))

    def _storyboard(self) -> None:
        self._media(storyboard=True)

    def _preview(self) -> None:
        self._media(storyboard=False)

    def _media(self, *, storyboard: bool) -> None:
        root = self.stage.root
        requested = parse_qs(urlsplit(self.path).query, keep_blank_values=True).get("key", [None])[0]
        snap = load_snapshot(root, *self._selection()) if requested is None else None
        key = snap.key if snap else checked_key(requested or "")
        path = play_cache.artifact(root, key, storyboard=storyboard)
        if storyboard and not path.is_file():
            snap = snap or load_snapshot(root, *self._selection())
            if snap.key != key:
                raise StageError("NOT_FOUND", "Storyboard unavailable", "Refresh /api/state", 404)
            path, _ = _ensure(root, snap, storyboard=True, curves=self.stage.curves)
        with play_cache.locked(root):
            try:
                f = path.open("rb")
            except FileNotFoundError as e:
                raise StageError("NOT_FOUND", "Preview unavailable", "POST /api/render", 404) from e
            play_cache.touch(path)
            size = os.fstat(f.fileno()).st_size
        with f:
            self._file(f, size, "image/jpeg" if storyboard else "video/mp4")

    def _file(self, f: BinaryIO, size: int, kind: str) -> None:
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
        root, closing, curves = self.stage.root, self.stage.closing, self.stage.curves
        generation = comments.book_generation(root)
        decoded = curves.generation
        last = _stamp(root, self.stage.stamp_cache)
        sources = self.stage.sources
        files = sources.stamp(last[0])
        checked = time.monotonic()
        hello = dict(rev=last[1], fp=last[0], sources=files, comments_generation=generation, signals_generation=decoded)
        self.wfile.write(f"event: rev\ndata: {json.dumps(hello)}\n\n".encode())
        self.wfile.flush()
        quiet = time.monotonic()
        while not closing.wait(POLL_S):
            current = comments.book_generation(root)
            if current != generation:
                generation = current
                self.wfile.write(f"event: comments\ndata: {json.dumps({'generation': generation})}\n\n".encode())
                self.wfile.flush()
                quiet = time.monotonic()
            if curves.generation != decoded:
                decoded = curves.generation
                self.wfile.write(f"event: signals\ndata: {json.dumps({'generation': decoded})}\n\n".encode())
                self.wfile.flush()
                quiet = time.monotonic()
            now = _stamp(root, self.stage.stamp_cache)
            moved, replaced = now != last, files
            if moved or time.monotonic() - checked >= SOURCES_POLL_S:
                checked = time.monotonic()
                replaced = sources.stamp(now[0])
                moved = moved or replaced != files
            if moved:
                last, files = now, replaced
                self.wfile.write(f"event: rev\ndata: {json.dumps({'rev': now[1], 'fp': now[0], 'sources': files})}\n\n".encode())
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
        media.kill_all()
        server.server_close()
