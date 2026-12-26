"""One request per connection to the persistent ve-render worker."""

import os
import shutil
import socket
import stat
import sys
import time
from collections.abc import Iterable
from contextlib import suppress
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import msgspec

from vedit import media

from .core.scene import FALLBACK
from .core.schema import BackendUnavailable, Refused, SourceTrack

INSTALL = "Install ve-render in ~/.local/bin or set VE_RENDER_BIN to its executable path"
Message = dict[str, object]


def link_cursor(screen: SourceTrack) -> None:
    if screen.normalized_path:
        original = Path(screen.path + ".cursor.json")
        link = Path(screen.media + ".cursor.json")
        with suppress(OSError):
            if not original.is_file():
                return
            target = original.resolve()
            if link.is_symlink():
                if link.exists() and link.resolve() == target:
                    return
                link.unlink()
            elif link.exists():
                return
            link.symlink_to(os.path.relpath(target, link.parent.resolve()))


def available() -> Path | None:
    override = os.getenv("VE_RENDER_BIN")
    binary = shutil.which(override or "ve-render")
    if not binary and not override:
        binary = shutil.which(str(Path.home() / ".local/bin/ve-render"))
    return Path(binary).absolute() if binary else None


def socket_path() -> Path:
    runtime = os.getenv("XDG_RUNTIME_DIR")
    default = Path(runtime) / "ve/render.sock" if runtime else Path(f"/tmp/ve-render-{os.getuid()}.sock")
    return Path(os.getenv("VE_RENDER_SOCKET", str(default)))


def _socket_usable(path: Path) -> bool:
    # Avoid starting a persistent worker when AF_UNIX cannot address this path.
    limit = 107 if sys.platform == "linux" else 103
    return len(os.fsencode(path)) <= limit


def _reply(lines: Iterable[bytes], request: Message) -> Message:
    for line in lines:
        try:
            reply = msgspec.json.decode(line, type=Message)
        except msgspec.DecodeError as e:
            raise OSError("Malformed ve-render response") from e
        if reply.get("v") != 1 or reply.get("id") != request["id"]:
            raise OSError("Mismatched ve-render response")
        if reply.get("event") in ("progress", "queued"):
            continue
        if reply.get("ok") is True:
            return reply
        if reply.get("ok") is not False:
            raise OSError("Missing ve-render status")
        code = reply.get("code")
        message = f"ve-render {code}: {reply.get('error')}"
        if (
            request["op"] == "hello"
            or code in ("unsupported_feature", "device_lost", "internal_error", "busy", "queue_full")
            or reply.get("retryable")
        ):
            raise BackendUnavailable(message, FALLBACK)
        raise Refused(message, "ve show findings")
    raise OSError("ve-render disconnected before completion")


def _absolute_inputs(scene: Message) -> Message:
    # A warm worker may have been started from a different project directory.
    result = scene.copy()
    for key, fields in (("clips", ("screenPath", "webcamPath")), ("audioOverlays", ("sourcePath",))):
        if key not in scene:
            continue
        rows = msgspec.convert(scene[key], type=list[Message])
        for row in rows:
            for field in fields:
                value = row.get(field)
                if isinstance(value, str) and value:
                    row[field] = str(Path(value).absolute())
        result[key] = rows
    return result


class Client:
    def __init__(self, sock_path: Path | None = None, binary: Path | None = None):
        self.sock_path = sock_path or socket_path()
        self.binary = binary

    def _send(self, request: Message, timeout: float) -> Message:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.settimeout(timeout)
            conn.connect(str(self.sock_path))
            conn.sendall(msgspec.json.encode(request) + b"\n")
            with conn.makefile("rb") as stream:
                return _reply(iter(lambda: stream.readline(1 << 20), b""), request)

    def hello(self, timeout: float = 5) -> Message:
        try:
            return self._send(dict(v=1, id=uuid4().hex, op="hello"), timeout)
        except OSError as e:
            raise BackendUnavailable(f"ve-render handshake failed: {e}", FALLBACK) from e

    def render(
        self,
        scene: Message,
        output_path: Path,
        *,
        kind: str,
        codec: str,
        profile: str,
        frame_range: tuple[int, int] | None = None,
        audio: dict[str, bool] | None = None,
    ) -> Message:
        request: Message = dict(
            v=1,
            id=uuid4().hex,
            op="render",
            scene=_absolute_inputs(scene),
            output=dict(kind=kind, path=str(output_path.absolute()), codec=codec, profile=profile),
        )
        if audio is not None:
            request["audio"] = audio
        if frame_range is not None:
            request["range"] = dict(start=frame_range[0], end=frame_range[1])
        connected = False
        try:
            if not _socket_usable(self.sock_path):
                raise OSError("AF_UNIX path too long")
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
                conn.settimeout(7200)
                conn.connect(str(self.sock_path))
                connected = True
                conn.sendall(msgspec.json.encode(request) + b"\n")
                with conn.makefile("rb") as stream:
                    return _reply(iter(lambda: stream.readline(1 << 20), b""), request)
        except OSError as e:
            # Once sendall starts, a failed connection may still have submitted the render.
            if connected:
                raise BackendUnavailable(f"ve-render connection failed after send: {e}", FALLBACK) from e
            binary = self.binary or available()
            if not binary:
                raise BackendUnavailable(f"ve-render unavailable: {e}", INSTALL) from e
        with NamedTemporaryFile(suffix=".json") as tmp:
            tmp.write(msgspec.json.encode(request))
            tmp.flush()
            try:
                result = media.run([binary, "run", "--request", tmp.name], timeout=7200)
            except Exception as e:
                raise BackendUnavailable(f"ve-render retry failed: {e}", FALLBACK) from e
        try:
            return _reply(result.stdout.splitlines(), request)
        except OSError as e:
            raise BackendUnavailable(str(e), FALLBACK) from e


def ensure_server(binary: Path, sock_path: Path) -> None:
    client = Client(sock_path, binary)
    deadline = time.monotonic() + 5
    try:
        sock_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            info = sock_path.lstat()
        except FileNotFoundError:
            pass
        else:
            if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid():
                raise BackendUnavailable(f"Unsafe ve-render socket: {sock_path}", FALLBACK)
            try:
                client.hello()
                return
            except BackendUnavailable as e:
                if not isinstance(e.__cause__, (ConnectionRefusedError, FileNotFoundError)):
                    raise
            # serve rechecks ownership and unlinks stale sockets under its
            # own lock. Never unlink a competing worker between probe and bind.
        with NamedTemporaryFile(prefix="ve-render-", suffix=".log") as log:
            process = media.spawn([binary, "serve", "--socket", sock_path], Path(log.name))
            while (remaining := deadline - time.monotonic()) > 0:
                try:
                    client.hello(remaining)
                    return
                except BackendUnavailable as e:
                    if process.poll() is not None:
                        try:
                            client.hello(min(1.0, max(0.2, remaining)))
                            return
                        except BackendUnavailable:
                            pass
                        raise BackendUnavailable(f"{e} {log.read(1200).decode(errors='replace')}", FALLBACK) from e
                    if not isinstance(e.__cause__, (ConnectionRefusedError, FileNotFoundError)):
                        raise BackendUnavailable(f"{e} {log.read(1200).decode(errors='replace')}", FALLBACK) from e
                    time.sleep(0.05)
    except OSError as e:
        raise BackendUnavailable(f"Cannot start ve-render: {e}", FALLBACK) from e
    raise BackendUnavailable("ve-render startup timed out", FALLBACK)


def render(
    scene: Message,
    output_path: Path,
    *,
    kind: str,
    codec: str,
    profile: str,
    frame_range: tuple[int, int] | None = None,
    audio: dict[str, bool] | None = None,
) -> Message:
    binary = available()
    if not binary:
        raise BackendUnavailable("ve-render executable unavailable", INSTALL)
    path = socket_path()
    if _socket_usable(path):
        ensure_server(binary, path)
    return Client(path, binary).render(scene, output_path, kind=kind, codec=codec, profile=profile, frame_range=frame_range, audio=audio)
