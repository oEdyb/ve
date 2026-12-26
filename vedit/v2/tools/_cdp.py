"""Small synchronous CDP client for a private, local Chrome page."""

import base64
import hashlib
import json
import os
import shutil
import signal
import socket
import struct
import sys
import time
from collections.abc import Generator
from contextlib import contextmanager, suppress
from functools import cache
from http.client import HTTPConnection
from pathlib import Path
from subprocess import TimeoutExpired  # noqa: TID251 - media.run propagates this exception
from tempfile import TemporaryDirectory, gettempdir
from typing import Any
from urllib.parse import urlsplit

from vedit import media

# Starting takes over 10 s on a busy machine. A Chrome that exits is still noticed at once.
START_S = 30


class Interrupted(Exception):
    """The page called a function added with Runtime.addBinding, or paused in the debugger."""


class Page:
    def __init__(self, conn: socket.socket, port: int, path: str):
        self.conn = conn
        self.stream = conn.makefile("rb")
        self.sequence = 0
        self.events: list[dict[str, Any]] = []
        key = base64.b64encode(os.urandom(16)).decode()
        conn.sendall(
            (
                f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
            ).encode()
        )
        accept = base64.b64encode(hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest())
        status = self.stream.readline()
        headers: dict[bytes, bytes] = {}
        while line := self.stream.readline().strip():
            name, _, value = line.partition(b": ")
            headers[name.lower()] = value
        if b" 101 " not in status or headers.get(b"sec-websocket-accept") != accept:
            raise OSError("DevTools upgrade failed")

    def send(self, data: bytes, opcode: int = 1) -> None:
        n = len(data)
        length = bytes([128 + n]) if n < 126 else struct.pack("!BH", 254, n) if n < 65536 else struct.pack("!BQ", 255, n)
        mask = os.urandom(4)
        self.conn.sendall(bytes([128 + opcode]) + length + mask + bytes(v ^ mask[i % 4] for i, v in enumerate(data)))

    def _read_exact(self, n: int) -> bytes:
        buf = self.stream.read(n)
        if len(buf) < n:
            raise OSError("DevTools connection closed")
        return buf

    def receive(self, deadline: float | None = None) -> dict[str, Any]:
        data = bytearray()
        while True:
            if deadline is not None:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError("DevTools response timed out")
                self.conn.settimeout(rem)
            flags, n = self._read_exact(2)
            masked = bool(n & 128)
            n &= 127
            if n == 126:
                n = int.from_bytes(self._read_exact(2))
            elif n == 127:
                n = int.from_bytes(self._read_exact(8))
            opcode = flags & 15
            if opcode == 8 or n > 128 << 20:
                raise OSError("DevTools connection closed or oversized frame")
            mask = self._read_exact(4) if masked else b""
            chunk = self._read_exact(n)
            if masked:
                chunk = bytes(v ^ mask[i % 4] for i, v in enumerate(chunk))
            if opcode == 9:
                self.send(chunk, 10)
            elif opcode in (0, 1):
                data.extend(chunk)
                if flags & 128:
                    message = json.loads(data)
                    if message.get("method") in ("Runtime.bindingCalled", "Debugger.paused"):
                        raise Interrupted(message["method"])
                    return message

    def call(self, method: str, timeout: float = 15.0, **params: object) -> dict[str, Any]:
        self.sequence += 1
        self.send(json.dumps(dict(id=self.sequence, method=method, params=params)).encode())
        deadline = time.monotonic() + timeout
        while True:
            response = self.receive(deadline)
            if response.get("id") == self.sequence:
                if "error" in response:
                    raise OSError(response["error"])
                result = response["result"]
                if "exceptionDetails" in result or "errorText" in result:
                    raise OSError(str(result)[:500])
                return result
            if "method" in response:
                self.events.append(response)

    def wait_event(self, method: str, timeout: float = 15.0) -> dict[str, Any]:
        for idx, ev in enumerate(self.events):
            if ev.get("method") == method:
                return self.events.pop(idx)
        deadline = time.monotonic() + timeout
        while True:
            msg = self.receive(deadline)
            if msg.get("method") == method:
                return msg
            if "method" in msg:
                self.events.append(msg)


@cache
def reaper() -> tuple[str, ...]:
    """setpriv with a parent-death signal, or nothing where it is missing or too old to have one."""
    if not shutil.which("setpriv"):
        return ()
    command = ("setpriv", "--pdeathsig", "KILL")
    try:
        media.run([*command, sys.executable, "-c", ""], timeout=10)
    except media.ToolStopped as e:
        # A cancelled check or a signal says nothing about setpriv, so ask again next time.
        # A broken setpriv can also exit 126, 127 or 255 with nobody stopping it.
        if e.returncode is None or e.returncode < 0:
            raise
        return ()
    except (OSError, media.ToolFailed, TimeoutExpired):
        return ()
    return command


@contextmanager
def chrome(folder: Path, w: int, h: int) -> Generator[Page]:
    # Chrome's sockets live outside the profile and survive SIGKILL. Keep their paths
    # short enough for Linux's Unix socket limit even with a deep project directory.
    parent = gettempdir()
    base = parent if len(os.fsencode(parent)) <= 52 else "/tmp"
    with TemporaryDirectory(prefix="ve-", dir=base, ignore_cleanup_errors=True) as scratch, _chrome(folder, w, h, scratch) as page:
        yield page


@contextmanager
def _chrome(folder: Path, w: int, h: int, scratch: str) -> Generator[Page]:
    profile = folder / "profile"
    # A SIGKILL of ve runs no cleanup. On Linux the kernel then kills Chrome, which takes its helpers with it.
    proc = media.spawn(
        [
            *reaper(),
            "google-chrome-stable",
            "--headless=new",
            "--hide-scrollbars",
            "--use-gl=angle",
            "--use-angle=swiftshader",
            "--enable-unsafe-swiftshader",
            # Compositor animations can show a frame from before the seek.
            "--disable-threaded-animation",
            "--disable-gpu-vsync",
            "--disable-frame-rate-limit",
            "--disable-background-networking",
            "--disable-extensions",
            "--no-first-run",
            "--remote-debugging-port=0",
            f"--user-data-dir={profile}",
            f"--window-size={w},{h}",
            "about:blank",
        ],
        folder / "chrome.log",
        env={**media.tool_env(), "TMPDIR": scratch},
    )
    try:
        deadline = time.monotonic() + START_S
        while True:
            if proc.poll() is not None or time.monotonic() > deadline:
                log_path = folder / "chrome.log"
                tail = log_path.read_text(errors="replace")[-400:].strip() if log_path.exists() else ""
                raise OSError(f"Chrome failed to start{': ' + tail if tail else ''}")
            try:
                port = int((profile / "DevToolsActivePort").read_text().splitlines()[0])
                http = HTTPConnection("127.0.0.1", port, timeout=5)
                try:
                    http.request("GET", "/json/list")
                    targets: list[dict[str, str]] = json.load(http.getresponse())
                    path = next(urlsplit(row["webSocketDebuggerUrl"]).path for row in targets if row["type"] == "page")
                    break
                finally:
                    http.close()
            except (OSError, ValueError, IndexError, StopIteration):
                time.sleep(0.05)
        with socket.create_connection(("127.0.0.1", port), timeout=15) as conn:
            page = Page(conn, port, path)
            with page.stream:
                page.call("Page.enable")
                page.call("Runtime.enable")
                page.call("Network.enable")
                page.call("Network.setBlockedURLs", urls=["http://*", "https://*", "ws://*", "wss://*"])
                page.call("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=1, mobile=False)
                page.call("Emulation.setDefaultBackgroundColorOverride", color=dict(r=0, g=0, b=0, a=0))
                yield page
    finally:
        # Chrome ignores SIGTERM here, and its profile is disposable.
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
