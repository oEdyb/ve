from __future__ import annotations

import atexit
import errno
import hashlib
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Generator, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager, nullcontext, suppress
from contextvars import ContextVar
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from vedit import gpu

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

TIMEOUT_S = 900
SR = 48000
CUDA_LIBS = os.environ.get("VE_CUDA_LIBS", "/usr/local/lib/ollama/cuda_v12")
MATTE_TOOL = Path(__file__).resolve().parents[1] / "matte"
MATTE_TIMEOUT_S = 3600
MAX_WORKERS = 6

T = TypeVar("T")
R = TypeVar("R")


_LIVE_PGIDS: set[int] = set()
_LIVE_LOCK = threading.Lock()


def kill_all() -> None:
    with _LIVE_LOCK:
        groups = _LIVE_PGIDS.copy()
    _kill(groups)


def _kill(groups: set[int]) -> None:
    def send(pgid: int, sig: int) -> bool:
        try:
            os.killpg(pgid, sig)
            return True
        except ProcessLookupError:
            return False

    groups = {pid for pid in groups if send(pid, signal.SIGTERM)}
    deadline = time.monotonic() + 0.5
    while groups and time.monotonic() < deadline:
        time.sleep(0.01)
        groups = {pid for pid in groups if send(pid, 0)}
    for pid in groups:
        send(pid, signal.SIGKILL)


atexit.register(kill_all)


class ToolFailed(Exception):
    def __init__(self, *args: object, returncode: int | None = None) -> None:
        super().__init__(*args)
        self.returncode = returncode


class ToolStopped(ToolFailed):
    """Someone stopped the tool, or it never started. That says nothing about its input."""


# Ended by SIGHUP, SIGINT, SIGKILL or SIGTERM. FFmpeg handles all but SIGKILL itself and then exits with 255.
# nice exits with 126 or 127 when it cannot start the tool.
STOPPED = frozenset({-1, -2, -9, -15, 126, 127, 255})


class Owner:
    """Tools started inside `owns()`, so they can be cancelled without touching anyone else's."""

    def __init__(self) -> None:
        self.pgids: set[int] = set()
        self.cancelled = False

    @contextmanager
    def owns(self, *, parents: tuple[Owner, ...] = ()) -> Generator[None]:
        token = _OWNERS.set((*parents, self))
        try:
            yield
        finally:
            _OWNERS.reset(token)

    def cancel(self) -> None:
        """Kill the running tools. One that is just starting sees the flag when it registers and dies there."""
        with _LIVE_LOCK:
            self.cancelled = True
            groups = self.pgids.copy()
        _kill(groups)


_OWNERS: ContextVar[tuple[Owner, ...]] = ContextVar("media_owners", default=())


def saved_identity(path: Path) -> tuple[str, int, int, int, int]:
    """Where a file resolves and its persistent stamp. Tells files apart when no digest names their content."""
    try:
        resolved = path.resolve(strict=True)
    except RuntimeError as error:  # Python 3.11 reports a symlink loop this way.
        raise OSError(errno.ELOOP, "Symlink loop", str(path)) from error
    # A Linux symlink can point to non-UTF-8 bytes. Keep SQLite and JSON keys lossless.
    stat = resolved.stat()
    return os.fsencode(resolved).hex(), stat.st_size, stat.st_mtime_ns, stat.st_ino, stat.st_ctime_ns


def literal_protocol_path(name: str) -> bool:
    """Path drops ./, which would turn a local name like ./file:a.png into an FFmpeg URL."""
    return name.startswith("./") and ":" in str(Path(name)).partition("/")[0]


def tool_env() -> dict[str, str]:
    env = dict(os.environ)
    if Path(CUDA_LIBS).exists() and CUDA_LIBS not in env.get("LD_LIBRARY_PATH", ""):
        env["LD_LIBRARY_PATH"] = CUDA_LIBS + ":" + env.get("LD_LIBRARY_PATH", "")
    return env


def gpu_need(argv: Sequence[str]) -> gpu.Need | None:
    decoders = sum(1 for i, a in enumerate(argv[:-1]) if a == "-hwaccel" and argv[i + 1] == "cuda")
    encoders = sum(1 for a in argv if a.endswith("_nvenc"))
    if not decoders and not encoders:
        return None
    return gpu.Need(f"{Path(argv[0]).name} {argv[-1][-60:]}", vram_mb(decoders, encoders), encoders)


def vram_mb(decoders: int, encoders: int) -> int:
    return 300 + 450 * decoders + 350 * encoders


def check_cancelled(tool: str = "GPU allocation") -> None:
    if any(owner.cancelled for owner in _OWNERS.get()):
        raise ToolStopped(f"{tool} cancelled")


def run(
    args: Sequence[str | Path],
    *,
    stdin: bytes | int | None = None,
    pass_fds: tuple[int, ...] = (),
    stdout: int | None = None,
    timeout: float = TIMEOUT_S,
    cwd: Path | None = None,
    need: gpu.Need | None = None,
    nice: bool = False,
) -> subprocess.CompletedProcess[bytes]:
    argv = [str(a) for a in args]
    wanted = need or gpu_need(argv)
    owners = _OWNERS.get()

    def check_cancelled() -> None:
        if any(owner.cancelled for owner in owners):
            raise ToolStopped(f"{argv[0]} cancelled")

    check_cancelled()
    if nice and os.name == "posix" and shutil.which("nice"):
        argv = ["nice", "-n", "19", *argv]
    with (
        gpu.lease(wanted, check_cancelled=check_cancelled) if wanted else nullcontext(),
        subprocess.Popen(
            argv,
            # A file descriptor connects the tool to a pipe or file the caller holds.
            stdin=subprocess.PIPE if isinstance(stdin, bytes) else stdin,
            pass_fds=pass_fds,
            stdout=subprocess.PIPE if stdout is None else stdout,
            stderr=subprocess.PIPE,
            cwd=cwd,
            env=tool_env(),
            start_new_session=True,
        ) as proc,
    ):
        try:
            with _LIVE_LOCK:
                _LIVE_PGIDS.add(proc.pid)
                for owner in owners:
                    owner.pgids.add(proc.pid)
                check_cancelled()
            output, errors = proc.communicate(input=stdin if isinstance(stdin, bytes) else None, timeout=timeout)
        except BaseException:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
            with suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=1)
            # The leader can exit before a descendant that ignores SIGTERM.
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            raise
        finally:
            with _LIVE_LOCK:
                _LIVE_PGIDS.discard(proc.pid)
                for owner in owners:
                    owner.pgids.discard(proc.pid)
        done = subprocess.CompletedProcess(argv, proc.wait(), output, errors)
    if done.returncode:
        tail = done.stderr.decode(errors="replace")[-1200:]
        failed = ToolStopped if done.returncode in STOPPED else ToolFailed
        raise failed(f"{argv[0]} exited {done.returncode}: {tail}", returncode=done.returncode)
    return done


def _cpus() -> int:
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1


def parallel(work: Callable[[T], R], items: Iterable[T], *, fail_fast: bool = False) -> list[R]:
    """Run CPU tool jobs a few at a time. Results and the first error come in item order, as in a loop.

    With fail_fast, propagate the first completed failure even if an earlier job is waiting for GPU room.
    GPU jobs still queue in vedit.gpu, because each one goes through run().
    """
    # Threads start with an empty context. Register each tool with both the caller and
    # this pool so a failed sibling can stop its peers without cancelling the caller.
    parents = _OWNERS.get()
    tools = Owner()

    def job(item: T) -> R:
        with tools.owns(parents=parents):
            return work(item)

    with ThreadPoolExecutor(min(MAX_WORKERS, _cpus())) as pool:
        try:
            futures = [pool.submit(job, item) for item in items]
            if fail_fast:
                for future in as_completed(futures):
                    future.result()
            return [future.result() for future in futures]
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            tools.cancel()
            raise


def spawn(args: Sequence[str | Path], log: Path, env: dict[str, str] | None = None) -> subprocess.Popen[bytes]:
    with log.open("ab") as out:
        return subprocess.Popen([str(a) for a in args], stdout=out, stderr=subprocess.STDOUT, env=env or tool_env(), start_new_session=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def decode_mono(path: Path, rate: int = SR, *, nice: bool = False) -> npt.NDArray[np.float32]:
    import numpy as np

    out = run(["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"], nice=nice).stdout
    return np.frombuffer(out, np.float32)


def loudness(path: Path) -> tuple[float, float]:
    err = run(["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-vn", "-af", "ebur128=peak=true", "-f", "null", "-"]).stderr.decode()
    return float(re.findall(r"I:\s+(-?[\d.]+) LUFS", err)[-1]), float(re.findall(r"Peak:\s+(-?[\d.]+) dBFS", err)[-1])


def matte_blocks(
    raw: Path,
    width: int,
    height: int,
    fps: float,
    start_s: float,
    blocks: Sequence[tuple[int, int, int, int]],
    resets: Sequence[int],
    out: Path,
    need: gpu.Need,
) -> None:
    uv = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
    rate = Fraction(fps).limit_denominator(1001)
    args = [uv, "run", "--project", MATTE_TOOL, "--frozen", "--quiet", "vematte", "--raw", raw, "--out", out, "--width", str(width)]
    args += ["--height", str(height), "--fps", f"{rate.numerator}/{rate.denominator}", "--start-s", f"{start_s:.6f}"]
    args += ["--resets", ",".join(map(str, resets)), "--blocks", ",".join(":".join(map(str, b)) for b in blocks)]
    run(args, timeout=MATTE_TIMEOUT_S, need=need)
