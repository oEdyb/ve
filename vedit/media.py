from __future__ import annotations

import atexit
import hashlib
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext, suppress
from fractions import Fraction
from pathlib import Path
from typing import TypeVar

import numpy as np
import numpy.typing as npt

from vedit import gpu

TIMEOUT_S = 900
SR = 48000
CUDA_LIBS = os.environ.get("VE_CUDA_LIBS", "/usr/local/lib/ollama/cuda_v12")
MATTE_TOOL = Path(__file__).resolve().parents[1] / "matte"
MATTE_TIMEOUT_S = 3600
MAX_WORKERS = 6

T = TypeVar("T")
R = TypeVar("R")

# Process group -> thread that started it.
_LIVE_PGIDS: dict[int, int] = {}
_LIVE_LOCK = threading.Lock()


def kill_all(threads: Sequence[threading.Thread] | None = None) -> None:
    owners = None if threads is None else {t.ident for t in threads}
    with _LIVE_LOCK:
        groups = {pid for pid, owner in _LIVE_PGIDS.items() if owners is None or owner in owners}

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
    pass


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
    return gpu.Need(f"{Path(argv[0]).name} {argv[-1][-60:]}", 300 + 450 * decoders + 350 * encoders, encoders)


def run(
    args: Sequence[str | Path],
    *,
    stdin: bytes | None = None,
    timeout: float = TIMEOUT_S,
    cwd: Path | None = None,
    need: gpu.Need | None = None,
    nice: bool = False,
) -> subprocess.CompletedProcess[bytes]:
    argv = [str(a) for a in args]
    wanted = need or gpu_need(argv)
    if nice and os.name == "posix" and shutil.which("nice"):
        argv = ["nice", "-n", "19", *argv]
    with (
        gpu.lease(wanted) if wanted else nullcontext(),
        subprocess.Popen(
            argv,
            stdin=subprocess.PIPE if stdin is not None else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=cwd,
            env=tool_env(),
            start_new_session=True,
        ) as proc,
    ):
        try:
            with _LIVE_LOCK:
                _LIVE_PGIDS[proc.pid] = threading.get_ident()
            stdout, stderr = proc.communicate(input=stdin, timeout=timeout)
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
                _LIVE_PGIDS.pop(proc.pid, None)
        done = subprocess.CompletedProcess(argv, proc.wait(), stdout, stderr)
    if done.returncode:
        tail = done.stderr.decode(errors="replace")[-1200:]
        raise ToolFailed(f"{argv[0]} exited {done.returncode}: {tail}")
    return done


def _cpus() -> int:
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1


def parallel(work: Callable[[T], R], items: Iterable[T]) -> list[R]:
    """Run CPU tool jobs a few at a time. Results and the first error come in item order, as in a loop.

    GPU jobs still queue in vedit.gpu, because each one goes through run().
    """
    threads: list[threading.Thread] = []
    with ThreadPoolExecutor(min(MAX_WORKERS, _cpus()), initializer=lambda: threads.append(threading.current_thread())) as pool:
        try:
            return [future.result() for future in [pool.submit(work, item) for item in items]]
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            # A worker may be about to start a child, so repeat until every worker has stopped.
            while alive := [t for t in threads if t.is_alive()]:
                kill_all(alive)
                time.sleep(0.01)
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
