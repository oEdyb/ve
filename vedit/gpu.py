from __future__ import annotations

import ctypes
import fcntl
import itertools
import json
import os
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from pathlib import Path

HEADROOM_MB = 1024
MAX_NVENC = 4
RECENT_S = 20.0
POLL_S = 0.25
_COUNTER = itertools.count()
_LOCAL = threading.Lock()


@dataclass(frozen=True)
class Need:
    label: str
    vram_mb: int
    nvenc: int = 0


@dataclass(frozen=True)
class Grant:
    pid: int
    label: str
    vram_mb: int
    nvenc: int
    at: float


def lease_dir() -> Path:
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    root = Path(runtime) / "vedit-gpu" if runtime else Path.home() / ".cache" / "vedit" / "gpu"
    root.mkdir(parents=True, exist_ok=True)
    return root


class _Nvml:
    def __init__(self) -> None:
        self.lib: ctypes.CDLL | None = None
        try:
            lib = ctypes.CDLL("libnvidia-ml.so.1")
            if lib.nvmlInit_v2() == 0:
                self.lib = lib
        except OSError:
            self.lib = None

    def memory_mb(self) -> tuple[int, int] | None:
        if self.lib is None:
            return None

        class Memory(ctypes.Structure):
            _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]

        handle = ctypes.c_void_p()
        memory = Memory()
        if self.lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(handle)) or self.lib.nvmlDeviceGetMemoryInfo(
            handle, ctypes.byref(memory)
        ):
            return None
        return memory.total // 2**20, memory.free // 2**20


@cache
def _nvml() -> _Nvml:
    return _Nvml()


def _memory() -> tuple[int, int] | None:
    return _nvml().memory_mb()


def _held(path: Path) -> bool:
    try:
        fd = os.open(path, os.O_RDONLY)
    except FileNotFoundError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(fd)
    return False


def _grants(root: Path) -> list[Grant]:
    live: list[Grant] = []
    for path in root.glob("lease-*.json"):
        if not _held(path):
            path.unlink(missing_ok=True)
            continue
        try:
            live.append(Grant(**json.loads(path.read_text())))
        except (OSError, ValueError, TypeError):
            continue
    return live


def _waiters(root: Path) -> list[Path]:
    alive = [p for p in root.glob("wait-*.json") if _held(p)]
    for stale in set(root.glob("wait-*.json")) - set(alive):
        stale.unlink(missing_ok=True)
    return sorted(alive)


def fits(need: Need, grants: list[Grant], memory: tuple[int, int] | None, now: float) -> bool:
    if sum(g.nvenc for g in grants) + need.nvenc > MAX_NVENC:
        return False
    if memory is None:
        return not grants or sum(g.vram_mb for g in grants) + need.vram_mb <= 8000
    total, free = memory
    if sum(g.vram_mb for g in grants) + need.vram_mb > total - HEADROOM_MB and grants:
        return False
    fresh = sum(g.vram_mb for g in grants if now - g.at < RECENT_S)
    return free - fresh >= need.vram_mb + HEADROOM_MB // 2 or not grants and free >= need.vram_mb


@contextmanager
def _allocation(root: Path, check_cancelled: Callable[[], None] | None) -> Generator[None]:
    """A suspended allocator can hold either lock beyond the lifetime of a preview."""
    while not _LOCAL.acquire(timeout=POLL_S):
        if check_cancelled:
            check_cancelled()
    try:
        with open(root / "alloc.lock", "a+") as alloc:
            delay = 0.001  # Ordinary contention lasts far less than a GPU capacity poll.
            while True:
                if check_cancelled:
                    check_cancelled()
                try:
                    fcntl.flock(alloc, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(delay)
                    delay = min(POLL_S, delay * 2)
            yield
    finally:
        _LOCAL.release()


def room(vram_mb: int, *, check_cancelled: Callable[[], None] | None = None) -> bool:
    """Whether the GPU has the memory for vram_mb now, beside what running leases hold. Queued work and encoder slots are not counted."""
    root = lease_dir()
    with _allocation(root, check_cancelled):
        return fits(Need("room", vram_mb), _grants(root), _memory(), time.time())


def _hold(path: Path, data: dict[str, object]) -> int:
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX)
    os.ftruncate(fd, 0)
    os.write(fd, json.dumps(data).encode())
    return fd


@contextmanager
def lease(need: Need, timeout: float = 7200.0, *, check_cancelled: Callable[[], None] | None = None) -> Generator[Grant]:
    root = lease_dir()
    tag = f"{time.time():017.6f}-{os.getpid()}-{next(_COUNTER)}"
    wait = root / f"wait-0-{tag}.json"
    with _allocation(root, check_cancelled):
        wait_fd = _hold(wait, {"pid": os.getpid(), "label": need.label})
    deadline = time.time() + timeout
    lease_fd = -1
    path = root / f"lease-{tag}.json"
    try:
        while True:
            with _allocation(root, check_cancelled):
                grants = _grants(root)
                ahead = [w for w in _waiters(root) if w.name < wait.name]
                if not ahead and fits(need, grants, _memory(), time.time()):
                    grant = Grant(os.getpid(), need.label, need.vram_mb, need.nvenc, time.time())
                    lease_fd = _hold(path, grant.__dict__)
                    break
            if time.time() > deadline:
                raise TimeoutError(f"no GPU room for {need.label} after {timeout:.0f} s")
            time.sleep(POLL_S)
        os.close(wait_fd)
        wait_fd = -1
        wait.unlink(missing_ok=True)
        if check_cancelled:
            check_cancelled()
        yield grant
    finally:
        if wait_fd >= 0:
            os.close(wait_fd)
            wait.unlink(missing_ok=True)
        if lease_fd >= 0:
            path.unlink(missing_ok=True)
            os.close(lease_fd)
