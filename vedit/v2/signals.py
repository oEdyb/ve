"""Cache quarter-second source curves, then integrate them on the program clock."""

import contextlib
import errno
import hashlib
import math
import os
import stat
import threading
import time
from collections.abc import Callable, Generator
from pathlib import Path
from subprocess import TimeoutExpired  # noqa: TID251 - media.run propagates this exception
from typing import NamedTuple

import msgspec
import numpy as np

from vedit import media

from .cache import Cache, RedirectedCache, file_stamp, persistent_stamp
from .core.map import Signals
from .core.schema import SourceTrack
from .core.timeline import CompiledTimeline, Shot, audio_sources, audio_window
from .store import atomic

TILE_S = 30.0
TILE_BUCKETS = int(TILE_S * 4)
FLOOR = {"audio": 0.01, "motion": 2.0}
RETRY_S = 60.0
Job = tuple[SourceTrack, str, int | None]


def _decode(path: Path, tile: int | None, duration: float) -> list[float]:
    if tile is None:
        pcm = media.decode_mono(path, 8000, nice=True)
        if not pcm.size:
            return []
        full = (pcm.size // 2000) * 2000
        out: list[float] = []
        if full:
            blocks = pcm[:full].reshape(-1, 2000)
            out.extend(np.sqrt(np.mean(blocks * blocks, axis=1)).tolist())
        if full < pcm.size:
            tail = pcm[full:]
            out.append(float(np.sqrt(np.mean(tail * tail))))
        return out
    start = tile * TILE_S
    lead = 0.25 if tile else 0.0
    length = min(TILE_S, duration - start) + lead
    raw = media.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            str(start - lead),
            "-t",
            str(length),
            "-threads",
            "2",
            "-i",
            path,
            "-vf",
            "fps=4,scale=64:36,format=gray",
            "-f",
            "rawvideo",
            "-",
        ],
        nice=True,
    ).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, 64 * 36).astype(np.int16)
    diffs: list[float] = np.abs(np.diff(frames, axis=0)).mean(axis=1).tolist()
    return diffs if tile else [0.0, *diffs]


def _signal_key(sha: str, kind: str, tile: int | None = None) -> str:
    version = "4v2" if tile is None else f"{tile}:tile30v1"
    return "signals-" + hashlib.sha256(f"{sha}:{kind}:{version}".encode()).hexdigest()[:16]


_GUARDED = getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)


def _read_cached(file: Path) -> bytes:
    """Read a cached curve. A pipe would block the request and a link could point anywhere: both count as missing.

    Any other failure, such as no permission or no free descriptors, is raised as before.
    """
    try:
        with open(file, "rb", opener=lambda path, flags: os.open(path, flags | _GUARDED)) as f:
            if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                raise FileNotFoundError(errno.ENOENT, "Not a plain file", str(file))
            return f.read()
    except OSError as e:
        # Linux and macOS report different errors for sockets. Preserve errors on regular files.
        socket_error = e.errno in (errno.ENXIO, getattr(errno, "EOPNOTSUPP", errno.ENXIO))
        if e.errno == errno.ELOOP or (socket_error and stat.S_ISSOCK(file.lstat().st_mode)):
            raise FileNotFoundError(errno.ENOENT, "Not a plain file", str(file)) from e
        raise


def _identity(path: Path, sha: str) -> str:
    """The live edit trusts a stored digest without reading the file, like its preview does since a replacement can keep
    the name, size and modification time. Tie the digest to the file actually there, so a replacement decodes again."""
    return sha + ":" + ",".join(map(str, persistent_stamp(path)))  # Without st_dev, which Btrfs changes on reboot.


def cached_loud_peaks(
    root: Path, src: SourceTrack, start_s: float, end_s: float, limit: int = 3, *, tracks: tuple[SourceTrack, ...] = ()
) -> list[dict[str, object]]:
    candidates = [s for s in tracks if src.group and s.group == src.group and s.role in ("dialogue", "microphone")]
    for track in [*candidates, src]:
        if not track.sha256:
            continue
        try:
            file = root / ".ve/cache" / (_signal_key(_identity(root / track.media, track.sha256), "audio") + ".json")
            values = msgspec.json.decode(_read_cached(file), type=list[float])
        except (OSError, msgspec.DecodeError):
            continue
        lo = max(0, math.ceil((start_s - track.offset_s) * 4))
        hi = min(len(values), math.ceil((end_s - track.offset_s) * 4))
        chosen: list[int] = []
        for i in sorted(range(lo, hi), key=values.__getitem__, reverse=True):
            if values[i] > 0 and all(abs(i - j) >= 4 for j in chosen):
                chosen.append(i)
                if len(chosen) >= limit:
                    break
        if chosen:
            return [dict(pin=f"{src.id}@{track.offset_s + i / 4:.2f}s", track=track.id, level=round(values[i], 5)) for i in chosen]
    return []


def _stored_fingerprint(cache: Cache, path: Path) -> str | None:
    """The fingerprint this file already has, without reading the file to make one."""
    size, mtime_ns, dev, ino, ctime_ns = file_stamp(path)
    query = "SELECT sha FROM fingerprints WHERE (dev,ino,size,mtime_ns,ctime_ns)=(?,?,?,?,?)"
    row = cache.db.execute(query, (dev, ino, size, mtime_ns, ctime_ns)).fetchone()
    return str(row[0]) if row else None


def _curve(
    cache: Cache,
    root: Path,
    src: SourceTrack,
    kind: str,
    tile: int | None,
    *,
    missing: dict[str, Job] | None = None,
    unhashed: set[Path] | None = None,
) -> list[float] | None:
    """Read a curve, decoding it on a cache miss. With `missing`, record the miss there instead of decoding.

    A source without a stored digest is looked up by hashing the whole file. With `unhashed`, record the file there instead.
    """
    path = root / src.media
    if not path.is_file():
        return None
    try:
        if src.sha256:
            sha = _identity(path, src.sha256)
        elif unhashed is None:
            sha = cache.file_fingerprint(path)
        elif (stored := _stored_fingerprint(cache, path)) is not None:
            sha = stored
        else:
            unhashed.add(path)
            return None
        key = _signal_key(sha, kind, tile)
        file = cache.root / f"{key}.json"
        try:
            return msgspec.json.decode(_read_cached(file), type=list[float] | None)
        except (FileNotFoundError, msgspec.DecodeError):
            if missing is not None:
                missing[key] = src, kind, tile
                return None
            try:
                values: list[float] | None = _decode(path, tile, src.duration_s)
            except (media.ToolStopped, TimeoutExpired):
                return None  # Caching this would mark good footage as unreadable for good.
            except (ValueError, media.ToolFailed):
                values = None
            atomic(file, values)
            cache.register(key, "signals", file)
            return values
    except OSError:
        return None


def _normalize(values: list[float], kind: str) -> list[float]:
    if not values:
        return []
    scale = max(float(np.percentile(values, 95)), FLOOR[kind])
    return [round(min(1.0, v / scale), 3) for v in values]


def analyze_timeline(
    t: CompiledTimeline,
    root: Path,
    max_buckets: int = 240,
    curve: Callable[[Cache, Path, SourceTrack, str, int | None], list[float] | None] | None = None,
) -> Signals:
    """Integrate every curve on the program clock. Without `curve`, first decode the missing ones in parallel."""
    if curve is None:
        return measure_timeline(t, root, max_buckets).signals
    if t.frames <= 0:
        return Signals(bucket_s=0.5, audio=[], motion=[])
    duration = t.frames / t.fps
    step = max(0.5, round(duration / max_buckets, 2))
    count = min(max_buckets, math.ceil(duration / step - 1e-9))
    audio = [0.0] * count
    motion = [0.0] * count
    seen = {"audio": False, "motion": False}
    cache = Cache(root)
    curves: dict[tuple[str, str, int | None], list[float] | None] = {}

    def add(shot: Shot, src: SourceTrack, kind: str, out: list[float], left: float, right: float) -> None:
        begin, end, seek = audio_window(shot, src, t.fps, left, right)
        if kind == "motion":
            # Rounding to output frames can extend a trim into the next tile.
            end = min(end, left + (shot.end_s - shot.start_s) / shot.speed)
        if begin >= end:
            return
        # Weight partial source samples at trims and bucket boundaries.
        # Rounding step down can leave a tail. Fold it into the final bucket.
        first = min(count - 1, max(0, int(begin / step)))
        for i in range(first, min(count, math.ceil(end / step))):
            a = i * step
            b = duration if i == count - 1 else (i + 1) * step
            lo = (seek + (max(a, begin) - begin) * shot.speed) * 4
            hi = (seek + (min(b, end) - begin) * shot.speed) * 4
            total = 0.0
            j = math.floor(round(lo, 9))
            last = math.ceil(round(hi, 9))
            while j < last:
                tile = j // TILE_BUCKETS if kind == "motion" else None
                base = (tile or 0) * TILE_BUCKETS
                stop = min(last, base + TILE_BUCKETS) if tile is not None else last
                key = (src.media, kind, tile)  # Two paths with one stored digest can hold different files.
                if key not in curves:
                    curves[key] = curve(cache, root, src, kind, tile)
                values = curves[key]
                if values is not None:
                    seen[kind] = True
                    total += sum(values[k - base] * (min(k + 1, hi) - max(k, lo)) for k in range(j, min(stop, base + len(values))))
                j = stop
            out[i] += total / (4 * shot.speed * (b - a))

    try:
        for shot in t.shots:
            for src in audio_sources(t, shot):
                add(shot, src, "audio", audio, shot.audio_start_s, shot.audio_end_s)
            screen = t.doc.sources[shot.source]
            if screen.width:
                add(shot, screen, "motion", motion, shot.start_frame / t.fps, shot.end_frame / t.fps)
    finally:
        cache.db.close()
    return Signals(
        bucket_s=step,
        audio=_normalize(audio, "audio") if seen["audio"] else [],
        motion=_normalize(motion, "motion") if seen["motion"] else [],
    )


class Measured(NamedTuple):
    """Signals and how many of their curves are in. While `done` is below `total`, a gap in the signals is not silence."""

    signals: Signals
    done: int
    total: int
    failed: tuple[str, ...] = ()
    pending: int = 0


def _scan(t: CompiledTimeline, root: Path, max_buckets: int) -> tuple[Measured, dict[str, Job], set[Path]]:
    """Integrate the cached curves without reading any footage. Also return the curves to decode and the files to hash first."""
    missing: dict[str, Job] = {}
    unhashed: set[Path] = set()
    failed: list[str] = []
    done = total = pending = 0

    def read(cache: Cache, root: Path, src: SourceTrack, kind: str, tile: int | None) -> list[float] | None:
        nonlocal done, total, pending
        jobs: dict[str, Job] = {}
        files: set[Path] = set()
        values = _curve(cache, root, src, kind, tile, missing=jobs, unhashed=files)
        missing.update(jobs)
        unhashed.update(files)
        total += 1
        if jobs or files:
            pending += 1
        elif values or (values is not None and tile is not None and tile > 0 and src.duration_s - tile * TILE_S < 0.25):
            done += 1
        else:
            failed.append(src.id)
        return values

    signals = analyze_timeline(t, root, max_buckets, read)
    return Measured(signals, done, total, tuple(dict.fromkeys(failed)), pending), missing, unhashed


def measure_timeline(
    t: CompiledTimeline, root: Path, max_buckets: int = 240, *, budget_s: float | None = None, cache_only: bool = False
) -> Measured:
    """Decode the missing curves in parallel, then integrate. Every finished curve is cached, so the next call continues from there.

    After `budget_s` nothing new starts, but what is already running finishes. With `cache_only`, no footage is read at all.
    """
    deadline = None if budget_s is None else time.monotonic() + budget_s
    measured, missing, unhashed = _scan(t, root, max_buckets)
    if cache_only or not (missing or unhashed):
        return measured
    if unhashed:
        # Hash each file once here, rather than in every worker that decodes a part of it.
        cache = Cache(root)
        with contextlib.closing(cache.db):
            for path in sorted(unhashed):
                if deadline is not None and time.monotonic() >= deadline:
                    break
                with contextlib.suppress(OSError):
                    cache.file_fingerprint(path)
        _, missing, _ = _scan(t, root, max_buckets)
    CurveWorker(root, threading.Event()).finish(missing, deadline)
    return _scan(t, root, max_buckets)[0]


def _worker_limit() -> int:
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    return max(1, min(4, cores // 2))  # Each motion decode uses two threads.


class CurveWorker:
    """Decode missing curves in parallel, each one once however many pages ask."""

    def __init__(self, root: Path, stop: threading.Event) -> None:
        self.root = root
        self.stop = stop
        # Bumped when a set of curves completes. Starts at the clock so a restarted server never repeats a number a page has seen.
        self.generation = int(time.time() * 1000)
        self.limit = _worker_limit()
        self.lock = threading.Lock()
        self.queue: dict[str, Job] = {}
        self.running: dict[str, Job] = {}
        self.waiting: list[set[str]] = []
        self.failed: dict[str, float] = {}  # When a result could not be stored. Pages stop waiting for it until RETRY_S has passed.
        self.threads: set[threading.Thread] = set()
        self.tools = media.Owner()
        self.holds = 0

    def analyze(self, t: CompiledTimeline) -> tuple[Signals, int | None]:
        """Return the finished signals, plus the generation they predate if more are on the way.

        Levels are scaled by the 95th percentile of the whole program, so a signal with any curve missing would draw at the
        wrong height and read as silence in the gaps. It stays empty until all its curves are in.
        """
        generation = self.generation
        missing: dict[str, dict[str, Job]] = {"audio": {}, "motion": {}}

        def read(cache: Cache, root: Path, src: SourceTrack, kind: str, tile: int | None) -> list[float] | None:
            found: dict[str, Job] = {}
            values = _curve(cache, root, src, kind, tile, missing=found)
            missing[kind].update({key: job for key, job in found.items() if time.monotonic() >= self.failed.get(key, -math.inf) + RETRY_S})
            return values

        try:
            signals = analyze_timeline(t, self.root, curve=read)
        except RedirectedCache:
            # The cache refuses a linked folder. Open the stage without curves rather than fail it: nothing is read,
            # decoded or written there, and renders and `ve show map` still report the refusal and its fix.
            return Signals(bucket_s=0.5, audio=[], motion=[]), None
        if not any(missing.values()):
            return signals, None
        self._request(missing["audio"], missing["motion"])
        partial = Signals(
            bucket_s=signals["bucket_s"],
            audio=[] if missing["audio"] else signals["audio"],
            motion=[] if missing["motion"] else signals["motion"],
        )
        return partial, generation

    def finish(self, jobs: dict[str, Job], deadline: float | None = None) -> None:
        """Decode these curves and wait for them. Past the deadline no new decode starts, but running ones finish and are cached."""
        if not jobs or (deadline is not None and time.monotonic() >= deadline):
            return
        try:
            self._request(jobs)
            with self.lock:
                live = [*self.threads]
            for thread in live:
                thread.join(None if deadline is None else max(0, deadline - time.monotonic()))
            self.stop.set()
            for thread in live:
                thread.join()
        except BaseException:
            self.close()
            raise

    def _request(self, *groups: dict[str, Job]) -> None:
        with self.lock:
            wanted: dict[str, Job] = {}
            for jobs in groups:
                wanted.update((key, job) for key, job in jobs.items() if key not in self.running)
                if jobs and set(jobs) not in self.waiting:
                    self.waiting.append(set(jobs))
            # The newest edit goes first.
            self.queue = wanted | {key: job for key, job in self.queue.items() if key not in wanted}
            self._start()

    def _start(self) -> None:
        """Call with the lock held."""
        while not self.stop.is_set() and not self.holds and len(self.threads) < min(self.limit, len(self.queue) + len(self.running)):
            thread = threading.Thread(target=self._work, name="ve-curves", daemon=True)
            self.threads.add(thread)
            thread.start()

    @contextlib.contextmanager
    def paused(self) -> Generator[None]:
        """Start no new decode while someone waits for a render. Decodes already running finish."""
        with self.lock:
            self.holds += 1
        try:
            yield
        finally:
            with self.lock:
                self.holds -= 1
                self._start()

    def _next(self) -> tuple[str, Job] | None:
        with self.lock:
            # An audio decode holds the whole track in memory, so only one runs at a time.
            busy = any(kind == "audio" for _, kind, _ in self.running.values())
            key = next((key for key, (_, kind, _) in self.queue.items() if kind != "audio" or not busy), None)
            if key is None or self.holds or self.stop.is_set():
                self.threads.discard(threading.current_thread())
                return None
            self.running[key] = self.queue.pop(key)
            return key, self.running[key]

    def _work(self) -> None:
        while item := self._next():
            key, job = item
            stored = self._store(job)
            with self.lock:
                del self.running[key]
                if not stored:
                    self.failed[key] = time.monotonic()
                for keys in self.waiting:
                    keys.discard(key)
                if not all(self.waiting):
                    self.waiting = [keys for keys in self.waiting if keys]
                    self.generation += 1

    def _store(self, job: Job) -> bool:
        left: dict[str, Job] = {}
        try:
            cache = Cache(self.root)
            with contextlib.closing(cache.db), self.tools.owns():
                _curve(cache, self.root, *job)
                _curve(cache, self.root, *job, missing=left)
        except Exception:  # noqa: BLE001 - a page waits for every job to finish, whatever went wrong
            return False
        return not left

    def close(self) -> None:
        """Stop within seconds and take the worker's own decoders along."""
        self.stop.set()
        self.tools.cancel()
        with self.lock:
            live = [*self.threads]
        deadline = time.monotonic() + 5
        for thread in live:
            thread.join(max(0, deadline - time.monotonic()))
