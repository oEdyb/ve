"""FFmpeg analysis and sample-domain room tone and sidechain processing."""

import hashlib
import math
import os
import sqlite3
from collections.abc import Callable
from contextlib import suppress
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

import numpy as np
import numpy.typing as npt

from vedit import media

from .cache import Cache, persistent_stamp
from .core.audio import RATE, AppliedEffect, AudioSpan
from .core.ops import duration, options
from .core.schema import Op, Refused, SourceTrack

HOP = RATE // 100
FF = ["ffmpeg", "-v", "error"]
PCM = ["-f", "f32le", "-ar", str(RATE), "-ac", "2"]
FloatArray = npt.NDArray[np.float32]
Effect = tuple[Op, int, int]


def feature_key(src: SourceTrack) -> str:
    path = Path(src.media)
    return hashlib.sha256(f"room-v3:{src.sha256 or path.resolve()}:{persistent_stamp(path)}".encode()).hexdigest()


def envelope(src: SourceTrack, folder: Path, cache: Cache | None, *, native_fd: int | None = None) -> FloatArray:
    # Analysis callers have no render workspace. Never treat a shared cache file as a private hit.
    if cache and os.path.abspath(folder) == os.path.abspath(cache.root):
        with cache.private_work() as work:
            return _envelope(src, work, cache, native_fd)
    return _envelope(src, folder, cache, native_fd)


def _envelope(src: SourceTrack, folder: Path, cache: Cache | None, native_fd: int | None) -> FloatArray:
    if native_fd is None:
        key = feature_key(src)
    else:
        # A symlink can change after pinning. Identify the open recording, never the current target.
        st = os.fstat(native_fd)
        identity = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        key = hashlib.sha256(f"room-fd-v1:{identity}".encode()).hexdigest()
    dest = folder / f"room-{key}.f32"
    if cache and not dest.exists():
        with suppress(OSError, sqlite3.Error), cache.root_directory() as directory:
            if cache.link_artifact(key, cache.root / dest.name, dest, directory):
                cache.touch([key])
    if not dest.exists():
        # FFmpeg streams the take. Only one scalar per 10 ms crosses into Python.
        log = folder / f"{uuid4()}.txt"
        filters = (
            "aresample=48000:async=1:first_pts=0,aformat=sample_fmts=flt:channel_layouts=mono,asetnsamples=n=480:p=1,"
            "astats=metadata=1:reset=1:measure_perchannel=none:measure_overall=RMS_level,"
            f"ametadata=print:key=lavfi.astats.Overall.RMS_level:file={log.name}"
        )
        source = f"/dev/fd/{native_fd}" if native_fd is not None else Path(src.media).resolve()
        try:
            media.run(
                [*FF, "-i", source, "-map", "0:a:0", "-af", filters, "-f", "null", "-"],
                cwd=folder,
                pass_fds=(native_fd,) if native_fd is not None else (),
                timeout=7200,
                nice=True,
            )
            with log.open() as stream:
                levels = np.fromiter((float(line.partition("=")[2]) for line in stream if line.startswith("lavfi.")), dtype=np.float32)
        finally:
            log.unlink(missing_ok=True)
        tmp = dest.with_suffix(f".{uuid4()}.tmp")
        try:
            levels.tofile(tmp)
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
        # Keep the measured levels private if the cache moved or is on another filesystem.
        if cache:
            with suppress(OSError, sqlite3.Error), cache.root_directory() as directory:
                try:
                    tmp.hardlink_to(dest)
                    os.replace(tmp, dest.name, dst_dir_fd=directory)
                    if os.path.samestat(os.fstat(directory), cache.root.lstat()):
                        cache.register(key, "room", cache.root / dest.name, published=dest.lstat())
                finally:
                    tmp.unlink(missing_ok=True)
    return np.fromfile(dest, dtype=np.float32)


def _patches(levels: FloatArray, length: int) -> tuple[npt.NDArray[np.intp], int, bool] | None:
    """Sliding maxima in linear time using block prefix and suffix maxima."""
    widths = dict.fromkeys((max(10, length), 50, 15, 10))
    valid = np.where(levels > -100, levels, np.inf)
    for adaptive in (False, True):
        limit = -47.0
        if adaptive:
            nonsilent = valid[np.isfinite(valid)]
            if not nonsilent.size:
                break
            limit = min(-25.0, float(np.percentile(nonsilent, 10)) + 6.0)
        for width in widths:
            if width > len(levels):
                continue
            blocks = np.pad(valid, (0, -len(valid) % width), constant_values=np.inf).reshape(-1, width)
            prefix = np.maximum.accumulate(blocks, axis=1).ravel()
            suffix = np.maximum.accumulate(blocks[:, ::-1], axis=1)[:, ::-1].ravel()
            count = len(valid) - width + 1
            peak = np.maximum(suffix[:count], prefix[width - 1 : len(valid)])
            quiet = np.flatnonzero(peak < limit)
            if not quiet.size:
                continue
            if adaptive:
                quiet = quiet[peak[quiet] == peak[quiet].min()]
            return quiet, width, adaptive
    silent = levels <= -100
    if silent.size and (silent.all() or (silent.size >= 10 and np.any(np.convolve(silent, np.ones(10)) == 10))):
        return None
    raise Refused("No non-silent room tone in this take", "Use a take with at least 100ms of quiet ambience")


def _patch_picker(levels: FloatArray) -> Callable[[int, float, float], tuple[int, int] | None]:
    # Only the required width affects the scan. Each mute still chooses its
    # nearest patch independently, preferring one outside the muted interval.
    @lru_cache(maxsize=4)
    def candidates(length: int) -> tuple[npt.NDArray[np.intp], int, bool] | None:
        return _patches(levels, length)

    def pick(need: int, start: float, end: float) -> tuple[int, int] | None:
        result = candidates(max(10, math.ceil(need / HOP)))
        if result is None:
            return None
        quiet, width, adaptive = result
        if not adaptive:
            outside = quiet[(quiet + width <= start) | (quiet >= end)]
            if outside.size:
                quiet = outside
        index = int(quiet[np.argmin(np.abs(quiet - start))])
        return index * HOP, width * HOP

    return pick


def fade(n: int) -> FloatArray:
    return np.sin(np.linspace(0, np.pi / 2, n, dtype=np.float32))


def _decode_room(source: str, offset: int, size: int, *, pass_fds: tuple[int, ...]) -> FloatArray:
    raw = media.run(
        [*FF, "-ss", str(offset / RATE), "-i", source, "-map", "0:a:0", "-t", str(size / RATE), *PCM, "-"], timeout=7200, pass_fds=pass_fds
    ).stdout
    return np.frombuffer(raw, dtype="<f4").reshape(-1, 2)


def room(decode: Callable[[int, int], FloatArray], region: tuple[int, int] | None, need: int) -> FloatArray:
    if region is None:
        return np.zeros((need, 2), dtype=np.float32)
    sound = decode(*region)
    if len(sound) >= need:
        return sound[:need]
    if not len(sound):
        raise Refused("Empty room tone", "Check source audio")
    overlap = min(RATE // 50, len(sound) // 2)
    result = np.empty((need, 2), dtype=np.float32)
    result[: len(sound)] = sound
    gain = fade(overlap)[:, None]
    pos = len(sound)
    while pos < need:
        result[pos - overlap : pos] = result[pos - overlap : pos] * np.sqrt(1 - gain**2) + sound[:overlap] * gain
        n = min(len(sound) - overlap, need - pos)
        result[pos : pos + n] = sound[overlap : overlap + n]
        pos += n
    return result


def splice(
    span: AudioSpan,
    lo: int,
    hi: int,
    chain: list[str],
    mutes: list[AppliedEffect],
    folder: Path,
    cache: Cache | None,
    *,
    native_fd: int | None = None,
) -> Path:
    src = span.src
    pick = _patch_picker(envelope(src, folder, cache, native_fd=native_fd))
    path = folder / f"{uuid4()}.pcm"
    seek = (lo - span.origin) * span.shot.speed / RATE
    source = f"/dev/fd/{native_fd}" if native_fd is not None else src.media
    pass_fds = (native_fd,) if native_fd is not None else ()
    media.run(
        [*FF, "-ss", str(seek), "-i", source, "-map", "0:a:0", "-af", ",".join(chain), *PCM, path],
        timeout=7200,
        nice=True,
        pass_fds=pass_fds,
    )
    audio = np.memmap(path, dtype="<f4", mode="r+", shape=(hi - lo, 2))

    # Nearby mutes often select the same quiet patch. Share only the raw
    # recording within this splice, before looping it to each hold's length.
    @lru_cache(maxsize=4)
    def short_room(offset: int, size: int) -> FloatArray:
        return _decode_room(source, offset, size, pass_fds=pass_fds)

    # Only native, unit-speed PCM maps source samples directly into this buffer.
    # Work left to right and never borrow from a region we might have overwritten.
    untouched = lo

    def decode(offset: int, size: int) -> FloatArray:
        start = offset + span.origin
        if native_fd is not None and untouched <= start and start + size <= hi:
            return audio[start - lo : start - lo + size]
        return short_room(offset, size) if size <= RATE else _decode_room(source, offset, size, pass_fds=pass_fds)

    # Merge touching holds, then take the maximum of intersecting soft edges.
    regions: list[tuple[int, int, int, int]] = []
    for effect in mutes:
        a, b, d = effect.start, effect.end, effect.soft
        a, b = max(lo, a), min(hi, b)
        regions.append((max(lo, a - d), a, b, min(hi, b + d)))
    regions.sort(reverse=True)
    while regions:
        group = [regions.pop()]
        left, _, _, right = group[0]
        while regions and regions[-1][0] <= right:
            group.append(regions.pop())
            right = max(right, group[-1][3])
        mask = np.zeros(right - left, dtype=np.float32)
        for lower, a, b, upper in group:
            mask[a - left : b - left] = 1
            for i, j, g in ((lower, a, fade(a - lower)), (b, upper, fade(upper - b)[::-1])):
                section = mask[i - left : j - left]
                np.maximum(section, g, out=section)
        scale = span.shot.speed / HOP
        region = pick(right - left, (left - span.origin) * scale, (right - span.origin) * scale)
        tone = room(decode, region, right - left)
        voice = audio[left - lo : right - lo]
        gain = mask[:, None]
        voice[:] = voice * np.sqrt(1 - gain**2) + tone * gain
        untouched = right
    audio.flush()
    return path


def duck_gain(voice: Path, folder: Path, first: int, last: int, ducks: list[Effect], *, music: bool = False) -> Path:
    """One control sample per ms, with 10 ms RMS blocks anchored to program zero."""
    pcm = np.memmap(voice, dtype="<f4", mode="r").reshape(-1, 2)
    n = math.ceil((last - first) / 48)
    rms = np.empty(math.ceil(n / 10), dtype=np.float32)
    for pos in range(0, len(pcm), RATE * 10):
        block = pcm[pos : pos + RATE * 10]
        square = np.mean(block**2, axis=1)
        means = np.mean(np.pad(square, (0, -len(square) % HOP)).reshape(-1, HOP), axis=1)
        rms[pos // HOP : pos // HOP + len(means)] = np.sqrt(means)
    target = np.ones(n, dtype=np.float32)
    attack = np.zeros(n, dtype=np.float32)
    release = np.zeros(n, dtype=np.float32)
    control_rms = np.repeat(rms, 10)
    for op, a, b in ducks:
        opts = options(op.args)
        window = slice(max(0, math.ceil((a - first) / 48)), min(n, math.ceil((b - first) / 48)))
        floor = 10 ** (float(opts.get("depth", "-10").removesuffix("dB")) / 20)
        threshold = 10 ** (float(opts.get("threshold", "-45" if music else "-35").removesuffix("dB")) / 20)
        active = (control_rms[window] > threshold) & (target[window] > floor)
        target[window][active] = floor
        attack[window][active] = math.exp(-0.001 / duration(opts.get("attack", "30ms")))
        release[window][active] = math.exp(-0.001 / duration(opts.get("release", "350ms")))
    value = 1.0
    decay = 0.0
    for i in range(n):
        goal = float(target[i])
        if goal < 1:
            decay = float(release[i])
        value = goal + (value - goal) * (float(attack[i]) if goal < value else decay)
        target[i] = value
    path = folder / "gain.wav"
    media.run(
        [*FF, "-f", "f32le", "-ar", "1000", "-ac", "1", "-i", "-", "-c:a", "pcm_f32le", path],
        stdin=np.pad(target, (0, 32), mode="edge").tobytes(),
    )
    return path
