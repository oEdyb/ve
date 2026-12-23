"""Cache quarter-second source curves, then integrate them on the program clock."""

import hashlib
import math
from pathlib import Path
from subprocess import TimeoutExpired  # noqa: TID251 - media.run propagates this exception

import msgspec
import numpy as np

from vedit import media

from .cache import Cache
from .core.map import Signals
from .core.schema import SourceTrack
from .core.timeline import CompiledTimeline, Shot, audio_sources, audio_window
from .store import atomic

FLOOR = {"audio": 0.01, "motion": 2.0}


def _decode(path: Path, kind: str) -> list[float]:
    if kind == "audio":
        pcm = media.decode_mono(path, 8000)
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
    raw = media.run(["ffmpeg", "-v", "error", "-i", path, "-vf", "fps=4,scale=64:36,format=gray", "-f", "rawvideo", "-"]).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, 64 * 36).astype(np.int16)
    return [0.0, *np.abs(np.diff(frames, axis=0)).mean(axis=1).tolist()]


def _signal_key(sha: str, kind: str) -> str:
    return "signals-" + hashlib.sha256(f"{sha}:{kind}:4v2".encode()).hexdigest()[:16]


def cached_loud_peaks(
    root: Path, src: SourceTrack, start_s: float, end_s: float, limit: int = 3, *, tracks: tuple[SourceTrack, ...] = ()
) -> list[dict[str, object]]:
    candidates = [s for s in tracks if src.group and s.group == src.group and s.role in ("dialogue", "microphone")]
    for track in [*candidates, src]:
        if not track.sha256:
            continue
        file = root / ".ve/cache" / (_signal_key(track.sha256, "audio") + ".json")
        try:
            values = msgspec.json.decode(file.read_bytes(), type=list[float])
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


def _curve(cache: Cache, root: Path, src: SourceTrack, kind: str) -> list[float] | None:
    path = root / src.media
    if not path.is_file():
        return None
    try:
        sha = src.sha256 or cache.file_fingerprint(path)
        key = _signal_key(sha, kind)
        file = cache.root / f"{key}.json"
        try:
            return msgspec.json.decode(file.read_bytes(), type=list[float] | None)
        except (FileNotFoundError, msgspec.DecodeError):
            try:
                values: list[float] | None = _decode(path, kind)
            except (OSError, ValueError, media.ToolFailed, TimeoutExpired):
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


def analyze_timeline(t: CompiledTimeline, root: Path, max_buckets: int = 240) -> Signals:
    if t.frames <= 0:
        return Signals(bucket_s=0.5, audio=[], motion=[])
    duration = t.frames / t.fps
    step = max(0.5, round(duration / max_buckets, 2))
    count = min(max_buckets, math.ceil(duration / step - 1e-9))
    audio = [0.0] * count
    motion = [0.0] * count
    seen = {"audio": False, "motion": False}
    cache = Cache(root)
    curves: dict[tuple[str, str], list[float] | None] = {}

    def add(shot: Shot, src: SourceTrack, kind: str, out: list[float], left: float, right: float) -> None:
        begin, end, seek = audio_window(shot, src, t.fps, left, right)
        if begin >= end:
            return
        key = (src.sha256 or src.media, kind)
        if key not in curves:
            curves[key] = _curve(cache, root, src, kind)
        values = curves[key]
        if values is None:
            return
        seen[kind] = True
        # Weight partial source samples at trims and bucket boundaries.
        # Rounding step down can leave a tail. Fold it into the final bucket.
        first = min(count - 1, max(0, int(begin / step)))
        for i in range(first, min(count, math.ceil(end / step))):
            a = i * step
            b = duration if i == count - 1 else (i + 1) * step
            lo = (seek + (max(a, begin) - begin) * shot.speed) * 4
            hi = (seek + (min(b, end) - begin) * shot.speed) * 4
            total = sum(values[j] * (min(j + 1, hi) - max(j, lo)) for j in range(int(lo), min(len(values), math.ceil(hi))))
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
