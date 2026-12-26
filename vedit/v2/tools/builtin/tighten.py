import hashlib
import math
import shlex
import shutil
import sqlite3
from bisect import bisect_left, bisect_right
from contextlib import closing, suppress
from functools import lru_cache
from itertools import pairwise
from operator import attrgetter
from pathlib import Path

import msgspec
import numpy as np
import numpy.typing as npt

from vedit import media
from vedit.v2.cache import Cache, file_stamp
from vedit.v2.core.ops import WordTiming
from vedit.v2.core.schema import Op, Refused
from vedit.v2.core.timeline import audio_sources
from vedit.v2.ingest import read_words
from vedit.v2.store import atomic
from vedit.v2.tools.registry import ParamSpec, Result, ToolCtx, ToolSpec, number


def _measure(path: Path) -> npt.NDArray[np.float32]:
    samples = media.decode_mono(path, 16000)
    if len(samples) < 480:
        return np.empty(0, dtype=np.float32)
    power = np.mean(np.pad(samples, (0, -len(samples) % 160)).reshape(-1, 160) ** 2, axis=1)
    padded = np.pad(power, (1, 1))
    levels = 10 * np.log10((padded[:-2] + padded[1:-1] + padded[2:]) / 3 + 1e-12)
    return np.asarray(levels, dtype=np.float32)


def _decoder() -> tuple[str, tuple[int, ...], str]:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise FileNotFoundError("ffmpeg")
    return exe, file_stamp(Path(exe)), media.tool_env().get("LD_LIBRARY_PATH", "")


@lru_cache(maxsize=4)
def _build(decoder: tuple[str, tuple[int, ...], str]) -> bytes:
    return media.run([decoder[0], "-version"]).stdout


def _recording(path: Path) -> tuple[int, ...] | None:
    # A playlist can be named .wav. Trust only local WAVE and ISO media
    # with a leading file-type box (FFmpeg disables external drefs).
    if ":" in str(path).partition("/")[0] or not path.is_file():
        return None
    stamp = file_stamp(path)
    with path.open("rb") as stream:
        head = stream.read(12)
    wave = head[:4] in (b"RIFF", b"RF64", b"BW64") and head[8:] == b"WAVE"
    iso = head[4:8] == b"ftyp" and 16 <= int.from_bytes(head[:4], "big") <= stamp[0]
    return stamp if wave or iso else None


def _levels(path: Path, root: Path) -> npt.NDArray[np.float32]:
    try:
        stamp = _recording(path)
    except OSError:
        stamp = None
    if stamp is None:
        return _measure(path)
    try:
        decoder = _decoder()
        identity = msgspec.json.encode(("16k-v2", str(path), stamp, decoder, np.__version__, _build(decoder)))
        key = "speech-" + hashlib.sha256(identity).hexdigest()
        cache = Cache(root)
    except media.ToolStopped:
        raise
    except (OSError, sqlite3.Error, media.ToolFailed):
        return _measure(path)

    with closing(cache.db):
        dest = cache.root / f"{key}.json"
        with suppress(OSError, sqlite3.Error, msgspec.DecodeError):
            if cache.reusable(key, dest):
                digest, raw = msgspec.json.decode(dest.read_bytes(), type=tuple[str, bytes])
                if (
                    len(raw) % 4 == 0
                    and hashlib.sha256(key.encode() + raw).hexdigest() == digest
                    and file_stamp(path) == stamp
                    and _decoder() == decoder
                ):
                    cache.touch([key])
                    return np.frombuffer(raw, dtype="<f4")

        levels = _measure(path)
        with suppress(OSError, sqlite3.Error):
            if file_stamp(path) == stamp and _decoder() == decoder:
                raw = levels.astype("<f4", copy=False).tobytes()
                atomic(dest, (hashlib.sha256(key.encode() + raw).hexdigest(), raw))
                cache.register(key, "speech", dest)
        return levels


def speech(path: Path, threshold: float | None, root: Path | None = None) -> list[tuple[float, float]]:
    levels = _levels(path, root) if root else _measure(path)
    if not levels.size:
        return []
    if threshold is None:
        ordered = np.sort(levels)
        floor, voice = ordered[len(levels) // 10], ordered[len(levels) * 95 // 100]
        threshold = max(-50.0, min(-30.0, float(voice) - 12, float(floor) + 12))
    edges = np.flatnonzero(np.diff((levels >= threshold).astype(int), prepend=0, append=0))
    runs: list[tuple[float, float]] = []
    for a, b in edges.reshape(-1, 2).tolist():
        if runs and a / 100 - runs[-1][1] < 0.04:
            runs[-1] = (runs[-1][0], b / 100)
        else:
            runs.append((a / 100, b / 100))
    return runs


def _guard_gap(inside: list[WordTiming], ordered: bool, a: float, b: float) -> tuple[float, float] | None:
    # Word alignments may include a little silence on either side.
    if ordered:
        left = bisect_right(inside, a, key=attrgetter("start_s"))
        right = bisect_left(inside, b, key=attrgetter("end_s"))
        if left:
            a = max(a, inside[left - 1].end_s)
        if right < len(inside):
            b = min(b, inside[right].start_s)
        first = bisect_right(inside, a, key=attrgetter("end_s"))
        if first < len(inside) and inside[first].start_s < b:
            return None
    else:
        a = max([a] + [w.end_s for w in inside if w.start_s <= a])
        b = min([b] + [w.start_s for w in inside if w.end_s >= b])
        if any(w.start_s < b and w.end_s > a for w in inside):
            return None
    return a, b


def run(ctx: ToolCtx, params: dict[str, str]) -> Result:
    t = ctx.compiled
    targets = {s.id for s in t.shots}
    if params["target"] != "all":
        requested = set(params["target"].split(","))
        if not requested <= targets:
            raise Refused("Unknown cut", "ve show cuts")
        targets = requested
    gap = number(params, "gap", 0) if "gap" in params else None
    keep = number(params, "keep", 0.4)
    threshold = number(params, "threshold", -40) if "threshold" in params else None
    if keep < 0 or (gap is not None and gap < 0):
        raise Refused("Expected nonnegative gap and keep", "ve tools")
    words = read_words(ctx.doc)
    # Overlaps are fine if both endpoints are monotone. Otherwise preserve
    # transcript order, which determines the first and last words of a cut.
    ordered = {source for source, rows in words.items() if all(a.start_s <= b.start_s and a.end_s <= b.end_s for a, b in pairwise(rows))}
    ops: list[Op] = []
    tight: list[dict[str, str]] = []
    cache: dict[str, list[tuple[float, float]]] = {}
    proposed_ends: dict[str, float] = {}
    saved = 0.0
    for i, shot in enumerate(t.shots):
        if shot.id not in targets:
            continue
        src = ctx.doc.sources[shot.source]
        fps = src.fps_num / src.fps_den or t.fps
        sources = audio_sources(t, shot)
        track = next((x for role in ("microphone", "dialogue", src.role) for x in sources if x.role == role), src)
        runs: list[tuple[float, float]] = []
        if track.audio:
            if track.media not in cache:
                cache[track.media] = speech(ctx.root / track.media, threshold, ctx.root)
            runs = cache[track.media]
        offset = track.offset_s
        lo, hi = shot.start_s, shot.end_s
        transcript = words.get(src.id, [])
        lower = max(src.offset_s, track.offset_s)
        upper = min(src.offset_s + src.duration_s, track.offset_s + track.duration_s)
        if src.id in ordered:
            left = bisect_right(transcript, lo, key=attrgetter("end_s"))
            right = bisect_left(transcript, hi, key=attrgetter("start_s"))
            inside = transcript[left:right]
            if left:
                lower = max(lower, transcript[left - 1].end_s)
            if right < len(transcript):
                upper = min(upper, transcript[right].start_s)
        else:
            inside = [w for w in transcript if w.start_s < hi and w.end_s > lo]
            lower = max([lower] + [w.end_s for w in transcript if w.end_s <= lo])
            upper = min([upper] + [w.start_s for w in transcript if w.start_s >= hi])
        first, last = (inside[0].start_s, inside[-1].end_s) if inside else (lo, hi)
        lower = max(lower, first - 0.45)
        upper = min(upper, last + 0.6)
        # Process in program order. The preceding end may already have moved,
        # while the following start is still at its original source position.
        if i and (prev := t.shots[i - 1]).source == shot.source and prev.end_s <= lo:
            lower = max(lower, proposed_ends.get(prev.id, prev.end_s))
        if i + 1 < len(t.shots) and (following := t.shots[i + 1]).source == shot.source and following.start_s >= hi:
            upper = min(upper, following.start_s)
        # Speech runs are disjoint and chronological. The immediate
        # neighbors bound how far either edge can move.
        left = bisect_right(runs, first, key=lambda run, shift=offset: run[1] + shift)
        right = bisect_left(runs, last, key=lambda run, shift=offset: run[0] + shift)
        active = [(a + offset, b + offset) for a, b in runs[left:right]]
        if left:
            lower = max(lower, runs[left - 1][1] + offset)
        if right < len(runs):
            upper = min(upper, runs[right][0] + offset)

        def pin(value: float, source: str = src.id) -> str:
            return f"{source}@{value:.8f}s"

        for edge, old, limit, air, neighbor in (("start", lo, lower, 0.07, i - 1), ("end", hi, upper, 0.14, i + 1)):
            start = edge == "start"
            boundary = (active[0][0] if start else active[-1][1]) if active else old
            room = boundary - limit if start else limit - boundary
            if not active or room < 0.04 or (inside and (first < lower if start else last > upper)):
                tight.append(dict(cut=shot.id, edge=edge, pin=pin(old)))
                continue
            # A previously squeezed pause is shared by the two adjacent cuts.
            if 0 <= neighbor < len(t.shots) and (other := t.shots[neighbor]).source == src.id:
                left, right = (other.end_s, lo) if start else (hi, other.start_s)
                pos = bisect_right(runs, left, key=lambda run, shift=offset: run[1] + shift)
                if left < right and (pos == len(runs) or runs[pos][0] + offset >= right):
                    slack = boundary - old if start else old - boundary
                    retained = keep * (0.45 if start else 0.55) if gap is not None else air
                    if 0 <= slack <= max(air, retained) + 1 / fps:
                        continue
            desired = max(limit, boundary - air) if start else min(limit, boundary + air)
            if inside:
                desired = min(first, desired) if start else max(last, desired)
            frame = round(desired * fps)
            frame = max(frame, math.ceil(limit * fps - 1e-8)) if start else min(frame, math.floor(limit * fps + 1e-8))
            desired = frame / fps
            delta = (frame - round(old * fps)) / fps
            if not start:
                proposed_ends[shot.id] = desired
            if delta:
                ops.append(Op("edge", (shot.id, edge, pin(desired))))
                saved += (delta if start else -delta) / shot.speed
        if gap is None:
            continue
        # Work backwards so every remaining gap belongs to the original ID.
        for j in range(len(active) - 1, 0, -1):
            a, b = active[j - 1][1], active[j][0]
            guarded = _guard_gap(inside, src.id in ordered, a, b)
            if guarded is None:
                continue
            a, b = guarded
            if b - a <= max(gap, keep) + 1e-9:
                continue
            left, right = round((a + keep * 0.55) * fps), round((b - keep * 0.45) * fps)
            left, right = max(left, math.ceil(a * fps)), min(right, math.floor(b * fps))
            if round(lo * fps) < left < right < round(hi * fps):
                ops.append(Op("skip", (shot.id, pin(left / fps), pin(right / fps))))
                saved += (right - left) / fps / shot.speed
    proposed = [shlex.join((op.name, *op.args)) for op in ops[:100]]
    return Result(dict(proposed=proposed, tight=tight[:100], saved_s=round(saved, 4), tight_total=len(tight)), tuple(ops))


TOOL = ToolSpec(
    "tighten",
    "Snap speech edges and optionally shorten pauses",
    {
        "target": ParamSpec("Comma-separated cut IDs or all", True),
        "gap": ParamSpec("Squeeze pauses longer than this many seconds"),
        "keep": ParamSpec("Seconds retained per pause (0.4)"),
        "threshold": ParamSpec("Override automatic dBFS threshold"),
    },
    run,
    effects=("timeline",),
)
