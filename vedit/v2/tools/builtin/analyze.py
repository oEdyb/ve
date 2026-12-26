"""Offline screen evidence on the take clock."""

import hashlib
import math
import os
import stat
from bisect import bisect_left, bisect_right
from pathlib import Path
from tempfile import NamedTemporaryFile

import msgspec
import numpy as np
import numpy.typing as npt
from msgspec.structs import replace

from vedit import media
from vedit.v2.audio_craft import FloatArray, envelope
from vedit.v2.cache import Cache
from vedit.v2.core.index import IndexEvent, Interval, SourceIndex, allowed_event, merge, omitted
from vedit.v2.core.review import same_take
from vedit.v2.core.schema import Op, Refused, SourceTrack
from vedit.v2.tools._measurements import measurements
from vedit.v2.tools.registry import ParamSpec, Result, ToolCtx, ToolSpec


class External(msgspec.Struct):
    events: tuple[IndexEvent, ...]
    source_sha256: str = ""
    clock: str = "take_seconds"
    v: int = 1


def imported(path: Path, src: SourceTrack) -> list[IndexEvent]:
    try:
        raw = path.read_bytes()
        data = (
            External(msgspec.json.decode(raw, type=tuple[IndexEvent, ...]))
            if raw.lstrip().startswith(b"[")
            else msgspec.json.decode(raw, type=External)
        )
        if data.v != 1 or data.clock != "take_seconds" or data.source_sha256 not in ("", src.sha256):
            raise ValueError
        events: list[IndexEvent] = []
        for e in data.events:
            if not (math.isfinite(e.start) and math.isfinite(e.end) and e.start < e.end and e.kind.strip() and 0 <= e.confidence <= 1):
                raise ValueError
            a, b = max(0.0, e.start), min(src.duration_s, e.end)
            if a < b:
                events.append(replace(e, start=a, end=b, roles=e.roles or ("screen",)))
        return events
    except (ValueError, OSError, msgspec.DecodeError) as exc:
        raise Refused("Invalid vision events", "Supply take_seconds events with start, end and kind") from exc


def windows(ctx: ToolCtx, src: SourceTrack, section: str | None) -> list[Interval]:
    sections = ctx.doc.sections
    spans = [r for x in sections for r in x.sources if same_take(ctx.compiled, r.source, src.id)]
    hidden = merge((r.start_s, r.end_s) for r in spans if r.roles and "screen" not in r.roles)
    wanted = (
        merge((r.start_s, r.end_s) for x in sections if x.name == section for r in x.sources if same_take(ctx.compiled, r.source, src.id))
        if section
        else [(0.0, src.duration_s)]
    )
    return [(lo, hi) for a, b in wanted for lo, hi in omitted(hidden, max(a, 0.0), min(b, src.duration_s))]


def quiet_track(ctx: ToolCtx, src: SourceTrack) -> tuple[FloatArray | None, float]:
    # Whole-take envelopes are safe only for unrestricted analysis.
    mic = next((x for x in ctx.doc.sources.values() if x.audio and x.role == "microphone" and same_take(ctx.compiled, x.id, src.id)), src)
    if not mic.audio:
        return None, 0.0
    cache = Cache(ctx.root)
    return envelope(mic, cache.root, cache), mic.offset_s


def _motion(source: str, a: float, b: float, pass_fds: tuple[int, ...] = ()) -> npt.NDArray[np.float64]:
    # Decode only permitted intervals. Never use a tile that crosses a privacy boundary.
    raw = media.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            str(a),
            "-t",
            str(b - a),
            "-i",
            source,
            "-vf",
            "fps=4,scale=64:36,format=gray",
            "-f",
            "rawvideo",
            "-",
        ],
        nice=True,
        pass_fds=pass_fds,
    ).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, 64 * 36).astype(np.int16)
    return np.abs(np.diff(frames, axis=0)).mean(axis=1)


def _scores(root: Path, source: str, a: float, b: float) -> npt.NDArray[np.float64]:
    # Pin the local ISO recording across identification and FFmpeg startup, even
    # when a parent symlink is retargeted and restored during the decode.
    path = Path(source)
    if ":" in source.partition("/")[0] or not Path("/proc/self/fd").is_dir():
        return _motion(source, a, b)
    # A FIFO can replace a regular file after is_file(). Never block the
    # probe, and close rejected inputs before the normal FFmpeg fallback.
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK) if path.is_file() else None
    except OSError:
        fd = None
    if fd is not None:
        try:
            if stat.S_ISREG(os.fstat(fd).st_mode) and os.read(fd, 8)[4:] == b"ftyp":
                pinned = Path(f"/proc/self/fd/{fd}")
                return measurements(
                    path,
                    root,
                    "motion",
                    ("gray-64x36-4fps-v2", a, b),
                    np.dtype("<f8"),
                    lambda: _motion(str(pinned), a, b, (fd,)),
                    pinned=pinned,
                )
        finally:
            os.close(fd)
    return _motion(source, a, b)


def candidates(
    root: Path, src: SourceTrack, a: float, b: float, speech: list[Interval] | None, levels: FloatArray | None, offset: float
) -> list[tuple[float, IndexEvent]]:
    # Cache only adjacent-frame differences for this exact permitted interval.
    # Reclassify them against current words and audio on every run.
    motion: list[float] = _scores(root, src.media, a, b).tolist()
    ranked: list[tuple[float, IndexEvent]] = []
    for i, score in enumerate([0.0, *motion]):
        start = a + i / 4
        end = min(start + 0.25, b)
        if start >= end or (i and (score < 2 or score < max(motion[max(0, i - 3) : i + 2]))):
            continue
        kind = "scene" if not i or score >= 25 else "motion"
        quiet = not src.audio
        if levels is not None:
            block = levels[max(0, round((start - offset) * 100)) : max(0, round((end - offset) * 100))]
            quiet = bool(block.size and np.max(block) < -45)
        if kind == "motion" and (quiet if speech is None else not _overlaps(start, end, speech)):
            kind = "silent_motion"
        ranked.append((score, IndexEvent(start, end, kind, roles=("screen",))))
    return ranked


def extract(src: SourceTrack, event: IndexEvent, folder: Path) -> Path | None:
    folder.mkdir(parents=True, exist_ok=True)
    label = f"{src.id}@{event.start:.3f}s"
    out = folder / f"{label}.png"
    vf = f"scale=960:-2,drawtext=text='{label}':fontsize=28:x=12:y=12:fontcolor=white:box=1:boxcolor=black:boxborderw=6"
    raw = media.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            str(event.start),
            "-t",
            str(event.end - event.start),
            "-i",
            src.media,
            "-frames:v",
            "1",
            "-vf",
            vf,
            "-c:v",
            "png",
            "-f",
            "image2pipe",
            "-",
        ],
        nice=True,
    ).stdout
    if not raw:
        return None
    out.write_bytes(raw)
    return out


def _contained(event: IndexEvent, windows: list[Interval]) -> bool:
    # Allowed windows are sorted and disjoint, including after hidden spans are removed.
    pos = bisect_right(windows, (event.start, math.inf))
    return bool(pos and event.end <= windows[pos - 1][1])


def _overlap_index(spans: list[Interval]) -> list[Interval]:
    # Words may be points and saved restrictions may be reversed. Keep strict
    # comparisons: among starts before the event ends, only the greatest end matters.
    index: list[Interval] = []
    for start, end in sorted((a, b) for a, b in spans if not math.isnan(a) and not math.isnan(b)):
        if not index or end > index[-1][1]:
            index.append((start, end))
    return index


def _overlaps(start: float, end: float, spans: list[Interval]) -> bool:
    # Both starts and ends are ordered. Touching edges do not overlap.
    pos = bisect_left(spans, (end,))
    return bool(pos and spans[pos - 1][1] > start)


def preserved_events(old: tuple[IndexEvent, ...], fresh: list[IndexEvent], allowed: list[Interval]) -> list[IndexEvent]:
    if not old:
        return []
    by_kind: dict[str, list[Interval]] = {}
    for event in fresh:
        by_kind.setdefault(event.kind, []).append((event.start, event.end))
    coverage = {kind: merge(spans) for kind, spans in by_kind.items()}

    return [event for event in old if _contained(event, allowed) and not _overlaps(event.start, event.end, coverage.get(event.kind, []))]


def _write_manifest(root: Path, src: SourceTrack, events: tuple[IndexEvent, ...]) -> Path:
    index = SourceIndex(1, src.sha256, "take_seconds", "ve analyze", events)
    payload = msgspec.json.encode(index, order="deterministic")
    digest = hashlib.sha256(payload).hexdigest()
    path = root / ".ve/cache" / f"index-{src.id}-{digest[:16]}.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: Path | None = None
        try:
            with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                tmp_path = Path(tmp.name)
                tmp.write(payload)
                tmp.flush()
                os.fsync(tmp.fileno())
            # Publish only complete bytes, without replacing a concurrent writer's manifest.
            try:
                path.hardlink_to(tmp_path)
                return path
            except FileExistsError:
                pass
            except OSError:
                if not path.exists():
                    tmp_path.replace(path)
                    return path
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
    if path.read_bytes() != payload:
        raise Refused(f"Conflicting analysis manifest {path}", "Check the cached manifest against project history")
    return path


def run(ctx: ToolCtx, params: dict[str, str]) -> Result:
    section = params.get("section")
    if section and not any(x.name == section for x in ctx.doc.sections):
        raise Refused("Unknown section", "ve show sections")
    sources = [s for s in ctx.doc.sources.values() if s.role == "screen" and s.width and s.height and params.get("source", s.id) == s.id]
    if not sources:
        raise Refused("No matching primary video", "ve show status")
    external = params.get("from_json")
    if external and len(sources) != 1:
        raise Refused("Ambiguous events source", "Specify source=c0")
    count = params.get("max_frames", "24")
    if not count.isdecimal() or params.get("frames", "true") not in ("true", "false"):
        raise Refused("Invalid frame options", "Use frames=true|false max_frames=24")
    limit = int(count) if params.get("frames", "true") == "true" else 0
    ops: list[Op] = []
    artifacts: dict[str, str] = {}
    frames: list[str] = []
    words = ctx.services.words() if ctx.services else {}
    for src in sources:
        allowed = windows(ctx, src, section)
        if not allowed or ctx.dry:
            continue
        restricted = [r for x in ctx.doc.sections for r in x.sources if r.roles and same_take(ctx.compiled, r.source, src.id)]
        if external:
            # Every overlapping group must allow the event.
            groups: dict[tuple[str, ...], list[Interval]] = {}
            for r in restricted:
                groups.setdefault(r.roles, []).append((r.start_s, r.end_s))
            restrictions = [(roles, _overlap_index(spans)) for roles, spans in groups.items()]
            fresh = [
                e
                for e in imported(ctx.root / external, src)
                if _contained(e, allowed)
                and all(allowed_event(e, roles) for roles, spans in restrictions if _overlaps(e.start, e.end, spans))
            ]
        else:
            spoken = words.get(src.id, []) if all("microphone" in r.roles for r in restricted) else []
            # Only absent words allow an audio fallback. NaN timings cannot overlap any window.
            speech = _overlap_index([(w.start_s, w.end_s) for w in spoken]) if spoken else None
            levels, offset = quiet_track(ctx, src) if not (section or restricted or spoken) else (None, 0.0)
            ranked = [item for a, b in allowed for item in candidates(ctx.root, src, a, b, speech, levels, offset)]
            fresh = [e for _, e in sorted(ranked, key=lambda x: -x[0])]
        for e in fresh[:limit]:
            path = extract(src, e, ctx.root / ".ve/analyze" / src.id / "frames")
            if path:
                frames.append(str(path))
                artifacts[path.stem] = str(path)
        old = ctx.services.indexes()[src.id].events if src.index_path and ctx.services else ()
        preserved = preserved_events(old, fresh, allowed)
        events = tuple(sorted(dict.fromkeys([*preserved, *fresh]), key=lambda e: (e.start, e.end, e.kind)))
        manifest = _write_manifest(ctx.root, src, events)
        artifacts[src.id] = str(manifest)
        ops.append(Op("index", (src.id, str(manifest))))
    return Result(dict(frames=frames, sources=[o.args[0] for o in ops]), tuple(ops), artifacts=artifacts)


TOOL = ToolSpec(
    "analyze",
    "Index screen motion or import vision events",
    {
        "source": ParamSpec("Primary video ID"),
        "section": ParamSpec("Allowed raw spans in a section"),
        "from_json": ParamSpec("Vision events in take seconds"),
        "frames": ParamSpec("Extract timecoded frames (true|false)"),
        "max_frames": ParamSpec("Maximum frames per source (24)"),
    },
    run,
    kind="analyzer",
    api_version=1,
    effects=("index", "artifacts"),
)
