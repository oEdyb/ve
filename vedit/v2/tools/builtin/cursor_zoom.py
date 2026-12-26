"""Plan non-overlapping zooms from source-clock cursor samples."""

import math
import shlex
from bisect import bisect_left
from pathlib import Path
from statistics import median

import msgspec

from vedit.v2.core.schema import Op, Refused, parse_pin
from vedit.v2.core.timeline import resolve
from vedit.v2.ingest import read_words
from vedit.v2.tools.registry import ParamSpec, Result, ToolCtx, ToolSpec

Point = tuple[float, float, float, bool]
HELP = "ve run cursor-zoom file=screen.cursor.json"


def samples(path: Path) -> list[Point]:
    try:
        raw: list[dict[str, object]] | dict[str, object] = msgspec.json.decode(
            path.read_bytes(), type=list[dict[str, object]] | dict[str, object]
        )
        rows = raw if isinstance(raw, list) else next((raw[k] for k in ("samples", "events", "points") if k in raw), None)
        events = msgspec.convert(rows, type=list[dict[str, object]])
    except (OSError, msgspec.DecodeError) as e:
        raise Refused(f"Invalid cursor file {path}", HELP) from e
    points: list[Point] = []
    for row in events:
        if row.get("visible") is False or row.get("directionExcluded") is True:
            continue
        try:
            t, x, y = (float(str(row[k])) for k in ("timeMs", "cx", "cy"))
        except (ValueError, KeyError):
            continue
        if math.isfinite(t) and 0 <= x <= 1 and 0 <= y <= 1:
            points.append((t / 1000, x, y, row.get("interactionType") == "click"))
    return sorted(points)


def clusters(points: list[Point]) -> list[list[Point]]:
    groups: list[list[Point]] = []
    for p in points:
        if not groups or p[0] - groups[-1][-1][0] > 0.8 or math.dist(p[1:3], groups[-1][0][1:3]) > 0.08:
            groups.append([])
        groups[-1].append(p)
    return groups


def run(ctx: ToolCtx, params: dict[str, str]) -> Result:
    t = ctx.compiled
    try:
        scale = float(params.get("scale", "1.5"))
        duration = float(params.get("min_dur", "1.5").removesuffix("s"))
        limit = int(params.get("max_zooms", "6"))
        if not 1.1 <= scale <= 3 or duration <= 0 or not math.isfinite(duration) or limit < 1:
            raise ValueError
    except ValueError as e:
        raise Refused("Invalid zoom parameters", HELP) from e
    source = params.get("source")
    if source is not None and (source not in ctx.doc.sources or ctx.doc.sources[source].role != "screen"):
        screens = sorted(key for key, src in ctx.doc.sources.items() if src.role == "screen")
        if not screens:
            raise Refused("No screen sources in this project", "ve show status")
        raise Refused(f"Invalid screen source {source}. Valid screen sources: {', '.join(screens)}", "ve show status")
    lo, hi = 0, t.frames
    if target := params.get("target"):
        shot = next((s for s in t.shots if s.id == target), None)
        if shot:
            lo, hi = shot.start_frame, shot.end_frame
        else:
            words = read_words(ctx.doc)
            lo = resolve(t, target, words)
            hi = resolve(t, target, words, True) if parse_pin(target).kind == "range" else t.frames
    explicit_file = params.get("file")
    eligible = [s for s in t.shots if (source is None or s.source == source) and max(lo, s.start_frame) < min(hi, s.end_frame)]
    if source is not None and target and not eligible:
        raise Refused(f"Screen source {source} does not appear in target span {target}", "ve show cuts")
    if explicit_file and source is None:
        screen_sources = sorted({s.source for s in eligible if ctx.doc.sources[s.source].role == "screen"})
        if len(screen_sources) > 1:
            retry = [
                "ve",
                "run",
                "cursor-zoom",
                *(f"{key}={value}" for key, value in params.items()),
                f"source={screen_sources[0]}",
                *(["--dry"] if ctx.dry else []),
            ]
            raise Refused(
                f"Multiple screen sources ({', '.join(screen_sources)}) match. Specify source=<screen ID>",
                shlex.join(retry),
            )
    if duration > t.frames / t.fps:
        return Result(dict(zooms=0, ops=()))
    size = max(1, math.ceil(duration * t.fps))
    cache: dict[Path, list[Point]] = {}
    missing: list[str] = []
    candidates: list[tuple[int, int, float, float]] = []
    for shot in eligible:
        src = ctx.doc.sources[shot.source]
        if explicit_file and src.role != "screen":
            continue
        path = ctx.root / (explicit_file or src.path + ".cursor.json")
        if not explicit_file and not path.is_file():
            if str(path) not in missing:
                missing.append(str(path))
            continue
        if path not in cache:
            cache[path] = samples(path)
        a, b = max(lo, shot.start_frame), min(hi, shot.end_frame)
        if b - a < size:
            continue
        src_lo = max(shot.start_s, shot.source_at(a, t.fps))
        src_hi = min(shot.end_s, shot.source_at(b, t.fps))
        # samples() is sorted by time, so the shot's samples are one slice. The offset stays inside the key to round as before.
        rows, offset = cache[path], src.offset_s
        first = bisect_left(rows, src_lo, key=lambda p: p[0] + offset)
        last = bisect_left(rows, src_hi, key=lambda p: p[0] + offset)
        points = [
            ((time + src.offset_s - shot.start_s) / shot.speed + shot.start_frame / t.fps, x, y, click)
            for time, x, y, click in rows[first:last]
        ]
        for group in clusters(points):
            clicks = [p for p in group if p[3]]
            if not clicks and group[-1][0] - group[0][0] < 0.6 - 1e-9:
                continue
            focus = clicks or group
            start = max(a, min(b - size, round(median(p[0] for p in focus) * t.fps - size / 2)))
            candidates.append((-len(clicks), start, median(p[1] for p in focus), median(p[2] for p in focus)))
    used = [(a, b) for op, a, b in t.pins if op.name == "zoom"]
    planned: list[tuple[int, Op]] = []
    gap = round(0.4 * t.fps)
    for _, start, x, y in sorted(candidates):
        if any(start < b + gap and a < start + size + gap for a, b in used):
            continue
        used.append((start, start + size))
        planned.append((start, Op("zoom", (f"f{start}", f"{scale:g}", f"dur={size / t.fps:.3f}s", f"fx={x:.3f}", f"fy={y:.3f}"))))
        if len(planned) == limit:
            break
    ops = tuple(op for _, op in sorted(planned, key=lambda item: item[0]))
    data: dict[str, object] = dict(zooms=len(ops), ops=ops)
    if not ops and missing:
        data["missing"] = missing
    return Result(data, ops)


TOOL = ToolSpec(
    "cursor-zoom",
    "Zoom at clicks and stable cursor positions",
    dict(
        file=ParamSpec("cursor JSON"),
        source=ParamSpec("Screen source ID"),
        scale=ParamSpec("1.1 to 3"),
        min_dur=ParamSpec("seconds"),
        max_zooms=ParamSpec("limit"),
        target=ParamSpec("pin or range"),
    ),
    run,
    effects=("timeline",),
)
