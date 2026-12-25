"""Render only the frames a span contact sheet shows, when that provably matches rendering the whole span."""

import math
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import msgspec
from PIL import Image

from vedit import media

from .core.ops import duration, options, text_content, zoom_follow
from .core.schema import Op, Refused, SourceTrack
from .core.timeline import CompiledTimeline, Shot, active_layout, camera, screen_plate, segments
from .layers import caption, matte_for
from .probe import probe
from .render import _ffmpeg_url, render  # pyright: ignore[reportPrivateUsage]

COUNT = 12
PREROLL = 5
STILLS = (".png", ".jpg", ".jpeg", ".webp")


class _Stream(msgspec.Struct):
    time_base: str
    start_pts: int
    pix_fmt: str = ""
    color_range: str = ""
    color_space: str = ""


class _Packet(msgspec.Struct):
    pts: int
    flags: str = ""


class _Format(msgspec.Struct):
    start_time: str


class _Probe(msgspec.Struct):
    streams: list[_Stream]
    format: _Format
    packets: list[_Packet] = []


def sampled(n: int) -> list[int]:
    """Frames that fps=12/n keeps: the last one that rounds to each output slot, with halves rounding up."""
    return [((2 * k + 1) * n + 2 * COUNT - 1) // (2 * COUNT) - 1 for k in range(COUNT)]


def _tracks(t: CompiledTimeline, shot: Shot, layout: str) -> list[SourceTrack]:
    """The videos a segment shows, base picture first."""
    screen, cam = t.tracks(shot)[0], camera(t, shot)
    if cam and layout in ("camera", "full"):
        return [cam]
    return [screen, cam] if cam and (layout == "split" or layout.startswith("inset")) else [screen]


def _probe(src: SourceTrack, windows: list[tuple[float, float]]) -> _Probe:
    # Pad the end: ffprobe stops at the first packet past it, and B-frames arrive out of order.
    # A source no tile shows only needs its stream facts. Without an interval ffprobe would list every packet.
    intervals = ",".join(f"{max(0, a - 0.1):.6f}%{b + 0.5:.6f}" for a, b in windows) or "%+#1"
    entries = "packet=pts,flags:stream=time_base,start_pts,pix_fmt,color_range,color_space:format=start_time"
    args = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", entries, "-of", "json"]
    raw = media.run([*args, "-read_intervals", intervals, src.media]).stdout
    return msgspec.json.decode(raw, type=_Probe)


def _decodes(src: SourceTrack, position: float) -> bool:
    """Whether a segment that seeks a track to a position gets a frame, so it fills all its frames.

    A segment that gets none adds no frames, and every later frame of the whole render moves up. That happens before the start
    and after the last frame, which can be up to a frame before the end. A track's input runs 0.2 s past its segment, so frames
    closer together than that always leave one in it. Ingest makes video tracks constant rate, but the margin keeps a frame of slack.
    """
    rate = Fraction(src.fps_num, src.fps_den)
    return src.width > 0 and src.fps_num > 0 and 1 / rate < Fraction(1, 5) and 0 <= position <= (src.frames - 2) / rate


def _first_frame(position: float, base: Fraction, ticks: int) -> int:
    # Match ffmpeg -ss: cut to whole microseconds, then round to the stream time base.
    us = int(Decimal(str(position)) * 1_000_000)
    return math.ceil(Fraction(math.floor(us / (1_000_000 * base) + Fraction(1, 2)), ticks))


def _shown(n: int, step: Fraction, ticks: int, speed: float) -> int:
    """Source frames between the first decoded frame and the one ffmpeg shows n output frames later."""
    middle = (n + Fraction(1, 2)) * step
    frame = math.ceil(middle) - 1
    for k in (frame, frame + 1):
        # setpts divides by speed and keeps whole ticks. Within a tick of the halfway point, the choice is unclear.
        exact = Fraction(speed) == Fraction(str(speed)) and (k * ticks / Fraction(speed)).denominator == 1
        if not exact and abs(k - middle) * ticks <= speed:
            raise ValueError("ambiguous frame")
    return frame


def _same_frame(t: CompiledTimeline, shot: Shot, src: SourceTrack, info: _Probe, left: int, start: int, frame: int) -> bool:
    """Whether a render from start shows the source frame that a render from the segment's left edge would."""
    stream = info.streams[0]
    base, rate = Fraction(stream.time_base), Fraction(src.fps_num, src.fps_den)
    ticks = 1 / (base * rate)
    if stream.start_pts or float(info.format.start_time) or ticks.denominator != 1:
        return False
    step = rate * Fraction(shot.speed) / Fraction(t.doc.canvas.fps_num, t.doc.canvas.fps_den)
    first, begin = (_first_frame(shot.source_at(f, t.fps) - src.offset_s, base, int(ticks)) for f in (left, start))
    try:
        shown, wanted = (at + _shown(frame - f, step, int(ticks), shot.speed) for at, f in ((begin, start), (first, left)))
    except ValueError:
        return False
    pts = {p.pts for p in info.packets}
    return shown == wanted and all(p % ticks == 0 for p in pts) and {k * ticks for k in (first, begin, shown)} <= pts


def _lead(info: _Probe, position: float) -> float:
    """Seconds decoded between the keyframe before a position and the position."""
    base = Fraction(info.streams[0].time_base)
    keys = [at for p in info.packets if "K" in p.flags and (at := float(p.pts * base)) <= position + 0.001]
    return position - max(keys, default=0.0)


def _plate_path(t: CompiledTimeline, op: Op) -> Path:
    name = op.args[1]
    return Path(t.doc.assets[name].path if name in t.doc.assets else name)


def _has_video(path: Path) -> bool:
    """Whether a file has a picture. Reads only the header and raises when it cannot, so the whole render reports it."""
    return any(s.codec_type == "video" for s in probe(path).streams)


def _renders_alone(path: Path) -> bool:
    """Whether a plate shows the same picture from any start. Raises when it cannot be read, so the whole render reports it."""
    if _ffmpeg_url(str(path)):
        # FFmpeg would open another input than the file read here.
        return False
    if path.suffix.lower() not in STILLS:
        return _has_video(path)
    with Image.open(path) as im:
        im.load()
        return not getattr(im, "is_animated", False)


def _plate_s(t: CompiledTimeline, op: Op, lo: int, stop: int) -> float:
    """Seconds of a plate decoded to reach a frame. Plates are read from their start, and a matte doubles the work."""
    if _plate_path(t, op).suffix.lower() in STILLS:
        return 0
    opts = options(op.args)
    return (duration(opts.get("cue", "0s"), zero=True) + (stop - lo) / t.fps + 1) * (2 if opts.get("depth") == "behind" else 1)


def _plan(t: CompiledTimeline, a: int, b: int) -> list[tuple[int, int]] | None:
    """(first frame to render, frame to show) per tile, or None when the whole span must be rendered."""
    if b - a < 2 * COUNT or any(f.sev == "hard" for f in t.findings):
        # Below two frames per tile, the frame count at end of stream decides whether tile 12 exists.
        return None
    whole = 0.0
    mattes: dict[Path, bool] = {}
    for op, lo, hi in t.pins:
        if hi <= a or lo >= b:
            continue
        if op.name == "zoom" and zoom_follow(op) == "cursor":
            return None
        if op.name in ("text", "hook"):
            # Lay out every caption, also one no tile shows, so one the whole render cannot draw fails as it does.
            try:
                caption(text_content(op))
            except (Refused, OSError, RuntimeError):
                return None
        if op.name == "place":
            path = _plate_path(t, op)
            if path.suffix.lower() in (".html", ".htm") or not _renders_alone(path):
                return None
            if not screen_plate(op):
                whole += _plate_s(t, op, lo, min(b, hi))
        if options(op.args).get("depth") == "behind":
            matte = Path(matte_for(t, options(op.args).get("matte", ""), lo, hi)[0])
            # Read the header even where no tile shows the cutout, so a broken matte fails as the whole render does.
            if matte not in mattes:
                # Path drops a leading ./, so FFprobe could read a matte name as a URL that FFmpeg opens literally.
                mattes[matte] = not _ffmpeg_url(str(matte)) and matte.is_file() and _has_video(matte)
            if not mattes[matte]:
                return None

    frames = [a + n for n in sampled(b - a)]
    windows: dict[str, list[tuple[float, float]]] = {}
    parts: list[tuple[str, list[SourceTrack]]] = []
    tiles: list[tuple[Shot, list[SourceTrack], int, int]] = []
    for shot, start, stop, active in segments(t, a, b):
        left, right = int(start), int(stop)
        layout = active_layout(t, active)
        used = _tracks(t, shot, layout)
        if not all(_decodes(s, shot.source_at(left, t.fps) - s.offset_s) for s in used):
            return None
        parts.append((layout, used))
        whole += (right - left) * shot.speed / t.fps * len(used)
        whole += sum(_plate_s(t, op, lo, right) for op, lo, hi in t.pins if screen_plate(op) and lo <= left < hi)
        for src in used:
            windows.setdefault(src.media, [])
        for frame in (f for f in frames if left <= f < right):
            tiles.append((shot, used, left, frame))
            for src in used:
                seek = [shot.source_at(f, t.fps) - src.offset_s for f in (left, max(left, frame - PREROLL), frame + 1)]
                windows[src.media] += [(seek[0], seek[0]), (seek[1], seek[2])]

    sources = {s.media: s for _, used in parts for s in used}
    info = dict(zip(sources, media.parallel(lambda s: _probe(s, sorted(set(windows[s.media]))), sources.values()), strict=True))
    # A track whose file lost its picture since ingest fails the whole render, even in a segment no tile shows.
    if not all(i.streams for i in info.values()):
        return None
    # One scaler converts every tile, so a segment whose base picture has other colour tags changes shade.
    looks = {
        tuple(
            (v.pix_fmt, v.color_range, v.color_space) for s in (used if layout == "split" else used[:1]) for v in info[s.media].streams[:1]
        )
        for layout, used in parts
    }
    if len(looks) != 1:
        return None
    plan: list[tuple[int, int]] = []
    # About one CPU second of fixed work per tile: starting ffmpeg, opening inputs, building the graph.
    cost = float(COUNT)
    for shot, used, left, frame in tiles:
        # Where frame rates differ, some starts line up with the whole render and others do not. The left edge always does.
        near = range(frame, max(left, frame - PREROLL - 1), -1)
        start = next((f for f in near if all(_same_frame(t, shot, s, info[s.media], left, f, frame) for s in used)), left)
        plan.append((start, frame))
        for src in used:
            cost += _lead(info[src.media], shot.source_at(start, t.fps) - src.offset_s) + (frame + 1 - start) * shot.speed / t.fps
        cost += sum(_plate_s(t, op, lo, frame + 1) for op, lo, hi in t.pins if op.name == "place" and lo <= frame < hi)
    # Short spans, long keyframe gaps and long plates can decode more per tile than the whole span does once.
    return plan if cost < whole else None


def render_tiles(t: CompiledTimeline, a: int, b: int, out: Path) -> bool:
    """Write the 4x3 sheet from its 12 frames. False means nothing was written and the caller must render the span."""
    try:
        plan = _plan(t, a, b)
        if plan is None:
            return False
        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out.parent) as tmp:
            folder = Path(tmp)

            def tile(item: tuple[int, tuple[int, int]]) -> None:
                i, (first, frame) = item
                skip = f"trim=start_frame={frame - first}," if frame > first else ""
                path = folder / f"{i:02}.png"
                render(t, path, True, backend="ffmpeg", start=first, end=frame + 1, video_filter=f"{skip}scale=240:-2", decoder_threads=1)

            media.parallel(tile, enumerate(plan))
            sheet = folder / "sheet.png"
            media.run(["ffmpeg", "-v", "error", "-i", folder / "%02d.png", "-vf", "tile=4x3", "-frames:v", "1", sheet])
            sheet.replace(out)
        return True
    except media.ToolStopped:
        # Someone stopped a tool, or the OOM killer did. Starting the whole render would only repeat that, slower.
        raise
    except (media.ToolFailed, Refused, OSError, ValueError, ArithmeticError, IndexError, msgspec.DecodeError):
        # The full render is the reference. Let it succeed or report the error.
        return False
