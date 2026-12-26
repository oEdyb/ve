import math
import re
from functools import lru_cache
from pathlib import Path

from PIL import ImageFont

from vedit import media

from .core.audio import sample_at
from .core.ops import duration, fades, options, text_content
from .core.scene import text_height
from .core.schema import BackendUnavailable, Op, Refused
from .core.timeline import CompiledTimeline, screen_plate, span_fingerprint
from .core.timeline import segments as segments
from .font_rules import font_path
from .probe import seek_before


def _frames(t: CompiledTimeline, path: Path, first: int, last: int, rate: str, pad: str = "") -> tuple[int, str]:
    """Seek and filters that select canvas frames [first, last) of a video."""
    # ve run html and ve run cutout write these kinds and record their hash.
    sha = next((a.sha256 for a in t.doc.assets.values() if a.kind in ("plate_video", "alpha") and Path(a.path) == path), "")
    seek = seek_before(path, first / t.fps, last / t.fps, t.fps, sha)
    if not seek:
        return 0, f"fps={rate},{pad}trim=start_frame={first}:end_frame={last}"
    # Restore absolute timestamps, so fps rounds exactly as it does without a seek, on fractional rates too.
    return seek, f"setpts=PTS+round({seek}/TB),fps={rate},{pad}trim=start_pts={first}:end_pts={last}"


def plate_input(
    t: CompiledTimeline, op: Op, lo: int, hi: int, start: float, stop: float, width: int, rate: str
) -> tuple[Path, int, float, str]:
    name = op.args[1]
    raw = t.doc.assets[name].path if name in t.doc.assets else name
    path = Path(raw).absolute() if media.literal_protocol_path(raw) else Path(raw)
    if path.suffix.lower() in (".html", ".htm"):
        raise BackendUnavailable("HTML playback requires a rasterized plate", "ve run html file=plate.html target=0s")
    cue = round(duration(options(op.args).get("cue", "0s"), zero=True) * t.fps)
    first = cue + round(max(0, start - lo))
    last = cue + round(min(stop, hi) - lo)
    seek, timing = 0, ""
    if path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
        seek, timing = _frames(t, path, first, last, rate, "tpad=stop_mode=clone:stop=-1,")
        timing += ","
    attack, release = fades(options(op.args))
    frame = "N"
    if (attack or release) and not timing:
        # Overlay holds the previous frame between timestamps. Emit the still once
        # between fades, keeping a frame of margin at each rounded boundary.
        count = last - first
        hold = max(0, math.ceil(attack * t.fps) + 1 - first)
        resume = min(count, hi - lo - math.ceil(release * t.fps) - 1 - first)
        skip = max(0, resume - hold - 1)
        # FFmpeg can parse sub-microsecond durations as zero and fade by frame count.
        if any(0 < d < 1e-6 for d in (attack, release)):
            skip = 0
        if skip:
            frame = f"N+gt(N\\,{hold})*{skip}"
        timing = f"loop=loop=-1:size=1:start=0,trim=end_frame={count - skip},"
    timing += f"format=rgba,settb=expr=1/({rate}),"
    if attack or release:
        # A nonzero st prevents fade from treating the first decoded PTS as its origin.
        timing += f"setpts={frame}+{first - cue + 1},"
        if attack:
            timing += f"fade=t=in:st={1 / t.fps:.9f}:d={attack:.9f}:alpha=1,"
        if release:
            timing += f"fade=t=out:st={(hi - lo + 1) / t.fps - release:.9f}:d={release:.9f}:alpha=1,"
    return path, seek, last / t.fps + 1 - seek, f"{timing}setpts={frame}+{round(max(0, lo - start))},scale={width}:-2"


def soundtrack(
    t: CompiledTimeline, start: float, stop: float, args: list[str | Path], filters: list[str], index: int, duck_music: str | None = None
) -> str:
    c = t.doc.canvas
    first, last = (sample_at(f, c.fps_num, c.fps_den) for f in (start, stop))
    labels = ["[audio]"]
    music_labels: list[str] = []
    for op, lo, hi in t.pins:
        if op.name not in ("music", "sfx") or hi <= start or lo >= stop:
            continue
        name = op.args[1]
        path = t.doc.assets[name].path if name in t.doc.assets else name
        opts = options(op.args)
        cue = float(opts.get("cue", "0s")[:-1])
        begin, end = (sample_at(f, c.fps_num, c.fps_den) for f in (lo, hi))
        elapsed = max(0, first - begin)
        delay = max(0, begin - first)
        length = min(last, end) - max(first, begin)
        total = end - begin
        args.extend(["-ss", str(cue + elapsed / 48000), "-t", str(length / 48000 + 0.05), "-i", path])
        label = f"[effect{index}]"
        gain = float(opts.get("gain", "0").removesuffix("dB"))
        chain = ["aresample=48000", "aformat=channel_layouts=stereo", f"atrim=end_sample={length}", f"volume={gain}dB"]
        # afade reads sample positions from PTS. Restore track time before fading.
        chain.append(f"asetpts=N+{elapsed}")
        attack, release = (round(x * 48000) for x in fades(opts))
        if attack:
            chain.append(f"afade=t=in:ss=0:ns={attack}")
        if release:
            chain.append(f"afade=t=out:ss={total - release}:ns={release}")
        chain.extend(["asetpts=N", f"adelay={delay}S:all=1"])
        filters.append(f"[{index}:a]" + ",".join(chain) + label)
        if duck_music and op.name == "music":
            music_labels.append(label)
        else:
            labels.append(label)
        index += 1
    if duck_music and music_labels:
        music = music_labels[0]
        if len(music_labels) > 1:
            music = "[music_bus]"
            filters.append("".join(music_labels) + f"amix=inputs={len(music_labels)}:normalize=0{music}")
        filters.append(f"{music}{duck_music}amultiply[music_ducked]")
        labels.insert(1, "[music_ducked]")
    if len(labels) == 1:
        return "[audio]"
    filters.append("".join(labels) + f"amix=inputs={len(labels)}:duration=first:normalize=0[mix]")
    return "[mix]"


@lru_cache(maxsize=128)
def _load_font(path: str) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, 1000)


def _text_font(text: str) -> ImageFont.FreeTypeFont:
    return _load_font(font_path(text))


def scene_text(text: str, *, layouts: dict[str, tuple[list[str], str]] | None = None) -> tuple[list[str], str]:
    """Use the same font for the whole caption on both backends, including symbols such as arrows and checkmarks."""
    if layouts is not None and text in layouts:
        return layouts[text]
    try:
        font = _text_font(text)
    except (OSError, Refused, media.ToolFailed):
        # Bitmap emoji may only exist at a fixed size. Let the native renderer lay them out.
        return text.split("\n"), "sans-serif"
    layout = text_lines(text, font), font.getname()[0] or "sans-serif"
    if layouts is not None:
        layouts[text] = layout
    return layout


def text_lines(text: str, font: ImageFont.FreeTypeFont) -> list[str]:
    """Wrap where ve-render wraps: at 90% of the canvas width minus 0.2 em on each side. One em is 1/18 of the width."""
    room = (0.9 * 18 - 0.4) * 1000
    lines: list[str] = []
    for paragraph in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = ""
        for word in re.split(r"(?<=\s)(?=\S)|(?<=\w-)(?=[^\W\d])|(?<=/)(?=[^/])", paragraph):
            if line and font.getlength((line + word).rstrip()) > room:
                lines.append(line.rstrip())
                line = ""
            while font.getlength(word.rstrip()) > room:
                fits = next(n for n in range(len(word), 0, -1) if n == 1 or font.getlength(word[:n]) <= room)
                lines.append(word[:fits])
                word = word[fits:]
            line += word
        lines.append(line.rstrip())
    return lines


def caption(text: str) -> tuple[ImageFont.FreeTypeFont, list[str]]:
    """The font and wrapped lines drawtext gets for a caption. Raises as the FFmpeg render does when it cannot lay them out."""
    try:
        font = _text_font(text)
    except OSError as e:
        raise Refused("FFmpeg cannot load the caption font", "Use a scalable font or replace unsupported symbols") from e
    return font, text_lines(text, font)


def _drawtext(text: str, folder: Path, name: str, width: int, height: int, enable: str) -> str:
    """Draw bold white lines centred on 80% of the height, as compile_scene places them for ve-render."""
    font, lines = caption(text)
    size = width / 18
    step = 1.4 * size
    ascent, descent = (x / 1000 for x in font.getmetrics())
    block = len(lines) * step
    top = max(0, height * (1 - text_height(len(lines), width, height) / 2) - block / 2)
    baseline = top + (step + (ascent - descent) * size) / 2
    filters: list[str] = []
    for i, line in enumerate(lines):
        if not line:
            continue
        path = folder / f"{name}-{i}.txt"
        path.write_text(line)
        filters.append(
            f"drawtext=textfile={path}:expansion=none:fontfile='{font.path}':fontsize={round(size)}:fontcolor=white"
            f":x=(w-tw)/2:y={round(baseline + i * step)}-ascent:{enable}"
        )
    return ",".join(filters) or "null"


def matte_for(t: CompiledTimeline, key: str, lo: int, hi: int) -> tuple[str, int]:
    fix = f"ve run cutout target=f{lo}-f{hi}"
    if key:
        item = t.doc.assets.get(key)
        if not item or item.kind != "alpha":
            raise Refused(f"Unknown cutout matte {key}", fix)
        span = re.fullmatch(r"(\d+)-(\d+)", item.span) if item.span else re.fullmatch(r"alpha-\d+-(\d+)-(\d+)", key)
        if not span or int(span[1]) > lo or hi > int(span[2]):
            raise Refused(f"Cutout matte {key} does not cover span", fix)
        a, b = int(span[1]), int(span[2])
        if item.fingerprint and item.fingerprint != span_fingerprint(t, a, b):
            raise Refused(f"Stale cutout matte {key}", fix)
        return item.path, a
    stale = False
    for name, item in reversed(list(t.doc.assets.items())):
        if item.kind != "alpha":
            continue
        span = re.fullmatch(r"(\d+)-(\d+)", item.span) if item.span else re.fullmatch(r"alpha-\d+-(\d+)-(\d+)", name)
        if span and int(span[1]) <= lo and hi <= int(span[2]):
            a, b = int(span[1]), int(span[2])
            if item.fingerprint and item.fingerprint != span_fingerprint(t, a, b):
                stale = True
                continue
            return item.path, a
    if stale:
        raise Refused("Stale cutout alpha for span", fix)
    raise Refused("No cutout alpha covering span", fix)


def _window_sum(windows: list[str]) -> str:
    """Balance the sum so long caption runs stay below FFmpeg's expression depth limit."""
    if len(windows) == 1:
        return windows[0]
    middle = len(windows) // 2
    return f"({_window_sum(windows[:middle])}+{_window_sum(windows[middle:])})"


def picture(
    t: CompiledTimeline,
    start: float,
    stop: float,
    args: list[str | Path],
    filters: list[str],
    index: int,
    folder: Path,
    width: int,
    height: int,
) -> tuple[str, int]:
    rate = f"{t.doc.canvas.fps_num}/{t.doc.canvas.fps_den}"
    label = "[video]"
    # Keep original indices for filter labels, but only sort layers drawn in this window.
    visible = (
        (i, op, lo, hi)
        for i, (op, lo, hi) in enumerate(t.pins)
        if hi > start and lo < stop and op.name in ("hook", "text", "place") and not screen_plate(op)
    )

    def window(lo: int, hi: int) -> str:
        return f"between(n,{max(0, lo - start)},{hi - start - 1})"

    ordered = sorted(visible, key=lambda item: options(item[1].args).get("depth") != "behind")
    cursor = 0
    while cursor < len(ordered):
        i, op, lo, hi = ordered[cursor]
        cursor += 1
        enable = f"enable='{window(lo, hi)}'"
        opts = options(op.args)
        behind = opts.get("depth") == "behind"
        output = f"[mid{i}]" if behind else f"[layer{i}]"
        if behind:
            filters.append(f"{label}split[bg{i}][fg{i}]")
            label = f"[bg{i}]"
        if op.name in ("text", "hook"):
            filters.append(f"{label}{_drawtext(text_content(op), folder, f'text{i}', width, height, enable)}{output}")
        else:
            path, seek, length, chain = plate_input(t, op, lo, hi, start, stop, width, rate)
            args.extend([*(["-ss", str(seek)] if seek else []), "-t", str(length), "-i", path])
            filters.append(f"[{index}:v]{chain}[plate{i}]")
            filters.append(f"{label}[plate{i}]overlay=0:(H-h)/2:{enable}{output}")
            index += 1
        if behind:
            matte, a = matte_for(t, opts.get("matte", ""), lo, hi)
            # At most one caption in a run changes the background on any frame.
            # Restore the subject once for the run, preserving gaps and layer order.
            windows = [window(lo, hi)]
            while op.name in ("text", "hook") and cursor < len(ordered):
                j, other, left, right = ordered[cursor]
                if left < hi or other.name not in ("text", "hook"):
                    break
                other_opts = options(other.args)
                if other_opts.get("depth") != "behind" or matte_for(t, other_opts.get("matte", ""), left, right) != (matte, a):
                    break
                windows.append(window(left, right))
                draw = _drawtext(text_content(other), folder, f"text{j}", width, height, f"enable='{windows[-1]}'")
                filters.append(f"{output}{draw}[mid{j}]")
                output = f"[mid{j}]"
                hi = right
                cursor += 1
            enable = f"enable='{_window_sum(windows)}'"
            seek, chain = _frames(t, Path(matte), round(max(0, start - a)), round(min(stop, hi) - a), rate)
            args.extend([*(["-ss", str(seek)] if seek else []), "-i", matte])
            filters.append(
                f"[{index}:v]{chain},settb=expr=1/({rate}),setpts=N+{round(max(0, a - start))},scale={width}:{height},format=gray[alpha{i}]"
            )
            index += 1
            filters.append(f"[fg{i}][alpha{i}]alphamerge[subj{i}]")
            filters.append(f"{output}[subj{i}]overlay={enable}[layer{i}]")
        label = f"[layer{i}]"
    return label, index
