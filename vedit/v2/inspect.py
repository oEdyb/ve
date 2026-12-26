import errno
import hashlib
import io
import math
import os
import re
import wave
from bisect import bisect_left
from contextlib import ExitStack
from pathlib import Path
from subprocess import TimeoutExpired  # noqa: TID251 - media.run timeout
from tempfile import TemporaryDirectory

import msgspec
import numpy as np
from PIL import Image, ImageDraw

from vedit import media

from .core.audio import RATE
from .core.comments import Comment, position
from .core.flow import Repair, analyze_joins
from .core.ops import apply_ops, parse_op
from .core.schema import Refused
from .core.timeline import CompiledTimeline, Shot, WordTiming, audio_sources, compile_timeline, resolve
from .core.unused import source_range, target_gaps, unused_gaps
from .ingest import read_words
from .probe import Window
from .render import _ffmpeg_url, _open_pcm, _pcm_stamp, auto_klippt, render  # pyright: ignore[reportPrivateUsage]
from .store import atomic
from .tiles import render_tiles


def frame(t: CompiledTimeline, target: str | float | int) -> int:
    if isinstance(target, int):
        return target
    if isinstance(target, float):
        return round(target * t.fps)
    for i, s in enumerate(t.shots):
        if target == s.id or (i > 0 and target in (f"j{i}", f"join{i}")):
            return s.start_frame
    try:
        return round(float(target) * t.fps)
    except ValueError:
        return resolve(t, target, read_words(t.doc))


def look_at(project: CompiledTimeline, time_or_frame: str | float | int, out_dir: Path) -> Path:
    f = frame(project, time_or_frame)
    return render(project, out_dir / f"f{f}.png", True, start=f, end=f + 1)


def look_strip(project: CompiledTimeline, target: str | int, out_dir: Path) -> Path:
    f = frame(project, target)
    a, b = max(0, f - 5), min(project.frames, f + 6)
    return render(project, out_dir / f"strip-{f}.png", True, start=a, end=b, video_filter=f"scale=160:-2,tile={b - a}x1")


def look_span(project: CompiledTimeline, start_s: float, end_s: float, out_dir: Path) -> Path:
    a, b = round(start_s * project.fps), min(project.frames, round(end_s * project.fps))
    out = out_dir / f"span-{a}-{b}.png"
    if render_tiles(project, a, b, out):
        return out
    return render(
        project,
        out,
        True,
        start=a,
        end=b,
        video_filter=f"fps={12 * project.fps / max(1, b - a)},scale=240:-2,tile=4x3",
    )


def look_clip(project: CompiledTimeline, start_s: float, end_s: float, out_dir: Path) -> Path:
    a = round(start_s * project.fps)
    b = round((start_s + min(6, max(2, end_s - start_s))) * project.fps)
    return render(project, out_dir / f"clip-{a}-{b}.mp4", True, start=a, end=b)


def audio_slice(t: CompiledTimeline, a: float, b: float, folder: Path) -> Path:
    lo, hi = a * t.fps, b * t.fps
    # Join reels require unmastered 16-bit PCM. ve-render masters to 24-bit.
    return render(t, folder / f"audio-{lo}-{hi}.wav", backend="ffmpeg", start=lo, end=hi)


def listen_at(project: CompiledTimeline, start_s: float, end_s: float, out_dir: Path) -> dict[str, object]:
    path = audio_slice(project, start_s, end_s, out_dir)
    peak = float(np.max(np.abs(media.decode_mono(path))))
    return dict(clip_wav=str(path), lufs=media.loudness(path)[0] if peak else -70, peak_dbfs=20 * math.log10(max(peak, 1e-9)))


def look_wave(project: CompiledTimeline, start_s: float, end_s: float, out_dir: Path) -> Path:
    path = audio_slice(project, start_s, end_s, out_dir)
    x = np.abs(media.decode_mono(path, 8000))
    im = Image.new("RGB", (1000, 220), "#111827")
    draw = ImageDraw.Draw(im)
    quiet = 0
    for i, chunk in enumerate(np.array_split(x, 1000)):
        h = float(np.max(chunk, initial=0)) * 95
        draw.line((i, 105 - h, i, 105 + h), fill="#5eead4")
        if h > 1 or i == 999:
            if i - quiet >= 40:
                draw.text((quiet, 196), f"{(i - quiet) * len(x) / 8000000:.2f}s", fill="yellow")
            quiet = i + 1
    out = path.with_suffix(".png")
    im.save(out)
    return out


_Packet = tuple[Path, float, float, Path]


def _packet_audio(packets: list[_Packet], source: Path, start: float, duration: float, dest: Path) -> str:
    packets.append((source, start, duration, dest))
    return str(dest)


def _write_packets(packets: list[_Packet], *, paired_audio: bool = False) -> None:
    def write(batch: list[_Packet]) -> None:
        nonlocal batch_size
        args: list[str | Path] = ["ffmpeg", "-v", "error", "-y", "-filter_threads", "1"]
        for source, start, _, _ in batch:
            if len(batch) > 1:
                # A replacement after the header check must not inherit WAV's explicit stream mapping.
                # Let FFmpeg detect the format and retry individually if it changed.
                args.extend(["-format_whitelist", "wav"])
            args.extend(["-ss", str(start), "-i", source])
        for i, (_, _, duration, dest) in enumerate(batch):
            if len(batch) > 1:
                args.extend(["-map", f"{i}:a:0", "-map_metadata", str(i), "-map_chapters", str(i)])
            elif paired_audio:
                # Match the mixer's [input:a] selection even when the camera marks another stream as default.
                args.extend(["-map", "0:a:0"])
            args.extend(["-t", str(duration), "-vn", "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", dest])
        try:
            media.run(args)
        except media.ToolStopped:
            raise
        except (media.ToolFailed, OSError) as exc:
            if isinstance(exc, OSError) and exc.errno != errno.E2BIG:
                raise
            if len(batch) == 1:
                raise
            # A batch can exceed the OS argument limit or exhaust FFmpeg worker threads.
            # Rewrite even partial files. A bad individual clip still fails normally.
            batch_size = 1
            for packet in batch:
                write([packet])

    def is_wave(source: Path) -> bool:
        try:
            if _ffmpeg_url(str(source)) or not source.is_file():
                return False
            with _open_pcm(source) as stream:
                _pcm_stamp(os.fstat(stream.fileno()))  # Reject a pipe swapped in after is_file().
                head = stream.read(12)
        except OSError:
            return False  # Let FFmpeg report inaccessible inputs as usual.
        return head[:4] in (b"RIFF", b"RF64", b"BW64") and head[8:] == b"WAVE"

    # Independent seeks and resamplers, bounded open files. Only map streams
    # across inputs for WAV. Unpaired containers keep automatic track selection.
    # FFmpeg holds an input and output per clip alongside stdin, stdout and stderr.
    # Leave two extra descriptors free. An indeterminate limit keeps the usual cap.
    limit = os.sysconf("SC_OPEN_MAX")
    batch_size = 16 if limit < 0 else max(1, min(16, (limit - 5) // 2))
    batch: list[_Packet] = []
    for packet in packets:
        if not is_wave(packet[0]):
            write([packet])
            continue
        batch.append(packet)
        if len(batch) == batch_size:
            write(batch)
            batch.clear()
    if batch:
        write(batch)


def _raw_side(t: CompiledTimeline, shot: Shot, edge: float, side: str, dest: Path, packets: list[_Packet]) -> dict[str, object]:
    priority = {"microphone": 0, "dialogue": 1}
    src = min(audio_sources(t, shot), key=lambda s: priority.get(s.role, 2), default=None)
    path = None
    cut = offset = None
    if src:
        cut = max(0.0, min(src.duration_s, edge - src.offset_s))
        start = max(0.0, cut - 3)
        end = min(src.duration_s, cut + (7 if side == "left" else 2))
        offset = cut - start
        if end > start:
            source = Path(src.media).absolute() if media.literal_protocol_path(src.media) else Path(src.media)
            path = _packet_audio(packets, source, start, end - start, dest)
    return {
        f"{side}_raw_wav": path,
        f"{side}_edge_s": cut,
        f"{side}_cut_at_s": offset,
        f"{side}_track": src.id if src else None,
    }


def _context(words: list[WordTiming], start: float, end: float, outgoing: bool, opposite: float | None) -> tuple[str, str]:
    def midpoint(word: WordTiming) -> float:
        return (word.start_s + word.end_s) / 2

    def phrase(items: list[WordTiming]) -> str:
        return " ".join(w.text[:80] for w in items)

    a = bisect_left(words, start, key=midpoint)
    b = bisect_left(words, end, key=midpoint)
    # For chronological cuts in one take, only the gap was discarded.
    limit = bisect_left(words, opposite, key=midpoint) if opposite is not None else None
    if outgoing:
        stop = min(b + 10, limit) if limit is not None else b + 10
        return phrase(words[max(a, b - 6) : b]), phrase(words[b:stop])
    return phrase(words[max(limit or 0, a - 6) : a]), phrase(words[a : min(b, a + 6)])


def listen_joins(t: CompiledTimeline, folder: Path, target: str | None = None) -> dict[str, object]:
    numbers = range(1, len(t.shots))
    if target is not None:
        match = re.fullmatch(r"j?([0-9]{1,10})", target)
        if not match or (number := int(match[1])) not in numbers:
            raise Refused(f"Unknown join {target[:40]}", "ve show cuts")
        numbers = range(number, number + 1)
        folder /= f"j{number}"

    folder.mkdir(parents=True, exist_ok=True)
    words = read_words(t.doc)
    rows: list[dict[str, object]] = []
    duration = t.frames / t.fps
    reel_path = folder / "joins-reel.wav"
    with TemporaryDirectory(dir=folder) as tmp, ExitStack() as stack:
        master = Path(tmp) / "master.wav"
        reel = wav = None
        if target is None:
            reel = stack.enter_context(wave.open(str(reel_path), "wb"))
            reel.setparams((2, 2, RATE, 0, "NONE", ""))
            if numbers:
                render(t, master, backend="ffmpeg")
                wav = stack.enter_context(wave.open(str(master), "rb"))

        packets: list[_Packet] = []
        for i in numbers:
            left, right = t.shots[i - 1 : i + 1]
            name = f"j{i}"
            at = right.start_frame / t.fps
            start, end = max(0.0, at - 3), min(duration, at + 2)
            if target is not None:
                render(t, master, backend="ffmpeg", start=start * t.fps, end=end * t.fps)
            clip = _packet_audio(packets, master, start if wav else 0, end - start, folder / f"{name}.wav")

            # Convert J/L boundaries to source time before selecting tracks and words.
            left_edge = left.end_s + (left.audio_end_s - at) * left.speed
            right_edge = right.start_s + (right.audio_start_s - at) * right.speed
            same_take = left.source == right.source and left_edge <= right_edge
            kept_left, after = _context(
                words.get(left.source, []),
                left.source_at(left.audio_start_s * t.fps, t.fps),
                left_edge,
                True,
                right_edge if same_take else None,
            )
            before, kept_right = _context(
                words.get(right.source, []),
                right_edge,
                right.end_s + (right.audio_end_s - right.end_frame / t.fps) * right.speed,
                False,
                left_edge if same_take else None,
            )
            row: dict[str, object] = dict(
                join=name,
                left=left.id,
                right=right.id,
                at_s=at,
                clip_wav=clip,
                cut_at_s=at - start,
                audio_cut_at_s=right.audio_start_s - start,
                clip_dur_s=end - start,
                words=dict(kept_left=kept_left, cut_after=after, cut_before=before, kept_right=kept_right),
            )
            row.update(_raw_side(t, left, left_edge, "left", folder / f"{name}-left.wav", packets))
            row.update(_raw_side(t, right, right_edge, "right", folder / f"{name}-right.wav", packets))
            if reel and wav:
                if rows:
                    reel.writeframes(bytes(RATE * 4 // 5))
                first = max(0, round((at - 0.75) * RATE))
                last = min(wav.getnframes(), round((at + 0.75) * RATE))
                wav.setpos(first)
                row.update(dur_s=(last - first) / RATE, reel_start_s=reel.tell() / RATE)
                reel.writeframes(wav.readframes(last - first))
            rows.append(row)
        _write_packets(packets, paired_audio=bool(t.doc.over.get("paired_audio")))

    index = folder / "index.json"
    atomic(index, rows)
    result: dict[str, object] = dict(joins=rows[:100], total=len(rows), truncated=len(rows) > 100, index=str(index))
    if target is None:
        result["reel"] = str(reel_path)
    return result


def _stills(t: CompiledTimeline, frames: list[int], folder: Path, backend: str) -> list[Path]:
    if backend == "klippt" or (backend == "auto" and auto_klippt(t)):
        # ve-render has one warm worker. Parallel stills could overflow its queue and fall back to FFmpeg pixels.
        return [render(t, folder / f"f{f}.png", True, backend=backend, start=f, end=f + 1) for f in frames]
    return media.parallel(lambda f: render(t, folder / f"f{f}.png", True, backend="ffmpeg", start=f, end=f + 1, decoder_threads=1), frames)


def storyboard(t: CompiledTimeline, folder: Path, *, backend: str = "auto") -> Path:

    if not t.shots:
        raise Refused("Empty storyboard", "ve show cuts")
    folder.mkdir(parents=True, exist_ok=True)
    count = min(24, len(t.shots))
    cols = min(4, count)
    board = Image.new("RGB", (cols * 300, math.ceil(count / cols) * 332), "#101722")
    draw = ImageDraw.Draw(board)
    with TemporaryDirectory() as tmp:
        shots = [t.shots[round(i * (len(t.shots) - 1) / max(1, count - 1))] for i in range(count)]
        frames = [(shot.start_frame + shot.end_frame) // 2 for shot in shots]
        for i, (shot, f, still) in enumerate(zip(shots, frames, _stills(t, frames, Path(tmp), backend), strict=True)):
            x, y = i % cols * 300, i // cols * 332
            with Image.open(still) as im:
                im.thumbnail((294, 300))
                board.paste(im, (x + (300 - im.width) // 2, y + (300 - im.height) // 2))
            active = [op for op, lo, hi in t.pins if lo <= f < hi]
            layout = next((o.args[1] for o in reversed(active) if o.name in ("layout", "cam")), t.doc.over.get("layout", "screen"))
            overlays = sum(o.name in ("place", "text", "hook") for o in active)
            draw.text((x + 5, y + 305), f"{shot.id}  {f / t.fps:.2f}s  {layout}  {overlays} overlays", fill="white")
    path = folder / "storyboard.png"
    board.save(path)
    return path


def look_join(t: CompiledTimeline, target: str, folder: Path) -> Path:
    from .core.schema import Refused

    f = frame(t, target)
    if not any(s.start_frame == f for s in t.shots[1:]):
        raise Refused("Unknown join", "ve show cuts")
    a, b = max(0, f - 2), min(t.frames, f + 3)
    path = render(t, folder / f"join-{f}.png", True, start=a, end=b, video_filter=f"scale=200:-2,tile={b - a}x1")
    waveform = look_wave(t, max(0, f / t.fps - 0.75), f / t.fps + 0.75, folder)
    with Image.open(path) as strip, Image.open(waveform) as wave_image:
        result = Image.new("RGB", (1000, strip.height + 220))
        result.paste(strip)
        result.paste(wave_image, (0, strip.height))
    result.save(path)
    return path


def look_comment(t: CompiledTimeline, c: Comment, folder: Path) -> dict[str, object]:
    f, _, _, stale = position(c, t)
    if not 0 <= f < t.frames:
        raise Refused("Comment frame outside current edit", f"ve show comments {c.id}")
    out = look_at(t, f, folder)
    if c.x is not None and c.y is not None:
        with Image.open(out) as image:
            draw = ImageDraw.Draw(image)
            x, y = round(c.x * image.width), round(c.y * image.height)
            for radius, color, width in ((14, "#00121a", 7), (12, "#00ffff", 3)):
                draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=color, width=width)
            draw.text(
                (max(2, min(image.width - 32, x + 16)), max(2, min(image.height - 16, y - 7))),
                c.id,
                fill="#00ffff",
                stroke_width=2,
                stroke_fill="#00121a",
                font_size=14,
            )
            out = folder / f"at-{c.id}.png"
            image.save(out)
    return dict(path=str(out), comment=c.id, frame=f, x=c.x, y=c.y, stale=stale)


def _source_batch(path: str, seeks: list[float], scale: str) -> list[Image.Image] | None:
    """Decode a long GOP once when both ends seek to the same sync sample."""
    # Limit the extra probe to dense sheets with enough repeated seeks to amortize it.
    if len(seeks) < 24 or seeks[-1] - seeks[0] > 120 or Path(path).suffix.lower() not in (".mp4", ".mov") or _ffmpeg_url(path):
        return None
    intervals = ",".join(f"{at:.9f}%+#1" for at in (seeks[0], seeks[-1]))
    entries = "format=format_name,start_time:stream=codec_name,start_time,time_base:packet=pts_time,flags"
    try:
        probe = ["ffprobe", "-v", "error", "-select_streams", "v", "-read_intervals", intervals, "-show_entries", entries]
        info = msgspec.json.decode(media.run([*probe, "-of", "json", path]).stdout, type=Window)
        if len(info.streams) != 1 or len(info.packets) != 2:
            return None
        stream = info.streams[0]
        first, last = info.packets
        if (
            not info.format.format_name.startswith("mov,")
            or stream.codec_name != "h264"
            or float(info.format.start_time) != 0
            or float(stream.start_time) != 0
            or not stream.time_base.startswith("1/")
            or "K" not in first.flags
            or "K" not in last.flags
            or first.pts_time != last.pts_time
            or float(first.pts_time) > seeks[0]
        ):
            return None
        # -ss truncates to microseconds and rounds to stream ticks. Only take exact
        # tick boundaries with ample room for that truncation, even at fractional fps.
        hz = int(stream.time_base[2:])
        ticks = [round(s * hz) for s in seeks]
        if not 0 < hz <= 100_000 or any(abs(s * hz - p) > 1e-5 for s, p in zip(seeks, ticks, strict=True)):
            return None
        select = "+".join(f"eq(pts,{p})" for p in ticks)
        args = ["ffmpeg", "-v", "error", "-copyts", "-ss", f"{seeks[0]:.9f}", "-t", str(seeks[-1] - seeks[0] + 1), "-i", path]
        args += ["-vf", f"select='{select}',{scale}", "-fps_mode", "passthrough", "-enc_time_base", stream.time_base, "-frame_pts", "1"]
        # Name images by actual presentation time. A gap or a filter restart must
        # never silently shift a later picture into an earlier slot.
        with TemporaryDirectory() as tmp:
            result = media.run([*args, "-frames:v", str(len(ticks)), Path(tmp) / "%d.png"])
            if result.stderr.strip():
                return None
            tiles: list[Image.Image] = []
            for p in ticks:
                with Image.open(Path(tmp) / f"{p}.png") as tile:
                    tiles.append(tile.copy())
            return tiles
    except media.ToolStopped:
        raise
    except (media.ToolFailed, TimeoutExpired, OSError, ValueError, ArithmeticError, msgspec.DecodeError):
        return None


def look_source(t: CompiledTimeline, target: str, folder: Path) -> dict[str, object]:
    if re.fullmatch(r"j\d+", target):
        gaps = target_gaps(t, unused_gaps(t, 0)[0], target)
        if not gaps:
            raise Refused(f"No unused footage at {target}", "ve show unused --min 0s")
        g = gaps[0]
        key, a, b = g.source, g.start_s, g.end_s
    else:
        key, a, b = source_range(t, target)
    src = t.doc.sources[key]
    if not src.width or b <= a:
        raise Refused("Expected a video source", "ve show status")
    fps = src.fps_num / src.fps_den or t.fps
    count = max(1, min(48, max(6, int(b - a)), math.ceil((b - a) * fps)))
    step = (b - a) / count
    width, height = 256, 144
    sheet = Image.new("RGB", (min(6, count) * width, math.ceil(count / 6) * height))
    draw = ImageDraw.Draw(sheet)
    shots = [s for s in t.shots if s.source == key]
    digest = hashlib.sha256(f"{src.sha256}:{src.media}:{key}:{a}:{b}:{shots}".encode()).hexdigest()[:16]
    path = folder / f"source-{digest}.jpg"
    folder.mkdir(parents=True, exist_ok=True)

    scale = f"scale={width}:{height}:force_original_aspect_ratio=decrease,setsar=1"

    def extract(seek: float) -> Image.Image:
        args = ["ffmpeg", "-v", "error", "-threads", "1", "-ss", f"{seek:.9f}", "-i", src.media, "-frames:v", "1", "-vf", scale]
        try:
            raw = media.run([*args, "-f", "image2pipe", "-vcodec", "png", "-"]).stdout
            with Image.open(io.BytesIO(raw)) as tile:
                return tile.copy()
        except (media.ToolFailed, OSError, TimeoutExpired) as exc:
            raise Refused(f"Cannot extract {key}@{src.offset_s + seek:.2f}s", "ve check") from exc

    seeks = [max(0, math.floor((a + i * step - src.offset_s) * fps + 1e-7) / fps) for i in range(count)]
    tiles = _source_batch(src.media, seeks, scale) or media.parallel(extract, seeks)
    for i, (seek, tile) in enumerate(zip(seeks, tiles, strict=True)):
        stamp = src.offset_s + seek
        x, y = i % 6 * width, i // 6 * height
        sheet.paste(tile, (x + (width - tile.width) // 2, y + (height - tile.height) // 2))
        draw.rectangle((x + 5, y + height - 23, x + 150, y + height - 5), fill="black")
        draw.text((x + 9, y + height - 21), f"{key}@{stamp:.3f}s", fill="white")
        kept = next((s.id for s in shots if s.start_s <= stamp < s.end_s), None)
        if kept:
            draw.rectangle((x, y, x + width - 1, y + height - 1), outline="cyan", width=4)
            draw.rectangle((x, y, x + max(40, 7 * len(kept) + 10), y + 20), fill="cyan")
            draw.text((x + 5, y + 3), kept, fill="black")
    sheet.save(path, quality=94, subsampling=0)
    return {"path": str(path), "source": key, "from": a, "to": b, "step_s": step, "tiles": count}


def _compare_tile_box(left: CompiledTimeline, right: CompiledTimeline) -> tuple[int, int]:
    w = max(left.doc.canvas.width, right.doc.canvas.width, 1)
    h = max(left.doc.canvas.height, right.doc.canvas.height, 1)
    return (240, 426) if h > w else (480, 270)


def _fit_tile(path: Path, box: tuple[int, int]) -> Image.Image:
    tile = Image.new("RGB", box, "#0f172a")
    with Image.open(path) as raw:
        im = raw.convert("RGB")
        im.thumbnail(box)
        tile.paste(im, ((box[0] - im.width) // 2, (box[1] - im.height) // 2))
    return tile


def _ended_tile(box: tuple[int, int], text: str) -> Image.Image:
    tile = Image.new("RGB", box, "#1f1215")
    draw = ImageDraw.Draw(tile)
    draw.rectangle((1, 1, box[0] - 2, box[1] - 2), outline="#ef4444", width=2)
    draw.text((14, box[1] // 2 - 8), text, fill="#fca5a5")
    return tile


def _frame_diff(left_im: Image.Image, right_im: Image.Image) -> tuple[float, float, bool]:
    # Both tiles are packed RGB at the same size. Unedited rows need no per-channel arithmetic.
    left, right = left_im.tobytes(), right_im.tobytes()
    if left == right:
        return 0.0, 0.0, False

    a = np.frombuffer(left, dtype=np.uint8)
    b = np.frombuffer(right, dtype=np.uint8)
    diff = np.abs(np.subtract(a, b, dtype=np.int16))
    mean_diff = float(diff.mean() / 255.0)
    red, green, blue = diff.reshape(-1, 3).T
    changed_pct = float((np.maximum(np.maximum(red, green), blue) > 8).mean() * 100.0)
    return changed_pct, mean_diff, changed_pct > 0.0


def look_compare(
    left: CompiledTimeline,
    right: CompiledTimeline,
    left_label: str,
    right_label: str,
    folder: Path,
    *,
    timestamps_s: list[float],
    left_meta: dict[str, object],
    right_meta: dict[str, object],
    backend: str = "auto",
) -> dict[str, object]:
    if not timestamps_s:
        raise Refused("No timestamps to compare", "ve look compare --help")
    if left.frames == 0 and right.frames == 0:
        raise Refused("Both timelines are empty", "ve show cuts")

    pairs: list[tuple[float, int | None, int | None]] = []
    for t_s in timestamps_s:
        lf = math.floor(t_s * left.fps + 1e-9)
        rf = math.floor(t_s * right.fps + 1e-9)
        pairs.append((t_s, lf if 0 <= lf < left.frames else None, rf if 0 <= rf < right.frames else None))

    left_frames = list(dict.fromkeys(lf for _, lf, _ in pairs if lf is not None))
    right_frames = list(dict.fromkeys(rf for _, _, rf in pairs if rf is not None))
    box = _compare_tile_box(left, right)
    tw, th = box
    gap = 8
    header_h = 36
    row_bar_h = 24
    row_h = row_bar_h + th + 6
    width = tw * 2 + gap * 3
    height = header_h + len(pairs) * row_h + 6

    sheet = Image.new("RGB", (width, height), "#0b1120")
    draw = ImageDraw.Draw(sheet)
    draw.rectangle((0, 0, width, header_h), fill="#111827")
    draw.text((gap, 11), f"A: {left_label}", fill="#38bdf8")
    draw.text((gap * 2 + tw, 11), f"B: {right_label}", fill="#f472b6")

    rows: list[dict[str, object]] = []
    folder.mkdir(parents=True, exist_ok=True)
    digest_input = f"{left_label}:{right_label}:{left_meta}:{right_meta}:{[round(t, 4) for t in timestamps_s]}:{box}"
    digest = hashlib.sha256(digest_input.encode()).hexdigest()[:16]
    out_path = folder / f"compare-{digest}.png"

    with TemporaryDirectory(dir=folder) as tmp:
        tmp_dir = Path(tmp)
        left_dir, right_dir = tmp_dir / "left", tmp_dir / "right"
        left_dir.mkdir()
        right_dir.mkdir()
        left_stills = dict(zip(left_frames, _stills(left, left_frames, left_dir, backend), strict=True)) if left_frames else {}
        right_stills = dict(zip(right_frames, _stills(right, right_frames, right_dir, backend), strict=True)) if right_frames else {}

        for idx, (t_s, lf, rf) in enumerate(pairs):
            y0 = header_h + idx * row_h
            im_l = _fit_tile(left_stills[lf], box) if lf is not None else _ended_tile(box, f"A ended ({left.frames / left.fps:.2f}s)")
            im_r = _fit_tile(right_stills[rf], box) if rf is not None else _ended_tile(box, f"B ended ({right.frames / right.fps:.2f}s)")
            if lf is None and rf is None:
                diff_pct, mean_diff, changed = 0.0, 0.0, False
                badge, badge_color = "OUT OF RANGE", "#94a3b8"
            elif lf is None or rf is None:
                diff_pct, mean_diff, changed = 100.0, 1.0, True
                badge, badge_color = "ONE SIDE ENDED", "#f87171"
            else:
                diff_pct, mean_diff, changed = _frame_diff(im_l, im_r)
                pct_label = "<0.1%" if 0 < diff_pct < 0.1 else f"{diff_pct:.1f}%"
                badge = f"CHANGED {pct_label}" if changed else "SAME"
                badge_color = "#fbbf24" if changed else "#94a3b8"

            draw.rectangle((0, y0, width, y0 + row_bar_h), fill="#1e293b" if changed else "#131c2e")
            l_tag = f"f{lf}" if lf is not None else "-"
            r_tag = f"f{rf}" if rf is not None else "-"
            draw.text((gap, y0 + 5), f"t={t_s:.2f}s   A:{l_tag}  B:{r_tag}", fill="#e2e8f0")
            draw.text((width - 150, y0 + 5), badge, fill=badge_color)

            img_y = y0 + row_bar_h
            sheet.paste(im_l, (gap, img_y))
            sheet.paste(im_r, (gap * 2 + tw, img_y))
            if changed:
                draw.rectangle((gap, img_y, gap + tw - 1, img_y + th - 1), outline="#f59e0b", width=2)
                draw.rectangle((gap * 2 + tw, img_y, gap * 2 + tw * 2 - 1, img_y + th - 1), outline="#f59e0b", width=2)

            rows.append(
                dict(
                    at_s=round(t_s, 3),
                    left_frame=lf,
                    right_frame=rf,
                    changed=changed,
                    changed_pct=round(diff_pct, 2),
                    mean_diff=round(mean_diff, 4),
                )
            )

    sheet.save(out_path)
    return dict(
        path=str(out_path),
        left=left_meta,
        right=right_meta,
        rows=rows,
        changed_rows=sum(1 for r in rows if r["changed"]),
        total_rows=len(rows),
    )


def listen_variants(t: CompiledTimeline, folder: Path, target: str | None) -> dict[str, object]:
    if not target or not re.fullmatch(r"j[1-9][0-9]{0,9}", target) or int(target[1:]) >= len(t.shots):
        raise Refused("Expected a specific join", "ve listen join j1 --variants")
    i = int(target[1:])
    words = read_words(t.doc)
    row = analyze_joins(t, words)[i - 1]
    choices = {r.label: r for r in row.repairs}
    candidates = [("A", Repair("current", ()))]
    if "finish" in choices:
        candidates.append(("B", choices["finish"]))
    elif not row.issue or row.issue.startswith("incoming"):
        candidates.append(("B", Repair("air", (f"air {row.left} 0.25s",))))
    if "back_out" in choices:
        candidates.append(("C", choices["back_out"]))
    elif row.tight:
        candidates.append(("C", Repair("tight", (row.tight,))))

    folder /= f"join-{target}-variants"
    folder.mkdir(parents=True, exist_ok=True)
    index, reel = folder / "index.json", folder / "reel.wav"
    variants: list[dict[str, object]] = []
    seen: set[float] = set()
    n = round(0.06 * RATE)
    pip = (np.sin(np.arange(n) * 2 * np.pi * 880 / RATE) * np.hanning(n) * 3000).astype("<i2").repeat(2).tobytes()
    with wave.open(str(reel), "wb") as out:
        out.setparams((2, 2, RATE, 0, "NONE", ""))
        for letter, repair in candidates:
            candidate = t
            if repair.ops:
                try:
                    doc, _ = apply_ops(t.doc, [parse_op(line) for line in repair.ops], words=words)
                    candidate = compile_timeline(doc, words)
                except Refused:
                    continue
                if any(f.sev == "hard" for f in candidate.findings):
                    continue
            edge = candidate.shots[i - 1].end_s
            if edge in seen:
                continue
            seen.add(edge)
            at = candidate.shots[i].start_frame / candidate.fps
            start, end = max(0.0, at - 2), min(candidate.frames / candidate.fps, at + 2)
            path = folder / letter / "out.wav"
            path.parent.mkdir(exist_ok=True)
            try:
                render(candidate, path, backend="ffmpeg", start=start * candidate.fps, end=end * candidate.fps)
            except Refused:
                if repair.label != "air":
                    raise
                # A take may have picture headroom but no usable quiet room tone.
                continue
            with wave.open(str(path), "rb") as wav:
                if variants:
                    out.writeframes(bytes(round(0.35 * RATE) * 4) + pip)
                out.writeframes(wav.readframes(wav.getnframes()))
            variants.append(dict(id=letter, label=repair.label, intent=repair.label, ops=repair.ops, wav=str(path), window_s=[start, end]))
    atomic(index, variants)
    return dict(dir=str(folder), reel=str(reel), index=str(index), variants=variants)
