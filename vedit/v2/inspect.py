import math
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from vedit import media

from .core.comments import Comment, position
from .core.schema import Refused
from .core.timeline import CompiledTimeline, resolve
from .ingest import read_words
from .render import render
from .store import atomic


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
    return render(project, out_dir / f"f{f}.png", True, backend="auto", start=f, end=f + 1)


def look_strip(project: CompiledTimeline, target: str | int, out_dir: Path) -> Path:
    f = frame(project, target)
    a, b = max(0, f - 5), min(project.frames, f + 6)
    return render(project, out_dir / f"strip-{f}.png", True, start=a, end=b, video_filter=f"scale=160:-2,tile={b - a}x1")


def look_span(project: CompiledTimeline, start_s: float, end_s: float, out_dir: Path) -> Path:
    a, b = round(start_s * project.fps), min(project.frames, round(end_s * project.fps))
    return render(
        project,
        out_dir / f"span-{a}-{b}.png",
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


def listen_joins(project: CompiledTimeline, out_dir: Path, pad_s: float = 0.75) -> list[dict[str, object]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    index: list[dict[str, object]] = []
    with wave.open(str(out_dir / "joins-reel.wav"), "wb") as reel:
        reel.setparams((2, 2, 48000, 0, "NONE", ""))
        for left, right in zip(project.shots, project.shots[1:], strict=False):
            at = right.start_frame / project.fps
            path = audio_slice(project, max(0, at - pad_s), at + pad_s, out_dir)
            with wave.open(str(path), "rb") as wav:
                if index:
                    reel.writeframes(bytes(48000 * 4 // 5))
                index.append(
                    dict(
                        join=f"j{len(index) + 1}",
                        left=left.id,
                        right=right.id,
                        at_s=at,
                        dur_s=wav.getnframes() / 48000,
                        clip_wav=str(path),
                        reel_start_s=reel.tell() / 48000,
                    )
                )
                reel.writeframes(wav.readframes(wav.getnframes()))
    atomic(out_dir / "joins.json", index)
    return index


def storyboard(t: CompiledTimeline, folder: Path) -> Path:
    from tempfile import TemporaryDirectory

    from .core.schema import Refused

    if not t.shots:
        raise Refused("Empty storyboard", "ve show cuts")
    folder.mkdir(parents=True, exist_ok=True)
    count = min(24, len(t.shots))
    cols = min(4, count)
    board = Image.new("RGB", (cols * 300, math.ceil(count / cols) * 332), "#101722")
    draw = ImageDraw.Draw(board)
    with TemporaryDirectory() as tmp:
        for i in range(count):
            shot = t.shots[round(i * (len(t.shots) - 1) / max(1, count - 1))]
            f = (shot.start_frame + shot.end_frame) // 2
            x, y = i % cols * 300, i // cols * 332
            with Image.open(look_at(t, f, Path(tmp))) as im:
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
