import hashlib
import math
import os
import re
import shlex
import sqlite3
import stat
from contextlib import closing, suppress
from pathlib import Path
from subprocess import TimeoutExpired  # noqa: TID251 - media.run timeout
from tempfile import TemporaryDirectory

import msgspec
from msgspec.structs import replace

from vedit import media
from vedit.v2.cache import Cache
from vedit.v2.core.ops import fades, options, parse_op
from vedit.v2.core.schema import Op, Refused
from vedit.v2.core.timeline import CompiledTimeline, resolve
from vedit.v2.ingest import read_words
from vedit.v2.inspect import audio_slice
from vedit.v2.probe import probe
from vedit.v2.render import _audio_key  # pyright: ignore[reportPrivateUsage]
from vedit.v2.store import atomic
from vedit.v2.tools._measurements import decoder_identity
from vedit.v2.tools.registry import ParamSpec, Result, ToolCtx, ToolSpec, number


def measure(cache: Cache, path: Path, cue: float, duration: float) -> float:
    key = f"lufs-v2-{cache.file_fingerprint(path)}-{cue}-{duration}"
    artifact = cache.root / key
    if cache.reusable(key, artifact):
        return float(artifact.read_text())
    info = probe(path)
    audio = next((stream for stream in info.streams if stream.codec_type == "audio"), None)
    if audio is None:
        raise Refused("No audio in music file", "Check file=")
    length = float(audio.duration) or float(str(info.format.get("duration", 0)))
    if cue + duration > length + 1e-9:
        raise Refused("Music is too short for the requested span", "Reduce cue= or shorten the span")
    err = media.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-ss", str(cue), "-t", str(duration), "-i", path, "-vn", "-af", "ebur128", "-f", "null", "-"]
    ).stderr
    levels = re.findall(rb"I:\s+(-?[\d.]+) LUFS", err)
    if not levels or float(levels[-1]) <= -70:
        raise Refused("Silent or unmeasurable music", "Check file= and cue=")
    level = float(levels[-1])
    artifact.write_text(str(level))
    cache.register(key, "lufs", artifact)
    return level


def _voice_key(t: CompiledTimeline) -> str | None:
    # A hit bypasses render(), including its refusal of invalid timelines.
    if t.frames <= 0 or any(f.sev == "hard" for f in t.findings):
        return None
    try:
        mix = _audio_key(t, 0, t.frames, decoder_identity())
    except media.ToolStopped:
        raise
    except (OSError, media.ToolFailed, TimeoutExpired):
        return None
    return f"voice-lufs-{mix}" if mix else None


def _digest(key: str, level: float) -> str:
    return hashlib.sha256(msgspec.json.encode((key, level))).hexdigest()


def _read_voice(path: Path) -> tuple[str, float]:
    # The cache entry can change after reusable(). A digest and a float fit in 128 bytes.
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= 128:
            raise ValueError("Invalid voice measurement")
        raw = os.read(fd, info.st_size + 1)
        if len(raw) != info.st_size:
            raise ValueError("Voice measurement changed")
        return msgspec.json.decode(raw, type=tuple[str, float])
    finally:
        os.close(fd)


def voice(ctx: ToolCtx, cache: Cache) -> float | None:
    t = ctx.compiled
    voice_only = replace(
        t,
        pins=tuple(p for p in t.pins if p[0].name == "audio-fx"),
        voice_only=True,
    )
    key = _voice_key(voice_only)
    if key:
        path = cache.root / key
        with suppress(OSError, sqlite3.Error, ValueError):
            if cache.reusable(key, path):
                digest, level = _read_voice(path)
                if math.isfinite(level) and level > -70 and digest == _digest(key, level) and key == _voice_key(voice_only):
                    cache.touch([key])
                    media.check_cancelled("ffmpeg")
                    return level

    with TemporaryDirectory() as folder:
        try:
            level = media.loudness(audio_slice(voice_only, 0, t.frames / t.fps, Path(folder)))[0]
        except IndexError:
            return None
    if key and math.isfinite(level) and level > -70 and key == _voice_key(voice_only):
        with suppress(OSError, sqlite3.Error):
            atomic(cache.root / key, (_digest(key, level), level))
            cache.register(key, "lufs", cache.root / key)
    return level if level > -70 else None


def run(ctx: ToolCtx, params: dict[str, str]) -> Result:
    t = ctx.compiled
    words = read_words(ctx.doc)
    start, end, file = params["from"], params["to"], params["file"]
    duration = (resolve(t, end, words, True) - resolve(t, start, words)) / t.fps
    cue, fade = params.get("cue", "0s"), params.get("fade", "2.5s,1.5s")
    op = parse_op(shlex.join(["music", start, file, f"to={end}", f"cue={cue}", f"fade={fade}"]))
    if duration <= 0 or sum(fades({"fade": fade})) > duration + 1e-9:
        raise Refused("Invalid music span or fades", "Extend the span or shorten fade=")
    under = number(params, "under", 26)
    path = Path(ctx.doc.assets[file].path if file in ctx.doc.assets else file)
    cache = Cache(ctx.root)
    with closing(cache.db):
        measured = voice(ctx, cache) if "voice_lufs" not in params else None
        ref = measured if measured is not None else number(params, "voice_lufs", -17)
        try:
            song = measure(cache, ctx.root / path, float(cue[:-1]), duration)
        except Refused:
            raise
        except (OSError, media.ToolFailed, ValueError) as exc:
            raise Refused("Silent or unmeasurable music", "Check file= and cue=") from exc
    gain = round(ref - under - song, 1)
    op = replace(op, args=(*op.args, f"gain={gain}dB"))
    matches = [old for old in ctx.doc.tracks.music if old.args[:2] == (start, file) and options(old.args).get("to") == end]
    data: dict[str, object] = dict(song_lufs=song, voice_lufs=ref, voice_measured=measured is not None, gain_db=gain, under=under)
    if len(matches) == 1 and matches[0].args == op.args:
        return Result(data, ())
    return Result(data, (*[Op("remove", (old.id,)) for old in matches], op))


TOOL = ToolSpec(
    "music-bed",
    "Set music loudness relative to voice",
    {
        "file": ParamSpec("Song path", True),
        "from": ParamSpec("Start pin or cut", True),
        "to": ParamSpec("End pin or cut", True),
        "cue": ParamSpec("Song offset (0s)"),
        "fade": ParamSpec("Fade in,out (2.5s,1.5s)"),
        "under": ParamSpec("LU below voice (26)"),
        "voice_lufs": ParamSpec("Override measured voice LUFS"),
    },
    run,
    effects=("timeline",),
)
