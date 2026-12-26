import re
import shlex
from pathlib import Path
from tempfile import TemporaryDirectory

from msgspec.structs import replace

from vedit import media
from vedit.v2.cache import Cache
from vedit.v2.core.ops import fades, options, parse_op
from vedit.v2.core.schema import Op, Refused
from vedit.v2.core.timeline import resolve
from vedit.v2.ingest import read_words
from vedit.v2.inspect import audio_slice
from vedit.v2.probe import probe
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


def voice(ctx: ToolCtx) -> float | None:
    t = ctx.compiled
    voice_only = replace(
        t,
        pins=tuple(p for p in t.pins if p[0].name == "audio-fx"),
        doc=replace(t.doc, sources={k: replace(src, audio=False) if src.role == "system" else src for k, src in t.doc.sources.items()}),
    )
    with TemporaryDirectory() as folder:
        try:
            level = media.loudness(audio_slice(voice_only, 0, t.frames / t.fps, Path(folder)))[0]
        except IndexError:
            return None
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
    measured = voice(ctx) if "voice_lufs" not in params else None
    ref = measured if measured is not None else number(params, "voice_lufs", -17)
    path = Path(ctx.doc.assets[file].path if file in ctx.doc.assets else file)
    cache = Cache(ctx.root)
    try:
        song = measure(cache, ctx.root / path, float(cue[:-1]), duration)
    except Refused:
        raise
    except (OSError, media.ToolFailed, ValueError) as exc:
        raise Refused("Silent or unmeasurable music", "Check file= and cue=") from exc
    finally:
        cache.db.close()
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
