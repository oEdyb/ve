from fractions import Fraction
from pathlib import Path
from uuid import uuid4

import msgspec

from vedit import media
from vedit.v2.core.schema import BackendUnavailable

from .cache import Cache
from .core.schema import Refused, SourceTrack
from .mp4_index import indexed_grid


class Stream(msgspec.Struct):
    codec_type: str
    nb_frames: str = ""
    width: int = 0
    height: int = 0
    r_frame_rate: str = "0/0"
    time_base: str = "1/1"
    duration: str = "0"


class Info(msgspec.Struct):
    streams: list[Stream]
    format: dict[str, object]


def probe(path: Path) -> Info:
    return msgspec.json.decode(
        media.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path]).stdout, type=Info
    )


def grid(path: Path, v: Stream) -> tuple[int, bool]:
    raw = media.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time", "-of", "json", path]).stdout
    try:
        packets = msgspec.json.decode(raw, type=dict[str, list[dict[str, object]]])["packets"]
        pts = sorted(Fraction(str(p["pts_time"])) for p in packets)
        if not pts or (v.nb_frames.isdigit() and int(v.nb_frames) != len(pts)):
            raise ValueError
        step = 1 / Fraction(v.r_frame_rate)
        if step <= 0:
            raise ValueError
        tolerance = max(Fraction(v.time_base), Fraction(1, 1000000))
    except (ValueError, KeyError, ZeroDivisionError, msgspec.DecodeError) as e:
        raise Refused("Incomplete packet grid or invalid frame rate", "ve init --help") from e
    return len(pts), any(abs(p - pts[0] - i * step) > tolerance for i, p in enumerate(pts))


def track(cache: Cache, path: Path, key: str, role: str, offset: float = 0, group: str = "", fps: int = 30) -> SourceTrack:
    path = path.resolve()
    sha = cache.file_fingerprint(path)
    info = probe(path)
    video = next((v for v in info.streams if v.codec_type == "video"), None)
    audio = any(v.codec_type == "audio" for v in info.streams)
    duration = float(str(info.format.get("duration", 0)))
    frames = 0
    rate = Fraction(0)
    normalized = None
    if video:
        # Rendered files keep the full packet scan: it also proves that every frame can be read back.
        frames, vfr = indexed_grid(path, video.r_frame_rate, video.time_base, video.nb_frames) or grid(path, video)
        if vfr:
            name = f"{sha}-{fps}"
            out = cache.root / "cfr" / f"{name}.mp4"
            out.parent.mkdir(exist_ok=True)
            if not out.exists():
                tmp = out.with_name(f"{uuid4()}.mp4")
                try:
                    media.run(
                        [
                            "ffmpeg",
                            "-v",
                            "error",
                            "-i",
                            path,
                            "-vf",
                            f"fps={fps}",
                            "-c:v",
                            "libx264",
                            "-preset",
                            "veryfast",
                            "-crf",
                            "14",
                            "-c:a",
                            "aac",
                            tmp,
                        ],
                        timeout=7200,
                    )
                    tmp.replace(out)
                finally:
                    tmp.unlink(missing_ok=True)
            cache.register(name, "cfr", out, True)
            normalized = str(out)
            video = next(v for v in probe(out).streams if v.codec_type == "video")
            frames, vfr = grid(out, video)
            if vfr:
                raise BackendUnavailable("CFR verification failed", "ve init --help")
        rate = Fraction(video.r_frame_rate)
        duration = frames / float(rate)
    if duration <= 0 or not (video or audio):
        raise BackendUnavailable(f"No usable media in {path}", "ve init --help")
    return SourceTrack(
        key,
        role,
        str(path),
        normalized,
        None,
        offset,
        rate.numerator,
        rate.denominator,
        frames,
        video.width if video else 0,
        video.height if video else 0,
        duration,
        sha,
        normalized is not None,
        group,
        audio,
    )
