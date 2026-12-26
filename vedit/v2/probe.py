import math
import os
import struct
from fractions import Fraction
from functools import cache, lru_cache
from pathlib import Path
from typing import BinaryIO
from uuid import uuid4

import msgspec

from vedit import media
from vedit.v2.core.schema import BackendUnavailable

from .cache import Cache, file_stamp
from .core.schema import Refused, SourceTrack


class Stream(msgspec.Struct):
    codec_type: str
    start_time: str = ""
    nb_frames: str = ""
    width: int = 0
    height: int = 0
    r_frame_rate: str = "0/0"
    time_base: str = "1/1"
    duration: str = "0"
    sample_fmt: str = ""
    codec_name: str = ""


class Info(msgspec.Struct):
    streams: list[Stream]
    format: dict[str, object]


class Packet(msgspec.Struct):
    pts_time: str = ""
    flags: str = ""


class Start(msgspec.Struct):
    start_time: str = ""
    time_base: str = ""
    codec_name: str = ""
    format_name: str = ""


class Window(msgspec.Struct):
    packets: list[Packet]
    streams: list[Start]
    format: Start


def probe(path: Path | BinaryIO) -> Info:
    """An open input is probed from its descriptor, even if its name is replaced."""
    args = ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json"]
    result = media.run([*args, path]) if isinstance(path, Path) else media.run([*args, "/dev/fd/0"], stdin=path.fileno())
    return msgspec.json.decode(result.stdout, type=Info)


# Codecs and picture formats whose NVDEC frames give the same pictures through ve's filters as FFmpeg's own decoder's.
# This held from the start and from seeks between keyframes, with B-frames, open GOPs, edit lists, odd sizes, variable
# frame rates, rotation and full range. Damaged pictures are concealed differently, and are not detected.
NVDEC = {
    ("h264", "yuv420p"),
    ("h264", "yuvj420p"),
    ("hevc", "yuv420p"),
    ("hevc", "yuv420p10le"),
    ("hevc", "yuv444p"),
    ("vp9", "yuv420p"),
    ("vp9", "yuv420p10le"),
    ("av1", "yuv420p"),
}


class _Picture(msgspec.Struct):
    codec_name: str = ""
    pix_fmt: str = ""


@cache
def _cuda() -> bool:
    try:
        return "cuda" in media.run(["ffmpeg", "-hide_banner", "-hwaccels"]).stdout.decode().split()
    except media.ToolStopped:
        raise
    except (media.ToolFailed, OSError):
        return False


@lru_cache(maxsize=256)
def _gpu_format(path: str, stamp: tuple[int, ...]) -> str:
    raw = media.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name,pix_fmt", "-of", "json", path])
    streams = msgspec.json.decode(raw.stdout, type=dict[str, list[_Picture]]).get("streams") or [_Picture()]
    return streams[0].pix_fmt if (streams[0].codec_name, streams[0].pix_fmt) in NVDEC else ""


def gpu_format(path: str) -> str:
    """The picture format NVDEC can decode this video in with the same frames as the CPU, or "" to decode it on the CPU."""
    if not _cuda():
        return ""
    try:
        return _gpu_format(path, file_stamp(Path(path)))
    except media.ToolStopped:
        raise
    except (media.ToolFailed, msgspec.DecodeError, OSError):
        return ""


def _microseconds(value: object) -> int | Fraction:
    # ffprobe prints six decimal places. Keep other precisions exact too.
    text = str(value)
    whole, _, part = text.partition(".")
    if len(part) == 6 and part.isdigit() and whole.removeprefix("-").isdigit():
        return int(whole + part)
    return Fraction(text) * 1_000_000


class _GridReport(msgspec.Struct):
    packets: list[Packet]
    streams: list[Stream] = []


def grid(path: Path, v: Stream) -> tuple[int, bool]:
    return video_grid(path, v)[1]


def video_grid(path: Path, v: Stream | None = None) -> tuple[Stream, tuple[int, bool]]:
    """Read packet times and, for freshly encoded chunks, the stream they belong to in the same pass."""
    entries = "packet=pts_time"
    if v is None:
        entries += ":stream=codec_type,nb_frames,r_frame_rate,time_base"
    raw = media.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", entries, "-of", "json", path]).stdout
    try:
        report = msgspec.json.decode(raw, type=_GridReport)
        if v is None:
            (v,) = report.streams
        packets = report.packets
        pts = sorted(_microseconds(p.pts_time) for p in packets)
        if not pts or (v.nb_frames.isdigit() and int(v.nb_frames) != len(pts)):
            raise ValueError
        step = 1_000_000 / Fraction(v.r_frame_rate)
        if step <= 0:
            raise ValueError
        tolerance = max(Fraction(v.time_base) * 1_000_000, 1)
    except (ValueError, KeyError, ZeroDivisionError, msgspec.DecodeError) as e:
        raise Refused("Incomplete packet grid or invalid frame rate", "ve init --help") from e
    # Compare in a shared unit so even fractional frame rates need no rounding.
    scale = math.lcm(step.denominator, tolerance.denominator)
    stride, limit = int(step * scale), int(tolerance * scale)
    variable = any(abs((p - pts[0]) * scale - i * stride) > limit for i, p in enumerate(pts))
    return v, (len(pts), variable)


@lru_cache(maxsize=256)
def _steady(path: Path, seconds: int, sha: str, stamp: tuple[int, ...]) -> bool:
    """Whether the decoder reports one picture format from the start. `stamp` drops the answer when the file changes."""
    if sha:
        return media.sha256(path) == sha
    # The first filter writes the container's parameter sets, including later sample descriptions, into the stream beside in-band ones.
    units = ["-map", "0:v:0", "-c", "copy", "-bsf:v", "h264_mp4toannexb,filter_units=pass_types=6|7", "-f", "data", "-"]
    done = media.run(["ffmpeg", "-v", "error", "-t", str(seconds), "-i", path, *units], nice=True)
    formats: set[bytes] = set()
    for unit in done.stdout.split(b"\0\0\1")[1:]:
        if unit[0] & 31 == 7:
            formats.add(unit.rstrip(b"\0"))
            continue
        # SEI: a list of (type, size, payload). Type 47 rotates the picture.
        body, i = unit.rstrip(b"\0").replace(b"\0\0\3", b"\0\0"), 1
        while i < len(body) - 1:
            header = [0, 0]
            for field in (0, 1):
                while body[i] == 255:
                    header[field] += 255
                    i += 1
                header[field] += body[i]
                i += 1
            if header[0] == 47:
                return False
            i += header[1]
    return len(formats) == 1 and not done.stderr


def seek_before(path: Path, at: float, end: float, fps: float, sha: str = "") -> int:
    """Whole second to input-seek to so canvas frames between `at` and `end` seconds decode the same as from zero. 0 means do not seek.

    `sha` is the recorded hash of a file ve encoded itself, in one pass.
    """
    k = int(at) - 2
    # Decoding a few seconds costs less than asking.
    if k < 2:
        return 0
    entries = "format=format_name,start_time:stream=codec_name,start_time,time_base:packet=pts_time,flags"
    window = ["-read_intervals", f"{k}%{at}", "-show_entries", entries]
    try:
        raw = media.run(["ffprobe", "-v", "error", "-select_streams", "v:0", *window, "-of", "json", path], nice=True).stdout
        info = msgspec.json.decode(raw, type=Window)
        stream = info.streams[0]
        zero = float(info.format.start_time)
        shown = [float(p.pts_time) - zero for p in info.packets if p.pts_time and "D" not in p.flags]
        if (
            # These containers index keyframes. Others can land between them.
            info.format.format_name.startswith(("mov,", "matroska,"))
            and stream.time_base.startswith("1/")
            # Unseeked plates count from their first frame, so it must be canvas frame 0.
            and abs(float(stream.start_time) - zero) * fps < 0.49
            and "K" in info.packets[0].flags
            and shown[0] <= k
            # fps repeats the latest frame. It needs one after the seek and no later than `at`, with a second to spare for decoder warmup.
            and any(k + 1 <= x <= at for x in shown)
            # FFmpeg rebuilds the graph when the picture format changes, which restarts fps and trim. Only H.264 is cheap to check.
            and (sha or stream.codec_name == "h264")
            # Doubling the checked length lets later cuts reuse the answer. FFmpeg reads a little past `end`.
            and _steady(path, 2 ** math.ceil(math.log2(end + 4)), sha, file_stamp(path))
        ):
            return k
    except media.ToolStopped:
        raise
    except (media.ToolFailed, msgspec.DecodeError, ValueError, IndexError, OSError):
        pass
    return 0


def _pcm_duration(path: Path) -> float | None:
    """Only plain 16-bit PCM, optionally with FFmpeg's single encoder tag."""
    if path.suffix.lower() != ".wav":
        return None
    with path.open("rb") as f:
        size = os.fstat(f.fileno()).st_size
        head = f.read(128)
    if len(head) < 44 or head[:4] != b"RIFF" or head[8:16] != b"WAVEfmt ":
        return None
    if int.from_bytes(head[4:8], "little") != size - 8:
        return None
    length, codec, channels, rate, byte_rate, align, bits = struct.unpack_from("<IHHIIHH", head, 16)
    if (length, codec, bits) != (16, 1, 16) or channels not in (1, 2) or rate not in (44100, 48000):
        return None
    if align != channels * 2 or byte_rate != rate * align:
        return None
    at = 36
    if head[at : at + 4] == b"LIST":
        length = int.from_bytes(head[40:44], "little")
        at = 44 + length
        if length % 2 or at + 8 > len(head) or head[44:52] != b"INFOISFT" or head[56:60] != b"Lavf":
            return None
        tag_size = int.from_bytes(head[52:56], "little")
        if tag_size < 5 or length != 12 + tag_size + tag_size % 2 or head[55 + tag_size] != 0:
            return None
    payload = size - at - 8
    if head[at : at + 4] != b"data" or payload <= 0 or payload % align or int.from_bytes(head[at + 4 : at + 8], "little") != payload:
        return None
    # ffprobe reports format duration in microseconds, rounding ties up.
    return ((payload // align * 1_000_000 + rate // 2) // rate) / 1_000_000


def track(cache: Cache, path: Path, key: str, role: str, offset: float = 0, group: str = "", fps: int = 30) -> SourceTrack:
    path = path.resolve()
    original = file_stamp(path)

    def check_source() -> None:
        if file_stamp(path) != original:
            raise Refused(f"Source changed during ingest: {path}", "Retry ve init once the source has finished writing")

    sha = cache.file_fingerprint(path)
    duration = _pcm_duration(path)
    if duration is not None:
        check_source()
        return SourceTrack(key, role, str(path), offset_s=offset, duration_s=duration, sha256=sha, group=group, audio=True)
    info = probe(path)
    video = next((v for v in info.streams if v.codec_type == "video"), None)
    audio = any(v.codec_type == "audio" for v in info.streams)
    duration = float(str(info.format.get("duration", 0)))
    frames = 0
    rate = Fraction(0)
    normalized = None
    if video:
        from .mp4_index import indexed_grid

        # Rendered files keep the full packet scan: it also proves that every frame can be read back.
        frames, vfr = indexed_grid(path, video.r_frame_rate, video.time_base, video.nb_frames) or grid(path, video)
        if vfr:
            name = f"{sha}-{fps}"
            out = cache.root / "cfr" / f"{name}.mp4"
            out.parent.mkdir(exist_ok=True)
            if not cache.reusable(name, out):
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
                    check_source()
                    tmp.replace(out)
                finally:
                    tmp.unlink(missing_ok=True)
            normalized = str(out)
            video = next(v for v in probe(out).streams if v.codec_type == "video")
            frames, vfr = grid(out, video)
            if vfr:
                raise BackendUnavailable("CFR verification failed", "ve init --help")
            cache.register(name, "cfr", out, True)
        rate = Fraction(video.r_frame_rate)
        duration = frames / float(rate)
    if duration <= 0 or not (video or audio):
        raise BackendUnavailable(f"No usable media in {path}", "ve init --help")
    check_source()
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
