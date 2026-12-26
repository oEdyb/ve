import fcntl
import hashlib
import math
import os
import shutil
import sqlite3
import struct
import threading
import time
import wave
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Generator, Iterable, Iterator
from contextlib import ExitStack, contextmanager, nullcontext, suppress
from errno import EISDIR, ELOOP, EMFILE, ENFILE, ENOENT, ENOTDIR, ENXIO, EOPNOTSUPP
from fractions import Fraction
from functools import lru_cache, partial
from importlib.metadata import version
from io import BufferedReader
from itertools import pairwise
from pathlib import Path
from stat import S_ISLNK, S_ISREG
from statistics import median
from subprocess import TimeoutExpired  # noqa: TID251 - media.run propagates this exception
from tempfile import TemporaryDirectory
from typing import BinaryIO
from uuid import uuid4

import msgspec
import numpy as np
from msgspec.structs import replace

from vedit import gpu, media
from vedit.v2.core.schema import BackendUnavailable, HardCheck

from . import klippt, play_cache
from .audio_craft import FF, HOP, PCM, Effect, duck_gain, splice
from .cache import Cache, RedirectedCache, private_work
from .core.audio import RATE, AppliedEffect, AudioSpan, PlannedAudio, planned_audio, sample_at
from .core.ops import duck_buses, duration, focus, gain_db, options, transition_color, zoom_follow
from .core.scene import FALLBACK, compile_scene, klippt_unsupported, needs_klippt, overlapping_pins
from .core.schema import Op, Refused, SourceTrack
from .core.timeline import CompiledTimeline, Shot, active_layout, camera, segment_pin_indices, transition_bounds
from .font_rules import caption_stamp
from .layers import matte_for, picture, plate_input, scene_text, screen_plate, segments, soundtrack
from .mp4_index import frame_times
from .probe import gpu_format, probe, video_grid
from .tools.builtin.cursor_zoom import Point, samples

Stamps = dict[str, tuple[int, ...] | None]


def _camera_crop(op: Op | None, inset: bool) -> str:
    opts = options(op.args) if op else {}
    flip = "hflip," if opts.get("mirror", "on" if inset else "off") == "on" else ""
    z = float(opts.get("zoom", "1"))
    if not op or z == 1:
        return flip
    fx, fy = focus(op)
    return (
        flip + f"crop=trunc(iw/{z}/2)*2:trunc(ih/{z}/2)*2:'max(0,min(iw-ow,trunc(iw*{fx}-ow/2)))':'max(0,min(ih-oh,trunc(ih*{fy}-oh/2)))',"
    )


def inset_box(w: int, h: int, layout: str) -> tuple[int, int, int, int]:
    iw = max(2, round(w * 0.25 / 2) * 2)
    ih = max(2, min(h // 2, round(iw * 9 / 32)) * 2)
    gap = max(0, min(round(h * 20 / 1080), (w - iw) // 2, (h - ih) // 2)) * 2
    corner = layout.partition("-")[2] or "br"
    x = gap if corner.endswith("l") else (w - iw) // 2 * 2 - gap
    y = gap if corner.startswith("t") else (h - ih) // 2 * 2 - gap
    return x, y, iw, ih


def _inset(i: int, w: int, h: int, layout: str, filters: list[str]) -> tuple[int, int, str]:
    x, y, iw, ih = inset_box(w, h, layout)
    r = ih * 0.3
    dx, dy = (f"max(abs({a}+0.5-{n / 2})-{n / 2 - r},0)/{r}" for a, n in (("X", iw), ("Y", ih)))
    # One mask frame, looped. A fourth-power corner is the squircle; the distance in pixels gives a 1 px soft edge.
    mask = f"color=black:s={iw}x{ih}:r=1:d=1,format=gray,geq=lum='255*clip((1-pow(pow({dx},4)+pow({dy},4),0.25))*{r}+0.5,0,1)',loop=-1:1,setpts=N/TB[im{i}]"
    filters.append(mask)
    return iw, ih, f"[p{i}_1][im{i}]alphamerge=shortest=1[ia{i}];[p{i}_0][ia{i}]overlay={x}:{y}:shortest=1,format=yuv420p[v{i}]"


class _CursorFocus:
    """Keep only the most recent recording, scoped to this render."""

    def __init__(self) -> None:
        self.key: tuple[Path, tuple[int, ...] | None] | None = None
        self.points: list[Point] = []

    def focus(self, screen: SourceTrack, start: float, duration: float) -> tuple[float, float]:
        path = Path(screen.path + ".cursor.json")
        stamp = _input_stamp(path)
        key = (path, stamp)
        if key != self.key:
            try:
                self.points = samples(path)
            except Refused as e:
                # A temporary read error must not publish a centered chunk or preview under an unchanged key.
                cause = e.__cause__
                if isinstance(cause, OSError) and (stamp is not None or not isinstance(cause, FileNotFoundError)):
                    raise Refused(f"Cannot read cursor file {path}: {cause}", "Render again") from e
                return 0.5, 0.5
            self.key = key
        first = bisect_left(self.points, (start,))
        last = bisect_left(self.points, (start + duration,), lo=first)
        points = self.points[first:last]
        if not points:
            return 0.5, 0.5
        return median(p[1] for p in points), median(p[2] for p in points)


def keep_sources(t: CompiledTimeline, out: Path) -> None:
    if any(Path(p).resolve() == out.resolve() for s in t.doc.sources.values() for p in (s.path, s.media)):
        raise Refused("Would overwrite source", "ve render --out new.mp4")


def auto_klippt(t: CompiledTimeline, *, available: bool | None = None) -> bool:
    if not needs_klippt(t):
        return False
    if available is None:
        available = klippt.available() is not None
    return available and not klippt_unsupported(t)


def render(
    t: CompiledTimeline,
    out: Path,
    proxy: bool = False,
    codec: str = "h264",
    backend: str = "auto",
    start: float | None = None,
    end: float | None = None,
    video_filter: str = "",
    *,
    project_dir: Path | None = None,
    on_chunks: Callable[[dict[str, int]], None] | None = None,
    decoder_threads: int = 0,
    inputs: Stamps | None = None,
) -> Path:
    """Pass the input_stamps that t was compiled from when files may have changed since. Default: they have not."""
    if backend == "klippt" and (reasons := klippt_unsupported(t)):
        raise BackendUnavailable(", ".join(reasons), FALLBACK)
    if any(f.sev == "hard" for f in t.findings):
        raise HardCheck("Timeline has hard findings", "ve show findings")
    keep_sources(t, out)
    full = start is None and end is None and not video_filter
    start = 0 if start is None else start
    stop = min(t.frames, end if end is not None else t.frames)
    if start < 0 or stop <= start:
        raise Refused("Empty inspection range", "ve show cuts")
    audio_only = out.suffix == ".wav"
    still = out.suffix == ".png"
    partial_proxy = proxy and not full and project_dir is not None and not video_filter
    # The timeline alone decides, so a preview, its stills and the final look the same. FFmpeg keeps finished shots, ve-render keeps none.
    if backend == "klippt" or (backend == "auto" and not partial_proxy and auto_klippt(t)):
        try:
            if video_filter or int(start) != start or int(stop) != stop:
                raise BackendUnavailable("FFmpeg filter or subframe range", FALLBACK)
            scene = compile_scene(
                t, proxy, layout_text=partial(scene_text, layouts={}), audio_only=audio_only, still_frame=int(start) if still else None
            )
            kind = "still" if still else "audio" if audio_only else "video"
            interval = (int(start), int(start) + 1 if still else int(stop)) if still or start or stop != t.frames else None
            out.parent.mkdir(parents=True, exist_ok=True)
            for op, pin_start, pin_end in t.pins:
                if op.name == "zoom" and zoom_follow(op) == "cursor":
                    for shot in t.overlapping_shots(pin_start, pin_end):
                        klippt.link_cursor(t.doc.sources[shot.source])
            klippt.render(
                scene,
                out,
                kind=kind,
                codec=codec,
                profile="proxy" if proxy else "master",
                frame_range=interval,
                audio=dict(normalize=False, even=False),
            )
            return out
        except (BackendUnavailable, Refused):
            if backend == "klippt":
                raise
    shots = tuple(s for s in t.shots if start <= s.start_frame and s.end_frame <= stop) if partial_proxy else ()
    aligned = bool(shots) and shots[0].start_frame == start and shots[-1].end_frame == stop
    if (full or aligned) and not still and not audio_only:
        root = project_dir or next((p.parent for p in out.parents if p.name == ".ve"), out.parent)
        counts = _chunked(t, out, root, proxy, codec, inputs, shots=None if full else shots)
        if on_chunks:
            on_chunks(counts)
    else:
        for encoder in _encoders(codec) if not (still or audio_only) else [""]:
            try:
                _span(t, out, start, stop, proxy, encoder, video_filter, project_dir=project_dir, decoder_threads=decoder_threads)
                break
            except media.ToolStopped:
                raise
            except media.ToolFailed:
                if not encoder.endswith("_nvenc"):
                    raise
    return out


def _encoders(codec: str) -> list[str]:
    cpu = {"h264": "libx264", "hevc": "libx265", "av1": "libsvtav1"}[codec]
    return [codec + "_nvenc", cpu] if Path("/dev/nvidia0").exists() else [cpu]


def _size(t: CompiledTimeline, proxy: bool) -> tuple[int, int]:
    c = t.doc.canvas
    return (max(2, c.width // 4 * 2), max(2, c.height // 4 * 2)) if proxy else (c.width, c.height)


AddInput = Callable[[SourceTrack | Path, float, float], int]
AddVideo = Callable[[SourceTrack, float, float], int]


def _video_span(
    t: CompiledTimeline,
    start: float,
    stop: float,
    w: int,
    h: int,
    rate: str,
    filters: list[str],
    add: AddInput,
    add_video: AddVideo,
    cursor: _CursorFocus,
) -> None:
    parts: list[str] = []
    for i, (shot, a, b, indices) in enumerate(segment_pin_indices(t, start, stop)):
        active = [t.pins[k][0] for k in indices]
        n = round(b - a)
        duration = (b - a) * shot.speed / t.fps
        at = shot.source_at(a, t.fps)
        sources = t.tracks(shot)
        screen = sources[0]
        cam = camera(t, shot)
        framing = next((op for op in reversed(active) if op.name in ("layout", "cam")), None)
        layout = active_layout(t, active)
        inset = cam is not None and layout.startswith("inset") and at < cam.offset_s + cam.duration_s and at + duration > cam.offset_s
        iw, ih, overlay = _inset(i, w, h, layout, filters) if inset else (0, 0, "")
        split = cam is not None and layout == "split"
        main = cam if cam and layout in ("camera", "full") else screen
        zoom = next((op for op in reversed(active) if op.name == "zoom"), None)
        crop = ""
        if zoom and (z := float(zoom.args[1])) > 1:
            fx, fy = cursor.focus(screen, at - screen.offset_s, duration) if zoom_follow(zoom) == "cursor" else focus(zoom)
            crop = (
                f"crop=trunc(iw/{z}/2)*2:trunc(ih/{z}/2)*2:'max(0,min(iw-ow,trunc(iw*{fx}-ow/2)))':'max(0,min(ih-oh,trunc(ih*{fy}-oh/2)))',"
            )
        for j, src in enumerate([screen, cam] if (split or inset) and cam else [main]):
            width, height = (iw, ih) if inset and j else (w, h // 2 if split else h)
            pos = at - src.offset_s
            label = f"p{i}_{j}" if split or inset else f"v{i}"
            if src.width and pos < src.duration_s and pos + duration > 0:
                idx = add_video(src, pos, duration)
                fit = (
                    f"scale={width}:{height}:force_original_aspect_ratio=increase:force_divisible_by=2,crop={width}:{height}"
                    if split or (inset and j)
                    else f"scale={width}:{height}:force_original_aspect_ratio=decrease:force_divisible_by=2,pad={w}:{height}:(ow-iw)/2:(oh-ih)/2"
                )
                seg_crop = _camera_crop(framing, inset) if src is cam and not split else crop if src is screen else ""
                vf = f"[{idx}:v]setpts=(PTS-STARTPTS)/{shot.speed},fps={rate},{seg_crop}{fit},setsar=1,format=yuv420p,tpad=start={max(0, round(-pos * t.fps / shot.speed))}:stop_mode=clone:stop={n}"
            else:
                vf = f"color=black:s={w}x{height}:r={rate}"
            branch = f"{vf},trim=end_frame={n},setpts=PTS-STARTPTS"
            if src is screen:
                for k in indices:
                    op, lo, hi = t.pins[k]
                    if not screen_plate(op):
                        continue
                    path, seek, length, chain = plate_input(t, op, lo, hi, a, b, width, rate)
                    idx = add(path, seek, length)
                    filters.append(f"{branch}[base{i}_{k}]")
                    filters.append(f"[{idx}:v]{chain}[screen{i}_{k}]")
                    branch = f"[base{i}_{k}][screen{i}_{k}]overlay=0:(H-h)/2"
            filters.append(f"{branch}[{label}]")
        if inset:
            filters.append(overlay)
        if split:
            filters.append(f"[p{i}_0][p{i}_1]vstack[v{i}]")
        parts.append(f"[v{i}]")
    filters.append("".join(parts) + f"concat=n={len(parts)}:v=1:a=0,settb=expr=1/({rate}),setpts=N[video]")


RAMP_PACKET = 1024


def _gain_filter(op: Op, a: int, b: int, lo: int, shot: Shot, discard: int = 0) -> str:
    opts = options(op.args)
    gain = gain_db(op)
    whole = op.args[0] == shot.id and not opts.keys() & {"dur", "to"}
    if whole and "ramp" not in opts:
        return f"volume={gain}dB"
    start = (a - lo) / RATE
    end = (b - lo) / RATE
    if "ramp" not in opts:
        return f"volume={gain}dB:enable='gte(t,{start})*lt(t,{end})'"
    ramp = duration(opts["ramp"])
    end = min(end, start + ramp)
    # enable evaluates per packet. Admit the boundary packet, then gate each
    # sample inside aeval so a pin between packet boundaries is still exact.
    db = f"{gain}*cos(PI/2*max(0,t-({start}))/{ramp})"
    gate = "" if whole else f"gte(t,{start})*"
    enable = "" if whole else f"gte(t,{start - RAMP_PACKET / RATE})*"
    factor = f"if({gate}lt(t,{end}),pow(10,({db})/20),1)"
    trim = f"atrim=start_sample={discard}," if discard else ""
    return f"asetnsamples=n={RAMP_PACKET}:p=0,{trim}aeval='val(0)*{factor}|val(1)*{factor}':c=stereo:enable='{enable}lt(t,{end})'"


def _open_pcm(path: Path) -> BufferedReader:
    # A regular recording can become a pipe after is_file(). Keep regular-file symlinks valid.
    return open(path, "rb", opener=lambda name, flags: os.open(name, flags | os.O_NONBLOCK))


def _pcm_stamp(stat: os.stat_result) -> tuple[int, ...]:
    if not S_ISREG(stat.st_mode):
        raise Refused("Audio input changed during verification", "Render again")
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=256)
def _pcm_codec(path: Path, stamp: tuple[int, ...], program: tuple[object, ...]) -> bool:
    """FFmpeg may discover compressed frames even under an ordinary PCM header."""
    # A parent directory can be swapped and restored without touching the file.
    # Give FFprobe a descriptor for the same recording whose header we checked.
    with _open_pcm(path) as wav:
        if _pcm_stamp(os.fstat(wav.fileno())) != stamp:
            raise OSError("Audio input changed before codec detection")
        streams = probe(wav).streams
        if _pcm_stamp(os.fstat(wav.fileno())) != stamp or _pcm_stamp(path.stat()) != stamp:
            raise OSError("Audio input changed during codec detection")
    return len(streams) == 1 and streams[0].codec_type == "audio" and streams[0].codec_name == "pcm_s16le"


def _local_wav(path: Path) -> bool:
    return path.suffix.lower() == ".wav" and not _ffmpeg_url(str(path)) and path.is_file()


def _seekable_pcm(path: Path, end: int, opened: BinaryIO | None = None) -> bool:
    """Accept only a single native PCM format and a complete, final data chunk."""
    if opened is None and not _local_wav(path):
        return False
    try:
        with _open_pcm(path) if opened is None else nullcontext(opened) as wav:
            stat = os.fstat(wav.fileno())
            stamp = _pcm_stamp(stat)
            size = stat.st_size
            # FFmpeg uses the first fmt chunk while Python wave accepts a later override.
            # Recognize the simple writer layout directly and defer everything else to FFmpeg.
            riff, length, kind, fmt_size, codec, channels, rate, byte_rate, align, bits = struct.unpack("<4sI8sIHHIIHH", wav.read(36))
            if (riff, length, kind, fmt_size) != (b"RIFF", size - 8, b"WAVEfmt ", 16):
                return False
            if channels not in (1, 2) or (codec, rate, byte_rate, align, bits) != (1, RATE, RATE * channels * 2, channels * 2, 16):
                return False
            tag, count = struct.unpack("<4sI", wav.read(8))
            if tag == b"LIST" and count >= 4 and wav.read(4) == b"INFO":
                # FFmpeg normally writes encoder metadata between fmt and data.
                wav.seek(count - 4 + count % 2, os.SEEK_CUR)
                tag, count = struct.unpack("<4sI", wav.read(8))
            if tag != b"data" or count % align or count < end * align or wav.tell() + count != size:
                return False
        return _pcm_codec(path.absolute(), stamp, _executable("ffprobe"))
    except media.ToolStopped:
        raise
    except (OSError, struct.error, media.ToolFailed, msgspec.DecodeError, TimeoutExpired):
        return False


_PcmSources = dict[tuple[Path, int], tuple[int, ...]]


class _PcmInputs(ExitStack):
    """Keep the recordings checked for direct seeks open through FFmpeg's last read."""

    def __init__(self, enabled: bool, retry: _PcmSources | None = None) -> None:
        super().__init__()
        self.enabled = enabled
        self.retry = retry
        self.stamps: dict[int, tuple[Path, int, tuple[int, ...]]] = {}

    def pin(self, path: Path, end: int) -> int | tuple[int, ...] | None:
        # The retry has released its descriptors. Return the original identity
        # so the mixer can stage the window once it knows the aligned start.
        if self.retry is not None:
            return self.retry.get((path, end))
        if not self.enabled or not _local_wav(path):
            return None
        try:
            with ExitStack() as pending:
                wav = pending.enter_context(_open_pcm(path))
                fd = wav.fileno()
                stamp = _pcm_stamp(os.fstat(fd))
                if fd < 3 or not _seekable_pcm(path, end, wav):
                    return None
                # Rewind the underlying descriptor even if the buffered reader has read ahead.
                os.lseek(fd, 0, os.SEEK_SET)
                self.enter_context(pending.pop_all())
                self.stamps[fd] = (path, end, stamp)
                return fd
        except OSError:
            return None

    def verify(self) -> None:
        if any(_pcm_stamp(os.fstat(fd)) != stamp for fd, (_, _, stamp) in self.stamps.items()):
            raise media.ToolFailed("Audio input changed during decoding")


def _retry_pcm(path: Path, stamp: tuple[int, ...], start: int, end: int, folder: Path) -> Path:
    """Stage only the requested samples, one verified recording at a time, without inheriting descriptors."""
    with _open_pcm(path) as source:
        if _pcm_stamp(os.fstat(source.fileno())) != stamp:
            raise media.ToolFailed("Audio input changed before retry")
        with wave.open(source, "rb") as wav:
            channels = wav.getnchannels()
            # Keep raw samples explicit: a new WAV header can trigger compressed-stream detection mid-take.
            suffix = "mono16" if channels == 1 else "stereo16"
            # Several tracks may share a window. Reuse its private copy within this encode only.
            key = hashlib.sha256(msgspec.json.encode((stamp, start, end))).hexdigest()
            dest = folder / f"{key}.{suffix}"
            if dest.exists():
                return dest
            wav.setpos(start)
            with dest.open("xb") as target:
                remaining = end - start
                while remaining:
                    media.check_cancelled()
                    count = min(remaining, RATE)
                    block = wav.readframes(count)
                    if len(block) != count * channels * 2:
                        raise media.ToolFailed("Audio input changed during retry")
                    target.write(block)
                    remaining -= count
        if _pcm_stamp(os.fstat(source.fileno())) != stamp:
            raise media.ToolFailed("Audio input changed during retry")
    return dest


def _mix(
    spans: list[PlannedAudio],
    first: int,
    last: int,
    filters: list[str],
    add: AddInput,
    folder: Path,
    cache: Cache | None,
    label: str,
    program: tuple[int, int] | None = None,
    pcm: _PcmInputs | None = None,
) -> None:
    """Mix the samples from first to last. A window of a longer mix passes the whole range as program."""
    filters.append(f"anullsrc=r=48000:cl=stereo,atrim=end_sample={last - first}[silence]")
    labels = ["[silence]"]
    for plan in spans:
        span = plan.span
        shot, src = span.shot, span.src
        window = span.window(first, last)
        if window is None:
            continue
        lo, hi, left, right = window
        # A span with mutes is read from a spliced file, whose packets place timed gains differently. Every window must choose alike.
        a, b = program or (first, last)
        muted_from, muted_to = max(a, lo), min(b, hi)
        # A late preview of a long take otherwise decodes every sample before the requested range.
        # Constant gains need no history. Keep the original clock for fades and preserve packet boundaries for timed effects.
        skip = 0
        pinned = None
        if pcm is not None and left - lo >= RATE and shot.speed == 1 and not any(_timed(e, span) for e in plan.effects):
            pinned = pcm.pin(Path(src.media), right - span.origin)
        if pinned is not None:
            # Leave a partial packet for atrim so fades see the same packet timestamps as a full decode.
            skip = (left - lo) // 4096 * 4096
        length = (hi - lo - skip) * shot.speed / RATE
        # A seek can leave only a few samples. FFmpeg rejects durations written in scientific notation.
        trim = f"atrim=end_sample={hi - lo - skip}" if skip else f"atrim=duration={length}"
        chain = ["aresample=48000", "aformat=channel_layouts=stereo", "asetpts=PTS-STARTPTS", trim]
        tempo = shot.speed
        while tempo < 0.5:
            chain.append("atempo=0.5")
            tempo *= 2
        while tempo > 2:
            chain.append("atempo=2")
            tempo /= 2
        if tempo != 1:
            chain.append(f"atempo={tempo}")
        clock = f"asetpts=(N+{skip})/SR/TB" if skip else "asetpts=N/SR/TB"
        chain.extend([f"apad=whole_len={hi - lo - skip}", f"atrim=end_sample={hi - lo - skip}", clock])
        mutes = [e for e in plan.effects if e.op.name == "mute" and e.start - e.soft < muted_to and e.end + e.soft > muted_from]
        if mutes:
            # Trim after decoding and tempo adjustment. Room selection needs complete
            # holds including soft edges, even when only part of one is audible.
            # Keep the prefix. Repacking the splice shifts packet timestamps,
            # which can move the final fade by a sample even without timed gains.
            finish = min(hi, max(right, max(e.end + e.soft for e in mutes)))
            if finish < hi:
                chain.append(f"atrim=end_sample={finish - lo}")
            # For several holds the codec probe costs less than decoding each room patch separately.
            with _PcmInputs(pcm is not None and pcm.enabled and shot.speed == 1 and len(mutes) >= 4) as recording:
                native = recording.pin(Path(src.media), hi - span.origin)
                assert not isinstance(native, tuple)  # This short-lived pin never retries.
                path = splice(span, lo, finish, chain, mutes, folder, cache, native_fd=native)
                recording.verify()
            idx = add(path, 0, (finish - lo) / RATE)
            chain = ["aformat=channel_layouts=stereo", "asetpts=N/SR/TB"]
        elif isinstance(pinned, tuple):
            path = _retry_pcm(Path(src.media), pinned, lo + skip - span.origin, right - span.origin, folder)
            idx = add(path, 0, length)
        else:
            idx = add(Path(f"/dev/fd/{pinned}") if pinned is not None else src, (lo + skip - span.origin) * shot.speed / RATE, length)
        for effect in plan.effects:
            op, a, b = effect.op, effect.start, effect.end
            if op.name == "audio-fx":
                # Once the first ramp fixes packet boundaries, drop whole packets
                # before the preview. Keep PTS for later gains and fades.
                discard = (left - lo - skip) // RAMP_PACKET * RAMP_PACKET if "ramp" in options(op.args) else 0
                chain.append(_gain_filter(op, a, b, lo, shot, discard))
                skip += discard
        for kind, size, offset, blend in (
            ("in", span.fade_in, 0, span.incoming),
            ("out", span.fade_out, hi - lo - span.fade_out, span.outgoing),
        ):
            if size:
                chain.append(f"afade=t={kind}:ss={offset}:ns={size}" + (":curve=qsin" if blend else ""))
        chain.extend(
            [f"atrim=start_sample={left - lo - skip}:end_sample={right - lo - skip}", "asetpts=N/SR/TB", f"adelay={left - first}S:all=1"]
        )
        filters.append(f"[{idx}:a]" + ",".join(chain) + f"[m{idx}]")
        labels.append(f"[m{idx}]")
    filters.append("".join(labels) + f"amix=inputs={len(labels)}:duration=first:normalize=0[{label}]")


MIX_SPANS = 16
MIX_TIMEOUT = 7200
MIX_GRACE = 60
STREAM = Path("pipe:0")


def _doubles(spans: list[PlannedAudio]) -> bool:
    """Whether FFmpeg may mix in 64-bit floats: a ramp's aeval or a 64-bit source can switch the whole graph, depending on its other spans."""
    if any("ramp" in options(e.op.args) for p in spans for e in p.effects):
        return True
    streams = (s for path in {p.span.src.media for p in spans} for s in probe(Path(path)).streams)
    return any(s.sample_fmt.startswith(("dbl", "s64")) for s in streams)


def _timed(effect: AppliedEffect, span: AudioSpan) -> bool:
    return effect.op.name == "mute" or "enable=" in _gain_filter(effect.op, effect.start, effect.end, span.envelope[0], span.shot)


def _edges(spans: list[PlannedAudio], first: int, last: int) -> list[int]:
    """Cut a long program into windows of about MIX_SPANS spans. A span that crosses an edge is rendered in both windows.

    One graph grows as spans x duration, because amix visits every input for every sample. Each input also costs a file and threads.
    Timed gains switch per packet and mutes change the packets, so an edge never falls inside a span with either.
    Each such span is mixed whole in one window, exactly as in one graph.
    """
    visible = [p for p in spans if p.span.window(first, last)]
    if len(visible) <= MIX_SPANS or _doubles(visible):
        return [first, last]
    held = [p.span.envelope for p in visible if any(_timed(e, p.span) for e in p.effects)]
    edges, count = [first], 0
    for plan in visible:
        count += 1
        edge = plan.span.envelope[0]
        if count > MIX_SPANS and edges[-1] < edge < last and not any(lo < edge < hi for lo, hi in held):
            edges.append(edge)
            count = 1
    return [*edges, last]


class _Windows:
    """FFmpeg runs that mix a bus window by window, in span order, so every sample is the same 32-bit float sum as in one graph."""

    def __init__(self, spans: list[PlannedAudio], edges: list[int], folder: Path, cache: Cache | None, label: str) -> None:
        self.jobs: list[list[str | Path]] = []
        for i, (first, last) in enumerate(pairwise(edges)):
            inputs: list[str | Path] = []
            graph: list[str] = []

            def add(src: SourceTrack | Path, at: float, length: float, inputs: list[str | Path] = inputs) -> int:
                idx = inputs.count("-i")
                _input(inputs, src, at, length)
                return idx

            _mix(spans, first, last, graph, add, folder, cache, label, (edges[0], edges[-1]))
            script = folder / f"{label}{i}.filters"
            script.write_text(";\n".join(graph))
            self.jobs.append(
                [*FF, "-filter_complex_threads", "2", *inputs, "-/filter_complex", script, "-map", f"[{label}]", *PCM, "pipe:1"]
            )

    def write(self, out: int) -> None:
        """Write the windows one after another to a file descriptor. The whole mix shares one time limit, as one graph did."""
        deadline = time.monotonic() + MIX_TIMEOUT
        for job in self.jobs:
            media.run(job, stdout=out, timeout=max(0.001, deadline - time.monotonic()), nice=True)


@contextmanager
def _streamed(windows: _Windows | None) -> Generator[int | None]:
    """Mix the windows into a pipe that the FFmpeg run inside reads, so the bus never lands on disk."""
    if windows is None:
        yield None
        return
    read, write = os.pipe()
    failed: list[BaseException] = []
    owner = media.Owner()
    done = threading.Event()

    def feed() -> None:
        try:
            with owner.owns():
                windows.write(write)
        except BaseException as error:
            failed.append(error)
        finally:
            os.close(write)
            done.set()

    thread = threading.Thread(target=feed, name="audio-windows", daemon=True)
    try:
        thread.start()
    except BaseException:
        os.close(read)
        os.close(write)
        raise
    try:
        yield read
    except BaseException:
        owner.cancel()
        raise
    finally:
        # Closing our end stops a window that is still writing. One that hangs instead has no reader left to wait for,
        # and an interrupt while we wait must not leave it running.
        try:
            os.close(read)
            done.wait(MIX_GRACE)
        finally:
            # Not is_alive(): Python can report a running thread as stopped once its join is interrupted.
            if not done.is_set():
                owner.cancel()
            thread.join()
    if failed:
        # The reader saw the stream end early and padded it with silence. Never keep that output.
        raise failed[0]


def _bus(
    spans: list[PlannedAudio],
    first: int,
    last: int,
    filters: list[str],
    add: AddInput,
    folder: Path,
    cache: Cache | None,
    label: str,
    pcm: _PcmInputs,
) -> _Windows | None:
    """Mix in the graph, or return the windows that stream a long mix into it."""
    edges = _edges(spans, first, last)
    if len(edges) == 2:
        _mix(spans, first, last, filters, add, folder, cache, label, pcm=pcm)
        return None
    idx = add(STREAM, 0, (last - first) / RATE)
    # Keep amix's planar float. FFmpeg would otherwise pick doubles for the filters downstream and round differently.
    filters.append(f"[{idx}:a]aformat=sample_fmts=fltp[{label}]")
    return _Windows(spans, edges, folder, cache, label)


def _input(args: list[str | Path], src: SourceTrack | Path, at: float, length: float) -> None:
    if src == STREAM:
        args.extend([*PCM, "-i", STREAM])
        return
    if isinstance(src, Path) and src.suffix == ".pcm":
        args.extend(PCM)
    elif isinstance(src, Path) and src.suffix in (".mono16", ".stereo16"):
        args.extend(["-f", "s16le", "-ar", str(RATE), "-ac", "1" if src.suffix == ".mono16" else "2"])
    args.extend(["-ss", str(max(0, at)), "-t", str(length + 0.2), "-i", src if isinstance(src, Path) else src.media])


def _audio_master(
    t: CompiledTimeline, start: float, stop: float, filters: list[str], add: AddInput, folder: Path, cache: Cache | None, pcm: _PcmInputs
) -> tuple[int, _Windows | None, str | None]:
    c = t.doc.canvas

    def sample(f: float) -> int:
        return sample_at(f, c.fps_num, c.fps_den)

    first, last = sample(start), sample(stop)
    samples = last - first
    spans = list(planned_audio(t))
    effects = [(op, sample(a), sample(b)) for op, a, b in t.pins if op.name == "duck"]
    max_release = max((duration(options(op.args).get("release", "350ms")) for op, _, _ in effects), default=0.0)
    preroll = round(min(first / RATE, max(1.0, 3 * max_release)) * RATE)
    system = [s for s in spans if s.span.src.role == "system"]
    voices = [s for s in spans if s.span.src.role != "system"]
    begin = (first - preroll) // HOP * HOP
    finish = min(sample(t.frames), ((last + HOP - 1) // HOP) * HOP)
    has_music = any(op.name == "music" and lo < stop and hi > start for op, lo, hi in t.pins)
    sys_ducks: list[Effect] = []
    music_ducks: list[Effect] = []
    for effect in effects:
        op, lo, hi = effect
        if lo >= finish or hi <= begin:
            continue
        duck_system, duck_music = duck_buses(op, bool(system), has_music)
        if duck_system:
            sys_ducks.append(effect)
        if duck_music:
            music_ducks.append(effect)
    if not voices or not any(a < last and b > first - preroll for _, a, b in sys_ducks + music_ducks):
        return samples, _bus(spans, first, last, filters, add, folder, cache, "audio", pcm), None

    # The duck reads the whole voice, so it is written to a file, as one graph did.
    voice = folder / "voice.pcm"
    with voice.open("wb") as stream:
        _Windows(voices, _edges(voices, begin, finish), folder, cache, "voice").write(stream.fileno())
    trim = f"atrim=start_sample={first - begin}:end_sample={last - begin},asetpts=N/SR/TB"

    def control(ducks: list[Effect], label: str, *, music: bool = False) -> None:
        gain = duck_gain(voice, folder, begin, finish, ducks, music=music).rename(folder / f"{label}.wav")
        gi = add(gain, 0, (finish - begin) / RATE)
        filters.append(f"[{gi}:a]aresample=48000,pan=stereo|c0=c0|c1=c0,aformat=channel_layouts=stereo,{trim}[{label}]")

    if sys_ducks:
        windows = _bus(system, first, last, filters, add, folder, cache, "system", pcm)
        vi = add(voice, 0, (finish - begin) / RATE)
        filters.append(f"[{vi}:a]{trim}[voice]")
        control(sys_ducks, "duckgain")
        filters.extend(
            [
                "[system][duckgain]amultiply[sys_ducked]",
                "[voice][sys_ducked]amix=inputs=2:duration=first:normalize=0[audio]",
            ]
        )
    else:
        windows = _bus(spans, first, last, filters, add, folder, cache, "audio", pcm)
    if music_ducks:
        control(music_ducks, "music_dg", music=True)
    return samples, windows, "[music_dg]" if music_ducks else None


def _transitions(t: CompiledTimeline, start: float, stop: float, w: int, h: int, rate: str) -> str:
    chain: list[str] = []
    for op, lo, hi in t.pins:
        if op.name != "transition" or lo >= stop or hi <= start:
            continue
        _, mid, _ = transition_bounds(t, op)
        color = transition_color(op)
        for kind, a, b in (("out", lo, mid), ("in", mid, hi)):
            if max(start, a) >= min(stop, b):
                continue
            enable = f"enable='between(n,{a - start},{b - 1 - start})'"
            if color == "black":
                # Offset by one tick to avoid FFmpeg's automatic origin at st=0.
                chain.append(f"setpts=N+{round(start) + 1},fade=t={kind}:st={(a + 1) / t.fps:.9f}:d={(b - a) / t.fps:.9f}:{enable}")
                continue
            # Non-black fade negotiates RGB even on disabled frames. Blend in
            # YUV instead. blend's N is one-based, enable's n is zero-based.
            i = len(chain)
            weight = f"N-1+{round(start)}-{a}" if kind == "out" else f"{b}-N+1-{round(start)}"
            chain.append(
                f"setpts=N[shot{i}];color=c={color}:s={w}x{h}:r={rate},format=yuv420p[tint{i}];"
                f"[shot{i}][tint{i}]blend=all_expr='round(A+(B-A)*({weight})/{b - a})':shortest=1:{enable}"
            )
    return ",".join(chain) + "," if chain else ""


class _PcmLimit(media.ToolFailed):
    """The extra descriptors held for direct seeks may have exhausted the file limit."""

    def __init__(self, message: str, sources: _PcmSources) -> None:
        super().__init__(message)
        self.sources = sources


class _DecodeFailed(media.ToolFailed):
    """A run that decoded on the GPU failed. The same run may still succeed on the CPU."""


def _span(
    t: CompiledTimeline,
    out: Path,
    start: float,
    stop: float,
    proxy: bool,
    encoder: str,
    video_filter: str = "",
    *,
    chunk: bool = False,
    project_dir: Path | None = None,
    render_cache: Cache | None = None,
    decoder_threads: int = 0,
    cursor: _CursorFocus | None = None,
) -> None:
    if chunk and encoder.endswith("_nvenc"):
        try:
            _encode(t, out, start, stop, proxy, encoder, video_filter, chunk=True, project_dir=project_dir, nvdec=True, cursor=cursor)
            return
        except _DecodeFailed:
            # A GPU decode that fails, or yields a wrong frame grid, is done again on the CPU as before.
            pass
    encode = partial(
        _encode,
        t,
        out,
        start,
        stop,
        proxy,
        encoder,
        video_filter,
        chunk=chunk,
        project_dir=project_dir,
        render_cache=render_cache,
        decoder_threads=decoder_threads,
        cursor=cursor,
    )
    try:
        encode()
    except _PcmLimit as limit:
        encode(pcm_retry=limit.sources)


def _encode(
    t: CompiledTimeline,
    out: Path,
    start: float,
    stop: float,
    proxy: bool,
    encoder: str,
    video_filter: str = "",
    *,
    chunk: bool = False,
    project_dir: Path | None = None,
    render_cache: Cache | None = None,
    decoder_threads: int = 0,
    nvdec: bool = False,
    cursor: _CursorFocus | None = None,
    pcm_retry: _PcmSources | None = None,
) -> None:
    audio_only = out.suffix == ".wav"
    still = out.suffix == ".png"
    c = t.doc.canvas
    w, h = _size(t, proxy)
    rate = f"{c.fps_num}/{c.fps_den}"
    args: list[str | Path] = ["ffmpeg", "-v", "error", "-filter_complex_threads", "2"]
    filters: list[str] = []
    count = 0

    def add(src: SourceTrack | Path, at: float, duration: float) -> int:
        nonlocal count
        _input(args, src, at, duration)
        count += 1
        return count - 1

    def add_video(src: SourceTrack, at: float, duration: float) -> int:
        """Add a picture input, decoded on the GPU when its format allows.

        NVDEC hands over NV12 or P010, which the filters read like the CPU's planar formats. No format filter forces them back:
        a stream whose format changes partway would then be converted at its head, unlike on the CPU.
        """
        if nvdec and gpu_format(src.media):
            args.extend(["-hwaccel", "cuda"])
        return add(src, at, duration)

    v, audio = not audio_only, not still and not chunk
    if v:
        _video_span(t, start, stop, w, h, rate, filters, add, add_video, cursor or _CursorFocus())
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{uuid4()}{out.suffix}")
    graph = tmp.with_suffix(".filters")
    root = project_dir or next((p.parent for p in out.parents if p.name == ".ve"), None)
    with TemporaryDirectory(dir=out.parent) as folder, _PcmInputs(pcm_retry is None, pcm_retry) as pcm:
        cache = render_cache
        if cache is None and root and audio and any(o.name == "mute" for o, _, _ in t.pins):
            with suppress(RedirectedCache):
                cache = Cache(root)
        try:
            samples, windows, duck_music = (
                _audio_master(t, start, stop, filters, add, Path(folder), cache, pcm) if audio else (0, None, None)
            )
            if v:
                label, count = picture(t, start, stop, args, filters, count, Path(folder), w, h)
                filters.append(
                    f"{label}settb=expr=1/({rate}),{_transitions(t, start, stop, w, h, rate)}setpts=N"
                    + ("," + video_filter if video_filter else "")
                    + "[out]"
                )
            mix = soundtrack(t, start, stop, args, filters, count, duck_music) if audio else ""
            args += ["-/filter_complex", graph]
            if v:
                args += ["-map", "[out]"]
            if audio:
                filters.append(f"{mix}alimiter=limit=0.95:level=0:latency=1,apad=whole_len={samples},atrim=end_sample={samples}[master]")
                args += ["-map", "[master]"]
                if audio_only:
                    args += ["-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le"]
            graph.write_text(";\n".join(filters))
            if still:
                args += ["-frames:v", "1"]
            elif not audio_only:
                hw = encoder.endswith("_nvenc")
                preset = "p2" if hw else "10" if encoder == "libsvtav1" else "veryfast"
                args += [
                    "-r",
                    rate,
                    "-pix_fmt",
                    "yuv420p",
                    "-c:v",
                    encoder,
                    "-preset",
                    preset,
                    "-cq" if hw else "-crf",
                    "23" if proxy else "17",
                ]
                if chunk:
                    args += ["-an", "-bf", "0", "-flags", "+cgop", "-video_track_timescale", str(c.fps_num)]
                    if encoder == "libx265":
                        args += ["-x265-params", "open-gop=0"]
                else:
                    args += ["-c:a", "aac", "-movflags", "+faststart"]
            if decoder_threads:
                args = [x for arg in args for x in (("-threads", str(decoder_threads), arg) if arg == "-i" else (arg,))]
            # Each segment can open a fresh pair of decoders. Check the same command that the lease will count.
            if "-hwaccel" in args:
                need = media.gpu_need([str(a) for a in (*args, tmp)])
                if need and not gpu.room(need.vram_mb, check_cancelled=media.check_cancelled):
                    raise _DecodeFailed("Insufficient GPU memory for all decoder inputs")
            try:
                with _streamed(windows) as stdin:
                    done = media.run([*args, tmp], stdin=stdin, timeout=7200, nice=True, pass_fds=tuple(pcm.stamps))
                    pcm.verify()
                # FFmpeg reported a damaged or broken stream. NVDEC conceals damage differently from the CPU decoder.
                if "-hwaccel" in args and done.stderr.strip():
                    raise media.ToolFailed(done.stderr.decode(errors="replace")[-1200:])
                if chunk:
                    video, timing = video_grid(tmp)
                    if timing != (stop - start, False) or Fraction(video.r_frame_rate) != Fraction(c.fps_num, c.fps_den):
                        raise media.ToolFailed("Invalid chunk frame grid")
            except media.ToolStopped:
                raise
            except media.ToolFailed as e:
                if "-hwaccel" in args:
                    raise _DecodeFailed(str(e)) from e
                raise
            tmp.replace(out)
        except media.ToolStopped:
            raise
        except (OSError, media.ToolFailed) as exc:
            exhausted = exc.errno in (EMFILE, ENFILE) if isinstance(exc, OSError) else "Too many open files" in str(exc)
            if pcm.stamps and exhausted:
                pcm.verify()
                sources: _PcmSources = {}
                for path, end, stamp in pcm.stamps.values():
                    if sources.setdefault((path, end), stamp) != stamp:
                        raise media.ToolFailed("Audio input changed before retry") from exc
                raise _PcmLimit(str(exc), sources) from exc
            raise
        finally:
            if cache is not None and cache is not render_cache:
                cache.db.close()
            graph.unlink(missing_ok=True)
            tmp.unlink(missing_ok=True)


CHUNK_VERSION = 6
# NVENC chunks from before a version could hold GPU-decoded pictures that differ from the CPU's: converted at the wrong place
# (1), or concealing damage FFmpeg reported (2). CPU chunk keys stay as they were.
NVENC_VERSION = 2


def _links(path: Path) -> list[os.stat_result]:
    """Every link on the way to the file, parent folders included. One can be pointed elsewhere during a render and back."""
    found: list[os.stat_result] = []
    at, *rest = (Path.cwd() / path).parts
    here, todo = Path(at), rest[::-1]
    while todo:
        # A part of ".." after a link leaves the folder the link points at, so follow the parts one at a time.
        step = here / todo.pop()
        stat = step.lstat()
        if not S_ISLNK(stat.st_mode):
            here = step.resolve() if step.name == ".." else step
            continue
        found.append(stat)
        if len(found) > 40:
            raise OSError(ELOOP, "Too many links", str(path))
        target = step.readlink()
        if target.is_absolute():
            here = Path(target.anchor)
        todo += [p for p in reversed(target.parts) if p != target.anchor]
    return found


def input_stamps(t: CompiledTimeline) -> Stamps:
    """Stamp every file a render reads. Unlike the modification time, the change time cannot be set back after a swap."""
    return _stamp_paths(_input_paths(t))


def _input_paths(t: CompiledTimeline) -> set[Path]:
    doc = t.doc
    paths = {play_cache.opened_media(doc.assets[name].path if name in doc.assets else name) for name in play_cache.asset_refs(doc)}
    paths.update(play_cache.opened_media(s.media) for s in doc.sources.values())
    if any(options(op.args).get("depth") == "behind" for op, _, _ in t.pins):
        paths.update(play_cache.opened_media(a.path) for a in doc.assets.values() if a.kind == "alpha")
    if any(op.name == "zoom" and zoom_follow(op) == "cursor" for op, _, _ in t.pins):
        # ve reads these itself, under the name as written.
        paths.update(Path(s.path + ".cursor.json") for s in doc.sources.values())
    return paths


def _stamp_paths(paths: set[Path]) -> Stamps:
    return {str(path): _input_stamp(path) for path in paths}


def _input_stamp(path: Path) -> tuple[int, ...] | None:
    try:
        stats = [path.stat(), *_links(path)]
        return tuple(x for s in stats for x in (s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns))
    except OSError:
        return None


def _identity(src: SourceTrack) -> tuple[object, ...]:
    return src.sha256, _saved_file(src.media), src.offset_s, src.duration_s, src.width, src.height


def _saved_file(name: str) -> tuple[object, ...]:
    """The opened file's part of a saved key: its resolved path and stamp, without st_dev, which a reboot can renumber.

    A recorded digest cannot stand in for the path. Normalized proxies inherit the original's digest.
    """
    return media.saved_identity(play_cache.opened_media(name))


PIECE_S = 30


def _even_ticks(path: Path, rate: Fraction) -> int:
    """Ticks per second when the MP4 index puts every frame exactly on the rate's grid, else 0."""
    try:
        with path.open("rb") as f:
            pts, scale = frame_times(f)
        # Input seeks use the container clock. A later video start shifts every independent seek.
        info = probe(path)
        video = next((s for s in info.streams if s.codec_type == "video"), None)
        if not video or not video.start_time or video.start_time != info.format.get("start_time"):
            return 0
    except media.ToolStopped:
        raise
    except (OSError, struct.error, LookupError, ValueError, ArithmeticError, media.ToolFailed):
        return 0
    step = scale / rate
    return scale if step.denominator == 1 and len(pts) > 1 and bool((np.diff(pts) == step.numerator).all()) else 0


def _grid_rule() -> str:
    """Name the code and FFprobe that judged a frame grid, so an answer is measured again when the rule may have changed."""
    program = _executable("ffprobe")
    return hashlib.sha256(msgspec.json.encode((CODE, program, _ffprobe(program)))).hexdigest()


def _executable(name: str) -> tuple[object, ...]:
    """The program a command name runs now. A replaced or relinked binary gives a new identity."""
    found = shutil.which(name)
    if not found:
        return (name,)
    path = Path(found).resolve()
    s = path.stat()
    # Saved keys use this, and a reboot can renumber st_dev.
    return str(path), s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


@lru_cache(maxsize=4)
def _ffprobe(identity: tuple[object, ...]) -> bytes:
    """FFprobe's version text, asked again whenever its executable changes."""
    # Not under nice: nice reports a missing or unrunnable program as a stop, which would cancel the render.
    return media.run(["ffprobe", "-version"]).stdout


def _piece_unit(t: CompiledTimeline, shot: Shot, cache: Cache | None = None) -> int:
    """Step in program frames, counted from a segment's start, at which a piece may start, or 0 to keep the shot whole.

    Each segment of a shot seeks on its own, and FFmpeg's fps filter picks frames relative to the first one it gets.
    A piece that starts inside a segment picks the same frames only when the shift is a whole number of source
    frames, and of time base ticks before and after the speed change, so every rounding repeats exactly.
    """
    speed = Fraction(shot.speed)
    canvas = Fraction(t.doc.canvas.fps_num, t.doc.canvas.fps_den)
    if speed.denominator > 64:
        return 0
    unit = 1
    for src in (t.doc.sources[shot.source], camera(t, shot)):
        if not src or not src.width:
            continue
        # Black padding and the inset depend on where a segment starts relative to the source.
        if not src.offset_s <= shot.start_s or src.offset_s + src.duration_s < shot.end_s or not src.fps_num:
            return 0
        rate = Fraction(src.fps_num, src.fps_den)
        path = play_cache.opened_media(src.media)
        measure = partial(_even_ticks, path, rate)
        if cache:
            try:
                rule = _grid_rule()
            except media.ToolStopped:
                raise
            except (OSError, media.ToolFailed):
                # Without FFprobe's identity an answer cannot be filed safely. The next render asks again.
                return 0
            ticks = cache.frame_grid(path, f"{rate} {rule}", measure)
        else:
            ticks = measure()
        if not ticks:
            return 0
        for step in (speed * rate / canvas, ticks / canvas):
            unit = math.lcm(unit, step.denominator)
    return unit


_Pins = tuple[tuple[Op, int, int], ...]


def _picture_pins(pins: _Pins, spans: Iterable[tuple[int, int]]) -> Iterator[_Pins]:
    return overlapping_pins(tuple(pin for pin in pins if pin[0].name in PICTURE_OPS), spans)


def _pieces(t: CompiledTimeline, shot: Shot, cache: Cache | None = None, *, pins: _Pins | None = None) -> list[tuple[int, int]]:
    """Split a long shot near fixed source times, so an edit or trim re-encodes only the pieces it touches.

    Each piece must hold the same frames as that part of the whole shot. Shots where that cannot be shown stay whole.
    """
    whole = [(shot.start_frame, shot.end_frame)]
    if (shot.end_frame - shot.start_frame) * shot.speed <= PIECE_S * t.fps:
        return whole
    if pins is None:
        pins = t.pins
    for op, lo, hi in pins:
        # The focus is the median over a segment, so it would change with where the piece ends.
        if lo < shot.end_frame and hi > shot.start_frame and op.name == "zoom" and zoom_follow(op) == "cursor":
            return whole
    unit = _piece_unit(t, shot, cache)
    if not unit:
        return whole
    starts: list[int] = []
    if unit > 1:
        local = replace(t, shots=(shot,), pins=pins)
        starts = [int(left) for _, left, _, _ in segments(local, shot.start_frame, shot.end_frame)]
    edges = [shot.start_frame]
    # Anchor on source time, so trimming either end or splitting the shot keeps the pieces between.
    k = int(shot.start_s // PIECE_S) + 1
    while True:
        edge = shot.start_frame + math.ceil((k * PIECE_S - shot.start_s) * t.fps / shot.speed - 1e-9)
        if unit > 1:
            i = bisect_right(starts, edge)
            left = starts[i - 1]
            edge = min(left + math.ceil((edge - left) / unit) * unit, starts[i] if i < len(starts) else shot.end_frame)
        if edge >= shot.end_frame:
            break
        if edge > edges[-1]:
            edges.append(edge)
        k += 1
    return list(pairwise([*edges, shot.end_frame]))


def _chunk_key(
    t: CompiledTimeline,
    shot: Shot,
    proxy: bool,
    codec: str,
    encoder: str,
    piece: tuple[int, int] | None = None,
    *,
    pins: _Pins | None = None,
) -> str:
    c = t.doc.canvas
    start, end = piece or (shot.start_frame, shot.end_frame)
    screen = t.doc.sources[shot.source]
    ops: list[object] = []
    layout = t.doc.over.get("layout")
    layouts = {str(layout)}
    cursor = None
    for op, lo, hi in t.pins if pins is None else pins:
        if hi <= start or lo >= end or op.name not in PICTURE_OPS:
            continue
        stamps: list[object] = []
        opts = options(op.args)
        if op.name in ("layout", "cam"):
            layouts.add(op.args[1])
        if op.name == "zoom" and zoom_follow(op) == "cursor":
            cursor = _input_stamp(Path(screen.path + ".cursor.json"))
        if op.name in ("text", "hook"):
            stamps.append(caption_stamp(t.doc.tracks.texts, op))
        if op.name == "transition":
            stamps.append(transition_bounds(t, op)[1] - start)
        if op.name == "place":
            name = op.args[1]
            raw = t.doc.assets[name].path if name in t.doc.assets else name
            if media.literal_protocol_path(raw):
                stamps.append("literal")  # Older chunks could contain the URL target instead.
            stamps.append(_saved_file(raw))
        if opts.get("depth") == "behind":
            matte, origin = matte_for(t, opts.get("matte", ""), lo, hi)
            stamps.append((_saved_file(matte), origin - start))
        args = tuple(a for a in op.args[1:] if not a.startswith(("to=", "dur=")))
        ops.append((op.name, args, lo - start, hi - start, stamps))
    camera = None
    if any(x in ("split", "camera", "full") or x.startswith("inset") for x in layouts):
        camera = next((_identity(s) for s in t.tracks(shot) if s.role == "camera" and s.width and s.height), None)
    payload = (
        CHUNK_VERSION,
        proxy,
        codec,
        encoder,
        *_size(t, proxy),
        c.fps_num,
        c.fps_den,
        "yuv420p",
        _identity(screen),
        # A whole shot keeps the key it had before shots were split.
        shot.start_s if start == shot.start_frame else shot.source_at(start, t.fps),
        shot.end_s if end == shot.end_frame else shot.source_at(end, t.fps),
        shot.speed,
        end - start,
        camera,
        cursor,
        ops,
        layout,
        t.doc.over.get("captions"),
        *((NVENC_VERSION,) if encoder.endswith("_nvenc") else ()),
    )
    return hashlib.sha256(msgspec.json.encode(payload, order="sorted")).hexdigest()


AUDIO_VERSION = 1
AAC_RATE = ["-b:a", "192k"]
# Each costs about 1.4 MB per minute of program. A few cover undo and A/B listening.
SOUNDTRACKS = 4


MPEG_AUDIO = (
    b"\xff\xfb",
    b"\xff\xfa",
    b"\xff\xf3",
    b"\xff\xf2",
    b"\xff\xe3",
    b"\xff\xe2",
    b"\xff\xf1",
    b"\xff\xf0",
    b"\xff\xf9",
    b"\xff\xf8",
)


def _self_contained(stream: BinaryIO) -> bool:
    """Recognise media that holds its own samples. A playlist can have any extension and point at files we never see."""
    head = stream.read(12)
    if head[:1] == b"G":
        # MPEG-TS: a sync byte every 188 bytes.
        return all(stream.seek(n * 188) == n * 188 and stream.read(1) == b"G" for n in (1, 2))
    if head[:3] == b"ID3":
        # FFmpeg skips the tag and probes what follows, which could itself be a playlist.
        size = sum(byte << shift for byte, shift in zip(head[6:10], (21, 14, 7, 0), strict=False))
        stream.seek(10 + size + (10 if head[5:6] and head[5] & 0x10 else 0))
        return stream.read(2) in MPEG_AUDIO
    return (
        head[:2] in MPEG_AUDIO
        or head[:4] in (b"OggS", b"fLaC", b"\x1aE\xdf\xa3")
        or (head[:4] in (b"RIFF", b"RF64", b"BW64") and head[8:] in (b"WAVE", b"AVI "))
        or (head[:4] == b"FORM" and head[8:] in (b"AIFF", b"AIFC"))
        # MOV can name external files, but FFmpeg ignores them unless enable_drefs is set.
        or head[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip")
    )


def _ffmpeg_url(path: str) -> bool:
    # FFmpeg opens mic.wav for file:mic.wav, not a local file literally named file:mic.wav.
    return ":" in path.partition("/")[0]


def _file_state(path: str) -> tuple[int, ...] | None:
    if _ffmpeg_url(path) or not Path(path).is_file():
        return None
    links = [x for s in _links(Path(path)) for x in (s.st_ino, s.st_ctime_ns)]
    with Path(path).open("rb") as stream:
        stat = os.fstat(stream.fileno())
        # ctime also catches a same-size replacement that kept the old mtime.
        return (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino, *links) if _self_contained(stream) else None


def _code_state() -> list[tuple[str, int, int]]:
    """Size and mtime of every module file. Any code change makes a new key, so no version needs bumping by hand."""
    package = Path(__file__).parents[1]
    return [(str(f.relative_to(package)), (s := f.stat()).st_size, s.st_mtime_ns) for f in sorted(package.rglob("*.py"))]


# Taken at import, so a long-running ve play never files sound from its old code under a newer program's key.
CODE = _code_state()
PICTURE_OPS = frozenset({"transition", "place", "layout", "zoom", "cam", "text", "hook"})


def _absolute(path: str) -> str:
    # ve play stores absolute source paths and the CLI may keep relative ones. Both run in the project folder.
    # A name that FFmpeg reads as a URL stays as it is, and _file_state refuses it.
    return path if _ffmpeg_url(path) else str(Path.cwd() / path)


def _located(plan: PlannedAudio) -> PlannedAudio:
    src = plan.span.src
    paths = {f: _absolute(v) for f in src.__struct_fields__ if f.endswith("path") and isinstance(v := getattr(src, f), str)}
    return replace(plan, span=replace(plan.span, src=replace(src, **paths)))


def _audio_key(t: CompiledTimeline, start: int, stop: int, tools: bytes) -> str | None:
    """Hash what the mixer reads. Whole structs, and every op not known to be picture-only, so anything added later is covered."""
    plans = [_located(p) for p in planned_audio(t)]
    pins = [pin for pin in t.pins if pin[0].name not in PICTURE_OPS]
    names = [op.args[1] for op, _, _ in pins if op.name in ("music", "sfx")]
    paths = {n: _absolute(t.doc.assets[n].path if n in t.doc.assets else n) for n in names}
    try:
        files = {path: _file_state(path) for path in {*paths.values(), *(p.span.src.media for p in plans)}}
    except OSError:
        return None
    if None in files.values():
        return None  # Missing, or may read other files: mix every time and let FFmpeg report problems.
    # Width and height only size pictures.
    canvas = replace(t.doc.canvas, width=0, height=0)
    payload = (AUDIO_VERSION, CODE, tools, RATE, AAC_RATE, canvas, start, stop, t.frames, plans, pins, paths, files)
    return hashlib.sha256(msgspec.json.encode(payload, order="sorted")).hexdigest()


def _tools() -> bytes:
    """FFmpeg's build and numpy's version: an FFmpeg update changes the AAC bytes even when the mix is the same."""
    return media.run(["ffmpeg", "-version"], nice=True).stdout + version("numpy").encode()


def _soundtrack(
    t: CompiledTimeline, start: int, stop: int, proxy: bool, root: Path, cache: Cache, folder: Path, tools: bytes | None = None
) -> Path:
    """Return an AAC track inside folder, where gc cannot remove it."""
    tools = tools or _tools()
    # Only reuse project soundtracks when the caller supplied the matching project cache.
    key = _audio_key(t, start, stop, tools) if cache.is_project_cache(root) else None
    path = cache.soundtrack(key or "")
    # Cache reads and publication are optional. A failed link or a changed entry must still allow a fresh mix.
    with suppress(OSError, sqlite3.Error):
        if key and cache.reusable(key, path):
            cached = folder / "cached.m4a"
            with cache.delivery_directory("audio") as directory:
                os.link(path.name, cached, src_dir_fd=directory, follow_symlinks=False)
            with suppress(OSError, sqlite3.Error, Refused):
                # Stream copy would carry damaged audio into the export. The kind column holds the hash.
                kind = f"audio:{_delivery_digest(cached)[1]}"
                if cache.db.execute("SELECT 1 FROM artifacts WHERE key=? AND kind=?", (key, kind)).fetchone():
                    cache.register(key, kind, path, published=cached.lstat())
                    return cached
            cached.unlink()
    master, encoded = folder / "master.wav", folder / "master.m4a"
    _span(t, master, start, stop, proxy, "", render_cache=cache)
    media.run(["ffmpeg", "-v", "error", "-i", master, "-c:a", "aac", *AAC_RATE, encoded], timeout=7200, nice=True)
    # An input replaced during the mix would file new sound under the old key.
    if key and key == _audio_key(t, start, stop, tools):
        with suppress(OSError, sqlite3.Error):
            with cache.delivery_directory("audio", create=True) as directory:
                entry = folder / "entry.m4a"
                entry.hardlink_to(encoded)
                os.replace(entry, path.name, dst_dir_fd=directory)
                if not os.path.samestat(os.fstat(directory), path.parent.lstat()):
                    return encoded
                cache.register(key, f"audio:{media.sha256(encoded)}", path, published=encoded.lstat())
            cache.keep_recent("audio:", SOUNDTRACKS)
    return encoded


# Only retain small exports. All final MP4s need input digests to distinguish rewrites from cache cleanup.
DELIVERY_LIMIT = 128 << 20


DeliveryIdentity = tuple[tuple[int, ...], str]  # File stamp and content digest.
DeliveryInputs = dict[Path, DeliveryIdentity]
_CHANGED_INPUT_ERRORS = (ELOOP, ENOENT, ENOTDIR, EISDIR, ENXIO, EOPNOTSUPP)


def _delivery_stamp(info: os.stat_result) -> tuple[int, ...]:
    if not S_ISREG(info.st_mode):
        raise Refused("A mux input changed while rendering", "Render again")
    return info.st_size, info.st_mtime_ns, info.st_dev, info.st_ino, info.st_ctime_ns


@contextmanager
def _delivery_file(path: Path, *, directory: int | None = None) -> Generator[tuple[BufferedReader, tuple[int, ...]]]:
    # Check the open descriptor, since the path can change between a stat and an open.
    try:
        flags = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW
        fd = os.open(path, flags) if directory is None else os.open(path.name, flags, dir_fd=directory)
    except OSError as exc:
        if exc.errno in _CHANGED_INPUT_ERRORS:
            raise Refused("A mux input changed while rendering", "Render again") from exc
        raise
    try:
        stamp = _delivery_stamp(os.fstat(fd))
        with open(fd, "rb", closefd=False) as stream:
            yield stream, stamp
    finally:
        os.close(fd)


def _delivery_digest(path: Path) -> DeliveryIdentity:
    with _delivery_file(path) as (stream, stamp):
        return stamp, hashlib.file_digest(stream, "sha256").hexdigest()


def _copy_delivery_input(src: Path, dst: Path) -> str:
    with dst.open("xb") as target:
        return _write_delivery_input(src, target)


def _write_delivery_input(src: Path, target: BinaryIO) -> str:
    digest = hashlib.sha256()
    with _delivery_file(src) as (stream, _):
        while block := stream.read(1 << 20):
            if target.write(block) != len(block):
                raise OSError("Short write copying a mux input")
            digest.update(block)
    return digest.hexdigest()


def _delivery_inputs(listing: Path, audio: Path) -> tuple[bytes, list[Path], DeliveryInputs]:
    with _delivery_file(listing) as (stream, listing_stamp):
        manifest = stream.read()
    chunks = [listing.parent / line[5:].decode() for line in manifest.splitlines() if line.startswith(b"file ")]
    # The list holds order and rounded durations. Hash the actual linked inputs, even when a chunk was rebuilt under the same key.
    inputs: DeliveryInputs = {listing: (listing_stamp, hashlib.sha256(manifest).hexdigest())}
    for path in (audio, *chunks):
        inputs[path] = _delivery_digest(path)
    return manifest, chunks, inputs


def _delivery_key(
    t: CompiledTimeline, audio: Path, tools: bytes, manifest: bytes, chunks: list[Path], inputs: DeliveryInputs
) -> str | None:
    size = sum(stamp[0] for stamp, _ in inputs.values()) - len(manifest)
    if size > min(DELIVERY_LIMIT, len(chunks) * 512 * 1024):
        return None
    payload = (
        "delivery",
        CODE,
        tools,
        _executable("ffmpeg"),
        t.doc.canvas.fps_num,
        AAC_RATE,
        manifest,
        inputs[audio][1],
        [inputs[path][1] for path in chunks],
    )
    return hashlib.sha256(msgspec.json.encode(payload)).hexdigest()


def _delivery_stable(inputs: DeliveryInputs) -> bool:
    """Linking and gc change ctime too. Only a change in bytes invalidates the current export."""
    stable = True
    for path, (stamp, digest) in inputs.items():
        try:
            current = _delivery_stamp(path.lstat())
        except OSError as exc:
            if exc.errno in _CHANGED_INPUT_ERRORS:
                raise Refused("A mux input changed while rendering", "Render again") from exc
            raise
        if current != stamp:
            stable = False
            if _delivery_digest(path)[1] != digest:
                raise Refused("A mux input changed while rendering", "Render again")
    return stable


def _remove_owned(directory: int, name: str, original: os.stat_result) -> None:
    with suppress(FileNotFoundError):
        if os.path.samestat(original, os.stat(name, dir_fd=directory, follow_symlinks=False)):
            os.unlink(name, dir_fd=directory)


def _publish_delivery(cache: Cache, key: str, tmp: Path, entry: Path, path: Path) -> None:
    # Pin both directories so a redirected cache cannot move publication or rollback to another folder.
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with ExitStack() as handles:
        directory = handles.enter_context(cache.delivery_directory("delivery", create=True))
        staging = os.open(entry.parent, flags)
        handles.callback(os.close, staging)
        fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ExitStack() as cleanup:
            fd = os.open(entry.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666, dir_fd=staging)
            # Keep the inode alive through registration, even if a concurrent writer replaces the published name.
            handles.callback(os.close, fd)
            original = os.fstat(fd)
            cleanup.callback(_remove_owned, staging, entry.name, original)
            with open(fd, "wb", closefd=False) as target:
                kind = f"delivery:{_write_delivery_input(tmp, target)}"
            published = os.fstat(fd)
            if not os.path.samestat(original, os.stat(entry.name, dir_fd=staging, follow_symlinks=False)):
                return
            os.replace(entry.name, path.name, src_dir_fd=staging, dst_dir_fd=directory)
            cleanup.pop_all()  # The old name can already belong to another writer.
        try:
            if not os.path.samestat(os.fstat(directory), path.parent.lstat()):
                raise OSError("Delivery directory changed")
            cache.register(key, kind, path, published=published)
        except (OSError, sqlite3.Error):
            _remove_owned(directory, path.name, original)
            raise
        cache.keep_recent("delivery:", 1)


def _join(tmp: Path, listing: Path, audio: Path, timescale: int) -> None:
    media.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            listing,
            "-i",
            audio,
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:v",
            "copy",
            "-video_track_timescale",
            str(timescale),
            "-c:a",
            "copy",
            # With copy this only sets the nominal rate in the header, as encoding here did.
            *AAC_RATE,
            "-movflags",
            "+faststart",
            tmp,
        ],
        timeout=7200,
        nice=True,
    )


@contextmanager
def _cached_delivery(cache: Cache, path: Path, size: int) -> Generator[BufferedReader]:
    with cache.delivery_directory("delivery") as directory, _delivery_file(path, directory=directory) as (source, stamp):
        if stamp[0] != size:
            raise Refused("Cached export changed size", "Render again")
        yield source


def _mux(t: CompiledTimeline, out: Path, listing: Path, audio: Path, cache: Cache | None, tools: bytes) -> None:
    with TemporaryDirectory(dir=out.parent) as staging:
        tmp = Path(staging) / f"output{out.suffix}"
        inputs: DeliveryInputs = {}
        key = None
        if cache and out.suffix.lower() == ".mp4":
            manifest, chunks, inputs = _delivery_inputs(listing, audio)
            with suppress(OSError):
                key = _delivery_key(t, audio, tools, manifest, chunks, inputs)
        path = cache.root / "delivery" / f"{key}.mp4" if key and cache else None
        if path and key and cache:
            verified_stamp = None
            # Never hardlink a writable export to the cache. Verify the copy before publishing, including after concurrent gc.
            with suppress(OSError, sqlite3.Error, Refused):
                row = cache.artifact(key, path)
                if row:
                    with _cached_delivery(cache, path, row[0]) as source, tmp.open("x+b") as target:
                        shutil.copyfileobj(source, target, 1 << 20)
                        target.seek(0)
                        stamp = _delivery_stamp(os.fstat(target.fileno()))
                        kind = f"delivery:{hashlib.file_digest(target, 'sha256').hexdigest()}"
                    if cache.db.execute("SELECT 1 FROM artifacts WHERE key=? AND kind=?", (key, kind)).fetchone():
                        verified_stamp = stamp
                        cache.touch([key])
            if verified_stamp is not None:
                _delivery_stable(inputs)
                # The name published by replace must still point to the descriptor we verified.
                if _delivery_stamp(tmp.lstat()) != verified_stamp:
                    raise Refused("The temporary export changed while rendering", "Render again")
                tmp.replace(out)
                return
            tmp.unlink(missing_ok=True)
        timescale = t.doc.canvas.fps_num
        _join(tmp, listing, audio, timescale)
        if not _delivery_stable(inputs):
            # A link count change and a temporary rewrite can leave identical bytes and timestamps except ctime.
            # Discard the ambiguous result and retry once on private copies verified against the original digests.
            tmp.unlink()
            with TemporaryDirectory(dir=listing.parent) as work:
                folder = Path(work)
                verified: dict[DeliveryIdentity, Path] = {}
                for src, identity in inputs.items():
                    copy = folder / src.name
                    # Repeated shots share an inode and digest. Link only within this private retry, never back to the cache.
                    if previous := verified.get(identity):
                        # This name could have been replaced since the first copy. A matching digest still permits reuse.
                        _delivery_stable({src: identity})
                        with suppress(OSError):
                            copy.hardlink_to(previous)
                            continue
                    if _copy_delivery_input(src, copy) != identity[1]:
                        raise Refused("A mux input changed while rendering", "Render again")
                    verified[identity] = copy
                _join(tmp, folder / listing.name, folder / audio.name, timescale)
        elif path and key and cache:
            with suppress(OSError, sqlite3.Error):
                entry = listing.parent / f"delivery-{uuid4()}.mp4"
                _publish_delivery(cache, key, tmp, entry, path)
        tmp.replace(out)


# Seconds a render waits for a chunk another process encodes, plus twice the piece's length.
CLAIM_WAIT_S = 30.0


@contextmanager
def _chunk_directory(cache: Cache) -> Generator[int | None]:
    """The chunks folder of the cache root this cache opened, or None once that root or its chunks folder was redirected."""
    with ExitStack() as stack:
        try:
            chunks = stack.enter_context(cache.delivery_directory("chunks", create=True))
        except OSError:
            chunks = None
        yield chunks


def _chunks(
    t: CompiledTimeline,
    shots: tuple[Shot, ...],
    cache: Cache,
    folder: Path,
    proxy: bool,
    codec: str,
    encoder: str,
    inputs: Stamps | None = None,
) -> tuple[Path, int, int]:
    paths = None
    if inputs is None:
        paths = _input_paths(t)
        inputs = _stamp_paths(paths)
    listing = folder / "list.txt"
    c = t.doc.canvas
    # Concat reads durations in microseconds. Round absolute boundaries once to avoid accumulating error.
    tick = Fraction(1_000_000 * c.fps_den, c.fps_num)
    pieces: list[tuple[Shot, tuple[int, int]]] = []
    keys: list[str] = []
    overlaps = _picture_pins(t.pins, ((s.start_frame, s.end_frame) for s in shots))
    for shot, pins in zip(shots, overlaps, strict=True):
        spans = _pieces(t, shot, cache, pins=pins)
        by_piece = (pins,) if len(spans) == 1 else _picture_pins(pins, spans)
        for piece, local in zip(spans, by_piece, strict=True):
            pieces.append((shot, piece))
            keys.append(_chunk_key(t, shot, proxy, codec, encoder, piece, pins=local))
    # Every lane publishes and reads through this one folder. A redirected cache renders every chunk without the cache.
    with _chunk_directory(cache) as chunks:
        stopped = threading.Event()

        def encode(cache: Cache, order: Iterable[int], *, first: bool) -> tuple[int, list[int]]:
            nonlocal paths
            rendered = 0
            reused: list[str] = []
            deferred: list[int] = []
            cursor = _CursorFocus()
            patient = True
            for i in order:
                if stopped.is_set():
                    break
                (_, (lo, hi)), key = pieces[i], keys[i]
                path = cache.chunk(key)
                link = folder / f"{encoder}-{i}.mp4"
                for attempt in range(3):
                    try:
                        hit = chunks is not None and cache.link_artifact(key, path, link, chunks)
                        if not hit:
                            # A chunk another process (ve play beside ve render) is encoding goes last, and is then most likely ready to reuse.
                            # A stopped or hung owner gets one bounded wait, then this render encodes alone as before.
                            wait = 0 if first or not patient else CLAIM_WAIT_S + 2 * (hi - lo) * c.fps_den / c.fps_num
                            with cache.claim(key, wait) if chunks is not None else nullcontext(True) as claimed:
                                if not claimed and first:
                                    deferred.append(i)
                                    break
                                patient = patient and claimed
                                hit = chunks is not None and cache.link_artifact(key, path, link, chunks)
                                if not hit:
                                    cache.touch(reused)
                                    reused.clear()
                                    fresh = folder / f"chunk-{i}.mp4"
                                    _span(t, fresh, lo, hi, proxy, encoder, chunk=True, cursor=cursor)
                                    # Never file a picture under the key of an input it was not made from.
                                    # A caller's snapshot may omit paths. Discover them from the timeline.
                                    if paths is None:
                                        paths = _input_paths(t)
                                    if _stamp_paths(paths) != inputs:
                                        raise Refused("An input changed while rendering", "Render again")
                                    # Keep the encoder's inode private to this render before exposing a name to gc or other writers.
                                    fresh.replace(link)
                                    if chunks is not None:
                                        with suppress(OSError, sqlite3.Error):
                                            published = link.lstat()
                                            fresh.hardlink_to(link)
                                            try:
                                                os.replace(fresh, path.name, dst_dir_fd=chunks)
                                            finally:
                                                fresh.unlink(missing_ok=True)
                                            if os.path.samestat(os.fstat(chunks), path.parent.lstat()):
                                                cache.register(key, "chunk", path, published=published)
                                    rendered += 1
                        if hit:
                            # From here gc can drop the cache entry but not this render's file.
                            reused.append(key)
                        break
                    except FileNotFoundError:
                        # gc removed the chunk before it was linked or registered. Treat it as a miss.
                        link.unlink(missing_ok=True)
                        if attempt == 2:
                            raise
            cache.touch(reused)
            return rendered, deferred

        def worker(lane: int) -> tuple[int, list[int]]:
            # SQLite connections and cursor samples belong to their worker. Each FFmpeg still takes its own GPU lease.
            # Without a cache folder, encode never queries the index, so the lanes can share the render's connection.
            local = cache
            try:
                if chunks is not None:
                    local = cache.reopen()
                return encode(local, range(lane, len(pieces), 2), first=True)
            except BaseException:
                stopped.set()
                raise
            finally:
                if local is not cache:
                    local.db.close()

        # Overlap startup, decode and verification on cold GPU renders. Keep warm reuse in one transaction.
        if (
            encoder.endswith("_nvenc")
            and len(keys) >= 4
            and (chunks is None or all(not cache.reusable(k, cache.chunk(k)) for k in keys[:2]))
        ):
            # Resolve once before sharing with workers. Serial cache hits can skip discovery entirely.
            if paths is None:
                paths = _input_paths(t)
            results = media.parallel(worker, (0, 1), fail_fast=True)
            rendered = sum(count for count, _ in results)
            pending = sorted(i for _, deferred in results for i in deferred)
        else:
            rendered, pending = encode(cache, range(len(pieces)), first=True)
        # Wait for other owners only after releasing all our claims, with one shared wait budget.
        if pending:
            extra, _ = encode(cache, pending, first=False)
            rendered += extra
        with listing.open("w") as stream:
            for i, (_, (lo, hi)) in enumerate(pieces):
                us = round(hi * tick) - round(lo * tick)
                stream.write(f"file {encoder}-{i}.mp4\nduration {us / 1_000_000:.6f}\n")
    return listing, rendered, len(pieces)


def _chunked(
    t: CompiledTimeline,
    out: Path,
    root: Path,
    proxy: bool,
    codec: str,
    inputs: Stamps | None = None,
    *,
    shots: tuple[Shot, ...] | None = None,
) -> dict[str, int]:
    if shots is None:
        shots = t.shots
    out.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        folder = stack.enter_context(private_work(root))
        try:
            cache = Cache(root)
        except RedirectedCache:
            # Exports can run without persistent cache data. Keep all scratch files away from redirected folders.
            root = folder
            cache = Cache(root)
        stack.callback(cache.db.close)
        for encoder in _encoders(codec):
            try:
                listing, rendered, total = _chunks(t, shots, cache, folder, proxy, codec, encoder, inputs)
                break
            except media.ToolStopped:
                raise
            except media.ToolFailed:
                if not encoder.endswith("_nvenc"):
                    raise
        else:
            raise media.ToolFailed("No video encoder available")
        start, stop = shots[0].start_frame, shots[-1].end_frame
        tools = _tools()
        audio = _soundtrack(t, start, stop, proxy, root, cache, folder, tools)
        _mux(t, out, listing, audio, None if proxy else cache, tools)
        return dict(total=total, rendered=rendered, reused=total - rendered)
