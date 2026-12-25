"""Video frame times from an MP4/MOV index, without reading the media data.

The index is trusted only when every box is one we know, all tables agree and every sample lies inside an mdat.
Anything else returns None, and the caller lets ffprobe read the packets instead.
"""

import os
import struct
from collections.abc import Iterator
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from typing import BinaryIO, NamedTuple

import numpy as np
import numpy.typing as npt

Ints = npt.NDArray[np.int64]
Span = tuple[int, int]
Boxes = dict[bytes, Span]

# These caps bound time and memory on hostile files, and keep every sum below well inside 64 bits.
MAX_INDEX = 64 << 20
MAX_SAMPLES = 1 << 21  # all tracks of a fragmented file together: over 5 hours of 60 fps video with audio
MAX_BOXES = 1 << 18
MAX_CHILDREN = 1 << 10
MAX_TICKS = 1 << 28  # FFmpeg rewrites very large deltas instead of using them
MAX_SECONDS = 1_000_000
CODECS = {b"avc1", b"hvc1", b"hev1", b"av01", b"apco", b"apcs", b"apcn", b"apch", b"ap4h", b"ap4x"}
OTHER_TRACKS = {b"soun", b"tmcd", b"meta", b"text", b"sbtl", b"subt", b"clcp"}
PADDING = {b"free", b"skip", b"wide"}
MOOV = {b"mvhd", b"trak", b"mvex", b"udta", b"meta", b"iods"} | PADDING
TRAK = {b"tkhd", b"edts", b"mdia", b"tref", b"udta", b"meta", b"tapt"}
MINF = {b"vmhd", b"smhd", b"gmhd", b"nmhd", b"sthd", b"hdlr", b"dinf", b"stbl"}
STBL = {b"stsd", b"stts", b"ctts", b"stss", b"stsc", b"stsz", b"stco", b"co64", b"sdtp", b"sgpd", b"sbgp", b"cslg"}


class Track(NamedTuple):
    id: int
    scale: int
    tables: Boxes
    edits: Span | None
    movie_scale: int
    fragment_defaults: dict[int, Span]


def need(ok: object) -> None:
    if not ok:
        raise ValueError("not a layout this module can vouch for")


def u32(data: bytes, at: int) -> int:
    return struct.unpack_from(">I", data, at)[0]


def children(data: bytes, span: Span, known: set[bytes]) -> list[tuple[bytes, Span]]:
    at, end = span
    found: list[tuple[bytes, Span]] = []
    while at < end:
        size, kind = struct.unpack_from(">I4s", data, at)
        need(kind in known and 8 <= size <= end - at and len(found) < MAX_CHILDREN)
        found.append((kind, (at + 8, at + size)))
        at += size
    return found


def unique(data: bytes, span: Span, known: set[bytes]) -> Boxes:
    found = children(data, span, known)
    need(len(dict(found)) == len(found))
    return dict(found)


def table(data: bytes, span: Span, columns: int, dtype: str = ">u4") -> Ints:
    """The rows of a box holding version, flags, row count and rows, which must fill the box exactly."""
    count, size = u32(data, span[0] + 4), columns * np.dtype(dtype).itemsize
    need(count <= MAX_SAMPLES and span[1] - span[0] == 8 + count * size)
    return np.frombuffer(data, dtype, count * columns, span[0] + 8).reshape(count, columns).astype(np.int64)


def only_entry(data: bytes, span: Span) -> int:
    """Where the single entry of an stsd or dref starts. FFmpeg reads on into later boxes when its size is wrong."""
    at, end = span
    need(u32(data, at + 4) == 1 and u32(data, at + 8) == end - at - 8)
    return at + 8


def after_dates(data: bytes, span: Span) -> int:
    """The track id of a tkhd or the timescale of an mdhd or mvhd. Version 1 has wider dates before it."""
    need(data[span[0]] in (0, 1))
    return u32(data, span[0] + (20 if data[span[0]] else 12))


def file_boxes(f: BinaryIO) -> Iterator[tuple[bytes, int, int, int]]:
    """Kind, start, body and end of each top-level box. A box that passes the end means a truncated file."""
    at, size, count = 0, os.fstat(f.fileno()).st_size, 0
    while at < size:
        f.seek(at)
        head = f.read(16)
        length, kind = struct.unpack_from(">I4s", head)
        body = at + 8
        if length == 1 and kind == b"mdat":
            length, body = struct.unpack_from(">Q", head, 8)[0], at + 16
        need(body <= at + length <= size and kind in PADDING | {b"ftyp", b"moov", b"moof", b"mdat", b"mfra"})
        yield kind, at, body, at + length
        at, count = at + length, count + 1
        need(count < MAX_BOXES)


def video_track(moov: bytes) -> Track:
    boxes = children(moov, (0, len(moov)), MOOV)
    top = dict(boxes)
    need(len(boxes) - len(top) == sum(k == b"trak" for k, _ in boxes) - 1 and b"covr" not in moov)  # cover art is a video stream
    extends = [s for k, s in children(moov, top.get(b"mvex", (0, 0)), {b"mehd", b"trex"}) if k == b"trex"]
    defaults = {u32(moov, a + 4): (a, b) for a, b in extends}
    need(all(b - a == 24 and u32(moov, a + 8) == 1 for a, b in extends) and bool(extends) == (b"mvex" in top))
    ids: list[int] = []
    videos: list[Track] = []
    for trak in (unique(moov, span, TRAK) for kind, span in boxes if kind == b"trak"):
        mdia = unique(moov, trak[b"mdia"], {b"mdhd", b"hdlr", b"minf", b"elng"})
        minf = unique(moov, mdia[b"minf"], MINF)
        stbl = unique(moov, minf[b"stbl"], STBL)
        handler = moov[mdia[b"hdlr"][0] + 8 : mdia[b"hdlr"][0] + 12]
        ids.append(after_dates(moov, trak[b"tkhd"]))
        if extends:
            need(not any(u32(moov, stbl[k][0] + at) for k, at in ((b"stts", 4), (b"stsc", 4), (b"stsz", 8))))
        codec = only_entry(moov, stbl[b"stsd"])
        source = only_entry(moov, unique(moov, minf[b"dinf"], {b"dref"})[b"dref"])
        if handler != b"vide":
            need(handler in OTHER_TRACKS)
            continue
        need(moov[codec + 4 : codec + 8] in CODECS and moov[source + 11] & 1)  # the last flag: the media is in this file
        edits = unique(moov, trak[b"edts"], {b"elst"})[b"elst"] if b"edts" in trak else None
        videos.append(Track(ids[-1], after_dates(moov, mdia[b"mdhd"]), stbl, edits, after_dates(moov, top[b"mvhd"]), defaults))
    need(len(videos) == 1 and len(set(ids)) == len(ids) and (not extends or sorted(ids) == sorted(u32(moov, a + 4) for a, _ in extends)))
    return videos[0]


def moov_samples(data: bytes, stbl: Boxes, mdat: Span) -> tuple[Ints, Ints]:
    """Presentation time and duration of each sample in decode order."""
    at, end = stbl[b"stsz"]
    count = u32(data, at + 8)
    need(0 < count <= MAX_SAMPLES and not u32(data, at + 4) and end - at == 12 + 4 * count)
    sizes = np.frombuffer(data, ">u4", count, at + 12).astype(np.int64)
    stts = table(data, stbl[b"stts"], 2)
    need(stts[:, 0].sum() == count and stts[:, 1].max() < MAX_TICKS)
    durations = np.repeat(stts[:, 1], stts[:, 0])
    pts = np.cumsum(durations) - durations
    if b"ctts" in stbl:
        ctts = table(data, stbl[b"ctts"], 2, ">i4")
        need(ctts[:, 0].min() > 0 and ctts[:, 0].sum() == count and np.abs(ctts[:, 1]).max() < MAX_TICKS)
        pts = pts + np.repeat(ctts[:, 1], ctts[:, 0])
    need((b"stco" in stbl) != (b"co64" in stbl))
    starts = (table(data, stbl[b"stco"], 1) if b"stco" in stbl else table(data, stbl[b"co64"], 1, ">i8"))[:, 0]
    runs = table(data, stbl[b"stsc"], 3)
    chunks = np.diff(np.append(runs[:, 0], len(starts) + 1))
    need(runs[0, 0] == 1 and chunks.min() > 0 and runs[:, 1].min() > 0 and (runs[:, 2] == 1).all())
    last = np.cumsum(np.repeat(runs[:, 1], chunks))
    need(last[-1] == count and sizes.min() > 0 and sizes.max() < 1 << 30)
    need(mdat[0] <= starts.min() and starts.max() <= mdat[1])  # first, so that adding sizes cannot overflow
    ends = starts + np.diff(np.append(0, np.cumsum(sizes)[last - 1]))
    need(ends.max() <= mdat[1])
    return pts, durations


def fragment_samples(data: bytes, moof: int, mdat: Span, track: Track, moov: bytes, budget: int) -> tuple[list[Ints], int]:
    """Presentation times of the video in one fragment, and how many more samples the file may hold.

    Every track is checked, because ffprobe reads them together. No two runs may share bytes, so no byte is counted twice.
    """
    found: list[Ints] = []
    used: list[Span] = []
    room = mdat[1] - mdat[0]
    for span in (s for k, s in children(data, (0, len(data)), {b"mfhd", b"traf"}) if k == b"traf"):
        (first, (at, end)), (second, clock), *runs = children(data, span, {b"tfhd", b"tfdt", b"trun"})
        need(data[clock[0]] in (0, 1) and clock[1] - clock[0] == 8 + 4 * data[clock[0]])
        need(first == b"tfhd" and second == b"tfdt" and all(k == b"trun" for k, _ in runs))
        flags, owner = struct.unpack_from(">II", data, at)
        need(not flags & ~0x20039 and flags & 0x20001)
        form = ">" + "Q" * (flags & 1) + "I" * (flags & 0x38).bit_count()
        need(end - at == 8 + struct.calcsize(form))
        values = list(struct.unpack_from(form, data, at + 8))
        base = values.pop(0) if flags & 1 else moof
        duration, size = struct.unpack_from(">II", moov, track.fragment_defaults[owner][0] + 12)
        duration = values.pop(0) if flags & 8 else duration
        size = values.pop(0) if flags & 16 else size
        time = struct.unpack_from(">Q" if data[clock[0]] else ">I", data, clock[0] + 4)[0]
        for _, (at, end) in runs:
            flags, count, offset = struct.unpack_from(">IIi", data, at)
            flags &= 0xFFFFFF
            columns = [c for c in (0x100, 0x200, 0x400, 0x800) if flags & c]
            at += 12 + (flags & 4)
            need(not flags & ~0xF05 and flags & 1 and 0 < count <= min(budget, room) and end - at == 4 * count * len(columns))
            rows = np.frombuffer(data, ">u4", count * len(columns), at).reshape(count, len(columns)).astype(np.int64)
            sizes = rows[:, columns.index(0x200)] if 0x200 in columns else np.full(count, size)
            durations = rows[:, columns.index(0x100)] if 0x100 in columns else np.full(count, duration)
            # FFmpeg applies a negative shift, which reads as a huge one here, only from the point where it appears.
            shifts = rows[:, columns.index(0x800)] if 0x800 in columns else np.zeros(count, np.int64)
            length = int(sizes.sum())
            budget, room = budget - count, room - length
            used.append((base + offset, base + offset + length))
            need(sizes.min() > 0 and mdat[0] <= base + offset <= mdat[1] - length)
            need(durations.max() < MAX_TICKS and shifts.max() < MAX_TICKS and time < 1 << 60)
            if owner == track.id:
                found.append(time + np.cumsum(durations) - durations + shifts)
            time += int(durations.sum())
    need(all(a[1] <= b[0] for a, b in pairwise(sorted(used))))
    return found, budget


def check_edits(data: bytes, track: Track, pts: Ints, durations: Ints | None) -> None:
    """Accept only edits that shift the whole track: an optional delay, then one edit that covers every sample."""
    at, end = track.edits or (0, 0)
    count = u32(data, at + 4)
    form = ">qqi" if data[at] else ">Iii"
    need(data[at] in (0, 1) and count in (1, 2) and end - at == 8 + struct.calcsize(form) * count and track.movie_scale)
    *delay, (length, start, rate) = struct.iter_unpack(form, data[at + 8 : end])
    need(all(e[1] == -1 and 0 <= e[0] < MAX_SECONDS * track.movie_scale for e in delay) and rate == 65536 and start == pts.min())
    if durations is not None:
        # FFmpeg stops at a keyframe that reaches the end of the edit, or at the second one when frames are reordered.
        stop = start + length * track.scale // track.movie_scale
        need(pts[0] == start and (pts[1:] > start).all() and pts.max() < stop < 1 << 62)
        need(((pts + durations)[:-1] >= stop).sum() <= (b"ctts" in track.tables))


def frame_times(f: BinaryIO) -> tuple[Ints, int]:
    """Sorted presentation times of every video frame, and how many ticks make a second."""
    moov, moof, moof_at, previous = b"", b"", 0, b""
    track: Track | None = None
    media: Span | None = None
    found: list[Ints] = []
    budget = MAX_SAMPLES
    for kind, start, body, end in file_boxes(f):
        fragmented = track is not None and bool(track.fragment_defaults)
        need((previous == b"moof") == (kind == b"mdat" and fragmented))
        if kind in (b"moov", b"moof"):
            need(end - start <= MAX_INDEX and (fragmented if kind == b"moof" else track is None))
            f.seek(body)
            data = f.read(end - body)
            if kind == b"moof":
                moof, moof_at = data, start
            else:
                moov, track = data, video_track(data)
                need(not (track.fragment_defaults and media))
        elif kind == b"mdat" and track and fragmented:
            runs, budget = fragment_samples(moof, moof_at, (body, end), track, moov, budget)
            found += runs
        elif kind == b"mdat":
            need(media is None)
            media = body, end
        previous = kind
    if track is None or previous == b"moof":
        raise ValueError("incomplete index")
    pts, durations = (np.concatenate(found), None) if track.fragment_defaults else moov_samples(moov, track.tables, media or (0, 0))
    need(track.scale and np.abs(pts).max() < MAX_SECONDS * track.scale)
    if track.edits:
        check_edits(moov, track, pts, durations)
    return np.sort(pts), track.scale


def indexed_grid(path: Path, rate: str, time_base: str, nb_frames: str) -> tuple[int, bool] | None:
    """What probe.grid returns for this file, or None when only reading the packets can tell."""
    try:
        with path.open("rb") as f:
            pts, scale = frame_times(f)
        fps = Fraction(rate)
        # ffprobe leaves nb_frames out for fragmented files.
        need(Fraction(time_base) == Fraction(1, scale) and (not nb_frames.isdigit() or int(nb_frames) == len(pts)))
        ticks = pts - pts[0]
        need(fps > 0 and max(int(ticks[-1]) * fps.numerator, len(pts) * scale * fps.denominator) < 1 << 62)
    except (OSError, struct.error, LookupError, ValueError, ArithmeticError):
        return None
    drift = np.abs(ticks * fps.numerator - np.arange(len(pts)) * (scale * fps.denominator)).max() / (scale * fps.numerator)
    tolerance = max(1 / scale, 1e-6)
    # ffprobe rounds times to a microsecond, so a drift this close to the tolerance needs its exact numbers.
    if abs(drift - tolerance) <= 1.1e-6:
        return None
    return len(pts), bool(drift > tolerance)
