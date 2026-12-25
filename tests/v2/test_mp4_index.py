import random
import struct
import tracemalloc

import pytest

from vedit import media
from vedit.v2 import probe
from vedit.v2.cache import Cache
from vedit.v2.core.schema import Refused
from vedit.v2.mp4_index import MAX_SAMPLES, indexed_grid

X264 = ("-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-g", "12")
FRAGMENTED = ("-movflags", "frag_keyframe+empty_moov+default_base_moof")


def ffmpeg(*args):
    media.run(["ffmpeg", "-v", "error", "-y", *map(str, args)])


def encode(path, *args, rate="30", seconds=2):
    ffmpeg("-f", "lavfi", "-i", f"testsrc2=s=96x64:r={rate}:d={seconds}", "-f", "lavfi", "-i", f"sine=d={seconds}", *args, path)
    return path


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    return encode(tmp_path_factory.mktemp("clip") / "clip.mp4", *X264, "-bf", "2")


def video(path):
    return next(s for s in probe.probe(path).streams if s.codec_type == "video")


def indexed(path, v=None):
    v = v or video(path)
    return indexed_grid(path, v.r_frame_rate, v.time_base, v.nb_frames)


def boxes(data, at=0, end=None):
    """Every (kind, start, end), containers before their children."""
    end = len(data) if end is None else end
    while at < end:
        size, kind = struct.unpack_from(">I4s", data, at)
        yield kind, at, at + size
        if kind in (b"moov", b"trak", b"mdia", b"minf", b"dinf", b"stbl", b"edts", b"moof", b"traf", b"mvex"):
            yield from boxes(data, at + 8, at + size)
        at += size


def find(data, kind, n=0):
    return [(a, b) for k, a, b in boxes(data) if k == kind][n]


ENCODES = {
    "h264-23976": ("24000/1001", *X264, "-bf", "2"),
    "h264-2997": ("30000/1001", *X264, "-bf", "0"),
    "h264-5994": ("60000/1001", *X264, "-bf", "2"),
    "open-gop": ("30", *X264, "-bf", "3", "-x264-params", "open-gop=1"),
    "hevc": ("30", "-c:v", "libx265", "-preset", "ultrafast", "-x265-params", "log-level=none:keyint=12:open-gop=1"),
    "av1": ("30", "-c:v", "libsvtav1", "-preset", "12", "-pix_fmt", "yuv420p"),
    "vfr": ("30", *X264, "-vf", "select='mod(n,7)'", "-fps_mode", "vfr"),
    "millisecond-ticks": ("30", *X264, "-video_track_timescale", "1000"),
}


@pytest.mark.parametrize("name", ENCODES)
def test_index_matches_the_packets(tmp_path, name):
    rate, *args = ENCODES[name]
    source = encode(tmp_path / "source.mp4", *args, rate=rate)
    remuxes = {
        "source.mp4": (),
        "fast.mp4": ("-movflags", "+faststart"),
        "delayed.mp4": ("-output_ts_offset", "1.5"),
        "by-keyframe.mp4": FRAGMENTED,
        "by-duration.mp4": ("-movflags", "empty_moov", "-frag_duration", "300000"),
        "negative.mp4": ("-movflags", "negative_cts_offsets"),
    }
    for file, flags in remuxes.items():
        path = tmp_path / file
        if flags:
            ffmpeg("-i", source, "-c", "copy", *flags, path)
        assert indexed(path) == probe.grid(path, video(path)), file
    assert probe.grid(source, video(source))[1] == (name == "vfr")


UNSUPPORTED = {
    "trimmed.mp4": ("-ss", "0.5"),
    "two-videos.mp4": ("-map", "0:v", "-map", "0:v"),
    "hybrid-fragments.mp4": ("-movflags", "frag_keyframe"),
    "segment-index.mp4": ("-movflags", "frag_keyframe+empty_moov+global_sidx"),
    "negative-shifts.mp4": ("-movflags", "frag_keyframe+empty_moov+default_base_moof+negative_cts_offsets"),
    "matroska.mkv": (),
}


@pytest.mark.parametrize("name", UNSUPPORTED)
def test_unusual_files_are_left_to_ffprobe(tmp_path, clip, name):
    args, path = UNSUPPORTED[name], tmp_path / name
    # An input seek with stream copy keeps the frames before the cut and hides them with an edit list.
    ffmpeg(*(args if "-ss" in args else ()), "-i", clip, "-c", "copy", *(() if "-ss" in args else args), path)
    assert indexed(path) is None


def patched(data, kind, offset, value, n=0):
    a, _ = find(data, kind, n)
    out = bytearray(data)
    struct.pack_into(">I", out, a + offset, value)
    return bytes(out)


def test_inconsistent_tables_are_left_to_ffprobe(tmp_path, clip):
    v, data, path = video(clip), clip.read_bytes(), tmp_path / "broken.mp4"
    stbl, moov = find(data, b"stbl"), find(data, b"moov")
    broken = {
        "two sample descriptions": patched(data, b"stsd", 12, 2),
        "unknown codec": patched(data, b"stsd", 20, 0x6D703476),
        "sample count": patched(data, b"stsz", 16, 59),
        "constant sample size": patched(data, b"stsz", 12, 100),
        "empty sample": patched(data, b"stsz", 20, 0),
        "sample past the media": patched(data, b"stsz", 20, 1 << 24),
        "huge run of frames": patched(data, b"stts", 16, 0xFFFFFFFF),
        "missing shifts": patched(data, b"ctts", 16, 0x7FFFFFFF),
        "chunk outside mdat": patched(data, b"stco", 16, 0),
        "chunk runs": patched(data, b"stsc", 16, 2),
        "second description used": patched(data, b"stsc", 24, 2),
        "two edits": patched(data, b"elst", 12, 2),
        "edit starts late": patched(data, b"elst", 20, 5000),
        "edit ends early": patched(data, b"elst", 16, 500),
        "edit speed": patched(data, b"elst", 24, 0x20000),
        "audio description longer than its box": patched(data, b"stsd", 18, 0x00FF6D70, 1),
        "media elsewhere": patched(data, b"dref", 24, 0),
        "missing table": patched(data, b"stsz", 4, 0x66726565),
        "compact table": patched(data, b"stsz", 4, 0x73747A32),
        "box longer than its parent": patched(data, b"stbl", 0, stbl[1] - stbl[0] + 8),
        "endless box": patched(data, b"stbl", 0, 0),
        "two indexes": data + data[slice(*moov)],
        "trailing bytes": data + b"\0\0\0",
    }
    assert indexed(clip) == (60, False)
    for name, content in broken.items():
        path.write_bytes(content)
        assert indexed(path, v) is None, name


def test_inconsistent_fragments_are_left_to_ffprobe(tmp_path, clip):
    good, path = tmp_path / "good.mp4", tmp_path / "broken.mp4"
    ffmpeg("-i", clip, "-c", "copy", *FRAGMENTED, good)
    v, data = video(good), good.read_bytes()
    trun = find(data, b"trun", 1)[0]
    broken = {
        "unknown fragment flag": patched(data, b"tfhd", 8, struct.unpack_from(">I", data, find(data, b"tfhd")[0] + 8)[0] | 0x40),
        "unknown track": patched(data, b"tfhd", 12, 9),
        "no offset": patched(data, b"trun", 8, struct.unpack_from(">I", data, trun + 8)[0] & ~1, 1),
        "run count": patched(data, b"trun", 12, 1 << 30),
        "media outside its mdat": patched(data, b"trun", 16, 1 << 24),
        "no decode time": patched(data, b"tfdt", 4, 0x66726565),
        "no media after the last header": data[: find(data, b"moof", -1)[1]],
        "fragment missing its header": data[: find(data, b"moof", 1)[0]] + data[find(data, b"moof", 1)[1] :],
    }
    assert indexed(good) == (60, False)
    for name, content in broken.items():
        path.write_bytes(content)
        assert indexed(path, v) is None, name


@pytest.mark.parametrize("flags", [("-movflags", "+faststart"), FRAGMENTED])
def test_truncated_files_behave_as_before(tmp_path, clip, flags):
    whole, cut = tmp_path / "whole.mp4", tmp_path / "cut.mp4"
    ffmpeg("-i", clip, "-c", "copy", *flags, whole)
    data = whole.read_bytes()
    for size in (len(data) - 1, len(data) * 2 // 3):
        cut.write_bytes(data[:size])
        assert indexed(cut) is None
    cache = Cache(tmp_path / "cache")
    if flags == FRAGMENTED:
        # Ending exactly between two fragments leaves a valid shorter file, which ffprobe accepts too.
        cut.write_bytes(data[: find(data, b"moof", -1)[0]])
        assert indexed(cut) == probe.grid(cut, video(cut)) == (48, False)
    else:
        with pytest.raises(Refused):
            probe.track(cache, cut, "c0", "camera")


def swapped(data, kind, *replacements, n=0):
    """Replace a whole box and grow or shrink the boxes around it. Media offsets are left alone."""
    start, stop = find(data, kind, n)
    new, out = b"".join(replacements), bytearray(data)
    for _, a, b in boxes(data):
        if a < start and b >= stop:
            struct.pack_into(">I", out, a, b - a + len(new) - (stop - start))
    return bytes(out[:start] + new + out[stop:])


def box(kind, *values):
    body = b"".join(values)
    return struct.pack(">I4s", len(body) + 8, kind) + body


def peak_memory(path, v):
    tracemalloc.start()
    try:
        return indexed(path, v), tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("offset", [2**63 - 10, 2**63, 2**64 - 1])
def test_chunk_offset_near_the_integer_limit(tmp_path, clip, offset):
    data, path = clip.read_bytes(), tmp_path / "offset.mp4"
    a, b = find(data, b"stco")
    offsets = [*struct.unpack(f">{(b - a - 16) // 4}I", data[a + 16 : b])[:-1], offset]
    path.write_bytes(swapped(data, b"stco", box(b"co64", struct.pack(f">II{len(offsets)}Q", 0, len(offsets), *offsets))))
    assert indexed(path) is None
    if offset < 2**63:  # FFmpeg reads the larger ones as negative and carries on, so its own scan decides
        with pytest.raises(Refused):
            probe.grid(path, video(path))


@pytest.fixture
def fragment(tmp_path, clip):
    """A fragmented file whose last video run is replaced by runs of one-byte samples, given as (count, offset in mdat)."""
    good = tmp_path / "good.mp4"
    ffmpeg("-i", clip, "-an", "-c", "copy", *FRAGMENTED, good)

    def build(*runs):
        data = good.read_bytes()
        data = patched(data, b"tfhd", 20, 1, -1)
        moof = find(data, b"moof", -1)
        grown = moof[1] - moof[0] + 20 * len(runs) - (find(data, b"trun", -1)[1] - find(data, b"trun", -1)[0])
        truns = [box(b"trun", struct.pack(">III", 1, count, grown + 8 + at)) for count, at in runs]
        path = tmp_path / "runs.mp4"
        path.write_bytes(swapped(data, b"trun", *truns, n=-1))
        return path, video(good)

    return build


def test_runs_may_not_share_media_bytes(fragment):
    path, v = fragment((100, 0), (100, 100))
    assert indexed(path, v) == probe.grid(path, v) == (48 + 200, True)
    for runs in ([(100, 0), (100, 99)], [(100, 100), (100, 50)], [(200, 0)] * 1000, [(1, 0)] * 1025):
        path, _ = fragment(*runs)
        answer, peak = peak_memory(path, v)
        assert answer is None
        assert peak < 2 << 20


def test_sample_budget_is_checked_before_expanding(fragment):
    path, v = fragment((MAX_SAMPLES, 0))
    data = path.read_bytes()
    with path.open("wb") as f:
        f.write(patched(data, b"mdat", 0, 4 * MAX_SAMPLES, -1))
        f.truncate(find(data, b"mdat", -1)[0] + 4 * MAX_SAMPLES)
    answer, peak = peak_memory(path, v)
    assert answer is None
    assert peak < 2 << 20


def test_long_file_with_a_wide_edit_list(tmp_path, clip):
    # Past 380 s, FFmpeg's fine movie timescale no longer fits 32 bits and it writes the version 1 boxes.
    path = tmp_path / "long.mp4"
    ffmpeg("-stream_loop", "199", "-i", clip, "-c", "copy", path)
    data = path.read_bytes()
    assert data[find(data, b"elst")[0] + 8] == 1
    assert indexed(path) == probe.grid(path, video(path))


def test_damaged_media_looks_the_same_to_both(tmp_path, clip):
    data = bytearray(clip.read_bytes())
    a, b = find(data, b"mdat")
    data[a + 8 : b] = bytes(b - a - 8)
    path = tmp_path / "zeroed.mp4"
    path.write_bytes(data)
    assert indexed(path) == probe.grid(path, video(path)) == (60, False)


def test_random_damage_never_changes_an_answer(tmp_path, clip):
    fragmented, path = tmp_path / "fragmented.mp4", tmp_path / "damaged.mp4"
    ffmpeg("-i", clip, "-c", "copy", *FRAGMENTED, fragmented)
    rng, answers = random.Random(7), 0
    for source in (clip, fragmented):
        v, data = video(source), source.read_bytes()
        leaves = [(a, b) for k, a, b in boxes(data) if k not in (b"mdat", b"free", b"udta")]
        for _ in range(150):
            damaged = bytearray(data)
            a, b = rng.choice(leaves)
            damaged[rng.randrange(a, min(b, a + 64))] ^= 1 << rng.randrange(8)
            if rng.random() < 0.3:
                at = a + 8 + 4 * rng.randrange((b - a - 8) // 4) if b - a >= 12 else a
                value = rng.choice([2**31, 2**32, 2**63, 2**64 - 1]) + rng.randrange(-10, 1)
                wide = value >= 2**32
                struct.pack_into(">Q" if wide else ">I", damaged, at, min(value, 2**64 - 1 if wide else 2**32 - 1))
            path.write_bytes(damaged)
            answer, peak = peak_memory(path, v)
            assert peak < 4 << 20
            if answer and answers < 16:
                answers += 1
                try:
                    actual = video(path)
                except (media.ToolFailed, StopIteration):
                    continue  # track() stops here, before asking for a grid
                if (answer := indexed(path, actual)) is not None:
                    assert answer == probe.grid(path, actual)
    assert answers


def test_sources_use_the_index_and_rendered_files_the_packets(tmp_path, clip, monkeypatch):
    scanned, run = [], media.run

    def spy(args, **kwargs):
        if "packet=pts_time" in args:
            scanned.append(args[-1])
        return run(args, **kwargs)

    monkeypatch.setattr(media, "run", spy)
    cache = Cache(tmp_path / "cache")
    assert probe.track(cache, clip, "c0", "camera").frames == 60
    assert scanned == []

    mkv = tmp_path / "clip.mkv"
    ffmpeg("-i", clip, "-c", "copy", mkv)
    assert probe.track(cache, mkv, "c1", "camera").frames == 60
    assert scanned == [mkv]

    vfr = encode(tmp_path / "vfr.mp4", *X264, "-vf", "select='mod(n,7)'", "-fps_mode", "vfr")
    track = probe.track(cache, vfr, "c2", "camera")
    assert track.vfr_normalized
    assert [str(p) for p in scanned[1:]] == [track.normalized_path]
