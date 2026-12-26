import struct

import numpy as np
import pytest
from msgspec.structs import replace

from vedit import media
from vedit.v2 import layers, probe
from vedit.v2.core.ops import parse_op
from vedit.v2.core.schema import AssetItem, Canvas, CutItem, ProjectDoc, SourceTrack, Tracks
from vedit.v2.core.timeline import compile_timeline
from vedit.v2.render import render


def clip(path, *output, rate="30", seconds=20):
    src = f"testsrc2=s=160x90:r={rate}:d={seconds}"
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", src, *(output or ("-c:v", "libx264", "-g", "60")), path])
    return path


@pytest.fixture
def doc(tmp_path):
    base = clip(tmp_path / "base.mkv", "-c:v", "ffv1", seconds=2)
    src = SourceTrack("c0", "screen", str(base), duration_s=2, width=160, height=90)
    return ProjectDoc(canvas=Canvas(160, 90), sources={"c0": src}, cuts=(CutItem("k1", "c0", "0s", "2s"),))


@pytest.fixture
def commands(monkeypatch):
    seen = []
    run = media.run

    def record(args, **kwargs):
        seen.append([str(a) for a in args])
        return run(args, **kwargs)

    monkeypatch.setattr(media, "run", record)
    return seen


def frames(doc, folder, a=20, b=26):
    out = render(compile_timeline(doc, {}), folder / "part.mkv", start=a, end=b, backend="ffmpeg", video_filter="null")
    return media.run(["ffmpeg", "-v", "error", "-i", out, "-an", "-f", "framemd5", "-"]).stdout


def unseeked(doc, folder, monkeypatch, **span):
    with monkeypatch.context() as m:
        m.setattr(layers, "seek_before", lambda *_: 0)
        return frames(doc, folder, **span)


def seeks(commands, path):
    """Input seek of `path` in each render command."""
    found = []
    for cmd in commands:
        if cmd[0] == "ffmpeg" and "-/filter_complex" in cmd and str(path) in cmd:
            head = cmd[: cmd.index(str(path)) - 1]
            own = head[len(head) - head[::-1].index("-i") + 1 :] if "-i" in head else head
            found.append(float(own[own.index("-ss") + 1]) if "-ss" in own else 0)
    return found


@pytest.mark.parametrize("canvas", [Canvas(160, 90), Canvas(160, 90, 30000, 1001)])
@pytest.mark.parametrize("depth", ["", " depth=screen", " depth=behind matte=subject"])
def test_deep_plate_seeks_without_changing_a_frame(doc, tmp_path, monkeypatch, commands, canvas, depth):
    plate = clip(tmp_path / "plate.mp4")
    matte = clip(tmp_path / "matte.mkv", "-vf", "format=gray", "-c:v", "ffv1")
    # The matte starts at f0, so only the plate is deep inside its file.
    assets = {"p": AssetItem(str(plate), "mp4", ""), "subject": AssetItem(str(matte), "alpha", media.sha256(matte), "0-600")}
    place = parse_op(f"place f0 p cue=12.345s to=f50 fade=0.3s{depth}")
    doc = replace(doc, canvas=canvas, assets=assets, tracks=Tracks(overlays=(place,)))
    seeked = frames(doc, tmp_path)
    assert seeks(commands, plate) == [11]
    assert seeked == unseeked(doc, tmp_path, monkeypatch)


def test_deep_matte_seeks_without_changing_a_frame(doc, tmp_path, monkeypatch, commands):
    base = clip(tmp_path / "long.mkv", "-c:v", "ffv1")
    matte = clip(tmp_path / "matte.mkv", "-vf", "format=gray", "-c:v", "ffv1")
    src = replace(doc.sources["c0"], path=str(base), duration_s=20)
    assets = {"subject": AssetItem(str(matte), "alpha", media.sha256(matte), "0-600")}
    cuts = (CutItem("k1", "c0", "0s", "20s"),)
    text = parse_op("text f0 MMMM depth=behind matte=subject to=f600")
    doc = replace(doc, sources={"c0": src}, cuts=cuts, assets=assets, tracks=Tracks(texts=(text,)))
    seeked = frames(doc, tmp_path, 450, 456)
    assert seeks(commands, matte) == [13]
    assert seeked == unseeked(doc, tmp_path, monkeypatch, a=450, b=456)


HOLE = ("-vf", "select='lt(t,8)+gt(t,14)'", "-fps_mode", "vfr", "-c:v", "libx264")
LATE = ("-f", "lavfi", "-i", "sine=d=20", "-vf", "setpts=PTS+0.7/TB", "-c:v", "libx264")


@pytest.mark.parametrize(
    "name,output,seconds",
    [
        ("short.mp4", (), 5),
        ("hole.mp4", HOLE, 20),
        ("hole.mkv", HOLE, 20),
        ("late.mp4", LATE, 20),
        ("unindexed.ts", (), 20),
        ("unchecked_codec.webm", ("-c:v", "libvpx-vp9", "-deadline", "realtime", "-cpu-used", "8"), 20),
    ],
)
def test_unprovable_plates_decode_from_the_start(doc, tmp_path, monkeypatch, commands, name, output, seconds):
    plate = clip(tmp_path / name, *output, seconds=seconds)
    doc = replace(doc, tracks=Tracks(overlays=(parse_op(f"place f0 {plate} cue=12s to=f60"),)))
    got = frames(doc, tmp_path)
    assert seeks(commands, plate) == [0]
    assert got == unseeked(doc, tmp_path, monkeypatch)
    assert len([x for x in got.splitlines() if x[:1] != b"#"]) == 6


def boxes(data, name):
    """Offsets of the video sample table box `name` and of its parents."""
    found, at = [], 0
    for want in (b"moov", b"trak", b"mdia", b"minf", b"stbl", name):
        while data[at + 4 : at + 8] != want:
            at += struct.unpack_from(">I", data, at)[0]
        found.append(at)
        at += 8
    return found


def two_descriptions(first, second, joined, out):
    """Give each half of a packet-copied join its own MP4 sample description, with no parameters in the stream."""

    def box(name, count, body):
        return struct.pack(">I4sII", 16 + len(body), name, 0, count) + body

    def entry(data):
        at = boxes(data, b"stsd")[-1]
        return data[at + 16 : at + struct.unpack_from(">I", data, at)[0]]

    data = joined.read_bytes()
    n = struct.unpack_from(">I", first, boxes(first, b"stsz")[-1] + 16)[0]
    at = boxes(data, b"stsz")[-1]
    total = struct.unpack_from(">I", data, at + 16)[0]
    start = struct.unpack_from(">I", data, boxes(data, b"stco")[-1] + 16)[0]
    split = start + sum(struct.unpack_from(f">{n}I", data, at + 20))
    for new in (
        box(b"stsd", 2, entry(data) + entry(second)),
        box(b"stsc", 2, struct.pack(">6I", 1, n, 1, 2, total - n, 2)),
        box(b"stco", 2, struct.pack(">2I", start, split)),
    ):
        *parents, at = boxes(data, new[4:8])
        old = struct.unpack_from(">I", data, at)[0]
        data = data[:at] + new + data[at + old :]
        for p in parents:
            data = data[:p] + struct.pack(">I", struct.unpack_from(">I", data, p)[0] + len(new) - old) + data[p + 4 :]
    out.write_bytes(data)


H264 = ("-c:v", "libx264", "-g", "30", "-bf", "0")


@pytest.mark.parametrize("change", ["scale=96:64", "format=yuv444p", "setsar=2", "scale=out_range=full,format=yuvj420p"])
@pytest.mark.parametrize("name", ["mixed.mkv", "mixed.mp4", "descriptions.mp4"])
def test_format_change_inside_a_plate_decodes_from_the_start(tmp_path, monkeypatch, name, change):
    a = clip(tmp_path / "a.mp4", "-vf", "scale=128:72,format=yuv420p", *H264, seconds=1)
    b = clip(tmp_path / "b.mp4", "-vf", f"scale=128:72,format=yuv420p,{change}", *H264, seconds=10)
    (tmp_path / "list").write_text("file a.mp4\nfile b.mp4\n")
    plate = tmp_path / name
    apart = name == "descriptions.mp4"
    joined = tmp_path / "joined.mp4" if apart else plate
    convert = ["-auto_convert", "0"] if apart else []
    media.run(["ffmpeg", "-v", "error", "-f", "concat", *convert, "-i", tmp_path / "list", "-c", "copy", joined])
    if apart:
        two_descriptions(a.read_bytes(), b.read_bytes(), joined, plate)
        shown = media.run(["ffprobe", "-v", "error", "-show_entries", "packet_side_data=side_data_type", "-of", "csv", plate]).stdout
        assert shown.count(b"New Extradata") == 1
    # FFmpeg rebuilds the graph at a racy moment here, so compare the decision, not the frames.
    assert probe.seek_before(plate, 6, 7, 30) == 0
    monkeypatch.setattr(probe, "_steady", lambda *_: True)
    assert probe.seek_before(plate, 6, 7, 30) == 4


def test_rotation_inside_the_stream_decodes_from_the_start(tmp_path):
    a = clip(tmp_path / "a.mp4", *H264, seconds=1)
    turn = ("-bsf:v", "h264_metadata=display_orientation=insert:rotate=90")
    clip(tmp_path / "b.mp4", *H264, *turn, seconds=10)
    (tmp_path / "list").write_text("file a.mp4\nfile b.mp4\n")
    plate = tmp_path / "mixed.mkv"
    media.run(["ffmpeg", "-v", "error", "-f", "concat", "-i", tmp_path / "list", "-c", "copy", plate])
    assert probe.seek_before(plate, 6, 7, 30) == 0
    media.run(["ffmpeg", "-v", "error", "-stream_loop", "10", "-i", a, "-c", "copy", tmp_path / "same.mkv"])
    assert probe.seek_before(tmp_path / "same.mkv", 6, 7, 30) == 4


def test_plates_ve_encoded_seek_only_while_their_hash_matches(tmp_path):
    plate = clip(tmp_path / "plate.mkv", "-vf", "format=rgba", "-c:v", "png")
    sha = media.sha256(plate)
    assert probe.seek_before(plate, 12, 13, 30, sha) == 10
    assert probe.seek_before(plate, 12, 13, 30) == 0
    plate.write_bytes(plate.read_bytes() + b"x")
    assert probe.seek_before(plate, 12, 13, 30, sha) == 0


def test_later_cuts_reuse_the_format_check(tmp_path, commands):
    plate = clip(tmp_path / "plate.mp4")
    commands.clear()
    assert [probe.seek_before(plate, at, at + 1, 30) for at in (6, 7, 8, 14, 15)] == [4, 5, 6, 12, 13]
    assert len([c for c in commands if c[0] == "ffmpeg"]) == 2


def test_no_probe_near_the_start_or_for_stills(doc, tmp_path, commands):
    plate = clip(tmp_path / "plate.mp4")
    still = tmp_path / "still.png"
    media.run(["ffmpeg", "-v", "error", "-i", plate, "-frames:v", "1", still])
    for op in (f"place f0 {plate} cue=1s to=f60", f"place f0 {still} to=f60"):
        commands.clear()
        frames(replace(doc, tracks=Tracks(overlays=(parse_op(op),))), tmp_path)
        assert not [c for c in commands if c[0] == "ffprobe"]


def test_replaced_plate_is_probed_again(tmp_path):
    plate = clip(tmp_path / "plate.mp4")
    assert probe.seek_before(plate, 12, 13, 30) == 10
    clip(tmp_path / "short.mp4", seconds=5).replace(plate)
    assert probe.seek_before(plate, 12, 13, 30) == 0


def test_broken_plate_fails_as_before(doc, tmp_path, monkeypatch):
    plate = tmp_path / "broken.mp4"
    plate.write_bytes(clip(tmp_path / "plate.mp4").read_bytes()[:5000])
    doc = replace(doc, tracks=Tracks(overlays=(parse_op(f"place f0 {plate} cue=12s to=f60"),)))
    with pytest.raises(media.ToolFailed) as new:
        frames(doc, tmp_path)
    with pytest.raises(media.ToolFailed) as old:
        unseeked(doc, tmp_path, monkeypatch)
    assert str(new.value).splitlines()[-1] == str(old.value).splitlines()[-1]


@pytest.mark.parametrize("plates", [False, True])
def test_disjoint_layers_share_moving_matte_without_changing_frames(doc, tmp_path, commands, plates):
    matte = clip(tmp_path / "moving.mkv", "-vf", "format=gray", "-c:v", "ffv1", seconds=2)
    assets = {"subject": AssetItem(str(matte), "alpha", "", "0-60")}
    if plates:
        plate = clip(tmp_path / "plate.mp4", "-vf", "negate", "-c:v", "libx264", seconds=2)
        assets["p"] = AssetItem(str(plate), "mp4", "")
    spans = [(0, 9), (9, 15), (19, 30), (26, 36)]

    def layered(keys):
        ops = []
        for i, ((lo, hi), key) in enumerate(zip(spans, keys, strict=True)):
            layer = f"place f{lo} p fade=0.1s cue=0.2s" if plates else f"text f{lo} Word{i}"
            ops.append(parse_op(f"{layer} depth=behind matte={key} to=f{hi}"))
        tracks = Tracks(overlays=tuple(ops)) if plates else Tracks(texts=tuple(ops))
        return replace(doc, assets=assets, tracks=tracks)

    grouped = frames(layered(["subject"] * len(spans)), tmp_path, 3, 34)
    # The last layer overlaps its predecessor and needs a separate composite.
    cmd = next(cmd for cmd in commands if "-/filter_complex" in cmd and str(matte) in cmd)
    assert cmd.count(str(matte)) == 2

    # Distinct paths force the original per-layer graph with identical pixels.
    keys = [f"m{i}" for i in range(len(spans))]
    for key in keys:
        path = tmp_path / f"{key}.mkv"
        path.hardlink_to(matte)
        assets[key] = replace(assets["subject"], path=str(path))
    assert grouped == frames(layered(keys), tmp_path, 3, 34)


def test_long_caption_run_with_gaps_renders_one_matte(doc, tmp_path, commands):
    base = clip(tmp_path / "long.mkv", "-vf", "drawbox=color=black:t=fill", "-c:v", "ffv1", seconds=8)
    matte = clip(tmp_path / "alpha.mkv", "-vf", "format=gray,geq=lum='255*gte(X,80)'", "-c:v", "ffv1", seconds=8)
    texts = tuple(parse_op(f"text f{i} Word depth=behind matte=subject to=f{i + 1}") for i in range(0, 240, 2))
    layered = replace(
        doc,
        sources={"c0": replace(doc.sources["c0"], path=str(base), duration_s=8)},
        cuts=(CutItem("k1", "c0", "0s", "8s"),),
        assets={"subject": AssetItem(str(matte), "alpha", "", "0-240")},
        tracks=Tracks(texts=texts),
    )
    out = render(compile_timeline(layered, {}), tmp_path / "run.mkv", start=0, end=240, backend="ffmpeg")
    pixels = media.run(["ffmpeg", "-v", "error", "-i", out, "-an", "-pix_fmt", "gray", "-f", "rawvideo", "-"]).stdout
    frames_gray = np.frombuffer(pixels, dtype=np.uint8).reshape(240, 90, 160)
    # The matte hides the right half of each word. Odd frames are gaps.
    assert (frames_gray[::2, :, :80].max(axis=(1, 2)) > 160).all()
    assert frames_gray[:, :, 82:].max() < 80
    assert frames_gray[1::2].max() < 80
    cmd = next(cmd for cmd in commands if "-/filter_complex" in cmd and str(matte) in cmd)
    assert cmd.count(str(matte)) == 1
