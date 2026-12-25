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
    assets = {"p": AssetItem(str(plate), "mp4", ""), "subject": AssetItem(str(matte), "alpha", "", "0-600")}
    place = parse_op(f"place f0 p cue=12.345s to=f50 fade=0.3s{depth}")
    doc = replace(doc, canvas=canvas, assets=assets, tracks=Tracks(overlays=(place,)))
    seeked = frames(doc, tmp_path)
    assert seeks(commands, plate) == [11]
    assert seeked == unseeked(doc, tmp_path, monkeypatch)


def test_deep_matte_seeks_without_changing_a_frame(doc, tmp_path, monkeypatch, commands):
    base = clip(tmp_path / "long.mkv", "-c:v", "ffv1")
    matte = clip(tmp_path / "matte.mkv", "-vf", "format=gray", "-c:v", "ffv1")
    src = replace(doc.sources["c0"], path=str(base), duration_s=20)
    assets = {"subject": AssetItem(str(matte), "alpha", "", "0-600")}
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
    ],
)
def test_unprovable_plates_decode_from_the_start(doc, tmp_path, monkeypatch, commands, name, output, seconds):
    plate = clip(tmp_path / name, *output, seconds=seconds)
    doc = replace(doc, tracks=Tracks(overlays=(parse_op(f"place f0 {plate} cue=12s to=f60"),)))
    got = frames(doc, tmp_path)
    assert seeks(commands, plate) == [0]
    assert got == unseeked(doc, tmp_path, monkeypatch)
    assert len([x for x in got.splitlines() if x[:1] != b"#"]) == 6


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
    assert probe.seek_before(plate, 12, 30) == 10
    clip(tmp_path / "short.mp4", seconds=5).replace(plate)
    assert probe.seek_before(plate, 12, 30) == 0


def test_broken_plate_fails_as_before(doc, tmp_path, monkeypatch):
    plate = tmp_path / "broken.mp4"
    plate.write_bytes(clip(tmp_path / "plate.mp4").read_bytes()[:5000])
    doc = replace(doc, tracks=Tracks(overlays=(parse_op(f"place f0 {plate} cue=12s to=f60"),)))
    with pytest.raises(media.ToolFailed) as new:
        frames(doc, tmp_path)
    with pytest.raises(media.ToolFailed) as old:
        unseeked(doc, tmp_path, monkeypatch)
    assert str(new.value).splitlines()[-1] == str(old.value).splitlines()[-1]
