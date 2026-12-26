import re
import subprocess
import sys
import threading
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from msgspec.structs import replace
from PIL import Image

from vedit import media
from vedit.v2 import inspect, tiles
from vedit.v2.core.ops import apply_ops, parse_op
from vedit.v2.core.schema import AssetItem, Canvas, CutItem, Refused
from vedit.v2.core.timeline import compile_timeline
from vedit.v2.ingest import ingest_media
from vedit.v2.render import render


def make_video(path, rate="30", *args, seconds=40):
    source = f"testsrc2=s=160x90:r={rate}:d={seconds}"
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", source, "-c:v", "libx264", "-preset", "ultrafast", "-g", "15", *args, path])
    return path


@pytest.fixture(scope="module")
def footage(tmp_path_factory):
    folder = tmp_path_factory.mktemp("footage")
    make_video(folder / "a30.mp4")
    make_video(folder / "a60.mp4", "60")
    make_video(folder / "a24.mp4", "24")
    make_video(folder / "a2997.mp4", "30000/1001")
    make_video(folder / "tagged.mp4", "30", "-colorspace", "bt709", "-color_range", "tv")
    media.run(["ffmpeg", "-v", "error", "-i", folder / "a60.mp4", "-c", "copy", "-video_track_timescale", "1000", folder / "coarse.mp4"])
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=red:s=160x20", "-frames:v", "1", folder / "plate.png"])
    return folder


def project(root, files, *ops, cuts=(), rate=(30, 1)):
    doc = ingest_media(files, root, "youtube")
    cuts = tuple(CutItem(f"k{i}", key, f"{key}@{a}s", f"{key}@{b}s", speed=speed) for i, (key, a, b, speed) in enumerate(cuts, 1))
    doc = replace(doc, canvas=Canvas(320, 180, *rate), cuts=cuts or doc.cuts, next_id=len(cuts or doc.cuts) + 1)
    if ops:
        doc, _ = apply_ops(doc, [parse_op(op) for op in ops], words={})
    return compile_timeline(doc, {})


@pytest.fixture
def rendered(monkeypatch):
    spans = []

    def record(t, out, *args, start, end, **kwargs):
        spans.append((start, end))
        return render(t, out, *args, start=start, end=end, **kwargs)

    monkeypatch.setattr(tiles, "render", record)
    monkeypatch.setattr(inspect, "render", record)
    return spans


def whole(t, a, b, out):
    return render(t, out, True, start=a, end=b, video_filter=f"fps={12 * t.fps / max(1, b - a)},scale=240:-2,tile=4x3")


def filter_picks(rate, lengths, folder):
    np.arange(max(lengths), dtype="<u2").tofile(folder / "index.raw")
    graph = [f"[0:v]split={len(lengths)}" + "".join(f"[i{n}]" for n in lengths)]
    outputs = []
    for n in lengths:
        graph.append(f"[i{n}]trim=end_frame={n},settb=expr=1/({rate}),setpts=N,fps={12 * float(rate) / n}[o{n}]")
        outputs += ["-map", f"[o{n}]", "-fps_mode", "passthrough", "-pix_fmt", "gray16le", "-f", "rawvideo", folder / f"{n}.raw"]
    source = ["-f", "rawvideo", "-pix_fmt", "gray16le", "-s", "1x1", "-r", str(rate), "-i", folder / "index.raw"]
    media.run(["ffmpeg", "-v", "error", *source, "-filter_complex", ";".join(graph), *outputs])
    return {n: np.fromfile(folder / f"{n}.raw", "<u2")[:12].tolist() for n in lengths}


@pytest.mark.parametrize("rate", [Fraction(30), Fraction(30000, 1001)])
def test_sampled_frames_match_ffmpeg(tmp_path, rate):
    # Multiples of 8 put output slots exactly halfway between two frames.
    lengths = [*range(24, 80), *range(80, 900, 56), 1001, 1800, 7192, 7193, 11192]
    assert {n: tiles.sampled(n) for n in lengths} == filter_picks(rate, lengths, tmp_path)


@pytest.mark.parametrize(
    ("name", "rate", "cuts", "ops"),
    [
        ("a30", (30, 1), [("c0", 1, 19, 1), ("c0", 20.5, 39, 1)], ["text 5s Hi dur=9s", "transition k1:k2 dip dur=2s color=white"]),
        ("a60", (30, 1), [("c0", 1.05, 39, 1)], ["zoom k1 1.5"]),
        ("a60", (30, 1), [("c0", 1, 39.7, 1.25)], []),
        ("a30", (30000, 1001), [("c0", 2 * i, 2 * i + 1.9, 1) for i in range(20)], []),
        ("a2997", (30, 1), [("c0", 0, 14, 1), ("c0", 15, 29, 1), ("c0", 30, 39, 1)], []),
        ("a24", (30, 1), [("c0", 1, 39, 1)], []),
        ("a30", (30, 1), [("c0", 1, 19, 1.1), ("c0", 20, 39, 1.1)], []),
    ],
)
def test_span_renders_only_shown_frames(tmp_path, footage, rendered, name, rate, cuts, ops):
    t = project(tmp_path, [footage / f"{name}.mp4"], *ops, cuts=cuts, rate=rate)
    out = inspect.look_span(t, 0.4, t.frames / t.fps + 5, tmp_path / "out")
    a = round(0.4 * t.fps)
    assert [end - 1 for _, end in sorted(rendered)] == [a + n for n in tiles.sampled(t.frames - a)]
    if rate[1] == 1:
        assert sum(end - start for start, end in rendered) <= 48
    assert out.name == f"span-{a}-{t.frames}.png"
    assert out.read_bytes() == whole(t, a, t.frames, tmp_path / "whole.png").read_bytes()
    assert [p.name for p in out.parent.iterdir()] == [out.name]


def test_uncertain_frames_start_at_the_cut(tmp_path, footage):
    # 60 fps frames do not land evenly on millisecond time stamps.
    t = project(tmp_path, [footage / "coarse.mp4"], cuts=[("c0", 1 + 3 * i, 3.9 + 3 * i, 1) for i in range(12)])
    plan = tiles._plan(t, 0, t.frames)
    assert plan and {first for first, _ in plan} <= {s.start_frame for s in t.shots}
    out = tmp_path / "out.png"
    assert tiles.render_tiles(t, 0, t.frames, out)
    assert out.read_bytes() == whole(t, 0, t.frames, tmp_path / "whole.png").read_bytes()


def test_short_span_renders_whole(tmp_path, footage, rendered):
    t = project(tmp_path, [footage / "a30.mp4"])
    for a, b in ((30, 31), (30, 41), (30, 90)):
        rendered.clear()
        out = inspect.look_span(t, a / 30, b / 30, tmp_path / "out")
        assert rendered == [(a, b)]
        assert Image.open(out).size == (960, 408)
    with pytest.raises(Refused, match="Empty inspection range"):
        inspect.look_span(t, 3, 3, tmp_path / "out")


@pytest.mark.parametrize("case", ["cursor", "colour", "late plate", "animated image"])
def test_unproven_span_renders_whole(tmp_path, footage, rendered, case):
    files, cuts, ops = [footage / "a30.mp4"], [("c0", 0, 40, 1)], []
    if case == "cursor":
        ops = ["zoom k1 1.5 follow=cursor"]
    elif case == "colour":
        files.append(footage / "tagged.mp4")
        cuts = [("c0", 0, 20, 1), ("c1", 0, 20, 1)]
    elif case == "animated image":
        plate = tmp_path / "plate.png"
        media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=160x90:r=5:d=5", "-f", "apng", plate])
        ops = [f"place f0 {plate} to=f1200"]
    else:
        # Every tile would decode the plate from its start.
        plate = make_video(tmp_path / "plate.mp4", seconds=5)
        ops = [f"place 0s {plate} to=f1200 cue=60s"]
    t = project(tmp_path, files, *ops, cuts=cuts)
    inspect.look_span(t, 0, 40, tmp_path / "out")
    assert rendered == [(0, t.frames)]


@pytest.mark.parametrize("missing", ["source", "plate"])
def test_missing_file_reports_the_whole_render_error(tmp_path, footage, missing):
    paths = {"source": tmp_path / "gone.mp4", "plate": tmp_path / "gone.png"}
    paths["source"].write_bytes((footage / "a30.mp4").read_bytes())
    paths["plate"].write_bytes((footage / "plate.png").read_bytes())
    # The plate covers no tile, so the tiles alone would hide that it is missing.
    t = project(tmp_path, [paths["source"]], f"place f60 {paths['plate']} to=f90")
    paths[missing].unlink()
    errors = []
    for look in (lambda: inspect.look_span(t, 0, 40, tmp_path), lambda: whole(t, 0, t.frames, tmp_path / "whole.png")):
        with pytest.raises(media.ToolFailed) as exc:
            look()
        errors.append(re.sub(r"0x[0-9a-f]+", "", str(exc.value)))
    assert errors[0] == errors[1] and paths[missing].name in errors[0]


def audio_only(path):
    path.unlink()
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=2", path])


@pytest.mark.parametrize("name", ["plate.png", "plate.mp4", "audio.mp4"])
def test_broken_plate_between_tiles_reports_the_whole_render_error(tmp_path, footage, name):
    plate = tmp_path / name
    plate.write_bytes(
        (footage / "plate.png").read_bytes() if name == "plate.png" else make_video(tmp_path / "ok.mp4", seconds=2).read_bytes()
    )
    t = project(tmp_path, [footage / "a30.mp4"], f"place f60 {plate} to=f90")
    assert tiles._plan(t, 0, t.frames)
    if name == "audio.mp4":
        audio_only(plate)
    else:
        plate.write_bytes(b"bad")
    with pytest.raises(media.ToolFailed):
        whole(t, 0, t.frames, tmp_path / "whole.png")
    with pytest.raises(media.ToolFailed):
        inspect.look_span(t, 0, 40, tmp_path)


def test_source_without_a_tile_is_not_scanned(tmp_path, footage, monkeypatch):
    t = project(tmp_path, [footage / "a30.mp4", footage / "a60.mp4"], cuts=[("c0", 0, 2, 1), ("c1", 0, 0.2, 1), ("c0", 2, 39, 1)])
    seen = {}
    real = tiles._probe

    def record(src, windows):
        info = real(src, windows)
        seen[Path(src.media).name] = len(windows), len(info.packets)
        return info

    monkeypatch.setattr(tiles, "_probe", record)
    assert tiles._plan(t, 0, t.frames)
    assert seen["a60.mp4"][0] == 0 and seen["a60.mp4"][1] <= 1 and seen["a30.mp4"][0] > 0


def test_parallel_order_limit_and_first_error(monkeypatch):
    monkeypatch.setattr(media, "_cpus", lambda: 2)
    lock, active, peak = threading.Lock(), 0, 0

    def work(i):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.02 if i % 2 else 0.05)
        with lock:
            active -= 1
        if i in (5, 6):
            raise ValueError(i)
        return i

    assert media.parallel(work, range(5)) == list(range(5))
    assert peak == 2
    with pytest.raises(ValueError, match="5"):
        media.parallel(work, range(4, 20))


def test_parallel_stop_kills_only_its_children(monkeypatch):
    monkeypatch.setattr(media, "_cpus", lambda: 2)
    started = []
    sleep = [sys.executable, "-c", "import time; time.sleep(60)"]
    other = threading.Thread(target=lambda: pytest.raises(media.ToolFailed, media.run, sleep), daemon=True)
    other.start()
    while not media._LIVE_PGIDS:
        time.sleep(0.01)
    (survivor,) = media._LIVE_PGIDS

    def work(i):
        started.append(i)
        if i == 0:
            while len(media._LIVE_PGIDS) < 2:
                time.sleep(0.01)
            raise SystemExit(143)
        media.run(sleep)

    begin = time.monotonic()
    with pytest.raises(SystemExit):
        media.parallel(work, range(30))
    assert time.monotonic() - begin < 30 and len(started) < 6
    assert set(media._LIVE_PGIDS) == {survivor}
    media.kill_all()
    other.join(5)
    assert not other.is_alive()


def test_sigterm_stops_storyboard(tmp_path, footage):
    cuts = [("c0", i, i + 1, 1) for i in range(24)]
    t = project(tmp_path, [footage / "a30.mp4"], cuts=cuts)
    log = tmp_path / "started"
    tool = tmp_path / "bin/ffmpeg"
    tool.parent.mkdir()
    tool.write_text(f"#!/bin/sh\necho $$ >> {log}\nexec sleep 60\n")
    tool.chmod(0o755)
    script = (
        "import os, sys; os.environ['PATH'] = sys.argv[1] + ':' + os.environ['PATH']; os.environ['VE_RENDER_BIN'] = '/nonexistent'\n"
        "sys.argv = ['ve', 'look', 'storyboard']; from vedit.v2.cli import main; sys.exit(main())"
    )
    from vedit.v2.core.schema import CommitInfo
    from vedit.v2.store import load, save

    save(tmp_path, replace(t.doc, rev=load(tmp_path).rev + 1), CommitInfo("init", "now"))
    proc = subprocess.Popen([sys.executable, "-c", script, tool.parent], cwd=tmp_path, stdout=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 60
        while not log.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        proc.terminate()
        output, _ = proc.communicate(timeout=30)
        assert proc.returncode == 143, output
    finally:
        proc.kill()
    pids = log.read_text().split()
    assert 1 <= len(pids) <= 2 * media.MAX_WORKERS
    assert not [pid for pid in pids if Path(f"/proc/{pid}").exists()]


@pytest.mark.parametrize("uses_ve_render", [True, False])
def test_storyboard_keeps_ve_render_serial(tmp_path, footage, monkeypatch, uses_ve_render):
    t = project(tmp_path, [footage / "a30.mp4"], cuts=[("c0", i, i + 1, 1) for i in range(4)])
    calls = []

    def fake(_t, out, _proxy, *, backend="auto", start, **kwargs):
        calls.append((backend, threading.current_thread() is threading.main_thread(), kwargs.get("decoder_threads", 0)))
        Image.new("RGB", (160, 90)).save(out)
        return out

    monkeypatch.setattr(inspect, "render", fake)
    monkeypatch.setattr(inspect, "auto_klippt", lambda _: uses_ve_render)
    inspect.storyboard(t, tmp_path)
    assert calls == [("auto", True, 0) if uses_ve_render else ("ffmpeg", False, 1)] * 4


def test_source_sheet_reports_first_failed_tile(tmp_path, footage, monkeypatch):
    t = project(tmp_path, [footage / "a30.mp4"])
    real, commands = media.run, []

    def fail(args, **kwargs):
        commands.append(args)
        if float(args[args.index("-ss") + 1]) >= 3:
            raise media.ToolFailed("broken")
        return real(args, **kwargs)

    monkeypatch.setattr(media, "run", fail)
    with pytest.raises(Refused, match=r"^Cannot extract c0@3\.00s$") as exc:
        inspect.look_source(t, "c0@0s-12s", tmp_path)
    assert exc.value.fix == "ve check" and isinstance(exc.value.__cause__, media.ToolFailed)
    assert all(args[args.index("-threads") + 1] == "1" and args.index("-threads") < args.index("-i") for args in commands)


@pytest.mark.parametrize(("rate", "cut"), [("24", 39), ("5", 39.81)])
def test_segment_past_the_last_frame_renders_whole(tmp_path, rendered, rate, cut):
    # The first segment starts after the source's last frame but before its end, so it gives no frames and the rest move up.
    src = make_video(tmp_path / f"a{rate}.mp4", rate)
    t = project(tmp_path, [src], cuts=[("c0", cut, 40, 1), ("c0", 0, 36, 1)])
    a = 29 if rate == "24" else 1
    out = inspect.look_span(t, a / t.fps, 40, tmp_path / "out")
    assert out.read_bytes() == whole(t, a, t.frames, tmp_path / "whole.png").read_bytes()
    assert rendered == [(a, t.frames)]


@pytest.mark.parametrize("broken", ["bytes", "audio", "folder", "url"])
def test_broken_matte_between_tiles_reports_the_whole_render_error(tmp_path, footage, broken, monkeypatch):
    matte = tmp_path / "matte.mkv"
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=white:s=320x180:r=30:d=1,format=gray", "-c:v", "ffv1", matte])
    name = str(matte)
    if broken == "url":
        # FFmpeg opens ./file:matte.mkv literally, but Path drops the ./ and FFprobe would read file:matte.mkv as matte.mkv.
        monkeypatch.chdir(tmp_path)
        (tmp_path / "file:matte.mkv").write_bytes(matte.read_bytes())
        name = "./file:matte.mkv"
    assets = {"red": AssetItem(str(footage / "plate.png"), "png", ""), "alpha-1-400-420": AssetItem(name, "alpha", "", "400-420")}
    t = project(tmp_path, [footage / "a30.mp4"])
    # Two cutouts share one matte, which is read once.
    places = [parse_op("place f400 red depth=behind to=f410"), parse_op("place f410 red depth=behind to=f420")]
    doc, _ = apply_ops(replace(t.doc, assets=assets), places, words={})
    t = compile_timeline(doc, {})
    probes = []
    real = tiles.probe
    monkeypatch.setattr(tiles, "probe", lambda path: probes.append(path) or real(path))
    if broken != "url":
        assert tiles._plan(t, 0, t.frames)
        assert probes.count(matte) == 1
    if broken == "url":
        (tmp_path / "file:matte.mkv").write_bytes(b"bad")
    elif broken == "audio":
        audio_only(matte)
    elif broken == "folder":
        matte.unlink()
        matte.mkdir()
    else:
        matte.write_bytes(b"bad")
    # No tile falls in f400-f420, so the tiles alone would never read the matte.
    assert not any(400 <= f < 420 for f in tiles.sampled(t.frames))
    with pytest.raises(media.ToolFailed):
        whole(t, 0, t.frames, tmp_path / "whole.png")
    with pytest.raises(media.ToolFailed):
        inspect.look_span(t, 0, 40, tmp_path / "out")


def test_camera_without_a_picture_between_tiles_reports_the_whole_render_error(tmp_path, footage):
    cam = make_video(tmp_path / "cam.mp4")
    t = project(tmp_path, [footage / "a30.mp4", cam], cuts=[("c0", 0, 13, 1), ("c0", 14, 14.5, 1), ("c0", 15, 39, 1)])
    sources = {"c0": replace(t.doc.sources["c0"], group="g"), "c1": replace(t.doc.sources["c1"], role="camera", group="g")}
    doc, _ = apply_ops(replace(t.doc, sources=sources), [parse_op("layout k2 inset-br")], words={})
    t = compile_timeline(doc, {})
    # The inset segment f390-f405 holds no tile, so only the whole render opens the camera.
    assert not any(390 <= f < 405 for f in tiles.sampled(t.frames)) and tiles._plan(t, 0, t.frames)
    audio_only(cam)
    with pytest.raises(media.ToolFailed):
        whole(t, 0, t.frames, tmp_path / "whole.png")
    with pytest.raises(media.ToolFailed):
        inspect.look_span(t, 0, 40, tmp_path / "out")


@pytest.mark.parametrize("text", ["\x01x", "\x85x"])
def test_caption_that_cannot_be_laid_out_between_tiles_reports_the_whole_render_error(tmp_path, footage, text):
    # A control character picks a font FreeType cannot size, or one that raqm cannot lay out.
    t = project(tmp_path, [footage / "a30.mp4"], f"text f400 '{text}' to=f420")
    assert not any(400 <= f < 420 for f in tiles.sampled(t.frames))
    errors = []
    for look in (lambda: inspect.look_span(t, 0, 40, tmp_path / "out"), lambda: whole(t, 0, t.frames, tmp_path / "whole.png")):
        with pytest.raises((Refused, RuntimeError)) as exc:
            look()
        errors.append((type(exc.value), str(exc.value)))
    assert errors[0] == errors[1]


def test_stopped_tile_render_stops_look_span(tmp_path, footage, monkeypatch):
    # A tile killed from outside, for example by the OOM killer, must not start the much longer whole render.
    t = project(tmp_path, [footage / "a30.mp4"])
    assert tiles._plan(t, 0, t.frames)
    whole_renders = []

    def stopped(*args, **kwargs):
        raise media.ToolStopped("ffmpeg exited -9", returncode=-9)

    monkeypatch.setattr(tiles, "render", stopped)
    monkeypatch.setattr(inspect, "render", lambda *args, **kwargs: whole_renders.append(args))
    with pytest.raises(media.ToolStopped):
        inspect.look_span(t, 0, 40, tmp_path / "out")
    assert not whole_renders and not list((tmp_path / "out").glob("*.png"))


def test_plate_name_ffmpeg_reads_as_a_url_reports_the_whole_render_error(tmp_path, footage, monkeypatch):
    # FFmpeg opens x:plate.png with protocol x, not the local file of that name. Only the whole render would notice.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "x:plate.png").write_bytes((footage / "plate.png").read_bytes())
    t = project(tmp_path, [footage / "a30.mp4"], "place f400 x:plate.png to=f420")
    assert not any(400 <= f < 420 for f in tiles.sampled(t.frames))
    with pytest.raises(media.ToolFailed):
        whole(t, 0, t.frames, tmp_path / "whole.png")
    with pytest.raises(media.ToolFailed):
        inspect.look_span(t, 0, 40, tmp_path / "out")


@pytest.mark.parametrize("rate", ["30", "30000/1001"])
def test_source_sheet_decodes_shared_keyframe_once(tmp_path, monkeypatch, rate):
    src = make_video(tmp_path / "long.mp4", rate, "-g", "2000", "-bf", "3", seconds=36)
    t = project(tmp_path, [src])
    target = "c0@6.13s-35.13s"
    paste, pictures = Image.Image.paste, []

    def capture(sheet, tile, *args, **kwargs):
        pictures.append((tile.size, tile.mode, tile.tobytes()))
        return paste(sheet, tile, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "paste", capture)
    real, decodes = media.run, []

    def record(args, **kwargs):
        if args[0] == "ffmpeg":
            decodes.append(args)
        return real(args, **kwargs)

    monkeypatch.setattr(media, "run", record)
    actual = inspect.look_source(t, target, tmp_path / "batch")
    assert len(decodes) == 1

    def no_index(args, **kwargs):
        if args[0] == "ffprobe":
            raise media.ToolFailed("unavailable")
        return record(args, **kwargs)

    monkeypatch.setattr(media, "run", no_index)
    reference = inspect.look_source(t, target, tmp_path / "single")
    assert len(pictures) == 58
    assert pictures[:29] == pictures[29:]
    assert len(decodes) == 1 + actual["tiles"]
    assert Path(actual["path"]).read_bytes() == Path(reference["path"]).read_bytes()


def test_source_batch_skips_different_keyframes(footage, monkeypatch):
    real = media.run

    def probe_only(args, **kwargs):
        assert args[0] == "ffprobe"
        return real(args, **kwargs)

    monkeypatch.setattr(media, "run", probe_only)
    assert inspect._source_batch(str(footage / "a30.mp4"), list(range(30)), "scale=256:144") is None


def test_source_batch_missing_frame_retries_individual_seeks(tmp_path, monkeypatch):
    src = make_video(tmp_path / "long.mp4", "30", "-g", "2000", seconds=25)
    t = project(tmp_path, [src])
    real, seeks, batches = media.run, [], []

    def incomplete(args, **kwargs):
        result = real(args, **kwargs)
        if "-frame_pts" in args:
            batches.append(args)
            (Path(args[-1]).parent / "0.png").unlink()
        elif args[0] == "ffmpeg":
            seeks.append(float(args[args.index("-ss") + 1]))
        return result

    monkeypatch.setattr(media, "run", incomplete)
    inspect.look_source(t, "c0", tmp_path)
    assert len(batches) == 1
    assert sorted(seeks) == list(range(25))


def test_source_batch_does_not_retry_stopped_decode(tmp_path, monkeypatch):
    src = make_video(tmp_path / "long.mp4", "30", "-g", "2000", seconds=25)
    t = project(tmp_path, [src])
    real = media.run

    def stop(args, **kwargs):
        if args[0] == "ffmpeg":
            assert "-frame_pts" in args
            raise media.ToolStopped("cancelled")
        return real(args, **kwargs)

    monkeypatch.setattr(media, "run", stop)
    with pytest.raises(media.ToolStopped, match="cancelled"):
        inspect.look_source(t, "c0", tmp_path)
