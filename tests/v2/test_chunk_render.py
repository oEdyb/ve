import json
import os
import shutil
import sys
from fractions import Fraction
from pathlib import Path

import pytest
from PIL import Image

from vedit import media
from vedit.v2 import render as renderer
from vedit.v2.cache import Cache
from vedit.v2.cli import main
from vedit.v2.core.ops import apply_ops, parse_op
from vedit.v2.core.schema import Canvas, CutItem, ProjectDoc, SourceTrack, Tracks
from vedit.v2.core.timeline import compile_timeline
from vedit.v2.probe import grid, probe, track
from vedit.v2.render import render


def test_chunk_lifecycle(project, monkeypatch, capsys):
    def ve(*args):
        monkeypatch.setattr(sys, "argv", ["ve", *args])
        status = main()
        result = json.loads(capsys.readouterr().out)
        assert status == 0, result
        return result["data"]

    def check_counts(n, mode="--proxy"):
        result = ve("render", mode, "--backend", "ffmpeg", "--out", "exports/out.mp4")
        assert result["chunks"] == dict(total=3, rendered=n, reused=3 - n)
        return Path(result["path"])

    ve("do", "remove t1", "edge k1 end c0@0.6s", "keep c0@2s c0@2.4s")
    out = check_counts(3, "--final")
    streams = probe(out).streams
    video = next(s for s in streams if s.codec_type == "video")
    assert grid(out, video) == (39, False)
    assert Fraction(video.r_frame_rate) == 30
    assert ve("check", "--final")["render_verified"]
    check_counts(3)
    ve("do", "zoom k2 1.5")
    check_counts(1)
    ve("do", "move k3 0")
    check_counts(0)
    ve("do", "audio-fx k2 gain=-4")
    check_counts(0)
    Image.new("RGB", (80, 80), "red").save("badge.png")
    ve("do", "place k1 badge.png")
    check_counts(1)
    Image.new("RGB", (90, 90), "blue").save("badge.png")
    check_counts(1)
    chunks = project / ".ve/cache/chunks"
    files = list(chunks.glob("*.mp4"))
    assert len(files) == 9
    media.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=red:s=160x90:r=30:d=10",
            "-f",
            "lavfi",
            "-i",
            "sine=duration=10",
            "-c:v",
            "libx264",
            "-shortest",
            "a.mp4",
        ]
    )
    check_counts(3)
    assert ve("cache", "gc", "--max-gb", "0")["removed_total"] >= len(files)
    assert not list(chunks.glob("*.mp4"))
    assert out.exists()


@pytest.mark.parametrize("num,den", [(30, 1), (30000, 1001)])
@pytest.mark.parametrize("held", [False, True])
def test_plate_phase(tmp_path, num, den, held):
    frames = 180 if held else 30
    plate = tmp_path / "plate.mp4"
    base = tmp_path / "base.mp4"
    for path, source in [(base, "color=black:s=160x90:r=30:d=7"), (plate, "nullsrc=s=160x90:r=15:d=1,geq=lum='30+12*N':cb=128:cr=128")]:
        media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", source, "-c:v", "libx264", path])
    doc = ProjectDoc(
        canvas=Canvas(160, 90, num, den),
        sources={"c0": SourceTrack("c0", "screen", str(base), width=160, height=90, duration_s=7)},
        cuts=(CutItem("k1", "c0", "f0", "f90"), CutItem("k2", "c0", "f90", "f180"))
        if held
        else (CutItem("k1", "c0", "f0", "f13"), CutItem("k2", "c0", "f18", "f35")),
        tracks=Tracks(overlays=(parse_op(f"place f2 {plate} to=f{frames - 2}"),)),
    )
    t = compile_timeline(doc, {})

    def levels(out):
        video = probe(out).streams[0]
        assert grid(out, video) == (frames, False)
        assert Fraction(video.r_frame_rate) == Fraction(num, den)
        return list(media.run(["ffmpeg", "-v", "error", "-i", out, "-vf", "scale=1:1,format=gray", "-f", "rawvideo", "-"]).stdout)

    direct = levels(render(t, tmp_path / "direct.mp4", backend="ffmpeg", start=0, end=frames))
    chunks = levels(render(t, tmp_path / "chunks.mp4", backend="ffmpeg"))
    assert chunks == pytest.approx(direct, abs=2)
    if held:
        assert min(chunks[90:178]) > 175
    assert chunks[13] > chunks[3] + 45


def test_encoder_failure_restarts_all_shots(tmp_path, monkeypatch):
    path = tmp_path / "source.mp4"
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=160x90:r=30:d=1", "-c:v", "libx264", path])
    doc = ProjectDoc(
        canvas=Canvas(160, 90),
        sources={"c0": SourceTrack("c0", "screen", str(path), width=160, height=90, duration_s=1)},
        cuts=(CutItem("k1", "c0", "f0", "f13"), CutItem("k2", "c0", "f13", "f30")),
    )
    timeline = compile_timeline(doc, {})
    run = media.run
    attempts = []

    def simulate(args, **kwargs):
        if args[0] == "ffmpeg":
            assert kwargs["nice"]
        if "-an" in args:
            i = args.index("-c:v") + 1
            attempts.append(args[i])
            if len(attempts) == 2:
                raise media.ToolFailed("NVENC unavailable")
            args[i] = "libx264"
            if "-cq" in args:
                args[args.index("-cq")] = "-crf"
                args[args.index("p2")] = "veryfast"
        if "concat" in args:
            assert "nvenc" not in args[args.index("-i") + 1].read_text()
        return run(args, **kwargs)

    monkeypatch.setattr(renderer, "_encoders", lambda codec: ["h264_nvenc", "libx264"])
    # Decode on the CPU, so the failure is the encoder's on any machine.
    monkeypatch.setattr(renderer, "gpu_format", lambda path: "")
    monkeypatch.setattr(media, "run", simulate)
    out = render(timeline, tmp_path / "out.mp4", backend="ffmpeg")
    assert attempts == ["h264_nvenc", "h264_nvenc", "libx264", "libx264"]
    assert grid(out, probe(out).streams[0]) == (30, False)


def test_long_shot_pieces(project, monkeypatch, capsys):
    monkeypatch.setattr("vedit.v2.render.PIECE_S", 2)

    def ve(*args):
        monkeypatch.setattr(sys, "argv", ["ve", *args])
        status = main()
        result = json.loads(capsys.readouterr().out)
        assert status == 0, result
        return result["data"]

    def rendered():
        return ve("render", "--proxy", "--backend", "ffmpeg", "--out", "exports/out.mp4")["chunks"]

    # k1 holds c0 0s-10s and splits at every 2s of source. k2 is shorter than a piece.
    assert rendered() == dict(total=6, rendered=6, reused=0)
    ve("do", "text 5s Mid dur=0.5s")
    assert rendered() == dict(total=6, rendered=1, reused=5)
    # Pieces sit on source time, so trimming either end keeps the pieces between.
    ve("do", "edge k1 end c0@9s")
    assert rendered() == dict(total=6, rendered=1, reused=5)
    ve("do", "edge k1 start c0@0.5s")
    # The text stays at 5s of the program, over other source frames now.
    assert rendered() == dict(total=6, rendered=2, reused=4)
    out = Path("exports/out.mp4")
    video = next(s for s in probe(out).streams if s.codec_type == "video")
    assert grid(out, video)[0] == round((8.5 + 0.3) * 30)


class Encoded(Exception):
    pass


def picture_frames(t, lo, hi, tmp_path, monkeypatch):
    """Hashes of the frames a chunk of [lo, hi) hands its encoder."""
    run = media.run
    found = []

    def hashes(args, **kwargs):
        if args[0] != "ffmpeg" or "-c:v" not in args:
            return run(args, **kwargs)
        args = [*args[: args.index("-r")], "-f", "framemd5", "-"]
        found.extend(line.rsplit(",", 1)[1].strip() for line in run(args).stdout.decode().splitlines() if not line.startswith("#"))
        raise Encoded

    monkeypatch.setattr(media, "run", hashes)
    try:
        renderer._span(t, tmp_path / "chunk.mp4", lo, hi, True, "libx264", chunk=True)
    except Encoded:
        pass
    finally:
        monkeypatch.setattr(media, "run", run)
    return found


@pytest.mark.parametrize(
    "screen,cam,speed,canvas",
    [
        # A 60 fps screen and a late 30 fps camera in a 30 fps project.
        ("60", "30", 1.0, (30, 1)),
        ("60", "30", 1.5, (30, 1)),
        # 29.97 against 30 ties the fps filter's rounding. Pieces must start a whole number of source frames into a segment.
        ("30000/1001", "30", 1.0, (30, 1)),
        ("25", "", 1.25, (30000, 1001)),
    ],
)
def test_pieces_match_the_whole_shot(tmp_path, monkeypatch, screen, cam, speed, canvas):
    monkeypatch.setattr(renderer, "PIECE_S", 1)
    cache = Cache(tmp_path)
    sources = {}
    for key, role, rate, offset in [("c0", "screen", screen, 0.0), ("c0.camera", "camera", cam, 0.044)]:
        if rate:
            path = tmp_path / f"{key}.mp4"
            media.run(
                ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=s=64x36:r={rate}:d=8", "-g", "300", "-c:v", "libx264", path]
            )
            sources[key] = track(cache, path, key, role, offset, "c0")
    cache.db.close()
    ops = ("layout 1.5s screen dur=1s", "zoom 2.2s 1.5 dur=1s", "text 3.4s Mid dur=0.5s", "transition k1 fade-out dur=0.5s")
    doc, _ = apply_ops(
        ProjectDoc(
            state="ingested",
            canvas=Canvas(128, 72, *canvas),
            over={"layout": "split"},
            sources=sources,
            cuts=(CutItem("k1", "c0", "c0@0.35s", "c0@7.4s", speed=speed),),
        ),
        [parse_op(op) for op in ops],
    )
    t = compile_timeline(doc, {})
    shot = t.shots[0]
    pieces = renderer._pieces(t, shot)
    assert len(pieces) > 2
    whole = picture_frames(t, shot.start_frame, shot.end_frame, tmp_path, monkeypatch)
    assert len(whole) == shot.end_frame - shot.start_frame
    assert [h for lo, hi in pieces for h in picture_frames(t, lo, hi, tmp_path, monkeypatch)] == whole


def test_uneven_frame_times_keep_the_shot_whole(tmp_path, monkeypatch):
    monkeypatch.setattr(renderer, "PIECE_S", 1)
    path = tmp_path / "a.mkv"
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=64x36:r=30:d=4", "-c:v", "libx264", path])
    cache = Cache(tmp_path)
    src = track(cache, path, "c0", "screen")
    cache.db.close()
    doc = ProjectDoc(canvas=Canvas(64, 36), sources={"c0": src}, cuts=(CutItem("k1", "c0", "c0@0s", "c0@4s"),))
    t = compile_timeline(doc, {})
    # Matroska counts in milliseconds, so 30 fps frames sit 33 or 34 ticks apart.
    assert renderer._pieces(t, t.shots[0]) == [(0, 120)]


def test_delayed_video_keeps_the_whole_shot(tmp_path, monkeypatch):
    path = tmp_path / "late.mp4"
    media.run(
        [
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=36", "-itsoffset", "1",
            "-f", "lavfi", "-i", "testsrc2=s=128x72:r=5:d=35", "-c:v", "libx264", "-c:a", "aac", path,
        ]
    )  # fmt: skip
    cache = Cache(tmp_path)
    src = track(cache, path, "c0", "screen")
    cache.db.close()
    doc = ProjectDoc(canvas=Canvas(128, 72, 5), sources={"c0": src}, cuts=(CutItem("k1", "c0", "c0@0s", "c0@35s"),))
    t = compile_timeline(doc, {})
    whole = picture_frames(t, 0, 175, tmp_path, monkeypatch)
    pieces = renderer._pieces(t, t.shots[0])
    assert len(whole) == 175
    assert [h for lo, hi in pieces for h in picture_frames(t, lo, hi, tmp_path, monkeypatch)] == whole
    assert pieces == [(0, 175)]


def test_remembered_frame_grid_is_measured_again_by_new_code(tmp_path, monkeypatch):
    path = tmp_path / "late.mp4"
    media.run(
        [
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=36", "-itsoffset", "1",
            "-f", "lavfi", "-i", "testsrc2=s=128x72:r=5:d=35", "-c:v", "libx264", "-c:a", "aac", path,
        ]
    )  # fmt: skip
    cache = Cache(tmp_path)
    src = track(cache, path, "c0", "screen")
    doc = ProjectDoc(canvas=Canvas(128, 72, 5), sources={"c0": src}, cuts=(CutItem("k1", "c0", "c0@0s", "c0@35s"),))
    t = compile_timeline(doc, {})
    try:
        # A build whose rule missed the delayed start remembered a grid for this file.
        with monkeypatch.context() as old:
            old.setattr(renderer, "_even_ticks", lambda path, rate: 15360)
            assert len(renderer._pieces(t, t.shots[0], cache)) == 2
        monkeypatch.setattr(renderer, "CODE", [*renderer.CODE, ("newer.py", 1, 1)])
        assert renderer._pieces(t, t.shots[0], cache) == [(0, 175)]
    finally:
        cache.db.close()


def test_replacing_ffprobe_in_a_running_process_measures_the_grid_again(tmp_path, monkeypatch):
    real = shutil.which("ffprobe")
    folder = tmp_path / "bin"
    folder.mkdir()
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")

    def install(version):
        # Write a new file and rename it over the old one, as a package update does.
        script = folder / "ffprobe.new"
        script.write_text(f'#!/bin/sh\n[ "$1" = -version ] && echo "{version}" && exit 0\nexec {real} "$@"\n')
        script.chmod(0o755)
        script.replace(folder / "ffprobe")

    path = tmp_path / "source.mp4"
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=128x72:r=5:d=35", "-c:v", "libx264", path])
    src = SourceTrack("c0", "screen", str(path), width=128, height=72, duration_s=35, fps_num=5, fps_den=1)
    doc = ProjectDoc(canvas=Canvas(128, 72, 5), sources={"c0": src}, cuts=(CutItem("k1", "c0", "0s", "35s"),))
    t = compile_timeline(doc, {})
    measured = []

    def count(path, rate):
        measured.append(path)
        return 10240

    monkeypatch.setattr(renderer, "_even_ticks", count)
    cache = Cache(tmp_path)
    try:
        install("ffprobe 1")
        for _ in range(2):
            assert renderer._pieces(t, t.shots[0], cache) == [(0, 150), (150, 175)]
        assert len(measured) == 1
        # Same version text, new program: still measured again.
        for version in ("ffprobe 1", "ffprobe 2"):
            install(version)
            renderer._pieces(t, t.shots[0], cache)
        assert len(measured) == 3
    finally:
        cache.db.close()


def test_ffprobe_failure_keeps_the_shot_whole_and_retries(tmp_path, monkeypatch):
    path = tmp_path / "source.mp4"
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=128x72:r=5:d=35", "-c:v", "libx264", path])
    src = SourceTrack("c0", "screen", str(path), width=128, height=72, duration_s=35, fps_num=5, fps_den=1)
    doc = ProjectDoc(canvas=Canvas(128, 72, 5), sources={"c0": src}, cuts=(CutItem("k1", "c0", "0s", "35s"),))
    t = compile_timeline(doc, {})
    run = media.run
    failure: list[Exception] = []

    def version(args, **kwargs):
        if list(args[:2]) == ["ffprobe", "-version"] and failure:
            raise failure[0]
        return run(args, **kwargs)

    monkeypatch.setattr(media, "run", version)
    renderer._ffprobe.cache_clear()
    cache = Cache(tmp_path)
    try:
        for error in (media.ToolFailed("ffprobe exited 1"), FileNotFoundError("ffprobe")):
            failure[:] = [error]
            assert renderer._pieces(t, t.shots[0], cache) == [(0, 175)]
        with monkeypatch.context() as m:
            m.setattr(renderer, "_executable", lambda name: (_ for _ in ()).throw(PermissionError(name)))
            assert renderer._pieces(t, t.shots[0], cache) == [(0, 175)]
        # Nothing was filed, and the next render asks again.
        assert cache.db.execute("SELECT count(*) FROM grids").fetchone() == (0,)
        failure.clear()
        assert renderer._pieces(t, t.shots[0], cache) == [(0, 150), (150, 175)]
        failure[:] = [media.ToolStopped("cancelled")]
        renderer._ffprobe.cache_clear()
        with pytest.raises(media.ToolStopped):
            renderer._pieces(t, t.shots[0], cache)
    finally:
        cache.db.close()
        renderer._ffprobe.cache_clear()


@pytest.mark.parametrize("program", ["missing", "not executable", "killed"])
def test_ffprobe_that_cannot_run_keeps_the_shot_whole(tmp_path, monkeypatch, program):
    path = tmp_path / "source.mp4"
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=128x72:r=5:d=35", "-c:v", "libx264", path])
    src = SourceTrack("c0", "screen", str(path), width=128, height=72, duration_s=35, fps_num=5, fps_den=1)
    doc = ProjectDoc(canvas=Canvas(128, 72, 5), sources={"c0": src}, cuts=(CutItem("k1", "c0", "0s", "35s"),))
    t = compile_timeline(doc, {})
    folder = tmp_path / "bin"
    folder.mkdir()
    # nice is on PATH, as on any Linux, so a tool that cannot start would exit 126 or 127 under it.
    (folder / "nice").symlink_to(shutil.which("nice") or "/usr/bin/nice")
    if program != "missing":
        (folder / "ffprobe").write_text("#!/bin/sh\nkill -TERM $$\n")
        (folder / "ffprobe").chmod(0o755 if program == "killed" else 0o644)
    monkeypatch.setenv("PATH", str(folder))
    renderer._ffprobe.cache_clear()
    cache = Cache(tmp_path)
    try:
        if program == "killed":
            # A stopped FFprobe is a cancellation, not an unproven grid.
            with pytest.raises(media.ToolStopped):
                renderer._pieces(t, t.shots[0], cache)
        else:
            assert renderer._pieces(t, t.shots[0], cache) == [(0, 175)]
    finally:
        cache.db.close()
        renderer._ffprobe.cache_clear()


def test_piece_grid_opens_file_urls_and_propagates_stops(tmp_path, monkeypatch):
    path = tmp_path / "source.mp4"
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=128x72:r=5:d=35", "-c:v", "libx264", path])
    src = SourceTrack("c0", "screen", f"file:{path}", width=128, height=72, duration_s=35, fps_num=5, fps_den=1)
    doc = ProjectDoc(canvas=Canvas(128, 72, 5), sources={"c0": src}, cuts=(CutItem("k1", "c0", "0s", "35s"),))
    t = compile_timeline(doc, {})
    cache = Cache(tmp_path)
    try:
        assert renderer._pieces(t, t.shots[0], cache) == [(0, 150), (150, 175)]
    finally:
        cache.db.close()

    attempts = []

    def stop(path):
        attempts.append(path)
        raise media.ToolStopped("cancelled")

    monkeypatch.setattr(renderer, "probe", stop)
    monkeypatch.setattr(renderer, "_encoders", lambda codec: ["h264_nvenc", "libx264"])
    with pytest.raises(media.ToolStopped):
        render(t, tmp_path / "out.mp4", project_dir=tmp_path / "fresh", backend="ffmpeg")
    assert attempts == [path]


def test_fresh_chunk_checks_rate_and_packets_in_one_probe(tmp_path, monkeypatch):
    src = tmp_path / "source.mp4"
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=160x90:r=30:d=1", "-c:v", "libx264", src])
    doc = ProjectDoc(
        canvas=Canvas(160, 90, 30, 1),
        sources={"c0": SourceTrack("c0", "screen", str(src), width=160, height=90, duration_s=1)},
        cuts=(CutItem("k1", "c0", "f0", "f15"),),
    )
    t = compile_timeline(doc, {})
    run = media.run
    checks = []

    def record(args, **kwargs):
        result = run(args, **kwargs)
        if args[0] == "ffprobe":
            checks.append(json.loads(result.stdout))
        return result

    monkeypatch.setattr(media, "run", record)
    renderer._span(t, tmp_path / "chunk.mp4", 0, 15, False, "libx264", chunk=True)
    assert len(checks) == 1
    assert checks[0]["streams"][0]["r_frame_rate"] == "30/1"
    assert len(checks[0]["packets"]) == 15
