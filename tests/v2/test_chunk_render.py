import json
import sys
from fractions import Fraction
from pathlib import Path

import pytest
from PIL import Image

from vedit import media
from vedit.v2.cli import main
from vedit.v2.core.ops import parse_op
from vedit.v2.core.schema import Canvas, CutItem, ProjectDoc, SourceTrack, Tracks
from vedit.v2.core.timeline import compile_timeline
from vedit.v2.probe import grid, probe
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
    from vedit.v2 import render as renderer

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
