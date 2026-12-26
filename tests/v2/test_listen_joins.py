import errno
import json
import os
import signal
import sys
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from vedit import media
from vedit.v2 import inspect
from vedit.v2.cli import main
from vedit.v2.core.schema import CutItem, ProjectDoc, SourceTrack
from vedit.v2.core.timeline import compile_timeline


@pytest.fixture
def ve(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    def invoke(*args, code=0):
        monkeypatch.setattr(sys, "argv", ["ve", *args])
        status = main()
        output = json.loads(capsys.readouterr().out)
        assert status == code, output
        return output.get("data", output)

    media.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=s=160x90:r=30:d=14",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=14",
            "-af",
            "volume=0:enable='lt(t,4)+gte(t,11)'",
            "-c:a",
            "pcm_s16le",
            "a.mkv",
        ]
    )
    invoke("init", "a.mkv", "--preset", "short")
    invoke("do", "edge k1 start c0@2s", "edge k1 end c0@4s", "keep c0@11s c0@14s")
    return invoke


def samples(path):
    with wave.open(path) as wav:
        assert wav.getparams()[:3] == (1, 2, 24000)
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")


def test_packet(ve):
    words = [dict(startSec=s, endSec=s + 0.2, text=w) for s, w in [(1, "excluded"), (3, "hello"), (5, "again"), (10, "and"), (12, "bye")]]
    Path("words.json").write_text(json.dumps(dict(words=words)))
    ve("do", "words c0 words.json")
    with patch.object(inspect, "render", wraps=inspect.render) as render:
        result = ve("listen", "joins", "j1")
        assert render.call_count == 1
        assert render.call_args.kwargs["end"] == 4 * render.call_args.args[0].fps
    (row,) = result["joins"]
    assert json.loads(Path(result["index"]).read_text()) == [row]
    assert row["words"] == dict(kept_left="hello", cut_after="again and", cut_before="again and", kept_right="bye")
    assert row["cut_at_s"] == row["audio_cut_at_s"] == 2
    assert row["left_edge_s"] == 4 and row["right_edge_s"] == 11
    assert row["left_cut_at_s"] == row["right_cut_at_s"] == 3
    assert [Path(row[key]).name for key in ("clip_wav", "left_raw_wav", "right_raw_wav")] == ["j1.wav", "j1-left.wav", "j1-right.wav"]
    left = samples(row["left_raw_wav"])
    assert len(left) == 10 * 24000 and not left[: 2 * 24000].any()
    assert np.max(left[9 * 24000 :]) > 1000
    assert len(samples(row["right_raw_wav"])) == 5 * 24000
    clip = samples(row["clip_wav"])
    assert len(clip) == 4 * 24000 and not clip[3 * 24000 :].any()


def test_bulk(ve):
    ve("do", "keep c0@0s c0@1s")
    with patch.object(inspect, "render", wraps=inspect.render) as render:
        result = ve("listen", "joins")
        assert render.call_count == 1 and render.call_args.kwargs == {"backend": "ffmpeg"}
    assert result["total"] == 2 and not result["truncated"]
    assert json.loads(Path(result["index"]).read_text()) == result["joins"]
    with wave.open(result["reel"]) as reel:
        assert reel.getparams()[:4] == (2, 2, 48000, 153600)
    assert [len(samples(r["clip_wav"])) for r in result["joins"]] == [96000, 96000]
    assert ve("listen", "joins", "2")["joins"][0]["join"] == "j2"
    for target in ("j99", "j0", "k1"):
        error = ve("listen", "joins", target, code=2)
        assert error["code"] == "REFUSED" and error["fix"] == "ve show cuts"


@pytest.mark.parametrize("lead,trail,expected", [(0.25, 0, 1.75), (0, 0.25, 2.25)])
def test_shifted_boundary(ve, lead, trail, expected):
    ve("do", f"pace k1 trail={trail}", f"pace k2 lead={lead}")
    row = ve("listen", "joins", "1")["joins"][0]
    assert row["cut_at_s"] == 2 and row["audio_cut_at_s"] == expected
    assert row["left_edge_s"] == 2 + expected and row["right_edge_s"] == 9 + expected


def test_slate_and_offsets(tmp_path):
    audio = tmp_path / "voice.wav"
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=4", audio])
    doc = ProjectDoc(
        sources={
            "s": SourceTrack("s", "screen", "screen", duration_s=10, group="a"),
            "mic": SourceTrack("mic", "microphone", str(audio), offset_s=1, duration_s=4, audio=True, group="a"),
            "dialogue": SourceTrack("dialogue", "dialogue", str(audio), offset_s=0.5, duration_s=4, audio=True),
            "title": SourceTrack("title", "screen", "title", duration_s=2),
        },
        cuts=(CutItem("k1", "s", "1s", "3s"), CutItem("k2", "title", "0s", "1s"), CutItem("k3", "s", "4s", "5s", dialogue_offset_s=2)),
    )
    a, b = inspect.listen_joins(compile_timeline(doc, {}), tmp_path)["joins"]
    assert a["right_raw_wav"] is b["left_raw_wav"] is None
    assert a["left_track"] == "mic" and a["left_cut_at_s"] == 2
    assert b["right_track"] == "dialogue" and b["right_cut_at_s"] == 1.5
    assert len(samples(a["left_raw_wav"])) == 4 * 24000


def test_bulk_index_is_complete(tmp_path, monkeypatch):
    def silence(t, dest, **kwargs):
        with wave.open(str(dest), "wb") as wav:
            wav.setparams((2, 2, 48000, 0, "NONE", ""))
            wav.writeframes(bytes(round(t.frames / t.fps * 48000) * 4))

    monkeypatch.setattr(inspect, "render", silence)
    monkeypatch.setattr(inspect, "_packet_audio", lambda *args: str(args[-1]))
    doc = ProjectDoc(
        sources={"s": SourceTrack("s", "screen", "screen", duration_s=1)},
        cuts=tuple(CutItem(f"k{i + 1}", "s", "0s", "0.1s") for i in range(102)),
    )
    result = inspect.listen_joins(compile_timeline(doc, {}), tmp_path)
    assert result["total"] == 101 and result["truncated"] and len(result["joins"]) == 100
    assert json.loads(Path(result["index"]).read_text())[100]["join"] == "j101"


def test_batched_packets_match_independent_seeks(tmp_path):
    # Different rates, offsets and end clipping across a full batch and its tail.
    sources = [tmp_path / f"{rate}.wav" for rate in (44100, 48000)]
    for source in sources:
        media.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"sine=f={source.stem[:3]}:r={source.stem}:d=1",
                "-metadata",
                f"title=Tone {source.stem}",
                "-metadata",
                f"artist=Artist {source.stem}",
                "-metadata",
                f"comment=Recorded at {source.stem}",
                source,
            ]
        )
    packets = [(sources[i % 2], i / 19, 0.237, tmp_path / f"clip{i}.wav") for i in range(17)]
    with patch.object(media, "run", wraps=media.run) as run:
        inspect._write_packets(packets)
        assert run.call_count == 2
    for source, start, duration, dest in packets:
        reference = tmp_path / "reference.wav"
        media.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-ss",
                str(start),
                "-i",
                source,
                "-t",
                str(duration),
                "-vn",
                "-ar",
                "24000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                reference,
            ]
        )
        np.testing.assert_array_equal(samples(str(dest)), samples(str(reference)))
        assert dest.read_bytes() == reference.read_bytes()


@pytest.mark.parametrize("case", ["misleading_extension", "file_url", "replaced_before_open"])
def test_packet_preserves_default_audio_stream(tmp_path, monkeypatch, case):
    # A misleading extension must not force selection of the silent first track.
    source = tmp_path / "video.wav"
    media.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=d=1",
            "-f",
            "lavfi",
            "-i",
            "sine=d=1",
            "-map",
            "0:a",
            "-map",
            "1:a",
            "-disposition:a:0",
            "0",
            "-disposition:a:1",
            "default",
            "-c:a",
            "pcm_s16le",
            "-f",
            "matroska",
            source,
        ]
    )
    if case == "file_url":
        # FFmpeg strips file: and reads the two-track container, even when a literal WAV exists.
        monkeypatch.chdir(tmp_path)
        source = Path("file:video.wav")
        media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=1", tmp_path / source])
    elif case == "replaced_before_open":
        replacement = source.rename(tmp_path / "replacement.mkv")
        media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anullsrc=d=1", source])
        run = media.run

        def replace_before_open(args):
            if replacement.exists():
                replacement.replace(source)
            return run(args)

        monkeypatch.setattr(media, "run", replace_before_open)
    outputs = [tmp_path / f"{i}.wav" for i in range(2)]
    inspect._write_packets([(source, 0, 0.5, dest) for dest in outputs])
    assert all(samples(str(dest)).any() for dest in outputs)


def test_packet_batch_respects_open_file_limit(tmp_path):
    source = tmp_path / "tone.wav"
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=1", source])
    # Change the soft limit only in the child that launches FFmpeg.
    script = """
import resource
from pathlib import Path
from vedit.v2.inspect import _write_packets

_, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (32, hard))
_write_packets([(Path("tone.wav"), 0, 0.5, Path(f"clip{i}.wav")) for i in range(16)])
"""
    media.run([sys.executable, "-c", script], cwd=tmp_path)
    for i in range(16):
        assert len(samples(str(tmp_path / f"clip{i}.wav"))) == 12000


def test_indeterminate_limit_keeps_normal_batches(tmp_path):
    source = tmp_path / "tone.wav"
    source.write_bytes(b"RIFF0000WAVE")
    with patch.object(inspect.os, "sysconf", return_value=-1), patch.object(media, "run") as run:
        inspect._write_packets([(source, 0, 0.5, tmp_path / f"{i}.wav") for i in range(17)])
    assert [call.args[0].count("-i") for call in run.call_args_list] == [16, 1]


def test_packet_batch_recovers_when_ffmpeg_cannot_start_threads(tmp_path, monkeypatch):
    source = tmp_path / "tone.wav"
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=1", source])
    packets = [(source, i / 10, 0.5, tmp_path / f"clip{i}.wav") for i in range(3)]
    run = media.run

    def constrained(args):
        if args.count("-i") > 1:
            packets[0][-1].write_bytes(b"partial")
            raise media.ToolFailed("ffmpeg exited 245: pthread_create() failed: Resource temporarily unavailable")
        return run(args)

    monkeypatch.setattr(media, "run", constrained)
    inspect._write_packets(packets)
    for _, start, _, dest in packets:
        ref = tmp_path / "solo.wav"
        run(["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-i", source, "-t", "0.5", "-ar", "24000", "-ac", "1", ref])
        assert dest.read_bytes() == ref.read_bytes()


def test_packet_batch_never_retries_cancellation(tmp_path):
    source = tmp_path / "tone.wav"
    source.write_bytes(b"RIFF0000WAVE")
    packets = [(source, 0, 0.5, tmp_path / f"clip{i}.wav") for i in range(2)]
    with patch.object(media, "run", side_effect=media.ToolStopped("cancelled")) as run, pytest.raises(media.ToolStopped):
        inspect._write_packets(packets)
    assert run.call_count == 1


def test_packet_failure_stops_at_first_bad_clip(tmp_path):
    source = tmp_path / "tone.wav"
    source.write_bytes(b"RIFF0000WAVE")
    packets = [(source, 0, 0.5, tmp_path / f"clip{i}.wav") for i in range(3)]
    errors = [media.ToolFailed("batch failed"), media.ToolFailed("bad clip")]
    with patch.object(media, "run", side_effect=errors) as run, pytest.raises(media.ToolFailed, match="bad clip"):
        inspect._write_packets(packets)
    assert run.call_count == 2


def test_packet_batch_exceeds_argument_limit(tmp_path):
    source = tmp_path / "tone.wav"
    source.write_bytes(b"RIFF0000WAVE")
    packets = [(source, 0, 0.5, tmp_path / f"clip{i}.wav") for i in range(3)]
    with patch.object(media, "run", side_effect=[OSError(errno.E2BIG, "Argument list too long"), None, None, None]) as run:
        inspect._write_packets(packets)
    assert [call.args[0][-1] for call in run.call_args_list[1:]] == [p[-1] for p in packets]

    with patch.object(media, "run", side_effect=PermissionError()) as run, pytest.raises(PermissionError):
        inspect._write_packets(packets)
    assert run.call_count == 1


@pytest.mark.parametrize("protocol", ["file", "concat"])
def test_raw_join_keeps_explicit_local_source(tmp_path, monkeypatch, protocol):
    monkeypatch.chdir(tmp_path)
    local = f"./{protocol}:take.wav"
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=4", local])
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anullsrc=d=4", "take.wav"])
    doc = ProjectDoc(
        sources={"s": SourceTrack("s", "screen", local, duration_s=4, audio=True)},
        cuts=(CutItem("k1", "s", "0s", "1s"), CutItem("k2", "s", "2s", "3s")),
    )
    row = inspect.listen_joins(compile_timeline(doc, {}), tmp_path)["joins"][0]
    assert samples(row["left_raw_wav"]).any()
    assert samples(row["right_raw_wav"]).any()


def test_packet_header_rejects_replacement_pipe(tmp_path, monkeypatch):
    source = tmp_path / "take.wav"
    source.write_bytes(b"RIFF0000WAVE")
    is_file = Path.is_file

    def swap(path):
        result = is_file(path)
        if path == source:
            path.unlink()
            os.mkfifo(path)
        return result

    def timeout(*_):
        pytest.fail("Join review blocked opening a replacement pipe")

    monkeypatch.setattr(Path, "is_file", swap)
    previous = signal.signal(signal.SIGALRM, timeout)
    try:
        signal.alarm(2)
        with patch.object(media, "run") as run, pytest.raises(inspect.Refused, match="Audio input changed"):
            inspect._write_packets([(source, 0, 0.5, tmp_path / "clip.wav")])
        run.assert_not_called()
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def test_paired_raw_join_uses_the_same_camera_stream_as_the_mix(tmp_path):
    camera = tmp_path / "camera.mkv"
    # The first stream carries voice. The container marks a silent second stream as default.
    media.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=s=160x90:r=30:d=4",
            "-f",
            "lavfi",
            "-i",
            "sine=f=660:d=4",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=d=4",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-map",
            "2:a",
            "-disposition:a:0",
            "0",
            "-disposition:a:1",
            "default",
            "-c:a",
            "pcm_s16le",
            camera,
        ]
    )
    doc = ProjectDoc(
        over={"paired_audio": True},
        sources={
            "s": SourceTrack("s", "screen", "screen", duration_s=4, group="a"),
            "cam": SourceTrack("cam", "camera", str(camera), duration_s=4, width=160, height=90, audio=True, group="a"),
        },
        cuts=(CutItem("k1", "s", "0s", "1s"), CutItem("k2", "s", "2s", "3s")),
    )
    row = inspect.listen_joins(compile_timeline(doc, {}), tmp_path)["joins"][0]
    assert row["left_track"] == row["right_track"] == "cam"
    for key in ("clip_wav", "left_raw_wav", "right_raw_wav"):
        assert np.argmax(np.abs(np.fft.rfft(samples(row[key])[:24000]))) == 660
