import os
import signal
import struct
import sys
import wave
from errno import EMFILE
from subprocess import TimeoutExpired
from types import SimpleNamespace

import pytest
from msgspec.structs import replace

from vedit import media
from vedit.v2.core.audio import SystemBlend, audio_plan, sample_at
from vedit.v2.core.scene import klippt_unsupported
from vedit.v2.core.schema import CutItem, ProjectDoc, Refused, SourceTrack
from vedit.v2.core.timeline import compile_timeline
from vedit.v2.render import render


@pytest.fixture
def doc():
    screen = SourceTrack("s", "screen", "screen", duration_s=10, group="a")
    system = SourceTrack("sys", "system", "game", duration_s=10, group="a", audio=True)
    slate = replace(screen, id="title", group="")
    return ProjectDoc(
        sources={"s": screen, "sys": system, "title": slate}, cuts=(CutItem("k1", "s", "0s", "2s"), CutItem("k2", "s", "4s", "6s"))
    )


def test_system_joins(doc):
    assert sample_at(1001, 30000, 1001) == 1603202
    t = compile_timeline(doc, {})
    a, b = audio_plan(t)
    assert a.outgoing == b.incoming == SystemBlend(96000, 12000)
    assert any("system audio" in r for r in klippt_unsupported(t))
    x, y = doc.cuts
    for cut in (replace(y, start="2s"), replace(y, source="title"), replace(y, start="0s")):
        spans = audio_plan(compile_timeline(replace(doc, cuts=(x, cut)), {}))
        assert not any(s.incoming or s.outgoing for s in spans)
        if cut.start == "2s":
            assert spans[0].fade_out == spans[1].fade_in == 0
    slate = replace(y, id="k3", source="title")
    a, b = audio_plan(compile_timeline(replace(doc, cuts=(x, slate, y)), {}))
    assert not a.outgoing and not b.incoming


def test_short_speed_and_handles(doc):
    x, y = doc.cuts
    short = replace(y, end="4.4s", speed=2)
    a, b = audio_plan(compile_timeline(replace(doc, cuts=(x, short)), {}))
    assert a.outgoing == b.incoming == SystemBlend(96000, 1200)
    # 0.1 seconds of incoming media before the cut becomes 2400 samples at 2x.
    sources = {**doc.sources, "sys": replace(doc.sources["sys"], offset_s=0.1)}
    a, b = audio_plan(compile_timeline(replace(doc, sources=sources, cuts=(x, replace(y, start="0.2s", speed=2))), {}))
    assert a.outgoing == b.incoming == SystemBlend(96000, 2400)


@pytest.mark.parametrize("lead,trail,join", [(0.2, 0, 86400), (0, 0.2, 105600)])
def test_shifted_join(doc, lead, trail, join):
    x, y = doc.cuts
    cuts = (replace(x, audio_trail_s=trail), replace(y, audio_lead_s=lead))
    a, b = audio_plan(compile_timeline(replace(doc, cuts=cuts), {}))
    assert a.outgoing == b.incoming == SystemBlend(join, 10800)
    with pytest.raises(Refused, match="empty audio"):
        compile_timeline(replace(doc, cuts=(x, replace(y, audio_lead_s=2))), {})


def test_partial_envelope(doc, tmp_path):
    path = tmp_path / "tone.wav"
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=437:r=48000:d=7", path])
    t = compile_timeline(replace(doc, sources={**doc.sources, "sys": replace(doc.sources["sys"], path=str(path))}), {})

    def pcm(start, end):
        with wave.open(str(render(t, tmp_path / f"{start}.wav", start=start, end=end, backend="ffmpeg"))) as f:
            assert f.getnframes() == (end - start) * 1600
            return f.readframes(f.getnframes())

    assert pcm(58, 63) == pcm(0, 120)[58 * 6400 : 63 * 6400]


@pytest.mark.parametrize("gain", [False, True])
@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("start", [3.123456, 4.995])
def test_late_pcm_preview_seeks_and_keeps_fade_clock(doc, tmp_path, monkeypatch, channels, start, gain):
    from vedit.v2 import render as renderer
    from vedit.v2.core.ops import apply_ops, parse_op
    from vedit.v2.inspect import audio_slice

    path = tmp_path / "take.wav"
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anoisesrc=r=48000:d=8:seed=17", "-ac", str(channels), path])
    source = replace(doc.sources["sys"], path=str(path), offset_s=0.01235)
    doc = replace(doc, sources={**doc.sources, "sys": source}, cuts=(CutItem("k1", "s", "1s", "6s"),))
    if gain:
        gains = [parse_op("audio-fx k1 gain=-3dB"), parse_op("audio-fx k1 gain=2dB layer=match")]
        doc = apply_ops(replace(doc, state="ingested"), gains)[0]
    t = compile_timeline(doc, {})
    seeks = []
    original = renderer._input

    def record(args, src, at, length):
        seeks.append(at)
        original(args, src, at, length)

    monkeypatch.setattr(renderer, "_input", record)
    preview = audio_slice(t, start, 5, tmp_path / "preview")
    # Leave less than one packet ahead of the first requested sample.
    assert 1 + start - source.offset_s - 4096 / 48000 <= seeks[0] <= 1 + start - source.offset_s + 1 / 48000
    monkeypatch.setattr(renderer, "_seekable_pcm", lambda *_: False)
    reference = audio_slice(t, start, 5, tmp_path / "reference")
    assert seeks[1] < 1
    assert preview.read_bytes() == reference.read_bytes()


def test_seek_requires_complete_native_pcm(tmp_path):
    from vedit.v2.render import _seekable_pcm

    path = tmp_path / "take.wav"
    for rate, width in [(44100, 2), (48000, 3), (48000, 2)]:
        with wave.open(str(path), "wb") as wav:
            wav.setparams((1, width, rate, 0, "NONE", ""))
            wav.writeframes(bytes(width * 200))
        assert _seekable_pcm(path, 200) == (rate == 48000 and width == 2)
        assert not _seekable_pcm(path, 201)
    path.write_bytes(path.read_bytes()[:-1])
    assert not _seekable_pcm(path, 200)
    path.write_bytes(b"RIFF")
    assert not _seekable_pcm(path, 1)
    assert not _seekable_pcm(tmp_path / "missing.wav", 1)


@pytest.mark.parametrize("speed, effect", [(1.5, None), (1, "audio-fx 2s gain=-3 dur=1s"), (1, "audio-fx k1 gain=-3 ramp=3s")])
def test_preview_keeps_history_for_tempo_and_gain(doc, tmp_path, monkeypatch, speed, effect):
    from vedit.v2 import render as renderer
    from vedit.v2.core.ops import apply_ops, parse_op
    from vedit.v2.inspect import audio_slice

    path = tmp_path / "take.wav"
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=r=48000:d=8", path])
    source = replace(doc.sources["sys"], path=str(path))
    doc = replace(doc, sources={**doc.sources, "sys": source}, cuts=(CutItem("k1", "s", "0s", "6s", speed=speed),))
    if effect:
        doc = apply_ops(replace(doc, state="ingested"), [parse_op(effect)])[0]
    monkeypatch.setattr(renderer, "_seekable_pcm", lambda *_: pytest.fail("Stateful audio must keep the original input"))
    audio_slice(compile_timeline(doc, {}), 2.5, 3.5, tmp_path)


def test_conflicting_wave_formats_preserve_full_decode(doc, tmp_path, monkeypatch):
    from vedit.v2 import render as renderer
    from vedit.v2.inspect import audio_slice

    path = tmp_path / "conflict.wav"
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anoisesrc=r=48000:d=8:seed=17", path])
    data = path.read_bytes()
    # FFmpeg uses the first format, Python wave uses the last.
    first = struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 1, 44100, 88200, 2, 16)
    path.write_bytes(b"RIFF" + struct.pack("<I", len(data) - 8 + len(first)) + data[8:12] + first + data[12:])
    source = replace(doc.sources["sys"], path=str(path))
    t = compile_timeline(replace(doc, sources={**doc.sources, "sys": source}, cuts=(CutItem("k1", "s", "1s", "7s"),)), {})
    preview = audio_slice(t, 3.123456, 5, tmp_path / "preview")
    with monkeypatch.context() as patch:
        patch.setattr(renderer, "_seekable_pcm", lambda *_: False)
        reference = audio_slice(t, 3.123456, 5, tmp_path / "reference")
    assert preview.read_bytes() == reference.read_bytes()
    assert not renderer._seekable_pcm(path, 240000)


@pytest.mark.parametrize("damage", ["extra_format", "extra_data", "alignment", "bits", "size"])
def test_seek_rejects_ambiguous_wave_layout(tmp_path, damage):
    from vedit.v2.render import _seekable_pcm

    path = tmp_path / "take.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 48000, 0, "NONE", ""))
        wav.writeframes(bytes(400))
    data = bytearray(path.read_bytes())
    if damage == "extra_format":
        data[36:36] = data[12:36]
    elif damage == "extra_data":
        data.extend(data[36:])
    elif damage == "alignment":
        data[32] = 4
    elif damage == "bits":
        data[34] = 12
    elif damage == "size":
        data.pop()
    struct.pack_into("<I", data, 4, len(data) - 8)
    path.write_bytes(data)
    assert not _seekable_pcm(path, 100)


def test_pcm_preview_with_two_samples_after_block_boundary(doc, tmp_path, monkeypatch):
    from vedit.v2 import render as renderer
    from vedit.v2.inspect import audio_slice

    path = tmp_path / "tail.wav"
    frames = 60 * 4096 + 2
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 48000, 0, "NONE", ""))
        wav.writeframes(struct.pack("<h", 24000) * frames)
    source = replace(doc.sources["sys"], path=str(path), duration_s=frames / 48000)
    t = compile_timeline(replace(doc, sources={**doc.sources, "sys": source}, cuts=(CutItem("k1", "s", "0s", "6s"),)), {})
    preview = audio_slice(t, 5.12, 5.2, tmp_path / "preview")
    monkeypatch.setattr(renderer, "_seekable_pcm", lambda *_: False)
    reference = audio_slice(t, 5.12, 5.2, tmp_path / "reference")
    assert preview.read_bytes() == reference.read_bytes()


@pytest.mark.parametrize(
    "codec, mux",
    [("ac3", "spdif"), ("ac3", "ac3"), ("eac3", "eac3"), ("aac", "adts"), ("libmp3lame", "mp3"), ("dca", "spdif"), ("dca", "dts")],
)
def test_encoded_audio_in_pcm_wave_keeps_decoder_history(doc, tmp_path, monkeypatch, codec, mux):
    from vedit.v2 import render as renderer
    from vedit.v2.inspect import audio_slice

    # PCM header with either S/PDIF bursts after a short lead-in or raw compressed frames.
    encoding = ["-strict", "-2", "-b:a", "1536k"] if codec == "dca" else ["-b:a", "192k"]
    raw = media.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "anoisesrc=r=48000:d=6:seed=17",
            "-ac",
            "2",
            "-c:a",
            codec,
            *encoding,
            "-f",
            mux,
            "-",
        ]
    ).stdout
    path = tmp_path / "take.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((2, 2, 48000, 0, "NONE", ""))
        wav.writeframes(bytes(8192) + raw if mux == "spdif" else raw.ljust(6 * 48000 * 4, b"\0"))
    source = replace(doc.sources["sys"], path=str(path))
    t = compile_timeline(replace(doc, sources={**doc.sources, "sys": source}, cuts=(CutItem("k1", "s", "0s", "6s"),)), {})
    preview = audio_slice(t, 3.123456, 5, tmp_path / "preview")
    with monkeypatch.context() as patch:
        patch.setattr(renderer, "_seekable_pcm", lambda *_: False)
        reference = audio_slice(t, 3.123456, 5, tmp_path / "reference")
    assert preview.read_bytes() == reference.read_bytes()
    assert not renderer._seekable_pcm(path, 240000)


@pytest.mark.parametrize("sync", ["7ffe8001", "fe7f0180", "1fffe800", "ff1f00e8"])
def test_isolated_dts_sync_in_pcm_is_not_a_dts_stream(tmp_path, sync):
    from vedit.v2.render import _seekable_pcm

    path = tmp_path / "take.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((2, 2, 48000, 0, "NONE", ""))
        wav.writeframes(bytes(262144) + bytes.fromhex(sync) + bytes(4096))
    assert _seekable_pcm(path, 48000)


def test_pcm_probe_cache_follows_file_changes_and_retries_failures(tmp_path, monkeypatch):
    from vedit.v2 import render as renderer
    from vedit.v2.probe import Info, Stream

    path = tmp_path / "take.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 48000, 0, "NONE", ""))
        wav.writeframes(bytes(400))
    # Vary just one field at a time without depending on the filesystem's timestamp resolution.
    stat = SimpleNamespace(st_mode=path.stat().st_mode, st_dev=1, st_ino=2, st_size=path.stat().st_size, st_mtime_ns=3, st_ctime_ns=4)
    stamp = renderer._pcm_stamp
    monkeypatch.setattr(renderer, "_pcm_stamp", lambda _: stamp(stat))
    pcm = Stream("audio", codec_name="pcm_s16le")
    answers = iter(
        [
            media.ToolStopped(),
            media.ToolFailed(),
            TimeoutExpired("ffprobe", 1),
            [pcm],
            [pcm, pcm],
            [Stream("audio", codec_name="aac")],
            [pcm],
        ]
    )

    def probe(_path):
        result = next(answers)
        if isinstance(result, Exception):
            raise result
        return Info(result, {})

    monkeypatch.setattr(renderer, "probe", probe)
    with pytest.raises(media.ToolStopped):
        renderer._seekable_pcm(path, 100)
    assert not renderer._seekable_pcm(path, 100)
    assert not renderer._seekable_pcm(path, 100)  # Timeout also falls back without caching the failure.
    assert renderer._seekable_pcm(path, 100)
    assert renderer._seekable_pcm(path, 200)
    stat.st_ctime_ns += 1
    assert not renderer._seekable_pcm(path, 100)
    stat.st_ino += 1
    assert not renderer._seekable_pcm(path, 100)
    stat.st_dev += 1
    assert renderer._seekable_pcm(path, 100)
    assert next(answers, None) is None


def test_pcm_seek_checks_the_input_ffmpeg_opens(doc, tmp_path, monkeypatch):
    from vedit.v2 import render as renderer
    from vedit.v2.inspect import audio_slice

    monkeypatch.chdir(tmp_path)
    # FFmpeg strips the file: prefix from a URL, but an absolute path keeps the colon.
    target = tmp_path / "take.wav"
    decoy = tmp_path / "file:take.wav"
    for path, rate in [(target, 44100), (decoy, 48000)]:
        media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"anoisesrc=r={rate}:d=6:seed=17", path])
    source = replace(doc.sources["sys"], path=decoy.name)
    t = compile_timeline(replace(doc, sources={**doc.sources, "sys": source}, cuts=(CutItem("k1", "s", "0s", "6s"),)), {})
    preview = audio_slice(t, 3.123456, 5, tmp_path / "preview")
    with monkeypatch.context() as patch:
        patch.setattr(renderer, "_seekable_pcm", lambda *_: False)
        reference = audio_slice(t, 3.123456, 5, tmp_path / "reference")
    assert preview.read_bytes() == reference.read_bytes()
    assert renderer._seekable_pcm(decoy, 240000)


def _write_pcm_and_encoded(pcm, encoded):
    raw = media.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anoisesrc=r=48000:d=3:seed=17", "-ac", "2", "-c:a", "ac3", "-f", "ac3", "-"]
    ).stdout
    for target, payload in [(pcm, b""), (encoded, raw)]:
        with wave.open(str(target), "wb") as wav:
            wav.setparams((2, 2, 48000, 0, "NONE", ""))
            wav.writeframes(payload.ljust(3 * 48000 * 4, b"\0"))


@pytest.mark.parametrize("restore", [False, True])
def test_retargeted_symlink_cannot_cache_another_files_codec(tmp_path, monkeypatch, restore):
    from vedit.v2 import render as renderer

    path = tmp_path / "source.wav"
    pcm = tmp_path / "pcm.wav"
    encoded = tmp_path / "encoded.wav"
    _write_pcm_and_encoded(pcm, encoded)
    path.symlink_to(encoded)
    probe = renderer.probe
    assert probe(encoded).streams[0].codec_name == "ac3"

    def switch_before_probe(name):
        path.unlink()
        path.symlink_to(pcm)
        result = probe(name)
        if restore:
            path.unlink()
            path.symlink_to(encoded)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(renderer, "probe", switch_before_probe)
        first = renderer._seekable_pcm(path, 48000)
    path.unlink()
    path.symlink_to(encoded)
    assert not renderer._seekable_pcm(path, 48000)
    assert not first


def test_directory_swap_during_probe_cannot_cache_another_files_codec(tmp_path, monkeypatch):
    from vedit.v2 import render as renderer

    folder = tmp_path / "source"
    other = tmp_path / "other"
    saved = tmp_path / "saved"
    path = folder / "take.wav"
    folder.mkdir()
    other.mkdir()
    _write_pcm_and_encoded(other / path.name, path)
    probe = renderer.probe
    assert probe(path).streams[0].codec_name == "ac3"

    def swap_during_probe(source):
        folder.rename(saved)
        other.rename(folder)
        try:
            return probe(source)
        finally:
            folder.rename(other)
            saved.rename(folder)

    with monkeypatch.context() as patch:
        patch.setattr(renderer, "probe", swap_during_probe)
        first = renderer._seekable_pcm(path, 48000)
    assert not renderer._seekable_pcm(path, 48000)
    assert not first


@pytest.mark.parametrize("stage", ["pin", "probe"])
def test_pcm_seek_rejects_pipe_swapped_in_after_file_check(tmp_path, monkeypatch, stage):
    from vedit.v2 import render as renderer

    path = tmp_path / "take.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 48000, 0, "NONE", ""))
        wav.writeframes(bytes(200))

    local, codec = renderer._local_wav, renderer._pcm_codec

    def swap():
        path.unlink()
        os.mkfifo(path)

    def check(name):
        result = local(name)
        swap()
        return result

    def probe(*args):
        swap()
        return codec(*args)

    if stage == "pin":
        monkeypatch.setattr(renderer, "_local_wav", check)
    else:
        monkeypatch.setattr(renderer, "_pcm_codec", probe)

    def timeout(*_):
        pytest.fail("PCM verification blocked opening a replacement pipe")

    previous = signal.signal(signal.SIGALRM, timeout)
    try:
        signal.alarm(2)
        with renderer._PcmInputs(True) as pcm, pytest.raises(Refused, match="Audio input changed"):
            pcm.pin(path, 100)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def test_pcm_seek_reads_the_verified_file_even_if_parent_is_swapped(doc, tmp_path, monkeypatch):
    from vedit.v2.inspect import audio_slice

    folder, other, saved = (tmp_path / name for name in ("source", "other", "saved"))
    path = folder / "take.wav"
    for parent, rate in [(folder, 48000), (other, 44100)]:
        parent.mkdir()
        media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"anoisesrc=r={rate}:d=6:seed=17", parent / path.name])
    source = replace(doc.sources["sys"], path=str(path))
    t = compile_timeline(replace(doc, sources={**doc.sources, "sys": source}, cuts=(CutItem("k1", "s", "0s", "6s"),)), {})
    reference = audio_slice(t, 3.123456, 5, tmp_path / "reference")
    run = media.run

    def swap_at_decode(args, **kwargs):
        if args[0] != "ffmpeg":
            return run(args, **kwargs)
        folder.rename(saved)
        other.rename(folder)
        try:
            return run(args, **kwargs)
        finally:
            folder.rename(other)
            saved.rename(folder)

    monkeypatch.setattr(media, "run", swap_at_decode)
    preview = audio_slice(t, 3.123456, 5, tmp_path / "preview")
    assert preview.read_bytes() == reference.read_bytes()


def test_pcm_seek_rejects_in_place_changes_and_closes_input(doc, tmp_path, monkeypatch):
    from vedit.v2.inspect import audio_slice

    path = tmp_path / "take.wav"
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=r=48000:d=6", path])
    source = replace(doc.sources["sys"], path=str(path))
    t = compile_timeline(replace(doc, sources={**doc.sources, "sys": source}, cuts=(CutItem("k1", "s", "0s", "6s"),)), {})
    run = media.run
    descriptors = []

    def modify_at_decode(args, **kwargs):
        if args[0] == "ffmpeg":
            descriptors.extend(kwargs.get("pass_fds", ()))
            with path.open("ab") as output:
                output.write(b"changed")
        return run(args, **kwargs)

    monkeypatch.setattr(media, "run", modify_at_decode)
    with pytest.raises(media.ToolFailed, match="Audio input changed"):
        audio_slice(t, 3.123456, 5, tmp_path / "preview")
    assert not list((tmp_path / "preview").glob("*.wav"))
    assert descriptors
    for fd in descriptors:
        with pytest.raises(OSError):
            os.fstat(fd)


def test_direct_seeks_do_not_exhaust_the_open_file_limit(tmp_path):
    # Lower only the child process's soft limit. Sixteen inputs fit when FFmpeg
    # opens them directly but not when it also inherits sixteen descriptors.
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anoisesrc=r=48000:d=6:seed=9:a=0.01", tmp_path / "take.wav"])
    script = """
import resource
from pathlib import Path
from vedit.v2 import render as renderer
from vedit.v2.core.schema import CutItem, ProjectDoc, SourceTrack
from vedit.v2.core.timeline import compile_timeline
from vedit.v2.inspect import audio_slice

screen = SourceTrack("s", "screen", "screen", duration_s=6, group="a")
tracks = {f"a{i}": SourceTrack(f"a{i}", "audio", "take.wav", duration_s=6, group="a", audio=True) for i in range(16)}
doc = ProjectDoc(sources={"s": screen, **tracks}, cuts=(CutItem("k1", "s", "0s", "6s"),))
t = compile_timeline(doc, {})
resource.setrlimit(resource.RLIMIT_NOFILE, (32, resource.getrlimit(resource.RLIMIT_NOFILE)[1]))
preview = audio_slice(t, 4.125, 5.25, Path("preview"))
renderer._seekable_pcm = lambda *_: False
reference = audio_slice(t, 4.125, 5.25, Path("reference"))
assert preview.read_bytes() == reference.read_bytes()
"""
    media.run([sys.executable, "-c", script], cwd=tmp_path)


@pytest.mark.parametrize(
    "error, retry",
    [
        (OSError(EMFILE, "Too many open files"), True),
        (media.ToolFailed("Too many open files"), True),
        (media.ToolStopped("Too many open files"), False),
        (media.ToolFailed("Bad recording"), False),
    ],
)
def test_only_descriptor_failure_rebuilds_mix_once_without_pins(doc, tmp_path, monkeypatch, error, retry):
    from vedit.v2.inspect import audio_slice

    path = tmp_path / "take.wav"
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=r=48000:d=6", path])
    source = replace(doc.sources["sys"], path=str(path))
    t = compile_timeline(replace(doc, sources={**doc.sources, "sys": source}, cuts=(CutItem("k1", "s", "0s", "6s"),)), {})
    run = media.run
    attempts = []

    def fail(args, **kwargs):
        if args[0] != "ffmpeg":
            return run(args, **kwargs)
        attempts.append(kwargs["pass_fds"])
        args[-1].write_bytes(b"partial")
        if len(attempts) == 1:
            raise error
        raise media.ToolFailed("Broken input")

    monkeypatch.setattr(media, "run", fail)
    with pytest.raises(media.ToolFailed if retry else type(error), match="Broken input" if retry else str(error)):
        audio_slice(t, 3.125, 5, tmp_path / "preview")
    assert attempts[0] and attempts[1:] == ([()] if retry else [])
    assert not list((tmp_path / "preview").iterdir())


@pytest.mark.parametrize("num,den", [(24000, 1001), (30000, 1001), (60000, 1001), (25, 1), (60, 1)])
def test_random_cut_edges_partition_the_absolute_sample_clock(doc, num, den):
    from fractions import Fraction
    from random import Random

    rng = Random(26012)
    lengths = [rng.randint(1, num // den * 8) for _ in range(600)]
    cuts = tuple(CutItem(f"k{i}", "s", "f0", f"f{length}") for i, length in enumerate(lengths, 1))
    canvas = replace(doc.canvas, fps_num=num, fps_den=den)
    t = compile_timeline(replace(doc, canvas=canvas, cuts=cuts), {})
    assert t.frames == sum(lengths)
    frame = sample = 0
    for length, span in zip(lengths, audio_plan(t), strict=True):
        frame += length
        boundary = round(Fraction(frame * 48000 * den, num))
        assert (span.start, span.end) == (sample, boundary)
        sample = boundary


def test_fractional_rate_pcm_preview_uses_absolute_cut_edges(doc, tmp_path):
    from fractions import Fraction

    path = tmp_path / "mic.wav"
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, 48000, 0, "NONE", ""))
        w.writeframes(struct.pack("<h", 1500) * (48000 * 10))
    src = replace(doc.sources["sys"], path=str(path), role="microphone")
    canvas = replace(doc.canvas, fps_num=30000, fps_den=1001)
    cuts = (CutItem("k1", "s", "f0", "f31"), CutItem("k2", "s", "f42", "f83"))
    t = compile_timeline(replace(doc, canvas=canvas, sources={"s": doc.sources["s"], "sys": src}, cuts=cuts), {})
    samples = Fraction(48000 * 1001, 30000)
    for a, b in [(0, 72), (0, 31), (31, 72), (30, 32), (31, 32)]:
        out = render(t, tmp_path / "preview.wav", start=a, end=b, backend="ffmpeg")
        with wave.open(str(out)) as w:
            assert w.getframerate() == 48000
            assert w.getnframes() == round(b * samples) - round(a * samples)


@pytest.mark.parametrize("channels", [1, 2])
def test_pcm_retry_keeps_original_audio_during_directory_swap(doc, tmp_path, monkeypatch, channels):
    from vedit.v2.inspect import audio_slice

    folder, other, saved = (tmp_path / name for name in ("source", "other", "saved"))
    for parent, hz in ((folder, 440), (other, 880)):
        parent.mkdir()
        media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"sine=f={hz}:r=48000:d=6", "-ac", str(channels), parent / "take.wav"])
    source = replace(doc.sources["sys"], path=str(folder / "take.wav"))
    t = compile_timeline(replace(doc, sources={**doc.sources, "sys": source}, cuts=(CutItem("k1", "s", "0s", "6s"),)), {})
    reference = audio_slice(t, 3.125, 5, tmp_path / "reference")
    run = media.run

    def swap(args, **kwargs):
        if args[0] != "ffmpeg":
            return run(args, **kwargs)
        if kwargs["pass_fds"]:
            raise OSError(EMFILE, "Too many open files")
        # Only the packet-aligned window is staged, never the whole take.
        staged = args[args.index("-i") + 1]
        assert staged.stat().st_size == (5 * 48000 - (150000 // 4096) * 4096) * channels * 2
        folder.rename(saved)
        other.rename(folder)
        try:
            return run(args, **kwargs)
        finally:
            folder.rename(other)
            saved.rename(folder)

    monkeypatch.setattr(media, "run", swap)
    preview = audio_slice(t, 3.125, 5, tmp_path / "preview")
    assert preview.read_bytes() == reference.read_bytes()


def test_pcm_retry_rejects_retarget_before_copy(doc, tmp_path, monkeypatch):
    from vedit.v2.inspect import audio_slice

    link = tmp_path / "take.wav"
    for name in ("first.wav", "second.wav"):
        with wave.open(str(tmp_path / name), "wb") as w:
            w.setparams((1, 2, 48000, 0, "NONE", ""))
            w.writeframes(bytes(48000 * 6 * 2))
    link.symlink_to("first.wav")
    source = replace(doc.sources["sys"], path=str(link))
    t = compile_timeline(replace(doc, sources={**doc.sources, "sys": source}, cuts=(CutItem("k1", "s", "0s", "6s"),)), {})
    run = media.run

    def retarget(args, **kwargs):
        if args[0] != "ffmpeg":
            return run(args, **kwargs)
        assert kwargs["pass_fds"]
        link.unlink()
        link.symlink_to("second.wav")
        raise media.ToolFailed("Too many open files")

    monkeypatch.setattr(media, "run", retarget)
    with pytest.raises(media.ToolFailed, match="Audio input changed"):
        audio_slice(t, 3.125, 5, tmp_path / "preview")
    assert not list((tmp_path / "preview").iterdir())
