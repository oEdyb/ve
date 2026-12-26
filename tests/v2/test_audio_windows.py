"""A long program is mixed in windows. Every sample must match the single graph that a short program still uses."""

import os
import signal
import threading
import time
import wave
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
from msgspec.structs import replace

from vedit import media
from vedit.v2 import render as renderer
from vedit.v2.core.ops import apply_ops, options, parse_op
from vedit.v2.core.schema import Canvas, CutItem, ProjectDoc, SourceTrack
from vedit.v2.core.timeline import compile_timeline

SR = 48000


@pytest.fixture
def take(tmp_path):
    """Nine cuts: three spans sound at each system blend, and noise exposes any change in rounding or order."""
    rng = np.random.default_rng(5)
    sources = {}
    # The system track ends early, so late cuts hold a partial span and then no system span at all.
    for name, role, rate, seconds in (("mic", "microphone", 44100, 24), ("sys", "system", SR, 19)):
        signal = rng.normal(0, 0.1, (rate * seconds, 2))
        # The last second is quiet enough to supply room tone.
        signal[-rate:] *= 0.01
        path = tmp_path / f"{name}.wav"
        with wave.open(str(path), "wb") as w:
            w.setparams((2, 2, rate, 0, "NONE", ""))
            w.writeframes((signal.clip(-1, 1) * 32767).astype("<i2").tobytes())
        sources[name] = SourceTrack(name, role, str(path), duration_s=seconds, audio=True, group="a", sha256=name)
    sources["screen"] = SourceTrack("screen", "screen", "screen", duration_s=24, group="a")
    sources["title"] = SourceTrack("title", "screen", "title", duration_s=24)
    cuts = tuple(CutItem(f"k{i + 1}", "screen", f"{2.4 * i:.1f}s", f"{2.4 * i + 1}s") for i in range(9))
    return ProjectDoc(state="ingested", sources=sources, cuts=cuts, canvas=Canvas(128, 72), counters={"k": 9})


def edit(doc, *lines):
    return apply_ops(doc, [parse_op(line) for line in lines])[0]


def compare(doc, root, monkeypatch, start=None, end=None, spans=4):
    t = compile_timeline(doc, {})
    inputs = []
    original = media.run

    def run(args, **kwargs):
        inputs.append(list(map(str, args)).count("-i"))
        return original(args, **kwargs)

    monkeypatch.setattr(media, "run", run)
    result = []
    for limit in (10**6, spans):
        inputs.clear()
        monkeypatch.setattr(renderer, "MIX_SPANS", limit)
        out = renderer.render(t, root / f"{limit}.wav", backend="ffmpeg", start=start, end=end, project_dir=root)
        with wave.open(str(out)) as f:
            result.append(np.frombuffer(f.readframes(f.getnframes()), dtype="<i2"))
    assert result[0].any()
    assert np.array_equal(*result)
    return inputs


@pytest.mark.parametrize(
    "lines",
    [
        (),
        ("pace k2 lead=0.3s trail=0.2s", "pace k5 lead=0.2s", "pace k8 trail=0.4s"),
        ("pace k2 speed=2", "pace k4 speed=0.4", "pace k7 speed=1.3"),
        ("audio-fx k2 gain=-12dB", "audio-fx k3 gain=-3 to=k6 track=system", "audio-fx 7.3s gain=4dB dur=0.5s"),
        ("mute k2", "mute 2.9s dur=0.4s", "mute 6.8s-8.1s track=microphone"),
        ("duck 0s dur=9999s", "mute k3", "audio-fx k6 gain=-6 track=microphone"),
        ("duck 0s dur=9999s", "music 0.5s {root}/mic.wav to=k8 gain=-12dB fade=0.5s,0.5s", "sfx 4s {root}/sys.wav dur=0.3s gain=-6"),
    ],
    ids=["blends", "handles", "speed", "gain", "mute", "duck", "music"],
)
def test_windows_match_one_graph(take, tmp_path, monkeypatch, lines):
    doc = edit(take, *(line.format(root=tmp_path) for line in lines))
    inputs = compare(doc, tmp_path, monkeypatch)
    if "gain=-3 to=k6" in " ".join(lines):
        # Timed gains cover every place an edge could go, so the mix keeps one graph. The edge tests below window gains.
        assert len(inputs) < 6 and max(inputs) > 7
    else:
        assert len(inputs) > 4 and max(inputs) <= 7


@pytest.mark.parametrize("spans", [1, 4, 16])
def test_gain_after_a_mute_in_the_window_before(take, tmp_path, monkeypatch, spans):
    # The mute ends before the edge, the gain starts at it, and one span holds both. Resampling gives packets that a spliced file lacks.
    mic = take.sources["mic"]
    take = replace(take, sources={**take.sources, "sys": replace(mic, id="sys", role="system")})
    doc = edit(take, "mute 7.5s dur=0.1s track=system", "audio-fx 7.99s gain=-20 dur=0.2s track=system")
    compare(doc, tmp_path, monkeypatch, spans=spans)


@pytest.mark.parametrize("spans", [1, 7, 16])
def test_any_window_size(take, tmp_path, monkeypatch, spans):
    compare(edit(take, "pace k3 lead=0.3s"), tmp_path, monkeypatch, spans=spans)


@pytest.mark.parametrize("lines", [(), ("duck 0s dur=9999s",)])
def test_partial_range(take, tmp_path, monkeypatch, lines):
    compare(edit(take, *lines), tmp_path, monkeypatch, 47, 211)


def test_gap_without_audio(take, tmp_path, monkeypatch):
    cuts = list(take.cuts)
    cuts[4:4] = [CutItem("k20", "title", "0s", "3s")]
    cuts.append(CutItem("k21", "title", "4s", "6s"))
    compare(replace(take, cuts=tuple(cuts)), tmp_path, monkeypatch)


@pytest.mark.parametrize("lines", [("audio-fx k1 gain=-12 ramp=0.5s",), ()], ids=["ramp", "64-bit source"])
def test_doubles_keep_one_graph(take, tmp_path, monkeypatch, lines):
    if not lines:
        path = tmp_path / "wide.wav"
        media.run(["ffmpeg", "-v", "error", "-i", tmp_path / "sys.wav", "-c:a", "pcm_f64le", path])
        take = replace(take, sources={**take.sources, "sys": replace(take.sources["sys"], path=str(path))})
    assert max(compare(edit(take, *lines), tmp_path, monkeypatch)) == 17


def test_thousand_cuts_stay_within_file_limits(take, tmp_path, monkeypatch):
    cuts = tuple(CutItem(f"k{i}", "screen", f"{i % 18}s", f"{i % 18}.1s") for i in range(1000))
    inputs = []
    original = media.run

    def run(args, **kwargs):
        if args[0] == "ffprobe":
            return original(args, **kwargs)
        inputs.append(list(map(str, args)).count("-i"))
        if isinstance(args[-1], Path):
            args[-1].write_bytes(b"")

    monkeypatch.setattr(media, "run", run)
    t = compile_timeline(replace(take, cuts=cuts), {})
    renderer.render(t, tmp_path / "long.wav", backend="ffmpeg", project_dir=tmp_path)
    assert sum(inputs) > 2000 and max(inputs) <= 20


def recorded(monkeypatch, fail=None):
    """Record every FFmpeg run in the render, and let fail make chosen ones fail before they start."""
    runs = []
    original = media.run

    def run(args, **kwargs):
        argv = list(map(str, args))
        runs.append((argv, kwargs))
        if fail and fail(argv, runs):
            raise media.ToolFailed("planned failure")
        return original(args, **kwargs)

    monkeypatch.setattr(media, "run", run)
    return runs


def windows(runs):
    return [(argv, kwargs) for argv, kwargs in runs if argv[-1] == "pipe:1"]


@pytest.mark.parametrize("lines", [(), ("duck 0s dur=9999s",)], ids=["plain", "duck"])
def test_the_bus_streams_instead_of_landing_on_disk(take, tmp_path, monkeypatch, lines):
    monkeypatch.setattr(renderer, "MIX_SPANS", 4)
    runs = recorded(monkeypatch)
    t = compile_timeline(edit(take, *lines), {})
    renderer.render(t, tmp_path / "out.wav", backend="ffmpeg", project_dir=tmp_path)
    assert len(windows(runs)) > 2
    # Only the voice that a duck reads whole is written out, as one graph did.
    assert [argv[-1] for argv, _ in runs if argv[-1].endswith(".pcm")] == []
    # The windows run beside the final mix, so it need not be the last run recorded.
    readers = [argv for argv, _ in runs if "pipe:0" in argv]
    assert len(readers) == 1 and readers[0][-1].endswith(".wav") and "[master]" in readers[0]


def test_the_windows_share_one_time_limit(take, tmp_path, monkeypatch):
    monkeypatch.setattr(renderer, "MIX_SPANS", 4)
    runs = recorded(monkeypatch)
    renderer.render(compile_timeline(take, {}), tmp_path / "out.wav", backend="ffmpeg", project_dir=tmp_path)
    limits = [kwargs["timeout"] for _, kwargs in windows(runs)]
    assert len(limits) > 2 and limits[0] <= 7200
    assert all(a > b for a, b in pairwise(limits))


@pytest.mark.parametrize("which", ["window", "reader"])
def test_a_failed_run_fails_the_render_without_hanging(take, tmp_path, monkeypatch, which):
    monkeypatch.setattr(renderer, "MIX_SPANS", 4)

    def fail(argv, runs):
        # The second window, after the reader has taken some samples, or the reader itself.
        return len(windows(runs)) == 2 and argv[-1] == "pipe:1" if which == "window" else "pipe:0" in argv

    recorded(monkeypatch, fail)
    before = threading.active_count()
    with pytest.raises(media.ToolFailed):
        renderer.render(compile_timeline(take, {}), tmp_path / "out.wav", backend="ffmpeg", project_dir=tmp_path)
    assert not (tmp_path / "out.wav").exists()
    assert threading.active_count() == before


class Stalled:
    """Stands in for windows whose FFmpeg never writes and never notices that its reader has gone."""

    def __init__(self):
        self.started = threading.Event()

    def write(self, out):
        self.started.set()
        media.run(["sleep", "600"], stdout=out)


@pytest.mark.parametrize("error", [media.ToolFailed, KeyboardInterrupt])
def test_a_stalled_window_is_killed_when_the_reader_fails(monkeypatch, error):
    monkeypatch.setattr(renderer, "MIX_GRACE", 500)
    windows = Stalled()
    before = threading.active_count()
    # The test hangs here if the window is waited for.
    with pytest.raises(error), renderer._streamed(windows):
        assert windows.started.wait(30)
        raise error
    assert threading.active_count() == before


def test_a_window_that_outlives_its_reader_fails_the_mix(monkeypatch):
    monkeypatch.setattr(renderer, "MIX_GRACE", 0.1)
    windows = Stalled()
    with pytest.raises(media.ToolFailed), renderer._streamed(windows):
        assert windows.started.wait(30)


def test_an_interrupt_while_waiting_for_a_window_kills_it():
    # A real signal: Python can report the thread as stopped after an interrupted join, which a stand-in would hide.
    interrupt = threading.Timer(0.3, os.kill, [os.getpid(), signal.SIGINT])
    before = set(media._LIVE_PGIDS)
    # A test run started in the background ignores SIGINT.
    handler = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with pytest.raises(KeyboardInterrupt), renderer._streamed(Stalled()):
            while before == media._LIVE_PGIDS:
                time.sleep(0.01)
            interrupt.start()
        assert before == media._LIVE_PGIDS
    finally:
        interrupt.cancel()
        signal.signal(signal.SIGINT, handler)
        media.kill_all()


def test_no_pipe_leaks_when_the_thread_cannot_start(monkeypatch):
    pipes = []
    pipe = os.pipe

    def recorded_pipe():
        pipes.append(pipe())
        return pipes[-1]

    def refuse(_thread):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(renderer.os, "pipe", recorded_pipe)
    monkeypatch.setattr(renderer.threading.Thread, "start", refuse)
    with pytest.raises(RuntimeError), renderer._streamed(Stalled()):
        pass
    for end in pipes[0]:
        with pytest.raises(OSError):
            os.fstat(end)


@pytest.mark.parametrize("spans", [1, 2, 4, 7])
@pytest.mark.parametrize(
    "lines",
    [
        ("audio-fx k3 gain=-3 to=k6 track=system", "audio-fx 7.3s gain=4dB dur=0.5s"),
        ("mute k2", "mute 2.9s dur=0.4s", "mute 6.8s-8.1s track=microphone", "audio-fx k8 gain=-6"),
    ],
    ids=["gain", "mute"],
)
def test_no_edge_falls_inside_a_span_with_effects(take, tmp_path, monkeypatch, spans, lines):
    monkeypatch.setattr(renderer, "MIX_SPANS", spans)
    doc = edit(take, *lines)
    t = compile_timeline(doc, {})
    plans = list(renderer.planned_audio(t))
    edges = renderer._edges(plans, 0, renderer.sample_at(t.frames, 30, 1))
    # Read from the ops themselves: a mute, or a gain pinned to a time or a range rather than one whole cut.
    timed = [
        p
        for p in plans
        if any(e.op.name == "mute" or not e.op.args[0].startswith("k") or options(e.op.args).keys() & {"dur", "to"} for e in p.effects)
    ]
    held = [p.span.envelope for p in timed]
    assert held and len(edges) > 2
    assert not [e for e in edges[1:-1] for lo, hi in held if lo < e < hi]
    compare(doc, tmp_path, monkeypatch, spans=spans)


@pytest.mark.parametrize("codec", ["pcm_s24le", "pcm_s32le", "flac", "pcm_f32le", "aac"])
def test_any_source_format_matches_one_graph(take, tmp_path, monkeypatch, codec):
    # A gain off the 16-bit grid fills the extra bits, so a change in mixing precision shows in the output.
    for name in ("mic", "sys"):
        path = tmp_path / f"{name}-{codec}.{'m4a' if codec == 'aac' else 'flac' if codec == 'flac' else 'wav'}"
        extra = ["-sample_fmt", "s32"] if codec == "flac" else []
        media.run(["ffmpeg", "-v", "error", "-i", tmp_path / f"{name}.wav", "-af", "volume=0.7731", "-c:a", codec, *extra, path])
        take = replace(take, sources={**take.sources, name: replace(take.sources[name], path=str(path))})
    runs = recorded(monkeypatch)
    compare(take, tmp_path, monkeypatch)
    # Only the windowed render streams, so this proves the comparison was not one graph against itself.
    assert len(windows(runs)) > 2


def test_a_video_render_reads_the_streamed_mix(take, tmp_path, monkeypatch):
    # A preview of part of the program encodes the picture in the same FFmpeg that reads the windows.
    video = tmp_path / "screen.mp4"
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=128x72:r=30:d=24", "-g", "300", "-pix_fmt", "yuv420p", video])
    take = replace(
        take,
        sources={**take.sources, "screen": replace(take.sources["screen"], path=str(video), fps_num=30, frames=720, width=128, height=72)},
    )
    t = compile_timeline(take, {})
    runs = recorded(monkeypatch)
    sound = []
    for limit in (10**6, 4):
        monkeypatch.setattr(renderer, "MIX_SPANS", limit)
        out = renderer.render(t, tmp_path / f"{limit}.mp4", backend="ffmpeg", start=3, end=t.frames - 2, project_dir=tmp_path)
        # Every channel as stored, so a difference in one channel cannot cancel out in a downmix.
        pcm = media.run(["ffmpeg", "-v", "error", "-i", out, "-map", "0:a", "-f", "f32le", "-"]).stdout
        sound.append(np.frombuffer(pcm, "<f4").reshape(-1, 2))
    assert len(windows(runs)) > 2 and any("pipe:0" in argv and argv[-1].endswith(".mp4") for argv, _ in runs)
    assert sound[0][:, 0].any() and sound[0][:, 1].any() and not np.array_equal(sound[0][:, 0], sound[0][:, 1])
    assert np.array_equal(*sound)


def test_chunked_duck_and_mute_keep_audio_private_after_cache_swap(take, tmp_path, monkeypatch):
    t = compile_timeline(edit(take, "duck 0s dur=9999s", "mute k3"), {})
    outside = tmp_path / "outside"
    outside.mkdir()
    original = renderer._span
    opened = Path.open
    voices = []

    def span(t, out, *args, **kwargs):
        if out.suffix == ".wav":
            (tmp_path / ".ve/cache").rename(tmp_path / "moved")
            (tmp_path / ".ve/cache").symlink_to(outside)
            return original(t, out, *args, **kwargs)
        out.write_bytes(b"video")

    def track(path, *args, **kwargs):
        if path.name == "voice.pcm":
            voices.append(path)
            assert not path.resolve().is_relative_to(outside)
        return opened(path, *args, **kwargs)

    def mux(t, out, listing, audio, *args):
        assert audio.stat().st_size and audio.parent == listing.parent

    monkeypatch.setattr(Path, "open", track)
    monkeypatch.setattr(renderer, "_encoders", lambda codec: ["libx264"])
    monkeypatch.setattr(renderer, "_chunk_key", lambda t, shot, *args, **kwargs: shot.id)
    monkeypatch.setattr(renderer, "_span", span)
    monkeypatch.setattr(renderer, "_mux", mux)
    renderer._chunked(t, tmp_path / "out.mp4", tmp_path, True, "h264")
    assert voices and not list(outside.iterdir())
