"""A long program is mixed in windows. Every sample must match the single graph that a short program still uses."""

import wave

import numpy as np
import pytest
from msgspec.structs import replace

from vedit import media
from vedit.v2 import render as renderer
from vedit.v2.core.ops import apply_ops, parse_op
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
        args[-1].write_bytes(b"")

    monkeypatch.setattr(media, "run", run)
    t = compile_timeline(replace(take, cuts=cuts), {})
    renderer.render(t, tmp_path / "long.wav", backend="ffmpeg", project_dir=tmp_path)
    assert sum(inputs) > 2000 and max(inputs) <= 20
