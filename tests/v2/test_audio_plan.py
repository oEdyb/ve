import wave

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
