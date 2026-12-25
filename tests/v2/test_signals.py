import pytest
from msgspec.structs import replace

from vedit import media
from vedit.v2.core.map import detect_beats, timeline_map
from vedit.v2.core.schema import PRESETS, Canvas, CutItem, Op, Refused, SourceTrack
from vedit.v2.core.timeline import compile_timeline
from vedit.v2.signals import analyze_timeline
from vedit.v2.tools.builtin import html_plate
from vedit.v2.tools.builtin.html_plate import run
from vedit.v2.tools.registry import ToolCtx


def timeline(path):
    src = SourceTrack("c0", "screen", str(path), duration_s=3, width=160, height=90, audio=True)
    doc = replace(PRESETS["short"], canvas=Canvas(160, 90, 30), sources={"c0": src}, cuts=(CutItem("k1", "c0", "0s", "3s"),))
    return compile_timeline(doc, {})


def test_beats(tmp_path):
    t = timeline(tmp_path / "missing")
    missing = analyze_timeline(t, tmp_path)
    assert missing["audio"] == [] and missing["motion"] == []
    assert detect_beats(t, **missing)[0] == dict(emphasis_flat=[], visual_spikes=[], silence_dips=[])
    signals = dict(audio=[0.65, 0.9, 0.4, 0.4, 0, 0.08], motion=[0.1, 0.15, 0.7, 0.9, 0, 0], bucket_s=0.5)
    beats, totals = detect_beats(t, **signals)
    assert beats == dict(
        emphasis_flat=[dict(from_s=0, to_s=1, audio=0.9, motion=0.15)],
        visual_spikes=[dict(from_s=1, to_s=2, motion=0.9)],
        silence_dips=[dict(from_s=2, to_s=3, duration_s=1)],
    )
    assert totals == dict(emphasis_flat=1, visual_spikes=1, silence_dips=1)
    pinned = replace(t, pins=((Op("text", ("0s", "hi")), 14, 16),))
    mapped = timeline_map(pinned, signals=signals)
    assert not mapped["beats"]["emphasis_flat"] and "signals" not in mapped


def test_static_noise_floor(tmp_path):
    from vedit.v2.signals import _normalize

    assert max(_normalize([0.02] * 20, "motion")) <= 0.02
    assert max(_normalize([0.0005] * 20, "audio")) <= 0.06


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / "test.mkv"
    media.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=160x90:r=30:d=3,drawbox=color=black:t=fill:enable='lt(t,1)'",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2,adelay=1000",
            "-c:a",
            "pcm_s16le",
            path,
        ]
    )
    return timeline(path)


def test_curves_and_recut(clip, tmp_path, monkeypatch):
    s = analyze_timeline(clip, tmp_path)
    for key in ("audio", "motion"):
        assert s[key][:2] == [0, 0]
        assert max(s[key][2:]) > 0.9
    assert len(list((tmp_path / ".ve/cache").glob("signals-*.json"))) == 2
    monkeypatch.setattr(media, "run", lambda *a, **kw: pytest.fail("decoded again"))
    recut = compile_timeline(replace(clip.doc, cuts=(CutItem("k2", "c0", "1s", "3s", speed=2),)), {})
    assert analyze_timeline(recut, tmp_path)["audio"] == pytest.approx([1, 1], abs=0.01)


def test_reactive_plate(clip, tmp_path):
    (tmp_path / "a.html").write_text("""<style>body{margin:0}</style><canvas></canvas><script>
    const ctx=document.querySelector('canvas').getContext('2d'), start=window.__veContext.start_s;
    window.__veSeek=t=>{
      ctx.fillStyle=window.__veSignal(t).audio>.8 && start===.9 ? 'red' : 'blue';
      ctx.fillRect(0,0,160,90);
    }</script>""")
    result = run(ToolCtx(tmp_path, False, clip.doc, clip), dict(file="a.html", target="0.9s", dur="0.2s", fps="10"))
    asset = result.assets[result.data["asset"]]
    raw = media.run(["ffmpeg", "-v", "error", "-i", asset.path, "-pix_fmt", "rgba", "-f", "rawvideo", "-"]).stdout
    assert raw[:4] == bytes.fromhex("0000ffff")
    assert raw[160 * 90 * 4 :][:4] == bytes.fromhex("ff0000ff")


def test_plain_plate_skips_analysis_but_still_checks_the_target(clip, tmp_path, monkeypatch):
    monkeypatch.setattr(html_plate, "analyze_timeline", lambda *a: pytest.fail("analyzed the timeline"))
    (tmp_path / "a.html").write_text("<style>body{margin:0;background:#0f0}</style>")
    ctx = ToolCtx(tmp_path, False, clip.doc, clip)
    result = run(ctx, dict(file="a.html", target="0.9s", dur="0.2s", fps="10"))
    assert result.data["total_frames"] == 2
    monkeypatch.setattr(html_plate, "animate", lambda *a: pytest.fail("captured for a bad target"))
    with pytest.raises(Refused):
        run(ctx, dict(file="a.html", target="nope", dur="0.2s", fps="10"))


def test_last_cut_survives_bucket_cap(clip, tmp_path):
    # 121 seconds rounds to 0.50 s per bucket. Only the final second has tone.
    # The 16 kHz resampler rings just before 1s, so repeat the silent first half-second.
    cuts = tuple(CutItem(f"k{i}", "c0", "0s", "0.5s") for i in range(240)) + (CutItem("k240", "c0", "1s", "2s"),)
    t = compile_timeline(replace(clip.doc, cuts=cuts), {})
    signals = analyze_timeline(t, tmp_path)
    assert signals["bucket_s"] == 0.5
    assert signals["audio"] == [0] * 239 + [1]


def test_flat_beats_bound_boundary_work_per_bucket(tmp_path, monkeypatch):
    t = timeline(tmp_path / "missing")
    text = Op("text", ("0s", "hi"))
    # Unsorted, nested captions cover exactly [0.5, 1.5) and [2, 2.5).
    pins = ((text, 60, 75), (text, 15, 45)) + tuple((text, i, i + 1) for i in range(16, 44))
    calls = 0

    def counted_round(value, digits):
        nonlocal calls
        calls += 1
        return round(value, digits)

    monkeypatch.setattr("vedit.v2.core.map.round", counted_round, raising=False)
    beats, totals = detect_beats(replace(t, pins=pins), [0.8] * 6, [0.1] * 6, 0.5)
    assert [(b["from_s"], b["to_s"]) for b in beats["emphasis_flat"]] == [(0, 0.5), (1.5, 2), (2.5, 3)]
    assert totals["emphasis_flat"] == 3
    # Two edges per bucket plus two per emitted span, independent of caption count.
    assert calls <= 2 * 6 + 2 * 3
