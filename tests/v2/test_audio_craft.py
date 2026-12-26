"""Audio craft acceptance spec.

Air extends picture and system together, replacing only the new voice tail.
Mutes preserve nonzero ambience. Track gains follow a cosine in dB. Duck
detects edited voice and attenuates system or music. Preview uses the master clock.
"""

import json
import os
import sys
import wave

import numpy as np
import pytest
from msgspec.structs import replace

from vedit import media
from vedit.v2.cli import main
from vedit.v2.core.ops import WordTiming, apply_ops, parse_op, track
from vedit.v2.core.scene import klippt_unsupported
from vedit.v2.core.schema import Canvas, Conflict, ProjectDoc, Refused, SourceTrack, VersionPatch
from vedit.v2.core.swarm import check_scope, collide, integrate
from vedit.v2.core.timeline import compile_timeline
from vedit.v2.play import stage_state
from vedit.v2.render import render
from vedit.v2.store import load

SR = 48000


def edit(doc, *lines, words=None):
    return apply_ops(doc, [parse_op(line) for line in lines], words=words)[0]


def take(root, *, stereo=True, floor=0.003, pause=1.0, system=False, loud=0.2):
    t = np.arange(4 * SR) / SR
    voice = np.sin(2 * np.pi * 400 * t) * np.where(t < 4 - pause, loud, floor)
    sources = {}
    for name, signal in [("c0", voice), ("game", 0.1 * np.sin(2 * np.pi * 1000 * t))]:
        if name == "game" and not system:
            continue
        path = root / f"{name}.wav"
        with wave.open(str(path), "wb") as w:
            w.setparams((2 if stereo else 1, 2, SR, 0, "NONE", ""))
            w.writeframes((np.repeat(signal, 2 if stereo else 1) * 32767).astype("<i2").tobytes())
        sources[name] = SourceTrack(name, "microphone" if name == "c0" else "system", str(path), duration_s=4, audio=True, group="a")
    return edit(ProjectDoc(state="ingested", sources=sources, canvas=Canvas(128, 72)), "keep c0@0s c0@4s")


def pcm(doc, root, start=0, end=None):
    t = compile_timeline(doc, {})
    out = render(t, root / "out.wav", backend="ffmpeg", start=start, end=end, project_dir=root)
    with wave.open(str(out), "rb") as w:
        assert w.getnframes() == ((end or t.frames) - start) * 1600
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").reshape(-1, 2).astype(float) / 32768


def level(x):
    return 10 * np.log10(np.mean(x * x))


def tone(x, hz, at, length=0.02):
    window = x[round(at * SR) : round((at + length) * SR), 0]
    return 20 * np.log10(2 * abs(np.mean(window * np.exp(2j * np.pi * hz * np.arange(len(window)) / SR))) + 1e-10)


@pytest.mark.parametrize(("floor", "pause"), [(0.003, 1), (0.025, 1), (0.003, 0.22), (0.003, 0.11)])
def test_mute(tmp_path, floor, pause):
    doc = take(tmp_path, floor=floor, pause=pause)
    original = (tmp_path / "c0.wav").read_bytes()
    doc = edit(doc, "mute 1s dur=500ms", "mute 1.4s to=1.6s")
    x = pcm(doc, tmp_path)
    assert level(x[SR : round(1.6 * SR)]) == pytest.approx(20 * np.log10(floor / np.sqrt(2)), abs=0.6)
    assert np.max(abs(np.diff(x[:, 0]))) < 0.012
    assert np.array_equal(pcm(doc, tmp_path, 27, 54), x[43200:86400])
    assert (tmp_path / "c0.wav").read_bytes() == original
    assert len(list((tmp_path / ".ve/cache").glob("room-*.f32"))) == 1


def test_no_room(tmp_path):
    with pytest.raises(Refused, match="room tone"):
        pcm(edit(take(tmp_path, pause=0, loud=1.0), "mute k1"), tmp_path)


@pytest.mark.parametrize("target", ["microphone", "system", "all"])
def test_gain(tmp_path, target):
    doc = take(tmp_path, system=True)
    opt = "" if target == "all" else f" track={target}"
    x = pcm(edit(doc, "audio-fx k1 gain=-12dB" + opt), tmp_path)
    assert tone(x, 400, 0.5) == pytest.approx(-14 - (0 if target == "system" else 12), abs=0.05)
    assert tone(x, 1000, 0.5) == pytest.approx(-20 - (0 if target == "microphone" else 12), abs=0.05)


@pytest.mark.parametrize("stereo", [True, False])
def test_ramp(tmp_path, stereo):
    doc = edit(take(tmp_path, stereo=stereo), "audio-fx 0.5s gain=-12dB track=microphone ramp=1s")
    assert compile_timeline(doc, {}).pins[0][1:] == (15, 45)
    x = pcm(doc, tmp_path)
    for t in (0, 0.25, 0.5, 0.75, 1):
        assert tone(x, 400, 0.5 + t, 0.01) - tone(x, 400, 0.2) == pytest.approx(-12 * np.cos(np.pi / 2 * (min(1, t + 0.005))), abs=0.04)
    assert np.array_equal(pcm(doc, tmp_path, 22, 55), x[35200:88000])


@pytest.mark.parametrize("stereo", [True, False])
def test_duck(tmp_path, stereo):
    doc = take(tmp_path, stereo=stereo, system=True)
    base = pcm(doc, tmp_path)
    ducked = edit(doc, "duck 0s depth=-10dB release=350ms dur=9999s", "mute 1s-2s")
    x = pcm(ducked, tmp_path)
    assert tone(x, 400, 0.8) == pytest.approx(tone(base, 400, 0.8), abs=0.02)

    def gain(at):
        return tone(x, 1000, at) - tone(base, 1000, at)

    assert gain(0.8) == pytest.approx(-10, abs=0.05)
    assert -10 < gain(1.05) < gain(1.35) < gain(1.8) < 0
    assert gain(2.8) == pytest.approx(-10, abs=0.05)
    assert gain(3.9) > -1
    assert np.max(abs(pcm(ducked, tmp_path, 97, 116) - x[155200:185600])) <= 1 / 32768


def test_air(tmp_path):
    doc = edit(take(tmp_path, system=True), "edge k1 end c0@1s", "air k1 350ms soft=15ms")
    t = compile_timeline(doc, {})
    assert t.pins[0][1:] == (30, t.frames)
    assert doc.cuts[0].end == "c0@1.35s"
    x = pcm(doc, tmp_path)
    assert tone(x, 400, 1.1) < -49
    assert tone(x, 1000, 1.1) == pytest.approx(-20, abs=0.02)
    with pytest.raises(Refused, match="available"):
        edit(doc, "air k1 3s")
    words = {"c0": [WordTiming(0, 1)]}
    doc = edit(doc, "remove afx1", "edge k1 end c0.0", "pace k1 speed=2", "air k1 0.5s", words=words)
    assert doc.cuts[0].end == "c0@2s"
    assert compile_timeline(doc, words).pins[0][1:] == (15, 30)


def test_swarm(tmp_path):
    base = take(tmp_path)
    lines = ("audio-fx k1 gain=-5 track=microphone", "audio-fx k1 gain=-7 track=system", "mute k1", "duck k1")
    doc = edit(base, *lines)
    t = compile_timeline(doc, {})
    check_scope(["audio"], tuple(map(parse_op, lines)), compile_timeline(base, {}), t, {})
    for i, pin in enumerate(t.pins):
        collide([pin], t.pins[i + 1 :])
    with pytest.raises(Conflict):
        collide(t.pins, t.pins)
    branches = {f"v{i}": VersionPatch((parse_op(line),)) for i, line in enumerate(lines)}
    merged, _ = integrate(replace(base, versions=branches), parse_op("merge v0 v1 v2 v3"), {})
    assert merged.tracks == doc.tracks
    doc = edit(doc, "audio-fx k1 gain=-4 track=system ramp=200ms", "skip k1 c0@1s c0@2s")
    assert [track(x) for x in doc.tracks.audio_fx if x.args[0] == "k2"] == ["microphone"]
    assert all("to=k2" in x.args for x in doc.tracks.audio_fx if x.name in ("mute", "duck"))
    reasons = " ".join(klippt_unsupported(compile_timeline(doc, {})))
    assert all(word in reasons for word in ("mute", "duck", "track", "ramp"))
    alt = replace(merged, versions={"alt": VersionPatch(tuple(map(parse_op, ("skip k1 c0@1s c0@2s", "remove afx2:alt:k1"))))})
    promoted, _ = integrate(alt, parse_op("promote alt"), {})
    assert [x.id for x in promoted.tracks.audio_fx if x.args[0] == "k2"] == ["afx1:k2"]


@pytest.mark.parametrize(
    "line",
    [
        "mute 0s",
        "mute c0.1>",
        "mute k1 soft=-2ms",
        "mute k1 track=x",
        "duck k1 depth=0",
        "duck k1 threshold=1",
        "duck k1 release=nan",
        "duck k1 attack=0ms",
        "audio-fx k1 gain=1 ramp=0s",
        "air k1 infs",
    ],
)
def test_invalid(line):
    with pytest.raises(Refused):
        parse_op(line)


def test_cli_air(project, monkeypatch, capsys):
    def ve(*args):
        monkeypatch.setattr(sys, "argv", ["ve", *args])
        status = main()
        data = json.loads(capsys.readouterr().out)
        assert status == 0, data
        return data["data"]

    schema = ve("show", "schema")
    assert {"mute", "air", "duck", "audio-fx"} <= set(schema["operations"])
    ve("do", "edge k1 end c0@2s")
    before = load(project)
    assert ve("do", "air k1 0.5s", "--scope", "cuts")["created"] == ["afx1"]
    assert "mute" in str(ve("show", "tracks"))
    assert stage_state(project)["tracks"]["audio_fx"][0]["kind"] == "mute"
    ve("undo")
    after = load(project)
    assert (after.cuts, after.tracks) == (before.cuts, before.tracks)


def test_air_reused_source_and_native_grid(tmp_path):
    base = take(tmp_path)
    src = replace(base.sources["c0"], fps_num=24)
    base = replace(base, sources={"c0": src})
    edited = edit(base, "keep c0@0.5s c0@1s", "air k2 350ms")
    t = compile_timeline(edited, {})
    # 12 original source frames + 8 new ones, mapped from 24 to 30 fps.
    assert t.frames == 145
    assert t.pins[0][1:] == (135, 145)
    alt = replace(base, versions={"v": VersionPatch(tuple(map(parse_op, ("edge k1 end c0@1s", "air k1 350ms", "remove v:afx1"))))})
    promoted, _ = integrate(alt, parse_op("promote v"), {})
    assert promoted.cuts[0].end == "c0@1.35s" and not promoted.tracks.audio_fx
    with pytest.raises(Refused, match="alternate version"):
        apply_ops(edit(base, "edge k1 end c0.0"), [parse_op("air k1 1s")], "v:", words={"c0": [WordTiming(0, 1)]})


def test_gain_after_splice_and_duck_after_gain(tmp_path):
    doc = take(tmp_path, system=True)
    fx = edit(doc, "mute 1s-1.5s", "audio-fx k1 gain=-24dB track=microphone", "duck 0s")
    x = pcm(fx, tmp_path)
    assert tone(x, 400, 1.2) == pytest.approx(-50.46 - 24, abs=0.3)
    assert tone(x, 1000, 0.8) == pytest.approx(-20, abs=0.02)
    fx = edit(doc, "duck 0s depth=-6dB", "duck 0.5s depth=-15dB", "music 0s " + doc.sources["game"].path + " gain=-20dB")
    x = pcm(fx, tmp_path)
    assert tone(x, 1000, 0.9) == pytest.approx(20 * np.log10(0.1 * 10 ** (-15 / 20) + 0.01), abs=0.04)


def test_word_line_point_and_range(tmp_path):
    words = {"c0": [WordTiming(0.5, 1), WordTiming(1.2, 1.6)]}
    doc = edit(take(tmp_path), "mute c0.0", "mute L1", "mute c0.0>-c0.1<", "duck c0.1>", "mute c0.0< dur=0.5s soft=0ms")
    assert [p[1:] for p in compile_timeline(doc, words).pins] == [(15, 30), (15, 48), (30, 36), (48, 120), (15, 30)]


def test_air_picture_continues(tmp_path):
    doc = take(tmp_path, system=True)
    path = tmp_path / "screen.mkv"
    media.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=black:s=128x72:r=30:d=4,drawbox=color=white:t=fill:enable='gte(t,1)'",
            "-c:v",
            "ffv1",
            path,
        ]
    )
    screen = SourceTrack("screen0", "screen", str(path), duration_s=4, width=128, height=72, group="a", fps_num=30)
    doc = replace(doc, sources={**doc.sources, screen.id: screen})
    doc = edit(doc, "drop k1", "keep screen0@0s screen0@1s", "air k2 0.5s", "duck 0s")
    out = render(compile_timeline(doc, {}), tmp_path / "master.mp4", backend="ffmpeg", project_dir=tmp_path)
    raw = media.run(["ffmpeg", "-v", "error", "-i", out, "-vf", "scale=2:2,format=gray", "-f", "rawvideo", "-"]).stdout
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 4)
    assert len(frames) == 45
    assert frames[29].max() < 10
    assert frames[30:].min() > 245


@pytest.mark.parametrize("loud,pause", [(0, 0), (0.2, 0.3)])
def test_digital_silence(tmp_path, loud, pause):
    x = pcm(edit(take(tmp_path, loud=loud, floor=0, pause=pause), "mute 1s-2s"), tmp_path)
    assert not x[SR : 2 * SR].any()


def test_short_room_beats_long_speech(tmp_path):
    doc = take(tmp_path, loud=0.05, floor=0.001, pause=0.3)
    x = pcm(edit(doc, "mute 0.5s-2.5s"), tmp_path)
    assert level(x[SR : 2 * SR]) == pytest.approx(-63, abs=1)


@pytest.mark.parametrize("native,rate", [(30, 60), (24, 30), (25, 30)])
def test_air_follows_owner(tmp_path, native, rate):
    base = take(tmp_path)
    doc = replace(base, canvas=replace(base.canvas, fps_num=rate), sources={"c0": replace(base.sources["c0"], fps_num=native)})
    doc = edit(doc, "keep c0@0s c0@1s", "air k2 350ms", "air k2 650ms soft=12ms")
    assert len(doc.tracks.audio_fx) == 1
    assert compile_timeline(doc, {}).pins[0][1:] == (5 * rate, 6 * rate)
    moved = edit(doc, "move k2 0")
    assert compile_timeline(moved, {}).pins[0][1:] == (rate, 2 * rate)
    trimmed = edit(moved, "edge k2 end c0@1.6s", "edge k2 start c0@1.2s")
    t = compile_timeline(trimmed, {})
    assert t.pins[0][1:] == (0, t.shots[0].end_frame)
    for line in ("edge k2 end c0@1s", "drop k2"):
        assert not edit(doc, line).tracks.audio_fx
    stale = compile_timeline(replace(doc, cuts=doc.cuts[:1]), {})
    assert not stale.pins and any(f.code == "PIN_DRIFT" for f in stale.findings)


def test_air_limit_and_owner_validation(tmp_path):
    doc = take(tmp_path)
    doc = replace(doc, sources={"c0": replace(doc.sources["c0"], fps_num=24, duration_s=1.022)}, canvas=replace(doc.canvas, fps_num=60))
    with pytest.raises(Refused, match="available"):
        edit(doc, "edge k1 end c0@1s", "air k1 25ms")
    for owner in ("bad", "k99"):
        with pytest.raises(Refused):
            edit(doc, f"mute c0@0s-c0@1s cut={owner}")


def test_split_owned_mutes_and_replay(tmp_path):
    doc = take(tmp_path)
    lines = [f"mute c0@{a}s-c0@{b}s cut=k1" for a, b in [(0, 1), (2, 3), (1, 2), (0, 3)]]
    lines += ["skip k1 c0@1s c0@2s", "mute c0@3s-c0@4s cut=v:k1", "remove v:afx4:v:k1"]
    alt = replace(doc, versions={"v": VersionPatch(tuple(map(parse_op, lines)))})
    promoted, _ = integrate(alt, parse_op("promote v"), {})
    assert [p[1:] for p in compile_timeline(promoted, {}).pins] == [(0, 30), (30, 60), (0, 30), (60, 90)]
    assert all("v:" not in str(op) for op in promoted.tracks.audio_fx)


def test_air_handles(tmp_path):
    base = edit(take(tmp_path), "edge k1 end c0@1s", "air k1 0.5s", "keep c0@2s c0@3s")
    tail = pcm(edit(base, "pace k1 trail=0.2s"), tmp_path)
    assert tone(tail, 400, 1.6) < -48
    lead = pcm(edit(base, "pace k2 lead=0.2s"), tmp_path)
    assert tone(lead, 400, 1.4) == pytest.approx(-14, abs=0.1)
    whole = pcm(edit(base, "pace k2 lead=0.2s", "mute k2"), tmp_path)
    assert tone(whole, 400, 1.4) < -48


def test_ramp_handles_and_ceil(tmp_path):
    base = edit(take(tmp_path), "edge k1 end c0@1s", "keep c0@2s c0@3s lead=0.2s")
    x = pcm(edit(base, "audio-fx k2 gain=-12 ramp=1s"), tmp_path)
    for at in (0.9, 1):
        assert tone(x, 400, at) == pytest.approx(-26, abs=0.1)
    assert compile_timeline(edit(base, "audio-fx 0s gain=-12 ramp=45ms"), {}).pins[0][1:] == (0, 2)


def test_duck_retune_and_release(tmp_path):
    base = edit(take(tmp_path, system=True), "duck 0s depth=-10dB")
    line = "duck 0s depth=-4dB dur=1s release=500ms"
    doc = edit(base, line)
    assert [fx.id for fx in doc.tracks.audio_fx] == ["afx1"]
    branch = replace(base, versions={"v": VersionPatch((parse_op(line),))})
    assert integrate(branch, parse_op("merge v"), {})[0].tracks == doc.tracks
    x = pcm(doc, tmp_path)
    assert tone(x, 1000, 0.8) == pytest.approx(-24, abs=0.05)
    partial = pcm(doc, tmp_path, 33, 45)
    assert tone(partial, 1000, 0.1) == pytest.approx(tone(x, 1000, 1.2), abs=0.02)
    t = compile_timeline(edit(take(tmp_path), "duck k1"), {})
    assert any(f.code == "DUCK_NOOP" and f.sev == "advisory" for f in t.findings)


def test_system_gain_does_not_follow_voice(tmp_path):
    base = take(tmp_path, system=True)
    doc = replace(base, sources={k: replace(v, group="") for k, v in base.sources.items()})
    doc = edit(doc, "drop k1", "keep game@0s game@1s", "keep c0@2s c0@3s lead=0.2s", "audio-fx k2 gain=-12", "duck 0s")
    assert tone(pcm(doc, tmp_path), 400, 0.9) == pytest.approx(-14, abs=0.1)


def test_splice_only_near_preview(tmp_path, monkeypatch):
    from vedit.v2 import render as renderer

    folders = []
    original = renderer.splice

    def capture(span, lo, hi, chain, mutes, folder, cache, **kwargs):
        folders.append(folder)
        return original(span, lo, hi, chain, mutes, folder, cache, **kwargs)

    monkeypatch.setattr(renderer, "splice", capture)
    doc = edit(take(tmp_path), "mute 2s-3s")
    pcm(doc, tmp_path, 0, 30)
    assert not folders
    pcm(doc, tmp_path, 45, 60)
    # Splice once, beside the output. A redirected cache must never receive temporary audio.
    (scratch,) = folders
    assert scratch.parent == tmp_path and not scratch.exists()


def test_incoming_system_ramp(tmp_path):
    base = edit(take(tmp_path, system=True), "edge k1 end c0@1s", "keep c0@2s c0@3s", "audio-fx k1 gain=-90 track=system")
    reference = pcm(edit(base, "audio-fx k2 gain=-12 track=system"), tmp_path)
    ramped = pcm(edit(base, "audio-fx k2 gain=-12 track=system ramp=1s"), tmp_path)
    assert tone(reference, 1000, 0.94) > -50
    assert tone(ramped, 1000, 0.94) == pytest.approx(tone(reference, 1000, 0.94), abs=0.02)


def test_offset_envelope(tmp_path):
    from vedit.v2.audio_craft import envelope

    path = tmp_path / "offset.mkv"
    media.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=s=32x32:d=1",
            "-itsoffset",
            "0.3",
            "-f",
            "lavfi",
            "-i",
            "sine=r=48000:d=0.5",
            "-c:a",
            "pcm_s16le",
            path,
        ]
    )
    levels = envelope(SourceTrack("a", "microphone", str(path)), tmp_path, None)
    assert np.all(levels[:29] <= -100) and np.all(levels[31:75] > -30)


def test_mute_spanning_cuts_and_skip(tmp_path):
    base = edit(take(tmp_path), "edge k1 end c0@1s", "keep c0@1s c0@2s", "keep c0@2s c0@3s")
    span_doc = edit(base, "mute k1 to=k3")
    x = pcm(span_doc, tmp_path)
    assert all(tone(x, 400, t, 0.3) < -42 for t in (0.3, 1.3, 2.3))

    dur_doc = edit(base, "mute k1 dur=2s")
    y = pcm(dur_doc, tmp_path)
    assert tone(y, 400, 0.3, 0.3) < -42 and tone(y, 400, 1.3, 0.3) < -42 and tone(y, 400, 2.3, 0.3) > -20

    skip_doc = edit(take(tmp_path), "mute k1", "skip k1 c0@1s c0@2s")
    z = pcm(skip_doc, tmp_path)
    assert tone(z, 400, 0.3, 0.3) < -42 and tone(z, 400, 1.3, 0.3) < -42


def test_subframe_owned_mute_dropped(tmp_path):
    base = take(tmp_path)
    src = replace(base.sources["c0"], fps_num=60, fps_den=1)
    doc = replace(base, canvas=Canvas(160, 90, 30, 1), sources={"c0": src})
    doc = edit(doc, "edge k1 end c0@2s", "air k1 500ms", "edge k1 end c0@2.017s")
    assert not doc.tracks.audio_fx
    assert not compile_timeline(doc, {}).findings


def test_spliced_system_gain_chain(tmp_path):
    # Use the take with a quiet tail so the splice has room tone.
    base = take(tmp_path)
    doc = edit(
        replace(base, sources={"c0": replace(base.sources["c0"], role="system")}),
        "mute 1s-1.5s track=system",
        "audio-fx 0.5s-2s gain=-6 track=system",
        "audio-fx 2s gain=-12 track=system ramp=1s",
    )
    x = pcm(doc, tmp_path)
    assert tone(x, 400, 0.7) == pytest.approx(tone(x, 400, 0.2) - 6, abs=0.1)


def test_mutes_decode_shared_room_once_per_take(tmp_path, monkeypatch):
    # Only the last 110 ms are quiet. Both holds must loop the same 100 ms
    # recording, even though their replacement lengths differ.
    reads = []
    run = media.run

    def record(args, **kwargs):
        if "-ss" in args and "-t" in args and args[-1] == "-":
            reads.append(args)
        return run(args, **kwargs)

    monkeypatch.setattr(media, "run", record)
    doc = edit(take(tmp_path, pause=0.11), "mute 1s dur=300ms soft=10ms", "mute 2s dur=500ms soft=10ms")
    x = pcm(doc, tmp_path)
    assert np.array_equal(x[SR : SR + 12000], x[2 * SR : 2 * SR + 12000])
    assert level(x[2 * SR : 2 * SR + 24000]) == pytest.approx(-53.5, abs=1)
    assert len(reads) == 1


def test_late_preview_skips_discarded_ramp_packets(tmp_path, monkeypatch):
    doc = edit(take(tmp_path), "audio-fx k1 gain=-12 ramp=4s", "audio-fx 0s gain=-6 ramp=4s")
    master = pcm(doc, tmp_path)
    graphs = []
    run = media.run

    def capture(args, **kwargs):
        if "-/filter_complex" in args:
            graphs.append(args[args.index("-/filter_complex") + 1].read_text())
        return run(args, **kwargs)

    monkeypatch.setattr(media, "run", capture)
    preview = pcm(doc, tmp_path, 61, 72)
    assert np.array_equal(preview, master[97600:115200])
    assert graphs[0].count("aeval=") == 2
    # Sample 97600 is inside packet 95. Both ramps must still process that packet.
    assert "asetnsamples=n=1024:p=0,atrim=start_sample=97280,aeval=" in graphs[0]


def test_repeated_mutes_scan_once_but_choose_local_room(tmp_path, monkeypatch):
    from vedit.v2 import audio_craft

    doc = take(tmp_path)
    # Two distinct 200 ms patches, each closest to a different mute.
    data = np.full(4 * SR, 9000, dtype="<i2")
    data[: SR // 5] = 60
    data[-SR // 5 :] = -90
    with wave.open(str(tmp_path / "c0.wav"), "wb") as w:
        w.setparams((2, 2, SR, 0, "NONE", ""))
        w.writeframes(data.repeat(2).tobytes())

    scans = []
    scan = audio_craft._patches

    def record(levels, length):
        scans.append(length)
        return scan(levels, length)

    monkeypatch.setattr(audio_craft, "_patches", record)
    x = pcm(edit(doc, "mute 1s dur=200ms soft=0ms", "mute 3s dur=200ms soft=0ms"), tmp_path)
    assert np.all(x[SR : SR + SR // 5] == 60 / 32768)
    assert np.all(x[3 * SR : 3 * SR + SR // 5] == -90 / 32768)
    assert scans == [20]


def test_room_selection_keeps_overlap_and_tie_rules():
    from vedit.v2.audio_craft import HOP, _patch_picker

    levels = np.full(60, -10, dtype=np.float32)
    for start in (0, 20, 40):
        levels[start : start + 10] = -55
    pick = _patch_picker(levels)
    # Ignore the overlapping middle patch. Equal distances favor the earlier one.
    assert pick(10 * HOP, 20, 30) == (0, 10 * HOP)
    assert pick(9 * HOP, 21, 30) == (40 * HOP, 10 * HOP)
    # When all patches overlap, use the closest one anyway.
    assert pick(10 * HOP, 9, 50) == (0, 10 * HOP)
    # Adaptive search ranks quietness first and permits overlap.
    levels[levels == -55] = -32
    levels[20:30] = -35
    adaptive = _patch_picker(levels)
    assert adaptive(10 * HOP, 20, 30) == (20 * HOP, 10 * HOP)
    assert adaptive(10 * HOP, 40, 50) == (20 * HOP, 10 * HOP)


@pytest.mark.parametrize("stereo", [True, False])
def test_local_room_uses_original_samples_without_extra_decodes(tmp_path, monkeypatch, stereo):
    from vedit.v2 import audio_craft

    doc = take(tmp_path, stereo=stereo)
    # Each hold has exactly one local 200 ms quiet patch, just before it.
    data = np.full(4 * SR, 9000, dtype="<i2")
    for i in range(4):
        data[i * SR : i * SR + SR // 5] = 60 + i * 10
    with wave.open(str(tmp_path / "c0.wav"), "wb") as w:
        w.setparams((2 if stereo else 1, 2, SR, 0, "NONE", ""))
        w.writeframes(data.repeat(2 if stereo else 1).tobytes())

    doc = edit(doc, *(f"mute {i}.5s dur=200ms soft=0ms" for i in range(4)))
    reads = []
    original = audio_craft._decode_room

    def record(src, offset, size, **kwargs):
        reads.append(offset)
        return original(src, offset, size, **kwargs)

    monkeypatch.setattr(audio_craft, "_decode_room", record)
    x = pcm(doc, tmp_path)
    for i in range(4):
        start = i * SR + SR // 2
        expected = round((60 + i * 10) / (1 if stereo else np.sqrt(2)))
        assert np.all(x[start : start + SR // 5] == expected / 32768)
    assert reads == []


def test_later_mute_reads_original_room_after_earlier_replacement(tmp_path):
    doc = take(tmp_path)
    data = np.full(4 * SR, 9000, dtype="<i2")
    data[SR : SR + SR // 5] = 60
    data[3 * SR : 3 * SR + SR // 5] = -90
    with wave.open(str(tmp_path / "c0.wav"), "wb") as w:
        w.setparams((2, 2, SR, 0, "NONE", ""))
        w.writeframes(data.repeat(2).tobytes())

    # The first hold overwrites the closest quiet patch for the second hold.
    doc = edit(doc, "edge k1 start c0@0.5s", *(f"mute {t}s dur=200ms soft=0ms" for t in (0.5, 1, 2, 3)))
    x = pcm(doc, tmp_path)
    assert np.all(x[SR // 2 : SR // 2 + SR // 5] == -90 / 32768)
    assert np.all(x[SR : SR + SR // 5] == 60 / 32768)


@pytest.mark.parametrize("swap", ["before_analysis", "after_analysis", "never"])
def test_room_splice_keeps_one_recording_and_releases_it(tmp_path, monkeypatch, swap):
    from vedit.v2 import render as renderer

    doc = take(tmp_path)
    path = tmp_path / "c0.wav"
    path.rename(tmp_path / "original.wav")
    for name, quiet, start in (("original.wav", 60, 0), ("replacement.wav", -90, 3)):
        data = np.full(4 * SR, 9000, dtype="<i2")
        data[start * SR : start * SR + SR // 5] = quiet
        with wave.open(str(tmp_path / name), "wb") as w:
            w.setparams((2, 2, SR, 0, "NONE", ""))
            w.writeframes(data.repeat(2).tobytes())
    path.symlink_to("original.wav")

    def redirect():
        path.unlink()
        path.symlink_to("replacement.wav")

    pin = renderer._PcmInputs.pin
    run = media.run
    pinned = []
    inherited = []

    def capture(self, source, end):
        fd = pin(self, source, end)
        assert fd is not None
        pinned.append(fd)
        if swap == "before_analysis":
            redirect()
        return fd

    def record(args, **kwargs):
        if "-/filter_complex" in args:
            inherited.extend(kwargs.get("pass_fds", ()))
            for fd in pinned:
                try:
                    stat = os.fstat(fd)
                except OSError:
                    continue
                assert not os.path.samestat(stat, (tmp_path / "original.wav").stat())
        done = run(args, **kwargs)
        if swap == "after_analysis" and "-af" in args and "astats=" in args[args.index("-af") + 1]:
            redirect()
        return done

    monkeypatch.setattr(renderer._PcmInputs, "pin", capture)
    monkeypatch.setattr(media, "run", record)
    doc = edit(doc, *(f"mute {t}s dur=200ms soft=0ms" for t in (0.5, 1, 1.5, 2)))
    x = pcm(doc, tmp_path)
    assert pinned
    # The first hold can borrow from the buffer. Later ones need the original file.
    for start in (SR // 2, SR, 3 * SR // 2, 2 * SR):
        assert np.all(x[start : start + SR // 5] == 60 / 32768)
    assert not inherited


@pytest.mark.parametrize("speed", [1, 1.25])
def test_mute_preview_stops_after_last_soft_edge(tmp_path, monkeypatch, speed):
    doc = edit(take(tmp_path), f"pace k1 speed={speed}", "mute 1.3s-1.6s soft=50ms", "mute 1.65s-2.1s soft=100ms")
    master = pcm(doc, tmp_path)
    sizes = []
    run = media.run

    def record(args, **kwargs):
        result = run(args, **kwargs)
        if str(args[-1]).endswith(".pcm"):
            sizes.append(os.stat(args[-1]).st_size)
        return result

    monkeypatch.setattr(media, "run", record)
    preview = pcm(doc, tmp_path, 42, 57)
    assert np.array_equal(preview, master[42 * 1600 : 57 * 1600])
    # Preserve the packet grid from zero through the last soft edge
    # (2.1 s + 100 ms), even though the preview ends at 1.9 s.
    assert sizes == [round(2.2 * SR) * 2 * 4]


def test_mute_preview_keeps_timed_gain_packet_boundaries(tmp_path):
    doc = edit(take(tmp_path), "mute 1.4s-1.6s", "audio-fx 1.7s gain=-12 dur=200ms")
    master = pcm(doc, tmp_path)
    # The preview starts between packets. A gain evaluated on a new packet
    # grid would switch on or off at a different sample.
    assert np.array_equal(pcm(doc, tmp_path, 37, 61), master[37 * 1600 : 61 * 1600])


def test_mute_preview_keeps_final_fade_packet_boundaries(tmp_path):
    doc = take(tmp_path)
    frames = 121
    src = replace(doc.sources["c0"], duration_s=frames / 30)
    data = np.full((frames * 1600, 2), 12000, dtype="<i2")
    data[:SR] = 60
    with wave.open(src.path, "wb") as w:
        w.setparams((2, 2, SR, 0, "NONE", ""))
        w.writeframes(data.tobytes())
    doc = edit(replace(doc, sources={"c0": src}), "edge k1 end c0@4.033333s", "mute 2s-2.2s")
    master = pcm(doc, tmp_path)
    assert len(master) == frames * 1600
    preview = pcm(doc, tmp_path, 51, frames)
    assert np.array_equal(preview, master[51 * 1600 :])


@pytest.mark.parametrize(
    ("system", "target", "music_db", "system_db"),
    [
        (False, "", -10, None),
        (False, "track=music", -10, None),
        (True, "", 0, -10),
        (True, "track=music", -10, 0),
        (True, "track=all", -10, -10),
        (True, "track=music", -10, -5),
    ],
)
def test_music_duck(tmp_path, system, target, music_db, system_db):
    doc = take(tmp_path, system=system, pause=2)
    for name, hz in (("song", 1500), ("hit", 2000)):
        media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"sine=f={hz}:r=48000:d=4", tmp_path / f"{name}.wav"])
    doc = edit(doc, f"music 0s {tmp_path}/song.wav dur=4s", f"sfx 0s {tmp_path}/hit.wav dur=4s")
    baseline = pcm(doc, tmp_path)
    ducked = edit(doc, f"duck 0s dur=3s {target}")
    if system_db == -5:
        ducked = edit(ducked, "duck 0s track=system depth=-5dB")
    assert not any(f.code == "DUCK_NOOP" for f in compile_timeline(ducked, {}).findings)
    result = pcm(ducked, tmp_path)
    for hz, expected in ((1500, music_db), (1000, system_db), (2000, 0), (400, 0)):
        if expected is not None:
            assert tone(result, hz, 1) - tone(baseline, hz, 1) == pytest.approx(expected, abs=0.1)
    assert tone(result, 1500, 3.8) == pytest.approx(tone(baseline, 1500, 3.8), abs=0.2)


def test_duck_noop_is_per_target(tmp_path):
    doc = take(tmp_path)
    doc = edit(doc, f"music 0s {tmp_path}/c0.wav", "duck 0s track=music", "duck 0s track=system")
    assert [f.at for f in compile_timeline(doc, {}).findings if f.code == "DUCK_NOOP"] == ["afx2"]


@pytest.mark.parametrize(("extra", "audible"), [
    (["camera=cam.mp4"], {400, 1000}),
    (["camera=cam.mp4", "system=other.wav"], {400, 700}),
    (["camera=cam.mp4", "dialogue=other.wav"], {700, 1000}),
    (["camera=cam.mp4", "mic=other.wav"], {700, 1000}),
    (["mic=other.wav"], {700, 1000}),
])
def test_raw_pair_sound(tmp_path, monkeypatch, capsys, extra, audible):
    monkeypatch.chdir(tmp_path)
    for name, hz in (("screen.mp4", 1000), ("cam.mp4", 400), ("other.wav", 700)):
        video = ["-f", "lavfi", "-i", "color=s=128x72:d=2:r=30"] if name.endswith(".mp4") else []
        media.run(["ffmpeg", "-v", "error", *video, "-f", "lavfi", "-i", f"sine=f={hz}:d=2:r=48000", name])
    monkeypatch.setattr(sys, "argv", ["ve", "init", "screen=screen.mp4", *extra, "--preset", "split"])
    assert main() == 0, capsys.readouterr()
    sound = pcm(load(tmp_path), tmp_path)
    for hz in (400, 700, 1000):
        db = tone(sound, hz, 1, 0.2)
        assert db > -26 if hz in audible else db < -55


def test_quiet_voice_ducks_music_and_respects_override(tmp_path):
    # A sine of peak 0.016 is -39 dB RMS. Compare with the same mix during its quiet tail.
    doc = take(tmp_path, loud=0.016, pause=2)
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=f=1500:d=4:r=48000", tmp_path / "bed.wav"])
    base = edit(doc, f"music 0s {tmp_path}/bed.wav dur=4s")
    for option, delta in (("", -10), ("threshold=-35dB", 0)):
        sound = pcm(edit(base, f"duck 0s track=music {option}"), tmp_path)
        assert tone(sound, 1500, 1) - tone(sound, 1500, 3.9) == pytest.approx(delta, abs=0.1)


@pytest.mark.parametrize("damage", ["unregistered", "truncated", "symlink", "overwrite", "intact"])
def test_quiet_track_verifies_room_cache(tmp_path, damage, monkeypatch):
    from types import SimpleNamespace

    from vedit.v2.audio_craft import feature_key
    from vedit.v2.cache import Cache
    from vedit.v2.tools.builtin.analyze import quiet_track

    doc = take(tmp_path)
    ctx = SimpleNamespace(root=tmp_path, doc=doc, compiled=compile_timeline(doc, {}))
    src = doc.sources["c0"]
    key = feature_key(src)
    expected, _ = quiet_track(ctx, src)
    assert len(expected) == 400
    cache = Cache(tmp_path)
    path = cache.root / f"room-{key}.f32"
    with cache.db:
        cache.db.execute("UPDATE artifacts SET last_used_at=0 WHERE key=?", (key,))
        if damage == "unregistered":
            cache.db.execute("DELETE FROM artifacts WHERE key=?", (key,))
    if damage == "symlink":
        other = tmp_path / "other"
        other.write_bytes(bytes(expected.nbytes))
        path.unlink()
        path.symlink_to(other)
    elif damage == "intact":
        monkeypatch.setattr(media, "run", lambda *a, **kw: pytest.fail("recomputed a valid hit"))
    else:
        path.write_bytes(bytes(4 if damage == "truncated" else expected.nbytes))
    actual, _ = quiet_track(ctx, src)
    np.testing.assert_array_equal(actual, expected)
    assert cache.db.execute("SELECT last_used_at FROM artifacts WHERE key=?", (key,)).fetchone()[0] > 0
    cache.db.close()


@pytest.mark.parametrize("caller", ["quiet", "join"])
def test_analysis_cache_swap_keeps_measurements_private(tmp_path, monkeypatch, caller):
    from types import SimpleNamespace

    from vedit.v2 import audio_analysis
    from vedit.v2.cache import Cache
    from vedit.v2.tools.builtin.analyze import quiet_track

    doc = edit(take(tmp_path), "mute 1s dur=500ms")
    doc = replace(doc, cuts=(replace(doc.cuts[0], end="1s"), replace(doc.cuts[0], id="k2", start="2s")))
    timeline = compile_timeline(doc, {})
    outside = tmp_path / "outside"
    outside.mkdir()
    original = Cache.__init__

    def swap(cache, *args, **kwargs):
        original(cache, *args, **kwargs)
        cache.root.rename(tmp_path / "saved")
        cache.root.symlink_to(outside)

    monkeypatch.setattr(Cache, "__init__", swap)
    if caller == "quiet":
        ctx = SimpleNamespace(root=tmp_path, doc=doc, compiled=timeline)
        assert len(quiet_track(ctx, doc.sources["c0"])[0]) == 400
    else:
        assert "j1" in audio_analysis.analyze(timeline, {}, tmp_path, True)[0]
    assert not list(outside.iterdir())


@pytest.mark.parametrize("mute", [False, True])
def test_partial_audio_with_redirected_cache(tmp_path, monkeypatch, mute):
    doc = take(tmp_path)
    if mute:
        doc = edit(doc, "mute 1s dur=500ms")
    outside = tmp_path / "outside"
    outside.mkdir()
    (tmp_path / ".ve").mkdir()
    (tmp_path / ".ve/cache").symlink_to(outside)
    run = media.run

    def check(*args, **kwargs):
        assert not list(outside.iterdir())
        return run(*args, **kwargs)

    monkeypatch.setattr(media, "run", check)
    x = pcm(doc, tmp_path, 27, 54)
    amplitude = 0.003 if mute else 0.2
    assert level(x[4800:24000]) == pytest.approx(20 * np.log10(amplitude / np.sqrt(2)), abs=0.6)
    assert not list(outside.iterdir())


@pytest.mark.parametrize("compute", [False, True])
@pytest.mark.parametrize("redirect", ["file", "cache", ".ve", "directory", "oversized"])
def test_join_analysis_ignores_redirected_metrics(tmp_path, compute, redirect):
    from vedit.v2.audio_analysis import analyze

    doc = take(tmp_path)
    doc = replace(doc, cuts=(replace(doc.cuts[0], end="1s"), replace(doc.cuts[0], id="k2", start="2s")))
    timeline = compile_timeline(doc, {})
    assert analyze(timeline, {}, tmp_path, False) == ({}, {})
    assert not (tmp_path / ".ve").exists()
    original = analyze(timeline, {}, tmp_path, True)
    assert "j1" in original[0]
    assert analyze(timeline, {}, tmp_path, False) == original
    cache = tmp_path / ".ve/cache"
    (path,) = cache.glob("join-*.json")
    outside = tmp_path / "outside"
    outside.mkdir()
    bogus = b'{"voice_step_db":99,"room_step_db":null,"pre_onset_db":null,"system_cut_db":null}'
    if redirect == "oversized":
        # Valid JSON even at the boundary, so truncating to the first 4096 bytes would accept false evidence.
        path.write_bytes(bogus.ljust(4096))
        assert analyze(timeline, {}, tmp_path, False)[0]["j1"].voice_step_db == 99
        path.write_bytes(bogus.ljust(4097))
    elif redirect == "directory":
        path.unlink()
        path.mkdir()
    else:
        target = path if redirect == "file" else cache if redirect == "cache" else cache.parent
        foreign = outside / path.relative_to(target.parent)
        foreign.parent.mkdir(parents=True, exist_ok=True)
        foreign.write_bytes(bogus)
        target.rename(tmp_path / "saved")
        target.symlink_to(outside / target.name)
    before = {p: p.read_bytes() for p in outside.rglob("*") if p.is_file()}
    assert analyze(timeline, {}, tmp_path, compute) == (original if compute else ({}, {}))
    assert {p: p.read_bytes() for p in outside.rglob("*") if p.is_file()} == before
