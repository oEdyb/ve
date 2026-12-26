import json
import os
import shutil
import sqlite3
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

from vedit import media
from vedit.v2.cli import main
from vedit.v2.core.ops import WordTiming, parse_op
from vedit.v2.core.scene import klippt_unsupported
from vedit.v2.core.schema import CutItem, ProjectDoc, Refused, SourceTrack
from vedit.v2.core.timeline import compile_timeline
from vedit.v2.ingest import read_transcript
from vedit.v2.render import render
from vedit.v2.store import load
from vedit.v2.tools.builtin import tighten
from vedit.v2.tools.registry import ToolCtx


@pytest.fixture
def ve(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    def invoke(*args, fail=False):
        monkeypatch.setattr(sys, "argv", ["ve", *args])
        status = main()
        result = json.loads(capsys.readouterr().out)
        assert status == (2 if fail else 0), result
        if fail:
            assert result["error"] and result["fix"]
            return result
        return result["data"]

    return invoke


def init(ve, volume="0"):
    media.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=s=128x72:r=30:d=6",
            "-f",
            "lavfi",
            "-i",
            "sine=f=1000:r=48000:d=6",
            "-af",
            f"volume='{volume}':eval=frame",
            "-c:a",
            "pcm_s16le",
            "a.mkv",
        ]
    )
    ve("init", "a.mkv", "--preset", "short")


@pytest.mark.parametrize("bad", ["gain=inf", "gain=NaN", "fade=1s,2s,3s", "fade=-1s", "cue=-1s", "cue=f3", "to=k1 dur=2s", "gain=3 gain=4"])
def test_bad_options(bad):
    with pytest.raises(Refused):
        parse_op(f"sfx k1 tone.wav {bad}")


@pytest.mark.parametrize("kind", ["sfx", "music"])
def test_track(ve, kind):
    init(ve)
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=f=1000:r=48000:d=6", "-af", "adelay=1000", "tone.wav"])
    ve("do", f"{kind} k1 tone.wav to=k1 fade=4s,3s", fail=True)
    ve("do", f"{kind} 1s tone.wav to=1s", fail=True)
    ve("do", f"{kind} k1 tone.wav to=k1 cue=1s gain=-6dB fade=1s")
    t = compile_timeline(load(Path.cwd()), {})
    assert klippt_unsupported(t)
    assert t.pins[-1][2] == t.frames
    full = media.decode_mono(render(t, Path("full.wav"), backend="ffmpeg"), 48000)
    part = media.decode_mono(render(t, Path("part.wav"), backend="ffmpeg", start=t.fps * 0.5, end=t.fps * 5.5), 48000)
    assert np.max(abs(full[96000:100000])) == pytest.approx(0.125 * 10 ** (-6 / 20), abs=0.001)
    for i in [24000, 264000]:
        assert np.max(abs(full[i - 240 : i + 240])) == pytest.approx(0.0313, abs=0.001)
    np.testing.assert_allclose(part[500:-500], full[24500:263500], atol=0.0001)


def test_music_bed(ve, monkeypatch):
    init(ve)
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=f=1000:r=48000:d=7", "tone.wav"])
    args = ("run", "music-bed", "from=k1", "to=k1", "file=tone.wav", "cue=1s")
    data = ve(*args)
    assert data["song_lufs"] == pytest.approx(-21.1, abs=0.2)
    assert data["voice_lufs"] == -17
    assert data["voice_measured"] is False
    assert "too short" in ve(*args[:-1], "cue=1.1s", fail=True)["error"]
    gain = round(-43 - data["song_lufs"], 1)
    assert load(Path.cwd()).tracks.music[0].args == ("k1", "tone.wav", "to=k1", "cue=1s", "fade=2.5s,1.5s", f"gain={gain}dB")
    ve("run", "music-bed", "from=k1", "to=k1", "file=a.mkv", "voice_lufs=-17", fail=True)
    monkeypatch.setattr(media, "run", lambda *a, **kw: pytest.fail("measurement not cached"))
    assert ve(*args, "voice_lufs=-17")["changes_total"] == 0
    assert ve(*args, "voice_lufs=-17", "under=20")["changes"] == ["remove", "music"]
    assert len(load(Path.cwd()).tracks.music) == 1


def test_skip(ve):
    init(ve)
    ve("do", "pace k1 lead=0.1 trail=0.2 speed=1.2", "layout k1 full", "zoom k1 2", "place k1 image.png", "audio-fx k1 gain=-4")
    ve("do", "text k1 Early dur=1s", "music k1 song.wav to=k1", "text k1 Entire", "cam k1 on")
    for a, b in [(0, 2), (4, 3), (1, 6), (1, 7)]:
        ve("do", f"skip k1 c0@{a}s c0@{b}s", fail=True)
    ve("do", "skip k1 c0@2s c0@3s", "--scope", "audio", fail=True)
    data = ve("do", "skip k1 c0@2s c0@3s", "--scope", "cuts,k1")
    assert set(data["created"]) == {"k2", "afx1:k2"}
    doc = load(Path.cwd())
    left, right = doc.cuts
    assert (left.id, left.end, right.id, right.start) == ("k1", "c0@2s", "k2", "c0@3s")
    assert (left.audio_lead_s, left.audio_trail_s, right.audio_lead_s, right.audio_trail_s) == (0.1, 0, 0, 0.2)
    assert right.speed == 1.2
    for lane in (doc.tracks.layouts, doc.tracks.zooms, doc.tracks.overlays, doc.tracks.cam_modes, doc.tracks.music):
        assert len(lane) == 1 and lane[0].args[-1] == "to=k2"
    assert [op.args for op in doc.tracks.texts] == [("k1", "Early", "dur=1s"), ("k1", "Entire", "to=k2")]
    assert doc.tracks.audio_fx[1].args == ("k2", "gain=-4")
    assert doc.counters["afx"] == 2


def test_tighten(ve):
    init(ve, "between(t,1,2)+between(t,4,5)")
    args = ("run", "tighten", "target=all")
    assert ve(*args, "--dry")["changes"] == ["edge", "edge"]
    assert load(Path.cwd()).cuts[0].start == "c0@0s"
    assert ve(*args, "gap=0.7")["changes"] == ["edge", "edge", "skip"]
    a, b = compile_timeline(load(Path.cwd()), {}).shots
    assert a.id == "k1"
    assert (a.start_s, a.end_s, b.start_s, b.end_s) == pytest.approx((0.93, 2.22, 3.82, 5.14), abs=0.06)
    assert ve(*args, "gap=0.7")["changes_total"] == 0


def test_tight_edges(ve):
    init(ve, "1")
    ve("do", "edge k1 start c0@1s", "edge k1 end c0@4s")
    data = ve("run", "tighten", "target=k1")
    assert data["changes_total"] == 0
    assert [row["edge"] for row in data["tight"]] == ["start", "end"]


def test_skip_words_and_promotion(ve):
    init(ve)
    Path("words.json").write_text(json.dumps({"words": [{"startSec": 1, "endSec": 2}, {"startSec": 3, "endSec": 4}]}))
    ve("do", "words c0 words.json", "layout k1 full", "version alt")
    assert ve("do", "skip k1 c0.0> c0.1<", "--alt", "alt")["created"] == ["alt:k1"]
    ve("do", "music k1 song.wav to=alt:k1 gain=-4", "--alt", "alt")
    ve("do", "promote alt")
    t = compile_timeline(load(Path.cwd()), {"c0": read_transcript(Path("words.json"))})
    assert len(t.doc.tracks.layouts) == 1
    assert t.pins[-1][2] == t.frames
    assert [s.id for s in t.shots] == ["k1", "k2"]


def test_tighten_word_guards(ve):
    init(ve, "between(t,1,2)+between(t,4,5)")
    words = [(0.6, 0.95), (1.1, 1.9), (4.1, 4.9), (5.09, 5.4)]
    Path("words.json").write_text(json.dumps({"words": [dict(startSec=a, endSec=b) for a, b in words]}))
    ve("do", "words c0 words.json", "edge k1 start c0.1<", "edge k1 end c0.2>")
    ve("run", "tighten", "target=k1")
    t = compile_timeline(load(Path.cwd()), {"c0": read_transcript(Path("words.json"))})
    assert 0.95 <= t.shots[0].start_s <= 1.1
    assert 4.9 <= t.shots[0].end_s <= 5.09


def test_skip_alt_ids(ve):
    init(ve)
    ve("do", "version alt")
    assert ve("do", "skip k1 c0@2s c0@3s", "text alt:k1 Branch", "--alt", "alt")["created"] == ["alt:k1", "alt:t1"]
    ve("do", "text k1 Main", "audio-fx k1 gain=-3")
    ve("do", "remove alt:t1", "remove afx1:alt:k1", "--alt", "alt")
    ve("do", "promote alt")
    tracks = load(Path.cwd()).tracks
    assert [o.args for o in tracks.texts] == [("k1", "Main", "to=k2")]
    assert [o.id for o in tracks.audio_fx] == ["afx1"]


def test_audio_pin_drift(ve):
    init(ve)
    ve("do", "sfx c0@2.5s hit.wav dur=1s")
    ve("do", "skip k1 c0@2s c0@3s")
    ve("do", "sfx c0@2.5s other.wav", fail=True)
    ve("do", "music k1 song.wav to=k2")
    ve("do", "drop k2")
    ve("do", "music k1 other.wav to=k2", fail=True)
    findings = ve("show", "findings")["findings"]
    assert {(f["code"], f["sev"], f["at"], f["fix"]) for f in findings} == {
        ("PIN_DRIFT", "hard", key, f've do "remove {key}"') for key in ("sfx1", "music1")
    }


def test_tighten_adjacent(ve):
    init(ve, "between(t,2.7,3.3)")
    ve("do", "edge k1 end c0@3s", "keep c0@3s c0@6s")
    ve("run", "tighten", "target=all")
    a, b = compile_timeline(load(Path.cwd()), {}).shots
    assert a.end_s == b.start_s == 3


def test_tighten_dead_air(ve):
    init(ve, "between(t,0.2,1)+between(t,5,5.8)")
    ve("do", "skip k1 c0@2.5s c0@3.5s")
    ve("run", "tighten", "target=all")
    a, b = compile_timeline(load(Path.cwd()), {}).shots
    assert (a.end_s, b.start_s) == pytest.approx((1.14, 4.93), abs=0.06)


def test_tighten_dialogue_offsets(tmp_path, monkeypatch):
    doc = ProjectDoc(
        sources={
            "c0": SourceTrack("c0", "screen", "video", fps_num=100, duration_s=10),
            "dialogue": SourceTrack("dialogue", "dialogue", "voice", audio=True, duration_s=10),
        },
        cuts=tuple(CutItem(f"k{i}", "c0", "0s", "6s", dialogue_offset_s=i) for i in (0, 1)),
    )
    monkeypatch.setattr(tighten, "speech", lambda *_: [(1, 2), (4, 5)])
    ctx = ToolCtx(tmp_path, True, doc, compile_timeline(doc, {}))
    result = tighten.run(ctx, {"target": "all", "gap": "1", "keep": "0"})
    assert [op.args for op in result.ops if op.name == "skip"] == [
        ("k0", "c0@2.00000000s", "c0@4.00000000s"),
        ("k1", "c0@3.00000000s", "c0@5.00000000s"),
    ]


@pytest.mark.parametrize(
    "times, skips",
    [
        ([(1, 2.1), (2, 2.3), (3.8, 5)], [("k1", "c0@2.30000000s", "c0@3.80000000s")]),
        ([(1, 2.3), (1.2, 1.4), (3.8, 5)], [("k1", "c0@2.30000000s", "c0@3.80000000s")]),
        ([(3.8, 5), (1, 2.3)], []),
        ([(1, 2.1), (2.5, 3), (3.8, 5)], []),
    ],
)
def test_tighten_gap_words(tmp_path, monkeypatch, times, skips):
    doc = ProjectDoc(
        sources={"c0": SourceTrack("c0", "screen", "video", fps_num=100, duration_s=6, audio=True)},
        cuts=(CutItem("k1", "c0", "0s", "6s"),),
    )
    words = {"c0": [WordTiming(a, b) for a, b in times]}
    monkeypatch.setattr(tighten, "read_words", lambda _: words)
    monkeypatch.setattr(tighten, "speech", lambda *_: [(1, 2), (4, 5)])
    ctx = ToolCtx(tmp_path, True, doc, compile_timeline(doc, words))
    result = tighten.run(ctx, {"target": "all", "gap": "1", "keep": "0"})
    assert [op.args for op in result.ops if op.name == "skip"] == skips


def test_tighten_reuses_measurement_across_thresholds(tmp_path, monkeypatch):
    path = tmp_path / "voice.wav"
    _write_voice(path, 3277, pad=16000)
    doc = ProjectDoc(
        sources={"c0": SourceTrack("c0", "microphone", path.name, audio=True, fps_num=100, duration_s=3)},
        cuts=(CutItem("k1", "c0", "0s", "3s"),),
    )
    ctx = ToolCtx(tmp_path, True, doc, compile_timeline(doc, {}))
    calls = []
    original_decode = media.decode_mono

    def decode(source, rate):
        calls.append(source)
        return original_decode(source, rate)

    monkeypatch.setattr(media, "decode_mono", decode)
    params = {"target": "all", "threshold": "-30"}
    original = tighten.run(ctx, params)
    assert [op.name for op in original.ops] == ["edge", "edge"]
    assert not tighten.run(ctx, dict(params, threshold="-10")).ops
    assert calls == [path]

    cached = next(tmp_path.glob(".ve/cache/speech-*"))
    cached.write_bytes(bytes(cached.stat().st_size))
    assert tighten.run(ctx, params) == original
    assert calls == [path, path]

    replacement = tmp_path / "replacement.wav"
    _write_voice(replacement, 0, pad=16000)
    os.utime(replacement, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns))
    replacement.replace(path)
    assert not tighten.run(ctx, params).ops
    assert calls == [path, path, path]


def test_tighten_does_not_publish_measurement_when_source_changes(tmp_path, monkeypatch):
    path = tmp_path / "voice.wav"
    _write_voice(path, 0)

    def decode(source, rate):
        source.write_bytes(b"changed")
        return np.ones(rate, np.float32)

    monkeypatch.setattr(media, "decode_mono", decode)
    assert tighten.speech(path, -30, tmp_path) == [(0, 1)]
    assert not list(tmp_path.glob(".ve/cache/speech-*"))


def _write_voice(path, amplitude, pad=0):
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", ""))
        stream.writeframes(np.pad(np.full(16000, amplitude, dtype="<i2"), pad).tobytes())


def test_tighten_follows_disguised_playlist(tmp_path):
    path = tmp_path / "list.wav"
    path.write_text("ffconcat version 1.0\nfile audio.wav\n")
    audio = tmp_path / "audio.wav"
    _write_voice(audio, 0)
    assert tighten.speech(path, -30, tmp_path) == []
    _write_voice(audio, 10000)
    assert tighten.speech(path, -30, tmp_path) == [(0, 1)]
    assert not list(tmp_path.glob(".ve/cache/speech-*"))


def test_tighten_rechecks_decoder(tmp_path, monkeypatch):
    path = tmp_path / "voice.wav"
    _write_voice(path, 0)
    assert tighten.speech(path, -30, tmp_path) == []
    decoder = tmp_path / "ffmpeg"
    # Same reported version, different executable and decoded samples.
    decoder.write_text(f'#!/bin/sh\nexec {shutil.which("ffmpeg")} "$@"\n')
    decoder.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setattr(media, "decode_mono", lambda source, rate: np.ones(rate, np.float32))
    assert tighten.speech(path, -30, tmp_path) == [(0, 1)]


@pytest.mark.parametrize("case", ["miss", "hit", "decode_error", "broken_index", "write_error"])
def test_tighten_closes_cache(tmp_path, monkeypatch, case):
    path = tmp_path / "voice.wav"
    _write_voice(path, 10000)
    if case == "hit":
        assert tighten.speech(path, -30, tmp_path) == [(0, 1)]
    if case == "broken_index":
        folder = tmp_path / ".ve/cache"
        folder.mkdir(parents=True)
        (folder / "index.sqlite").write_bytes(b"invalid sqlite database")

    connections = []
    connect = sqlite3.connect

    def track(*args, **kwargs):
        db = connect(*args, **kwargs)
        connections.append(db)
        return db

    def fail(*args):
        raise OSError("unavailable")

    monkeypatch.setattr(sqlite3, "connect", track)
    if case == "decode_error":
        monkeypatch.setattr(media, "decode_mono", fail)
        with pytest.raises(OSError, match="unavailable"):
            tighten.speech(path, -30, tmp_path)
    else:
        if case == "write_error":
            monkeypatch.setattr("vedit.v2.tools._measurements.atomic", fail)
        if case == "hit":
            monkeypatch.setattr(media, "decode_mono", fail)
        assert tighten.speech(path, -30, tmp_path) == [(0, 1)]

    assert len(connections) == 1
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        connections[0].execute("SELECT 1")


@pytest.mark.parametrize("extra", [[], ["system=screen.mp4"], ["mic=cam.mp4"]])
def test_music_bed_measures_quiet_webcam_without_loud_screen(ve, extra):
    for name, gain in (("screen.mp4", 1), ("cam.mp4", 0.1)):
        media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=128x72:d=5:r=30",
                   "-f", "lavfi", "-i", "sine=f=440:d=5:r=48000", "-af", f"volume={gain}", name])
    ve("init", "screen=screen.mp4", "camera=cam.mp4", *extra, "--preset", "split")
    result = ve("run", "music-bed", "from=k1", "to=k1", "file=screen.mp4", "--dry")
    # Same tone at one tenth of the amplitude is 20 dB quieter. Music goes another 26 LU below it.
    assert result["voice_measured"]
    assert result["voice_lufs"] == pytest.approx(result["song_lufs"] - 20, abs=0.5)
    assert result["gain_db"] == pytest.approx(-46, abs=0.5)


def test_music_bed_reuses_only_unchanged_voice(ve, monkeypatch):
    init(ve, "0.5")
    _write_voice(Path("song.wav"), 5000, pad=48000)
    args = ("run", "music-bed", "from=k1", "to=k1", "file=song.wav", "--dry")
    original = media.loudness
    scans = []

    def scan(path):
        scans.append(path)
        return original(path)

    monkeypatch.setattr(media, "loudness", scan)
    first = ve(*args)
    assert first["voice_measured"]
    assert ve(*args, "under=20")["gain_db"] == pytest.approx(first["gain_db"] + 6)
    assert len(scans) == 1

    artifact = next(Path(".ve/cache").glob("voice-lufs-*"))
    # Still a valid measurement of the same size, with a different value.
    raw = artifact.read_bytes()
    # Change the last decimal digit regardless of FFmpeg's reported level.
    damaged = raw[:-2] + (b"1" if raw[-2:-1] == b"0" else b"0") + raw[-1:]
    assert len(damaged) == len(raw) and damaged != raw
    artifact.write_bytes(damaged)
    assert ve(*args) == first
    assert len(scans) == 2

    ve("do", "audio-fx k1 gain=-6dB")
    assert ve(*args)["voice_lufs"] == pytest.approx(first["voice_lufs"] - 6, abs=0.2)
    assert len(scans) == 3


def test_music_bed_does_not_save_unstable_voice(ve, monkeypatch):
    init(ve, "0.5")
    _write_voice(Path("song.wav"), 5000, pad=48000)
    args = ("run", "music-bed", "from=k1", "to=k1", "file=song.wav", "--dry")
    original = media.loudness

    def replace_during_scan(path):
        source = Path("a.mkv")
        shutil.copy2(source, "replacement.mkv")
        Path("replacement.mkv").replace(source)
        return original(path)

    monkeypatch.setattr(media, "loudness", replace_during_scan)
    first = ve(*args)
    assert first["voice_measured"]
    assert not list(Path(".ve/cache").glob("voice-lufs-*"))
    monkeypatch.setattr(media, "loudness", original)
    assert ve(*args) == first
    assert list(Path(".ve/cache").glob("voice-lufs-*"))


def test_music_bed_hit_cannot_hide_hard_findings(ve, tmp_path):
    from msgspec.structs import replace

    from vedit.v2.core.schema import Finding, HardCheck
    from vedit.v2.tools.builtin import music_bed

    init(ve, "0.5")
    _write_voice(Path("song.wav"), 5000, pad=48000)
    params = {"from": "k1", "to": "k1", "file": "song.wav"}
    doc = load(tmp_path)
    timeline = compile_timeline(doc, {})
    assert music_bed.run(ToolCtx(tmp_path, True, doc, timeline), params).data["voice_measured"]
    problem = Finding("INVALID", "hard", "k1", "Invalid timeline", "Fix it")
    with pytest.raises(HardCheck, match="hard findings"):
        music_bed.run(ToolCtx(tmp_path, True, doc, replace(timeline, findings=(problem,))), params)


def test_music_bed_warm_hit_respects_cancellation(ve, tmp_path):
    from vedit.v2.tools.builtin import music_bed

    init(ve, "0.5")
    _write_voice(Path("song.wav"), 5000, pad=48000)
    params = {"from": "k1", "to": "k1", "file": "song.wav"}
    doc = load(tmp_path)
    ctx = ToolCtx(tmp_path, True, doc, compile_timeline(doc, {}))
    assert music_bed.run(ctx, params).data["voice_measured"]
    owner = media.Owner()
    owner.cancel()
    with owner.owns(), pytest.raises(media.ToolStopped, match="cancelled"):
        music_bed.run(ctx, params)


@pytest.mark.parametrize("race", ["redirect", "oversize", "growth"])
def test_music_bed_rechecks_open_voice_entry(ve, monkeypatch, race):
    from vedit.v2.cache import Cache

    init(ve, "0.5")
    _write_voice(Path("song.wav"), 5000, pad=48000)
    args = ("run", "music-bed", "from=k1", "to=k1", "file=song.wav", "--dry")
    first = ve(*args)
    artifact = next(Path(".ve/cache").glob("voice-lufs-*"))
    original = artifact.read_bytes()
    inode = artifact.stat().st_ino
    reusable, fstat = Cache.reusable, os.fstat

    grew = False

    def grow():
        nonlocal grew
        grew = True
        with artifact.open("ab") as stream:
            stream.write(b" " * 65536)  # Still valid JSON.

    def checked(cache, key, path):
        hit = reusable(cache, key, path)
        if hit and key.startswith("voice-lufs-"):
            if race == "redirect":
                artifact.rename("outside")
                artifact.symlink_to(Path("outside").absolute())
            elif race == "oversize":
                grow()
        return hit

    def stat_then_grow(fd):
        st = fstat(fd)
        if race == "growth" and st.st_ino == inode and st.st_size == len(original):
            grow()
        return st

    monkeypatch.setattr(Cache, "reusable", checked)
    monkeypatch.setattr(os, "fstat", stat_then_grow)
    assert ve(*args) == first
    assert grew == (race != "redirect")
    assert not artifact.is_symlink()
    assert artifact.read_bytes() == original
