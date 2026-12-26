"""Public CLI replays of the same tasks given to cold editors."""

import subprocess
import sys
from pathlib import Path

import pytest
from ax_mixed import grade, levels, setup, ve


@pytest.fixture
def editor(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path / "edit", Path(sys.executable).with_name("ve")


def test_mix(editor):
    folder, exe = editor
    setup(folder, exe, "mix")

    def run(*args):
        return ve(folder, exe, *args)

    run("init", "screen.mp4", "camera.mp4", "--preset", "split")
    run("do", "edge k1 end c0@2s", "keep c0@2s c0@4s", "version polish")
    alt = ("--alt", "polish")
    match = run("run", "match-voice", *alt)
    assert match["clips"]["k2"]["gain_db"] == pytest.approx(6.02, abs=0.15)
    run("do", "layout 0s camera dur=1s", *alt)
    before = (folder / "ve.json").read_bytes()
    preview = run("look", "compare", "main", "polish", "--at", "0.5s,1.5s")
    assert [r["changed"] for r in preview["rows"]] == [True, False]
    mic, screen = [run("listen", "at", "0s-4s", "--track", track, *alt)["clip_wav"] for track in ("microphone", "system")]
    for path, wanted, absent in [(mic, 660, 330), (screen, 330, 660)]:
        sound = levels(path, [wanted, absent])
        assert min(sound[:, 0]) > -30 and max(sound[:, 1]) < -60
        assert abs(sound[1, 0] - sound[0, 0]) < 0.3
    assert (folder / "ve.json").read_bytes() == before
    run("do", "promote polish")
    run("render", "--final")
    grade(folder, exe, "mix")


def test_restore(editor):
    folder, exe = editor
    setup(folder, exe, "restore")

    def run(*args):
        return ve(folder, exe, *args)

    note = run("show", "comments")["comments"][0]
    gap = run("show", "unused", "j1")["gaps"][0]
    cut = run("do", gap["restore"], "transition j1 dip dur=0.4s color=white")["created"][0]
    run("do", f"section rescue {cut}")
    run("review", "section", "rescue", "--full", "--pack")
    run("comment", "resolve", note["id"], "--if-version", str(note["version"]))
    run("render", "--final")
    grade(folder, exe, "restore")


def test_match_options(editor):
    folder, exe = editor
    setup(folder, exe, "mix")
    ve(folder, exe, "init", "screen.mp4", "camera.mp4", "--preset", "split")
    ve(folder, exe, "do", "edge k1 end c0@2s", "keep c0@2s c0@4s")
    # Full mix power goes from 1 + 1 to 1 + 0.25, so 10 log10(2/1.25) = 2.04 dB.
    mixed = ve(folder, exe, "run", "match-voice", "track=all", "--dry")
    assert mixed["clips"]["k2"]["gain_db"] == pytest.approx(2.04, abs=0.15)
    ve(folder, exe, "do", "audio-fx k2 gain=2dB track=microphone")

    def mic_difference():
        clip = ve(folder, exe, "listen", "at", "0s-4s", "--track", "microphone")
        first, second = levels(clip["clip_wav"], [660])[:, 0]
        return first - second

    # The independent 2 dB manual gain plus 4.02 dB automatic gain must stay at 6.02 dB.
    assert mic_difference() == pytest.approx(4.02, abs=0.15)
    for _ in range(2):
        result = ve(folder, exe, "run", "match-voice")
        assert result["clips"]["k2"]["gain_db"] == pytest.approx(4.02, abs=0.15)
        assert abs(mic_difference()) < 0.1


def test_silent_camera_and_timed_gain(editor):
    from ax_mixed import read, take

    folder, exe = editor
    setup(folder, exe, "mix")
    take(folder, "silent.mp4", "red", 660, ["-af", "volume=0"])
    ve(folder, exe, "init", "screen=screen.mp4", "camera=silent.mp4", "screen=screen.mp4", "camera=camera.mp4", "--preset", "split")
    ve(folder, exe, "do", "audio-fx k2 gain=-20dB track=microphone dur=0.5s", "version test")
    matched = ve(folder, exe, "run", "match-voice", "--alt", "test")
    assert matched["reference"] == "k2" and matched["skipped"] == ["k1"]
    ve(folder, exe, "do", "promote test")
    fx = read(folder / "ve.json")["tracks"]["audio_fx"]
    assert len(fx) == 2 and "dur=0.5s" in fx[0]["args"] and "layer=match" in fx[1]["args"]
    assert all(op["args"][0] == "k2" for op in fx)
    early, late = [ve(folder, exe, "listen", "at", span, "--track", "microphone")["peak_dbfs"] for span in ("4.1s-4.4s", "5s-5.3s")]
    assert late - early == pytest.approx(20, abs=1)


def test_missing_track_and_invalid_reference(editor):
    folder, exe = editor
    setup(folder, exe, "restore")
    before = (folder / "ve.json").read_bytes()
    for args, message in [
        (["listen", "at", "0s-1s", "--track", "system"], "No system track"),
        (["run", "match-voice", "track=bad"], "Expected track=microphone"),
    ]:
        result = subprocess.run([exe, *args], cwd=folder, capture_output=True, text=True, timeout=30)
        assert result.returncode == 2 and message in result.stdout
        assert (folder / "ve.json").read_bytes() == before


def test_audit_rejects_late_or_self_comparison():
    from ax_mixed import audit

    compare = ["look", "compare", "main", "polish"]
    promote = ["do", "promote polish"]
    for first, second in [(promote, compare), (["look", "compare", "main", "main"], promote)]:
        calls = [dict(args=a, end=i, rc=0) for i, a in enumerate([first, second, ["check", "--final"]])]
        with pytest.raises(AssertionError, match="comparison"):
            audit(calls, "mix")
