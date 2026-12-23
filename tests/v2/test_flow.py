import json
import sys
import wave
from pathlib import Path

import msgspec
import numpy as np
import pytest
from msgspec.structs import replace

from vedit.v2.cli import main
from vedit.v2.core.audio import RATE, planned_audio, sample_for_source, source_time_at
from vedit.v2.core.flow import analyze_joins, boundary
from vedit.v2.core.ops import WordTiming as W
from vedit.v2.core.ops import apply_ops, parse_op
from vedit.v2.core.schema import AcceptedFinding, CutItem, ProjectDoc, SourceTrack
from vedit.v2.core.timeline import compile_timeline
from vedit.v2.inspect import listen_variants

DOC = ProjectDoc(
    state="edited",
    sources={"c0": SourceTrack("c0", "screen", "a", duration_s=10, audio=True, group="take")},
    cuts=(CutItem("k1", "c0", "0s", "2s"), CutItem("k2", "c0", "6s", "9s")),
)
WORDS = {"c0": [W(1, 1.5, "Opus 5.6,"), W(1.8, 1.96, "and"), W(1.977, 2.2, "I"), W(2.23, 2.5, "agree."), W(6.5, 7, "Hello.")]}


def edit(doc, *lines):
    return apply_ops(doc, [parse_op(line) for line in lines], words=WORDS)[0]


def test_audio_clock_and_ownership():
    system = SourceTrack("sys", "system", "b", duration_s=10, audio=True, group="take")
    mic = replace(DOC.sources["c0"], role="microphone")
    doc = edit(
        replace(DOC, sources={"c0": mic, "sys": system}),
        "pace k1 speed=2 trail=0.2s",
        "mute k1 soft=10ms",
        "audio-fx k1 gain=-3",
        "duck k1",
    )
    a, b, c, d = planned_audio(compile_timeline(doc, {}))
    assert a.span.end == 57600
    assert [(e.op.name, e.start, e.end, e.soft) for e in a.effects] == [("mute", 0, 57600, 480), ("audio-fx", 0, 57600, 0)]
    assert [e.op.name for e in b.effects] == ["audio-fx"]
    assert not c.effects and not d.effects
    assert source_time_at(a.span, 57600) == 2.4
    assert sample_for_source(c.span, 6.2) == 57600
    lead = edit(DOC, "pace k2 lead=0.2s", "mute k2")
    left, right = planned_audio(compile_timeline(lead, {}))
    assert left.span.end == right.effects[0].start == round(1.8 * RATE)


@pytest.mark.parametrize(
    ("text", "gap", "split"),
    [
        ("a.", 0, True),
        ("a!", 0, True),
        ("a?", 0, True),
        ("a,", 0.22, True),
        ("a;", 0.21, False),
        ("a:", 0.22, True),
        ("a", 0.35, True),
        ("a", 0.349, False),
    ],
)
def test_phrase(text, gap, split):
    assert boundary(W(0, 1, text), W(1 + gap, 2, "b")) is split


@pytest.mark.parametrize(
    ("words", "issue"),
    [
        (WORDS["c0"], "stray pickup"),
        ([W(1.9, 2.1, "because")], "mid-word"),
        ([W(1.7, 2, "and"), W(2.04, 2.4, "then,")], "mid-clause"),
        ([W(1.7, 2, "done."), W(2.04, 2.4, "then,")], None),
        ([W(1.7, 2, "done"), W(2.25, 2.4, "then,")], None),
        ([W(5.7, 5.97, "and"), W(6, 6.1, "that"), W(6.5, 7, "Hello")], "incoming stray"),
    ],
)
def test_edges(words, issue):
    t = compile_timeline(DOC, {"c0": words})
    if issue:
        (f,) = t.findings
        assert f.code == "BROKEN_THOUGHT" and issue in f.msg and f.look == "ve listen join j1 --variants"
    else:
        assert not t.findings


def test_continuation_and_seamless():
    words = {"c0": [W(3.8, 4, "Okay,"), W(4.1, 5, "it flies through the wall.")]}
    (row,) = analyze_joins(compile_timeline(DOC, words), words)
    assert row.continues == '1.8s later: "Okay, it flies through the wall."'
    t = compile_timeline(edit(DOC, "edge k2 start c0@2s"), WORDS)
    assert not t.findings and not analyze_joins(t, WORDS)[0].continues


def test_accept():
    doc = edit(DOC, "accept BROKEN_THOUGHT j1")
    assert doc.accepted[0].fingerprint and not compile_timeline(doc, WORDS).findings
    moved = edit(doc, "edge k1 end c0@2.1s")
    assert compile_timeline(moved, WORDS).findings[0].code == "BROKEN_THOUGHT"
    legacy = msgspec.json.decode(b'{"code":"BROKEN_THOUGHT","at":"j1"}', type=AcceptedFinding)
    assert not legacy.fingerprint and not compile_timeline(replace(moved, accepted=(legacy,)), WORDS).findings


def test_inherited_mute():
    doc = edit(DOC, "air k1 0.3s", "edge k1 end c0@2.6s")
    (f,) = compile_timeline(doc, WORDS).findings
    assert f.code == "MUTED_SPEECH" and "I" in f.msg
    accepted = edit(doc, f"accept MUTED_SPEECH {f.at}")
    assert not compile_timeline(accepted, WORDS).findings
    assert compile_timeline(edit(accepted, "edge k1 end c0@3s"), WORDS).findings
    assert [f.code for f in compile_timeline(edit(DOC, "mute 1.53s-1.6s soft=150ms"), WORDS).findings] == ["BROKEN_THOUGHT"]


@pytest.fixture
def ve(project, monkeypatch, capsys):
    def invoke(*args, ok=True):
        monkeypatch.setattr(sys, "argv", ["ve", *args])
        status = main()
        data = json.loads(capsys.readouterr().out)
        assert (status == 0) == ok, data
        return data.get("data", data)

    Path("words.json").write_text(json.dumps(dict(words=[dict(startSec=w.start_s, endSec=w.end_s, text=w.text) for w in WORDS["c0"]])))
    invoke("do", "drop k2", "words c0 words.json")
    return invoke


def test_receipt(ve):
    row = ve("do", "skip k1 c0@2s c0@6s")["flow"][0]
    assert row["words_lost"] == ["I", "agree."] and row["issues"] == ["BROKEN_THOUGHT"]
    assert [r["label"] for r in row["repairs"]] == ["finish", "back_out"]
    row = ve("do", row["repairs"][0]["ops"][0])["flow"][0]
    assert row["words_gained"] == ["I", "agree."] and row["status"] == "better"
    ve("do", "edge k1 end c0@2s")
    assert "MUTED_SPEECH" in ve("do", "air k1 0.3s")["flow"][0]["issues"]


def test_show_and_variants(ve):
    ve("do", "skip k1 c0@2s c0@6s", "keep c0@8s c0@9s")
    data = ve("show", "joins")
    assert data["total"] == 2 and data["clean_count"] == 1 and len(data["joins"]) == 1
    assert len(ve("show", "joins", "--full")["joins"]) == 2
    assert ve("show", "joins", "j2")["joins"][0]["join"] == "j2"
    for target in [[], ["j0"], ["j3"]]:
        ve("listen", "join", *target, "--variants", ok=False)
    before = Path("ve.json").read_bytes()
    result = ve("listen", "join", "j1", "--variants")
    variants = result["variants"]
    assert [v["label"] for v in variants] == ["current", "finish", "back_out"]
    assert json.loads(Path(result["index"]).read_text()) == variants
    for v in variants:
        if v["ops"]:
            ve("do", *v["ops"], "--dry")
    for path in [result["reel"], *(v["wav"] for v in variants)]:
        with wave.open(path) as wav:
            assert wav.getparams()[:3] == (2, 2, 48000) and wav.getnframes() > 0
    assert Path("ve.json").read_bytes() == before


def test_branch_acceptance(ve):
    ve("do", "skip k1 c0@2s c0@6s", "version trial")
    ve("do", "accept BROKEN_THOUGHT j1", "--alt", "trial")
    assert not ve("show", "joins", "j1", "--alt", "trial")["joins"][0]["issues"]
    ve("do", "edge k1 end c0@2.1s", "--alt", "trial")
    assert ve("show", "joins", "j1", "--alt", "trial")["joins"][0]["issues"] == ["BROKEN_THOUGHT"]


def test_clean_variants(ve):
    ve("do", "skip k1 c0@3s c0@6s")
    variants = ve("listen", "join", "j1", "--variants")["variants"]
    # The fixture has a constant sine wave and no usable room tone.
    assert [v["label"] for v in variants] == ["current", "tight"]
    assert ve("show", "joins", "--full", "--span", "0s-1s")["total"] == 0


@pytest.mark.parametrize(("duration", "expected"), [(0.08, True), (0.12, False), (0.5, False)])
def test_fraction_threshold(duration, expected):
    # One 30fps frame covers 42% of 80ms but only 28% of 120ms.
    t = compile_timeline(edit(DOC, "mute 1s dur=33ms"), {"c0": [W(1, 1 + duration, "word")]})
    assert any(f.code == "MUTED_SPEECH" for f in t.findings) == expected


def test_air_with_ambience(tmp_path):
    path = tmp_path / "take.wav"
    time = np.arange(10 * RATE) / RATE
    signal = np.sin(time * 2 * np.pi * 440) * np.where(time < 9, 6000, 100)
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, RATE, 0, "NONE", ""))
        wav.writeframes(signal.astype("<i2").tobytes())
    transcript = tmp_path / "words.json"
    transcript.write_text(json.dumps({"words": [dict(startSec=1, endSec=1.5, text="Done.")]}))
    doc = replace(DOC, sources={"c0": replace(DOC.sources["c0"], path=str(path), words_path=str(transcript))})
    result = listen_variants(compile_timeline(doc, {}), tmp_path, "j1")
    assert [v["label"] for v in result["variants"]] == ["current", "air", "tight"]


def test_shift_and_promote_acceptance(ve):
    ve("do", "version trial")
    ve("do", "skip k1 c0@2s c0@6s", "accept BROKEN_THOUGHT j1", "--alt", "trial")
    ve("do", "promote trial")
    assert not ve("show", "joins", "j1")["joins"][0]["issues"]
    ve("do", "keep c0@7s c0@8s before=k1")
    assert not ve("show", "joins", "j2")["joins"][0]["issues"]
    ve("do", "edge k1 end c0@2.1s")
    assert ve("show", "joins", "j2")["joins"][0]["issues"] == ["BROKEN_THOUGHT"]


def test_drop_inherited_issue():
    from vedit.v2.core.flow import flow_receipt

    before = edit(DOC, "keep c0@7s c0@8s")
    after = edit(before, "drop k2")
    row = flow_receipt(compile_timeline(before, WORDS), compile_timeline(after, WORDS), WORDS)[0]
    assert row["issues"] == ["BROKEN_THOUGHT"] and row["status"] == "changed"


@pytest.mark.parametrize(("delay", "phrase", "visible"), [(1.8, "Okay it flies", True), (2.1, "Okay it flies", False), (1, "Uh", False)])
def test_join_exceptions(ve, delay, phrase, visible):
    Path("words.json").write_text(json.dumps(dict(words=[dict(startSec=2 + delay, endSec=2.2 + delay, text=phrase)])))
    ve("do", "skip k1 c0@2s c0@6s")
    assert ve("show", "joins")["clean_count"] == int(not visible)
    assert phrase in ve("show", "joins", "--full")["joins"][0]["continues"]


def test_summary_priority():
    from vedit.v2.cli import success
    from vedit.v2.core.schema import Finding

    extra = tuple(Finding("SHORT_SHOT", "advisory", "k1", "short", "") for _ in range(6))
    assert success(DOC, {}, extra=extra, compiled=compile_timeline(DOC, WORDS))["findings"][0].code == "BROKEN_THOUGHT"


def test_promote_branch_mute(ve):
    ve("do", "version trial")
    ve("do", "skip k1 c0@3s c0@6s", "mute trial:k1", "--alt", "trial")
    rows = ve("show", "findings", "--alt", "trial")["findings"]
    at = next(f["at"] for f in rows if f["code"] == "MUTED_SPEECH")
    ve("do", f"accept MUTED_SPEECH {at}", "--alt", "trial")
    ve("do", "promote trial")
    assert not any(f["code"] == "MUTED_SPEECH" for f in ve("show", "findings")["findings"])
