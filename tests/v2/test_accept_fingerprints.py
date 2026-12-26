"""Acceptances hide findings by fingerprint. Count the work, since the output alone cannot show repeats."""

from collections import Counter

import pytest
from msgspec.structs import replace

from vedit.v2.core import audio, flow, timeline
from vedit.v2.core.ops import WordTiming, apply_batch, apply_ops, parse_op, versioned
from vedit.v2.core.schema import AcceptedFinding, Canvas, CutItem, ProjectDoc, SourceTrack, VersionPatch
from vedit.v2.core.timeline import compile_timeline

SRC = SourceTrack("c0", "screen", "a", width=160, height=90, duration_s=60, audio=True, group="a")
DOC = ProjectDoc(
    state="edited",
    canvas=Canvas(160, 90, 30, 1),
    sources={"c0": SRC, "cam": replace(SRC, id="cam", role="camera", audio=False)},
    # Every cut ends inside a word, so every join is a BROKEN_THOUGHT.
    cuts=tuple(CutItem(f"k{i + 1}", "c0", f"{i * 3}s", f"{i * 3 + 2}s") for i in range(6)),
)
WORDS = {"c0": [w for i in range(20) for w in (WordTiming(i * 3 + 0.5, i * 3 + 1, "hello"), WordTiming(i * 3 + 1.8, i * 3 + 2.2, "world"))]}
MUTES = [f"audio-fx k{i} gain=-40dB" for i in (1, 2, 3)]


def edit(doc, *lines, namespace=""):
    return apply_ops(doc, [parse_op(x) for x in lines], namespace, words=WORDS)[0]


def codes(doc, version=None):
    return Counter(f.code for f in compile_timeline(doc, WORDS, version).findings)


@pytest.fixture
def work(monkeypatch):
    """Count compiles, audio plans and fingerprints."""
    calls = Counter()

    def count(module, name):
        real = getattr(module, name)

        def counted(*args, **kwargs):
            calls[name] += 1
            return real(*args, **kwargs)

        monkeypatch.setattr(module, name, counted)

    count(timeline, "compile_timeline")
    count(flow, "finding_fingerprint")
    plan = audio.planned_audio

    def planned(t):
        calls["planned_audio"] += 1
        return plan(t)

    for module in (audio, flow):
        monkeypatch.setattr(module, "planned_audio", planned)
    return calls


def test_compile_work_does_not_grow_with_acceptances(work):
    doc = edit(DOC, *MUTES)
    accepted = edit(doc, *(f"accept MUTED_SPEECH k{i}:afx{i}" for i in (1, 2, 3)), "accept BROKEN_THOUGHT j1")
    assert codes(doc) == {"MUTED_SPEECH": 3, "BROKEN_THOUGHT": 5}
    work.clear()
    assert codes(accepted) == {"BROKEN_THOUGHT": 4}
    # Three muted and five broken joins: once each, sharing the plan that found them.
    assert work == {"planned_audio": 1, "finding_fingerprint": 8}


def test_only_codes_with_a_fingerprinted_acceptance_are_fingerprinted(work):
    doc = edit(DOC, *MUTES, "accept BROKEN_THOUGHT j1")
    doc = replace(doc, accepted=(*doc.accepted, AcceptedFinding("MUTED_SPEECH", "k1:afx1")))
    work.clear()
    assert codes(doc) == {"MUTED_SPEECH": 2, "BROKEN_THOUGHT": 4}
    assert work["finding_fingerprint"] == 5


def test_consecutive_accepts_share_one_compile(work):
    doc = edit(DOC, *MUTES)
    lines = [f"accept MUTED_SPEECH k{i}:afx{i}" for i in (1, 2, 3)] + ["accept BROKEN_THOUGHT j2"]
    one_by_one = doc
    for line in lines:
        one_by_one = edit(one_by_one, line)
    work.clear()
    batch = edit(doc, *lines)
    assert work["compile_timeline"] == 1 and work["planned_audio"] == 2
    assert batch.accepted == one_by_one.accepted and all(a.fingerprint for a in batch.accepted)


@pytest.mark.parametrize(
    ("change", "accept"),
    [
        ("edge k1 end c0@1.9s", "accept BROKEN_THOUGHT j1"),
        ("audio-fx k1 gain=-50dB", "accept MUTED_SPEECH k1:afx1"),
        ("layout k1 split", "accept CAM_DROPPED k1"),
    ],
)
def test_accept_after_another_op_sees_the_updated_timeline(work, change, accept):
    # The camera ends early, so layouts that show it are reported.
    doc = replace(DOC, sources={**DOC.sources, "cam": replace(DOC.sources["cam"], duration_s=1)})
    doc = edit(doc, *MUTES, "layout k1 camera")
    work.clear()
    batch = edit(doc, accept, change, accept)
    assert work["compile_timeline"] == 2
    before, after = batch.accepted
    assert before.fingerprint and after.fingerprint and before.fingerprint != after.fingerprint
    assert after == edit(edit(doc, change), accept).accepted[0]
    # The first acceptance alone no longer covers the changed edit.
    assert codes(batch) != codes(replace(batch, accepted=(before,)))
    assert codes(replace(batch, accepted=(before,))) == codes(replace(batch, accepted=()))


def test_a_finding_created_in_the_batch_can_be_accepted_there():
    doc = edit(DOC, "accept BROKEN_THOUGHT j1", MUTES[0], "accept MUTED_SPEECH k1:afx1")
    assert all(a.fingerprint for a in doc.accepted) and codes(doc) == {"BROKEN_THOUGHT": 4}


def test_legacy_and_unmatched_rows():
    doc = edit(DOC, MUTES[0])
    stale = AcceptedFinding("BROKEN_THOUGHT", "j1", "0" * 16)
    assert codes(replace(doc, accepted=(stale,))) == codes(doc)
    legacy = AcceptedFinding("BROKEN_THOUGHT", "j1")
    assert codes(replace(doc, accepted=(stale, legacy))) == {"BROKEN_THOUGHT": 4, "MUTED_SPEECH": 1}
    # Positions match one code only, and a finding without a fingerprint never matches a stored one.
    assert codes(replace(doc, accepted=(AcceptedFinding("MUTED_SPEECH", "j1"),))) == codes(doc)
    short = edit(DOC, "edge k1 end c0@0.4s")
    assert codes(replace(short, accepted=(AcceptedFinding("SHORT_SHOT", "k1", "0" * 16),)))["SHORT_SHOT"] == 1


def test_hard_findings_are_never_hidden():
    doc = edit(DOC, "transition k6 fade-out", "drop k6")
    (hard,) = [f for f in compile_timeline(doc, WORDS).findings if f.sev == "hard"]
    doc = replace(doc, accepted=(AcceptedFinding(hard.code, hard.at), AcceptedFinding(hard.code, hard.at, "0" * 16)))
    assert codes(doc)[hard.code] == 1


def test_findings_with_the_same_code_and_place_share_a_verdict():
    (beat,) = edit(DOC, 'beat c0@50s-c0@51s "gone"').beats
    doc = replace(DOC, beats=(beat, replace(beat, note="also gone")))
    assert codes(doc)["BEAT_LOST"] == 2
    assert not codes(edit(doc, f"accept BEAT_LOST {beat.id}"))["BEAT_LOST"]


def test_branch_acceptances():
    doc = replace(DOC, versions={"alt": VersionPatch()})
    lines = ["audio-fx k1 gain=-40dB", "accept MUTED_SPEECH k1:alt:afx1", "accept BROKEN_THOUGHT j1"]
    head, _, ops = apply_batch(versioned(doc, "alt"), [parse_op(x) for x in lines], "alt:", words=WORDS)
    stored = {(a.code, a.at): a.fingerprint for a in head.accepted}
    assert all(stored.values())
    ops = tuple(replace(op, id=stored[op.args]) if op.name == "accept" else op for op in ops)
    doc = replace(doc, versions={"alt": VersionPatch(ops)})
    assert codes(doc, "alt") == {"BROKEN_THOUGHT": 4} and codes(doc) == {"BROKEN_THOUGHT": 5}


def test_speech_acceptances_scan_plans_once_for_lookup(monkeypatch):
    doc = edit(DOC, *MUTES, "accept MUTED_SPEECH k1:afx1")
    planned = audio.planned_audio
    scans = 0

    class Plans(tuple):
        def __iter__(self):
            nonlocal scans
            scans += 1
            return super().__iter__()

    monkeypatch.setattr(audio, "planned_audio", lambda t: Plans(planned(t)))
    assert codes(replace(doc, accepted=()))["MUTED_SPEECH"] == 3
    baseline = scans
    scans = 0
    assert codes(doc)["MUTED_SPEECH"] == 2
    assert scans <= baseline + 1


def test_saved_speech_fingerprints_survive_namespaced_cuts_and_effects():
    doc = replace(DOC, cuts=(replace(DOC.cuts[0], id="a:k1"), *DOC.cuts[1:]))
    doc = edit(doc, "mute a:k1", "audio-fx k2 gain=-40dB", namespace="b:")
    # Fingerprints saved by the original linear search.
    saved = (
        AcceptedFinding("MUTED_SPEECH", "a:k1:b:afx1", "68557aeb26e5a584"),
        AcceptedFinding("MUTED_SPEECH", "k2:b:afx2", "6da9f349e91833d7"),
    )
    assert codes(doc)["MUTED_SPEECH"] == 2
    assert not codes(replace(doc, accepted=saved))["MUTED_SPEECH"]
    assert edit(doc, *(f"accept {a.code} {a.at}" for a in saved)).accepted == saved


def test_camera_acceptances_share_one_layout_scan(monkeypatch):
    doc = replace(DOC, sources={"c0": SRC}, over={"layout": "split"})
    doc = edit(doc, "layout 2.5s screen dur=0.5s", "zoom 3.25s 2 dur=0.25s")
    # Saved by the per-shot scan. Even zoom edges that keep the same layout split the fingerprint.
    saved = (
        AcceptedFinding("CAM_DROPPED", "k2", "d55a46b0c48a241a"),
        AcceptedFinding("CAM_DROPPED", "k6", "c6cee2fd8d7df7e8"),
    )
    scans = 0
    original = timeline.segment_pin_indices

    def counted(*args):
        nonlocal scans
        scans += 1
        return original(*args)

    monkeypatch.setattr(timeline, "segment_pin_indices", counted)
    assert codes(doc)["CAM_DROPPED"] == 6
    baseline = scans
    scans = 0
    accepted = replace(doc, accepted=saved)
    assert codes(accepted)["CAM_DROPPED"] == 4
    assert scans <= baseline + 1
    assert edit(doc, *(f"accept {a.code} {a.at}" for a in saved)).accepted == saved
    assert codes(edit(accepted, "layout k2 camera"))["CAM_DROPPED"] == 5
