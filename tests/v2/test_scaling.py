"""Large projects: compile work must follow project size, and the indexes behind it must not change a result."""

import sys

import pytest
from msgspec.structs import replace

from vedit.v2.core.audio import planned_audio
from vedit.v2.core.flow import JoinFlow, flow_receipt, issues
from vedit.v2.core.ops import apply_batch, replay, versioned
from vedit.v2.core.review import digest, review_section
from vedit.v2.core.schema import Beat, Canvas, CutItem, Finding, Op, ProjectDoc, ReviewSpan, Section, SourceTrack, Tracks, VersionPatch
from vedit.v2.core.timeline import CompiledTimeline, Shot, WordTiming, compile_timeline, resolve, segments


def make(lengths, **tracks):
    """Back-to-back cuts of the given frame counts at 30 fps, one source second apart."""
    cuts = tuple(CutItem(f"k{i}", "c0", f"c0@{i}s", f"c0@f{i * 30 + n}") for i, n in enumerate(lengths, 1))
    size = len(lengths) + 2
    sources = {
        "c0": SourceTrack("c0", "screen", "a.mp4", fps_num=30, width=100, height=100, duration_s=size, group="g"),
        "c0.camera": SourceTrack("c0.camera", "camera", "b.mp4", fps_num=30, width=100, height=100, duration_s=size, group="g"),
        "c0.microphone": SourceTrack("c0.microphone", "microphone", "c.wav", duration_s=size, group="g", audio=True),
    }
    return ProjectDoc(state="edited", canvas=Canvas(1920, 1080, 30), sources=sources, cuts=cuts, tracks=Tracks(**tracks))


def edited(n):
    """Every kind of per-cut decision the compiler has to look up."""
    doc = make(
        [24] * n,
        layouts=tuple(Op("layout", (f"k{i}", "inset-br"), f"l{i}", framing_order=i) for i in range(1, n + 1)),
        overlays=tuple(Op("place", (f"c0@{i}.1s", "p.png", "dur=0.4s"), f"ov{i}") for i in range(1, n + 1, 4)),
        audio_fx=tuple(Op("mute", (f"c0@{i}.1s-c0@{i}.5s", f"cut=k{i}"), f"afx{i}") for i in range(1, n + 1)),
    )
    doc = replace(
        doc,
        sections=tuple(Section(f"s{i}", spans=(f"k{i}",), sources=(ReviewSpan("c0", i, i + 1),)) for i in range(1, n + 1, 4)),
        beats=tuple(Beat(f"b{i}", f"c0@{i}.1s-c0@{i}.5s", "note") for i in range(1, n + 1, 4)),
    )
    words = [WordTiming(i + at, i + at + 0.2, "word") for i in range(1, n + 1) for at in (0.1, 0.35, 0.6)]
    return doc, {"c0": words}


def opcodes(run):
    """Interpreter steps in the core. Unlike time, the count is the same on any machine."""
    count = 0

    def trace(frame, event, _):
        nonlocal count
        if "/v2/core/" not in frame.f_code.co_filename:
            return None
        frame.f_trace_opcodes = True
        count += event == "opcode"
        return trace

    previous = sys.gettrace()
    sys.settrace(trace)
    try:
        run()
    finally:
        sys.settrace(previous)
    return count


def compiling(n):
    doc, words = edited(n)
    return lambda: compile_timeline(doc, words)


def captioning(n):
    doc = make([30], texts=tuple(Op("text", (f"L{i}", "caption"), f"t{i}") for i in range(1, n + 1)))
    words = {"c0": [WordTiming(1.1, 1.5, line=i) for i in range(1, n + 1) for _ in range(4)]}
    return lambda: compile_timeline(doc, words)


def test_line_pins_follow_transcript_order_and_refresh_between_compiles():
    doc = make([30], texts=(Op("text", ("L2", "caption"), "t1"), Op("text", ("L3", "missing"), "t2")))
    words = {"c0": [WordTiming(1.2, 1.9, line=2), WordTiming(1.3, 1.4), WordTiming(1.1, 1.6, line=2)]}
    t = compile_timeline(doc, words)
    assert [(op.id, lo, hi) for op, lo, hi in t.pins] == [("t1", 6, 18)]
    assert ("PIN_DRIFT", "L3") in {(f.code, f.at) for f in t.findings}
    words["c0"][-1] = WordTiming(1.5, 1.8, line=2)
    assert compile_timeline(doc, words).pins[0][2] == 24


def digesting(n):
    doc, words = edited(n)
    t = compile_timeline(doc, words)
    return lambda: digest(t, words, {}, [])


def reviewing(n):
    section = Section("take", sources=(ReviewSpan("c0", 0, n + 1),))
    doc = replace(make([15] * n), sections=(section,))
    words = {"c0": [WordTiming(i, i + 0.2, "kept") for i in range(1, n + 1)]}
    t = compile_timeline(doc, words)
    return lambda: review_section(t, "take", words, {}, [], full=True)


def receipting(n):
    doc, words = edited(n)
    before = compile_timeline(doc, words)
    after = compile_timeline(replace(doc, cuts=doc.cuts[1:]), words)
    return lambda: flow_receipt(before, after, words)


def adding_captions(n):
    doc = make([30 * n])
    ops = tuple(Op("text", (f"f{i * 12}", "caption", "dur=0.4s")) for i in range(n))
    return lambda: apply_batch(doc, ops)


def adjusting_audio(n):
    doc = make([30] * n)
    ops = tuple(Op("audio-fx", (cut.id, "gain=-3dB")) for cut in doc.cuts)
    return lambda: apply_batch(doc, ops)


def promoting_captions(n):
    ops = tuple(Op("text", (f"f{i * 12}", "caption", "dur=0.4s")) for i in range(n))
    doc = replace(make([30 * n]), versions={"alt": VersionPatch(ops)})
    return lambda: replay(doc, "alt", doc)


def removing(n):
    doc, _ = edited(n)
    ops = tuple(Op("remove", (item.id,)) for item in doc.tracks.layouts)
    return lambda: apply_batch(doc, ops)


def alternative(n):
    ops = tuple(Op("keep", (f"c0@{i}s", f"c0@{i + 1}s")) for i in range(n))
    return replace(make([]), versions={"alt": VersionPatch((*ops, Op("text", ("alt:k1", "first"))))})


def opening(n):
    doc = alternative(n)
    return lambda: versioned(doc, "alt")


def promoting(n):
    doc = alternative(n)
    return lambda: replay(doc, "alt", doc)


# Four times the cuts is 4x the work when linear and 16x when quadratic. A digest still scans the shots
# once per section and beat, so it only has to stay clear of cubic (64x).
@pytest.mark.parametrize(
    ("job", "limit"),
    [
        (opening, 7),
        (promoting, 7),
        (promoting_captions, 7),
        (removing, 7),
        (adding_captions, 7),
        (adjusting_audio, 7),
        (compiling, 7),
        (captioning, 7),
        (receipting, 7),
        (reviewing, 7),
        (digesting, 25),
    ],
)
def test_work_follows_project_size(job, limit):
    small, large = opcodes(job(40)), opcodes(job(160))
    assert large < limit * small


def spans(t, start=0, stop=None):
    return [(s.id, a, b, [op.id for op in active]) for s, a, b, active in segments(t, start, t.frames if stop is None else stop)]


def pinned(*pins, lengths=(10, 10)):
    t = compile_timeline(make(lengths), {})
    return replace(t, pins=tuple((Op(name, ("f0", "x", *args), key), lo, hi) for key, name, lo, hi, *args in pins))


def test_segments_keep_lane_order():
    # b starts before a but is listed after it. Order decides which layout wins, so it must follow the pins.
    t = pinned(("a", "layout", 4, 12), ("b", "zoom", 0, 20), ("c", "text", 6, 8), ("d", "layout", 4, 12))
    assert spans(t) == [
        ("k1", 0, 4, ["b"]),
        ("k1", 4, 10, ["a", "b", "d"]),
        ("k2", 10, 12, ["a", "b", "d"]),
        ("k2", 12, 20, ["b"]),
    ]


def test_segments_split_only_on_framing():
    t = pinned(("s", "place", 3, 5, "depth=screen"), ("f", "place", 6, 8), ("m", "music", 0, 20))
    assert spans(t, 0, 10) == [("k1", 0, 3, ["m"]), ("k1", 3, 5, ["s", "m"]), ("k1", 5, 10, ["m"])]


def test_segments_zero_length_pin_splits_without_showing():
    assert spans(pinned(("z", "zoom", 4, 4))) == [("k1", 0, 4, []), ("k1", 4, 10, []), ("k2", 10, 20, [])]


def test_segments_partial_and_fractional_range():
    t = pinned(("a", "zoom", 0, 4), ("b", "zoom", 4, 15))
    assert spans(t, 3.5, 14.25) == [("k1", 3.5, 4, ["a"]), ("k1", 4, 10, ["b"]), ("k2", 10, 14.25, ["b"])]
    assert spans(t, 4, 5) == [("k1", 4, 5, ["b"])]
    assert spans(t, 5, 5) == spans(t, 20, 30) == []


def test_empty_timeline():
    t = compile_timeline(make([]), {})
    assert spans(t) == [] and planned_audio(t) == () and [f.code for f in t.findings] == ["EMPTY_TIMELINE"]


def effects(doc):
    return {p.span.shot.id: [(e.op.id, e.start, e.end) for e in p.effects] for p in planned_audio(compile_timeline(doc, {}))}


def test_effect_reaches_every_span_it_overlaps():
    doc = make(
        [30, 30, 30],
        audio_fx=(
            Op("mute", ("f45-f75",), "late"),
            Op("audio-fx", ("f0-f90", "gain=-3dB"), "all"),
            Op("audio-fx", ("k2", "gain=-6dB"), "own"),
            Op("mute", ("f0-f30",), "first"),
        ),
    )
    late, everywhere, first = ("late", 72000, 120000), ("all", 0, 144000), ("first", 0, 48000)
    assert effects(doc) == {"k1": [everywhere, first], "k2": [late, everywhere, ("own", 48000, 96000)], "k3": [late, everywhere]}
    # k2 now leads by 0.2s, so its sound starts inside the first mute. Whole-cut effects cover the handle.
    k1, k2, k3 = doc.cuts
    led = effects(replace(doc, cuts=(k1, replace(k2, audio_lead_s=0.2), k3)))
    assert led["k2"] == [late, everywhere, ("own", 38400, 96000), first]


def test_cut_owned_mute_stays_in_its_cut():
    # k1 and k2 play the same source seconds. Only the owner is muted, up to the end of its trail.
    doc = make([30, 30], audio_fx=(Op("mute", ("c0@1.5s-c0@2s", "cut=k2"), "m"),))
    k1, k2 = doc.cuts
    doc = replace(doc, cuts=(k1, replace(k2, start=k1.start, end=k1.end)))
    assert effects(doc) == {"k1": [], "k2": [("m", 72000, 96000)]}


def test_plate_gap_between_equidistant_edges():
    def gaps(at):
        doc = make([30, 4, 30], overlays=(Op("place", (f"f{at}-f50", "p.png"), "ov1"),))
        return [f.msg for f in compile_timeline(doc, {}).findings if f.code == "PLATE_GAP"]

    # f30 and f34 are equally near. Set order has always picked f34 here, and the report must not flip.
    assert gaps(32) == ["Plate start f32 is -2f from cut f34 (possible flash)"]
    assert gaps(33) == ["Plate start f33 is -1f from cut f34 (possible flash)"]
    assert gaps(27) == ["Plate start f27 is -3f from cut f30 (possible flash)"]
    assert gaps(26) == gaps(30) == gaps(38) == []


def test_first_duplicate_id_wins():
    doc = make([10, 20])
    dialogue = SourceTrack("dialogue", "dialogue", "d.wav", duration_s=9, audio=True)
    doc = replace(
        doc,
        sources={**doc.sources, "dialogue": dialogue},
        cuts=(replace(doc.cuts[0], dialogue_offset_s=1), replace(doc.cuts[1], id="k1", dialogue_offset_s=2)),
    )
    t = compile_timeline(doc, {})
    assert (resolve(t, "k1", {}), resolve(t, "k1", {}, True)) == (0, 10)
    assert [t.tracks(s)[-1].offset_s for s in t.shots] == [1, 1]


def test_replace_does_not_reuse_lookups():
    t = compile_timeline(make([10, 20]), {})
    assert resolve(t, "k2", {}) == 10
    assert resolve(replace(t, shots=(replace(t.shots[1], start_frame=0, end_frame=20),)), "k2", {}) == 0


def test_join_issues_match_whole_ids():
    def muted(at):
        return Finding("MUTED_SPEECH", "advisory", at, at, "")

    broken = Finding("BROKEN_THOUGHT", "advisory", "j1", "j1", "")
    other = replace(broken, at="j11")
    # A branch may itself be called j1, which must not be mistaken for the join.
    findings = (muted("j1:k9:afx1"), muted("k2:afx1:k5"), broken, muted("k22:afx1"), other, muted("alt:k1:alt:afx1"), muted("k1:afx1"))
    t = CompiledTimeline(ProjectDoc(), (Shot("k1", "c0", 0, 1, 0, 1, 1, 0, 1),), findings, ())

    def found(left, right):
        return [f.at for f in issues(t, JoinFlow("j1", left, right, "", "", None, "", "", ()))]

    assert found("k1", "k2") == ["k2:afx1:k5", "j1", "k1:afx1"]
    assert found("alt:k1", "k3") == ["j1", "alt:k1:alt:afx1"]


def test_source_pins_scale_with_reordered_cuts():
    def work(n):
        doc = make([24] * n)
        t = compile_timeline(replace(doc, cuts=doc.cuts[::-1]), {})
        return opcodes(lambda: [resolve(t, f"c0@{i}.2s", {}) for i in range(1, n + 1)])

    assert work(160) < 7 * work(40)


def test_source_pins_choose_first_playback_after_rounding():
    doc = make([30, 30])
    first, second = doc.cuts
    t = compile_timeline(replace(doc, cuts=(replace(second, speed=2), replace(first, end="c0@3s"))), {})
    assert resolve(t, "screen@f59", {}) == 44
    assert resolve(t, "c0@f64", {}) == 2
    assert resolve(t, "c0@f90", {}, True) == 15
    assert resolve(t, "c0@f89", {}) == 74
    assert resolve(t, "c0@f91", {}, True) == 15
    assert resolve(t, "c0.0", {"c0": [WordTiming(1.5, 2.5, "word")]}) == 30


def test_line_pin_uses_earliest_matching_shot_across_sources():
    doc = make([30, 30, 30])
    sources = {**doc.sources, "c1": replace(doc.sources["c0"], id="c1")}
    a, b, c = doc.cuts
    b = replace(b, source="c1", start="c1@2s", end="c1@3s")
    t = compile_timeline(replace(doc, sources=sources, cuts=(a, b, c)), {})
    words = {"c0": [WordTiming(3, 3.5)], "c1": [WordTiming(2.5, 3)]}
    assert resolve(t, "L1", words) == 45
    assert resolve(t, "L1", words, True) == 60


def test_track_selection_scales_with_recording_groups():
    def work(n):
        sources = {}
        cuts = []
        for i in range(n):
            key = f"c{i}"
            for suffix, role in (("", "screen"), (".mic", "microphone"), (".cam", "camera")):
                name = key + suffix
                sources[name] = SourceTrack(name, role, name, duration_s=2, group=key)
            cuts.append(CutItem(f"k{i}", key, "0s", "1s"))
        t = compile_timeline(replace(make([]), sources=sources, cuts=tuple(cuts)), {})

        def select():
            for shot in t.shots:
                assert [s.id for s in t.tracks(shot)] == [shot.source, shot.source + ".mic", shot.source + ".cam"]

        return opcodes(select)

    assert work(160) < 7 * work(40)


def test_digest_locates_each_comment_once_across_overlapping_sections(monkeypatch):
    from vedit.v2.core import review
    from vedit.v2.core.comments import Comment

    doc = replace(make([24, 24]), sections=(Section("first", spans=("k1",)), Section("both", spans=("k1", "k2"))))
    t = compile_timeline(doc, {})
    moved = Comment(id="n1", frame=0, time_s=0, text="moved", by="test", cut_id="old", source_anchor="c0@2.2s")
    stale = replace(moved, id="n2", source_anchor="c0@5s")
    shared = replace(moved, id="n3", source_anchor="c0@1.2s")
    calls = []
    position = review.position

    def locate(c, timeline):
        calls.append(c.id)
        return position(c, timeline)

    monkeypatch.setattr(review, "position", locate)
    result = digest(t, {}, {}, [moved, stale, shared])
    assert [s["open_comments"] for s in result["sections"]] == [1, 2]
    assert calls == ["n1", "n2", "n3"]


def test_index_span_maps_each_shot_once(monkeypatch, tmp_path):
    from argparse import Namespace

    from vedit.v2 import views
    from vedit.v2.core.index import IndexEvent, SourceIndex

    t = compile_timeline(make([30] * 10), {})
    # The span runs from source time 1.5 to 10.5. A point at a cut
    # touches both adjacent shots but falls strictly inside neither.
    events = tuple(IndexEvent(a, b, "motion") for a, b in [(1, 1.5), (2, 2), (2, 2.1), (10.4, 10.6), (10.5, 11)])
    index = SourceIndex(1, "", "take_seconds", "test", events)
    monkeypatch.setattr(views, "read_indexes", lambda doc: {"c0": index})
    original = Shot.source_at
    calls = []

    def counted(self, frame, fps):
        calls.append(frame)
        return original(self, frame, fps)

    monkeypatch.setattr(Shot, "source_at", counted)
    args = Namespace(mode="index", span="0.5-9.5", source=None, kind=None, search=None, unused=False, limit=100)
    result = views.show(t, args, {}, tmp_path)
    assert [(e.start, e.end) for e in result["events"]] == [(2, 2.1), (10.4, 10.6)]
    assert len(calls) <= 2 * len(t.shots)


def test_video_span_visits_only_active_screen_plates(monkeypatch):
    from vedit.v2 import render

    n = 80
    t = pinned(*[(f"p{i}", "place", i, i + 1, "depth=screen") for i in reversed(range(n))], lengths=(20,) * 4)
    visits = 0
    original = render.screen_plate

    def counted(op):
        nonlocal visits
        visits += 1
        return original(op)

    monkeypatch.setattr(render, "screen_plate", counted)
    monkeypatch.setattr(render, "plate_input", lambda *_: ("plate.png", 0, 1, "null"))
    filters = []
    render._video_span(t, 0, n, 100, 100, "30", filters, lambda *_: 1, lambda *_: 0, render._CursorFocus())
    assert [f for f in filters if f.startswith("[1:v]")] == [f"[1:v]null[screen{i}_{n - i - 1}]" for i in range(n)]
    assert visits <= 2 * n


def test_otio_groups_markers_once_and_only_on_matching_screen_clips():
    from vedit.v2.core.otio import to_otio

    class Findings(list):
        scans = 0

        def __iter__(self):
            self.scans += 1
            return super().__iter__()

    t = compile_timeline(make([12, 12]), {})
    first, second = t.findings
    findings = Findings([second, first, replace(first, at="k1:afx1"), replace(first, msg="again", sev="hard")])
    tracks = to_otio(t, findings)["tracks"]["children"]
    assert [track["name"] for track in tracks] == ["screen", "camera", "microphone"]
    assert [[(m["comment"], m["color"]) for m in clip["markers"]] for clip in tracks[0]["children"]] == [
        [("Under 0.6s", "YELLOW"), ("again", "RED")],
        [("Under 0.6s", "YELLOW")],
    ]
    assert not any(clip["markers"] for track in tracks[1:] for clip in track["children"])
    assert findings.scans == 1


def test_digest_disjoint_chapters_follow_project_size():
    def job(n):
        sections = tuple(Section(f"s{i}", spans=(f"k{i}-k{i + 4}",)) for i in range(1, n, 5))
        t = compile_timeline(replace(make([30] * n), sections=sections), {})
        return lambda: digest(t, {}, {}, [])

    # Four times as many adjacent five-cut chapters should not need 16x the work.
    assert opcodes(job(160)) < 7 * opcodes(job(40))


def test_review_disjoint_windows_count_each_cut_once_and_only_interior_joins():
    section = Section("take", spans=("f2-f5", "f7-f38", "f60-f90"))
    t = compile_timeline(replace(make([30] * 4), sections=(section,)), {})
    findings = tuple(Finding("CAM_DROPPED", "advisory", f"j{i}", "camera", "") for i in (1, 2, 3))
    result = review_section(replace(t, findings=findings), "take", {}, {}, [])
    assert result["cuts"] == ["k1", "k2", "k3"]
    assert result["join_issues"] == [findings[0]]
