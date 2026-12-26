from itertools import combinations

import pytest

from vedit.v2.core.index import IndexEvent, SourceIndex, fraction, hits
from vedit.v2.core.schema import CutItem, ProjectDoc, SourceTrack
from vedit.v2.core.timeline import compile_timeline


@pytest.mark.parametrize("spans", [[], [(4, 8)], [(8, 12), (2, 5), (4, 6), (8, 12), (12, 14)]])
def test_index_query_matches_edit_order_and_kept_seconds(spans):
    doc = ProjectDoc(
        sources={"c0": SourceTrack("c0", "screen", "video.mp4", duration_s=20)},
        cuts=tuple(CutItem(f"k{i}", "c0", f"c0@{a}s", f"c0@{b}s") for i, (a, b) in enumerate(spans, 1)),
    )
    timeline = compile_timeline(doc, {})
    events = tuple(IndexEvent(a, b, "motion") for a, b in combinations(range(17), 2))
    index = SourceIndex(1, "hash", "take_seconds", "test", events)

    # Count each kept second once even when the edit reuses footage.
    kept_seconds = {second for a, b in spans for second in range(a, b)}
    for row, event in zip(hits(timeline, {}, {"c0": index}), events, strict=True):
        a, b = int(event.start), int(event.end)
        assert row.overlap == len(kept_seconds.intersection(range(a, b))) / (b - a)

        # Visit edges in edit order. Only a strictly closer edge can replace a winner.
        cut = join = None
        cut_distance = join_distance = float("inf")
        for i, span in enumerate(spans):
            for j, at in enumerate(span):
                distance = abs(at - min(b, max(a, at)))
                if distance < cut_distance:
                    cut, cut_distance = f"k{i + 1}", distance
                if 0 < i + j < len(spans) and distance < join_distance:
                    join, join_distance = f"j{i + j}", distance
        assert (row.nearest_cut, row.nearest_join) == (cut, join)


def test_point_beats_include_start_and_exclude_end():
    assert fraction([], 0, 0) == 0
    assert [fraction([(2, 4), (5, 6)], p, p) for p in range(7)] == [0, 0, 1, 1, 0, 1, 0]


def test_short_events_do_not_scan_every_cut():
    operations = 0

    class Start(float):
        def __sub__(self, other):
            nonlocal operations
            operations += 1
            return super().__sub__(other)

        def __gt__(self, other):
            nonlocal operations
            operations += 1
            return super().__gt__(other)

    n = 256
    doc = ProjectDoc(
        sources={"c0": SourceTrack("c0", "screen", "video.mp4", duration_s=2 * n)},
        cuts=tuple(CutItem(f"k{i + 1}", "c0", f"c0@{2 * i}s", f"c0@{2 * i + 1}s") for i in range(n)),
    )
    events = tuple(IndexEvent(Start(2 * i + 1.25), 2 * i + 1.5, "motion") for i in range(n))
    index = SourceIndex(1, "hash", "take_seconds", "test", events)
    rows = hits(compile_timeline(doc, {}), {}, {"c0": index})
    assert [row.nearest_cut for row in rows] == [cut.id for cut in doc.cuts]
    assert all(row.status == "unused" for row in rows)
    # Bound distance and overlap work without relying on wall time.
    assert operations < 4 * n * n.bit_length()


def test_section_only_builds_hits_for_contained_decision_events(monkeypatch):
    from vedit.v2.core import review
    from vedit.v2.core.schema import ReviewSpan, Section

    spans = (ReviewSpan("c0", 8, 10), ReviewSpan("c0", 2, 8), ReviewSpan("c0", 3, 4))
    doc = ProjectDoc(
        sources={key: SourceTrack(key, "screen", key + ".mp4", duration_s=20, group="take") for key in ("c0", "cam")},
        sections=(Section("one", sources=spans), Section("other", sources=(ReviewSpan("cam", 5, 6, ("camera",)),))),
    )
    events = (
        IndexEvent(8, 10, "reaction", "last", 0.5),
        IndexEvent(3, 5, "subtitle", "nested", 0.5),
        IndexEvent(4, 7, "reversal", "private", roles=("screen",)),
        IndexEvent(7, 9, "subtitle", "crosses touching spans"),
        IndexEvent(3, 4, "motion", "wrong kind"),
        IndexEvent(3, 4, "reversal", "first"),
        *(IndexEvent(11, 12, "subtitle", "outside") for _ in range(100)),
    )
    index = SourceIndex(1, "hash", "take_seconds", "test", events)
    processed = []

    def record(t, words, indexes):
        processed.extend((src, e.text) for src, idx in indexes.items() for e in idx.events)
        return hits(t, words, indexes)

    monkeypatch.setattr(review, "hits", record)
    result = review.review_section(compile_timeline(doc, {}), "one", {}, {"c0": index, "cam": index}, [])
    assert [row["text"] for row in result["decisions"]] == ["first", "nested", "last"]
    assert sorted(processed) == [("c0", "first"), ("c0", "last"), ("c0", "nested")]


def test_restricted_transcript_and_events_do_not_scan_every_span():
    from vedit.v2.core.index import visible_words
    from vedit.v2.core.review import visible_indexes
    from vedit.v2.core.schema import ReviewSpan, Section
    from vedit.v2.core.timeline import WordTiming

    comparisons = 0

    class End(float):
        def __gt__(self, other):
            nonlocal comparisons
            comparisons += 1
            return super().__gt__(other)

    n = 256
    spans = tuple(ReviewSpan("cam", i, End(i + 0.5), ("screen",)) for i in reversed(range(n)))
    doc = ProjectDoc(
        sources={key: SourceTrack(key, "screen", key + ".mp4", duration_s=n, group="take") for key in ("c0", "cam")},
        sections=(Section("restricted", sources=spans),),
    )
    timeline = compile_timeline(doc, {})
    words = [WordTiming(i + 0.5, i + 0.75) for i in range(n)]
    assert visible_words(timeline, "c0", words) == words
    assert comparisons < n * n.bit_length() * 2

    comparisons = 0
    events = tuple(IndexEvent(w.start_s, w.end_s, "subtitle", roles=("microphone",)) for w in words)
    index = SourceIndex(1, "hash", "take_seconds", "test", events)
    assert visible_indexes(timeline, {"c0": index}) == {"c0": index}
    assert comparisons < n * n.bit_length() * 2


def test_restrictions_keep_distinct_word_and_event_boundaries():
    from vedit.v2.core.index import visible_words
    from vedit.v2.core.review import visible_indexes
    from vedit.v2.core.schema import ReviewSpan, Section
    from vedit.v2.core.timeline import WordTiming

    spans = (
        ReviewSpan("c0", 3, 4, ("microphone",)),
        ReviewSpan("c0", 2, 6, ("screen",)),
        ReviewSpan("c0", 3, 5, ("screen",)),
        ReviewSpan("c0", 8, 7, ("screen",)),
    )
    doc = ProjectDoc(sources={"c0": SourceTrack("c0", "screen", "video.mp4", duration_s=10)}, sections=(Section("one", sources=spans),))
    timeline = compile_timeline(doc, {})
    words = [WordTiming(a, b) for a in range(10) for b in range(a, 10)]
    nan = float("nan")
    words.extend([WordTiming(nan, 5), WordTiming(3, nan), WordTiming(nan, nan)])
    assert visible_words(timeline, "c0", words) == [
        w for w in words if not any(w.start_s < r.end_s and w.end_s >= r.start_s for r in spans if "microphone" not in r.roles)
    ]
    events = tuple(
        IndexEvent(a, b, "subtitle", roles=roles) for a, b in combinations(range(10), 2) for roles in [(), ("screen",), ("microphone",)]
    )
    index = SourceIndex(1, "hash", "take_seconds", "test", events)
    assert visible_indexes(timeline, {"c0": index})["c0"].events == tuple(
        e for e in events if all(e.roles and set(e.roles) <= set(r.roles) for r in spans if e.start < r.end_s and e.end > r.start_s)
    )


def test_omitted_clips_gaps_to_requested_window():
    from vedit.v2.core.index import omitted

    spans = [(1, 3), (5, 7), (9, 11)]
    assert omitted([], 1, 2) == [(1, 2)]
    assert omitted(spans, 2, 10) == [(3, 5), (7, 9)]
    assert omitted(spans, 3, 5) == [(3, 5)]
    assert omitted(spans, 5, 7) == []
    assert omitted(spans, 6, 6) == []
    assert omitted(spans, 12, 14) == [(12, 14)]


def test_late_windows_do_not_rescan_earlier_restrictions():
    from vedit.v2.core.index import omitted

    comparisons = 0

    class Start(float):
        def __ge__(self, other):
            nonlocal comparisons
            comparisons += 1
            return super().__ge__(other)

    n = 256
    hidden = [(Start(i), i + 0.5) for i in range(n)]
    for i in range(n):
        assert omitted(hidden, i + 0.25, i + 1) == [(i + 0.5, i + 1)]
    assert comparisons <= n * n.bit_length()
