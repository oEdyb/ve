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
