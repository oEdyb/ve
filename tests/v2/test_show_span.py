from argparse import Namespace

import pytest

from vedit.v2.core.schema import CutItem, Op, ProjectDoc, Tracks
from vedit.v2.core.timeline import CompiledTimeline, Shot
from vedit.v2.views import show


@pytest.mark.parametrize("mode", ["cuts", "tracks"])
def test_span_filters_by_id_without_rescanning_every_match(tmp_path, mode):
    comparisons = 0

    class Id(str):
        __hash__ = str.__hash__

        def __eq__(self, other):
            nonlocal comparisons
            comparisons += 1
            return super().__eq__(other)

    n = 256
    cuts = tuple(CutItem(Id(f"k{i}"), "c0", f"{i}s", f"{i + 1}s") for i in range(n))
    texts = tuple(Op("text", (f"{i}s", "Hi"), Id(f"t{i}")) for i in reversed(range(n)))
    doc = ProjectDoc(cuts=cuts, tracks=Tracks(texts=texts))
    shots = tuple(Shot(c.id, "c0", i, i + 1, i, i + 1, 1, i, i + 1) for i, c in enumerate(cuts))
    pins = tuple((op, i, i + 1) for i, op in enumerate(reversed(texts)))
    timeline = CompiledTimeline(doc, shots, (), pins)
    data = show(timeline, Namespace(mode=mode, span="k1-k254", limit=2), {}, tmp_path)
    assert data["total"] == 254 and data["truncated"]
    if mode == "cuts":
        assert data["cuts"] == list(cuts[1:3])
        assert data["shots"] == list(shots[1:3])
    else:
        assert data["tracks"] == list(texts[1:3])
        assert [p["id"] for p in data["pins"]] == ["t1", "t2"]
    assert comparisons < 8 * n
