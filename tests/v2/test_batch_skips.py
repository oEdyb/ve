import pytest

from vedit.v2.core import ops
from vedit.v2.core.schema import CutItem, Op, ProjectDoc, Refused, Section, SourceTrack

DOC = ProjectDoc(
    state="edited",
    sources={"c1": SourceTrack("c1", "screen", "clip.mp4", duration_s=40)},
    cuts=(CutItem("k1", "c1", "c1@0s", "c1@30s", audio_lead_s=0.1, audio_trail_s=0.2), CutItem("k3", "c1", "c1@30s", "c1@40s")),
    sections=(Section("part", spans=("k1", "k3-k1", "k1-k3", "k2", "f0-f10")), Section("end", spans=("k3",))),
)
SKIPS = (
    Op("skip", ("k1", "c1@10s", "c1@12s"), by="first"),
    Op("skip", ("k1", "c1@2s", "c1@5s"), by="second"),
    Op("skip", ("k2", "c1@16s", "c1@20s")),
)


def test_batch_splits_visit_sections_once(monkeypatch):
    visits = 0
    original = ops.replace

    def counted(obj, **kwargs):
        nonlocal visits
        if isinstance(obj, Section):
            visits += 1
        return original(obj, **kwargs)

    monkeypatch.setattr(ops, "replace", counted)
    doc, changes, recorded = ops.apply_batch(DOC, SKIPS)
    assert changes == ["skip"] * 3 and recorded == SKIPS
    assert doc.rev == 1 and doc.next_id == doc.counters["k"] == 6
    assert doc.cuts == (
        CutItem("k1", "c1", "c1@0s", "c1@2s", audio_lead_s=0.1, by="second"),
        CutItem("k4", "c1", "c1@5s", "c1@10s", by="second"),
        CutItem("k2", "c1", "c1@12s", "c1@16s", by="first"),
        CutItem("k5", "c1", "c1@20s", "c1@30s", audio_trail_s=0.2, by="first"),
        DOC.cuts[1],
    )
    assert doc.sections[0].spans == ("k1-k5", "k3-k5", "k1-k3", "k2-k5", "f0-f10")
    assert doc.sections[1] == DOC.sections[1]
    assert visits <= len(DOC.sections)


def test_batch_split_validates_against_previous_split():
    with pytest.raises(Refused, match="strictly inside"):
        ops.apply_batch(DOC, (SKIPS[0], SKIPS[0]))


def test_batch_split_keeps_zoom_across_all_pieces():
    zoomed, _ = ops.apply_ops(DOC, [ops.parse_op("zoom k1 2")])
    doc, _ = ops.apply_ops(zoomed, SKIPS)
    assert doc.tracks.zooms[0].args == ("k1", "2", "to=k5")
    assert doc.sections[0].spans[0] == "k1-k5"
