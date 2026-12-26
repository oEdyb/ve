import pytest
from msgspec.structs import replace

from vedit.v2.core import ops
from vedit.v2.core.schema import CutItem, Op, ProjectDoc, Refused, Tracks

DOC = ProjectDoc(state="edited", cuts=(CutItem("k1", "c0", "0s", "5s"),))


def test_caption_batch_materializes_lane_once(monkeypatch):
    writes = 0

    def counted(obj, **fields):
        nonlocal writes
        if isinstance(obj, Tracks):
            writes += 1
        return replace(obj, **fields)

    monkeypatch.setattr(ops, "replace", counted)
    batch = tuple(Op("text", (f"f{i}", "Hi"), by="A") for i in range(100))
    result, changes, recorded = ops.apply_batch(DOC, batch + batch)
    assert result.tracks.texts == tuple(Op("text", (f"f{i}", "Hi"), f"t{i + 1}", "A") for i in range(100))
    assert changes == ["text"] * 100
    assert recorded == batch + batch
    assert writes == 1


def test_branch_captions_keep_first_author_and_share_counter():
    first = Op("text", ("k1", "Hi"), by="A")
    second = Op("hook", ("0s", "Hi"))
    doc = replace(DOC, tracks=Tracks(texts=(replace(first, id="t1"),)), counters={"alt:t": 8})
    batch = (first, replace(first, by="B"), second)
    result, changes, recorded = ops.apply_batch(doc, batch, "alt:")
    assert result.tracks.texts == (*doc.tracks.texts, replace(first, id="alt:t8"), replace(second, id="alt:t9"))
    assert result.counters == {"alt:t": 10}
    assert changes == ["text", "hook"]
    assert recorded == batch
    assert ops.apply_batch(result, batch, "alt:") == (result, [], batch)
    with pytest.raises(Refused, match="Unknown cut"):
        ops.apply_batch(doc, (second, Op("text", ("k99", "No"))))


@pytest.mark.parametrize(
    ("name", "field", "prefix", "value"),
    [
        ("place", "overlays", "ov", "logo.png"),
        ("zoom", "zooms", "z", "1.5"),
        ("music", "music", "music", "bed.wav"),
        ("sfx", "sfx", "sfx", "bell.wav"),
    ],
)
def test_append_only_lanes(name, field, prefix, value):
    first = Op(name, ("k1", value))
    second = Op(name, ("f10", value))
    batch = (first, second, first)
    result, changes, recorded = ops.apply_batch(DOC, batch)
    assert getattr(result.tracks, field) == (replace(first, id=prefix + "1"), replace(second, id=prefix + "2"))
    assert changes == [name, name]
    assert recorded == batch
    assert result.counters == {prefix: 3}
