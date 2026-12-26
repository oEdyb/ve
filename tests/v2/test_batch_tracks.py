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


def test_audio_batch_replaces_in_order_and_keeps_branch_ids():
    gain = ops.parse_op("audio-fx k1 gain=-3dB")
    mute = ops.parse_op("mute c0@0s-c0@1s cut=k1")
    duck = ops.parse_op("duck k1")
    system = ops.parse_op("audio-fx k1 gain=-2dB track=system")
    revised = ops.parse_op("audio-fx k1 gain=-5dB track=all")
    main_mute = replace(mute, id="afx2")
    doc = replace(DOC, tracks=Tracks(audio_fx=(replace(gain, id="afx1"), main_mute)))
    batch = (gain, mute, duck, system, revised, replace(mute, by="B"), replace(duck, by="B"))
    result, changes, recorded = ops.apply_batch(doc, batch, "alt:")
    assert result.tracks.audio_fx == (
        main_mute,
        replace(mute, id="alt:afx2"),
        replace(duck, id="alt:afx3"),
        replace(system, id="alt:afx4"),
        replace(revised, id="alt:afx1"),
    )
    assert result.counters == {"alt:afx": 6}
    assert changes == ["audio-fx", "mute", "duck", "audio-fx", "audio-fx"]
    assert recorded == batch
    repeat = (revised, mute, duck, system)
    assert ops.apply_batch(result, repeat, "alt:") == (result, [], repeat)
    with pytest.raises(Refused, match="Unknown cut"):
        ops.apply_batch(doc, (*batch, ops.parse_op("mute c0@0s-c0@1s cut=k99")))


def test_audio_batch_with_two_existing_gains_replaces_only_the_first():
    first = Op("audio-fx", ("k1", "gain=-1"), "afx1")
    second = Op("audio-fx", ("k1", "gain=-2"), "afx2")
    doc = replace(DOC, tracks=Tracks(audio_fx=(first, second)), counters={"afx": 3})
    gain = ops.parse_op("audio-fx k1 gain=-3")
    result, changes, _ = ops.apply_batch(doc, (gain,) * 4)
    assert result.tracks.audio_fx == (second, replace(gain, id="afx1"))
    assert changes == ["audio-fx"]
    assert result.counters == {"afx": 4}


def test_audio_batch_preserves_unrelated_effect_with_no_arguments():
    mute = Op("mute", (), "afx1")
    doc = replace(DOC, tracks=Tracks(audio_fx=(mute,)), counters={"afx": 2})
    duck = ops.parse_op("duck k1")
    result, changes, recorded = ops.apply_batch(doc, (duck,) * 4)
    assert result.tracks.audio_fx == (mute, replace(duck, id="afx2"))
    assert changes == ["duck"]
    assert recorded == (duck,) * 4
