import pytest
from msgspec.structs import replace

from vedit.v2.core import ops
from vedit.v2.core.schema import CutItem, Op, ProjectDoc, Refused, Tracks, VersionPatch

DOC = ProjectDoc(state="edited", cuts=(CutItem("k1", "c0", "0s", "5s"),))


@pytest.fixture
def track_writes(monkeypatch):
    writes = 0

    def counted(obj, **fields):
        nonlocal writes
        if isinstance(obj, Tracks):
            writes += 1
        return replace(obj, **fields)

    monkeypatch.setattr(ops, "replace", counted)
    return lambda: writes


def test_caption_batch_materializes_lane_once(track_writes):
    batch = tuple(Op("text", (f"f{i}", "Hi"), by="A") for i in range(100))
    result, changes, recorded = ops.apply_batch(DOC, batch + batch)
    assert result.tracks.texts == tuple(Op("text", (f"f{i}", "Hi"), f"t{i + 1}", "A") for i in range(100))
    assert changes == ["text"] * 100
    assert recorded == batch + batch
    assert track_writes() == 1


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


def test_mixed_appends_materialize_tracks_once(track_writes):
    text = Op("text", ("k1", "Hi"), by="A")
    zoom = Op("zoom", ("k1", "1.5"))
    hook = Op("hook", ("0s", "Hi"))
    batch = (text, zoom, replace(text, by="B"), hook, zoom)
    doc = replace(DOC, tracks=Tracks(texts=(replace(text, id="t1"),)), counters={"t": 2, "alt:z": 4})
    result, changes, recorded = ops.apply_batch(doc, batch, "alt:")
    assert result.tracks.texts == (*doc.tracks.texts, replace(text, id="alt:t1"), replace(hook, id="alt:t2"))
    assert result.tracks.zooms == (replace(zoom, id="alt:z4"),)
    assert result.counters == {"t": 2, "alt:z": 5, "alt:t": 3}
    assert changes == ["text", "zoom", "hook"]
    assert recorded == batch
    assert ops.apply_batch(result, batch, "alt:") == (result, [], batch)
    with pytest.raises(Refused, match="Unknown cut"):
        ops.apply_batch(doc, (*batch, Op("zoom", ("k99", "2"))), "alt:")
    assert track_writes() == 1


def test_mixed_promotion_keeps_identical_main_items(track_writes):
    text = Op("text", ("k1", "Hi"), by="A")
    zoom = Op("zoom", ("k1", "1.5"))
    patch = VersionPatch((text, zoom, replace(text, by="B"), zoom))
    original = replace(text, id="t1", by="original")
    doc = replace(DOC, tracks=Tracks(texts=(original,)), counters={"t": 2}, versions={"alt": patch})
    result = ops.replay(doc, "alt", doc)
    assert result.tracks == Tracks(texts=(original, replace(text, id="t2")), zooms=(replace(zoom, id="z1"),))
    assert result.counters == {"t": 3, "z": 2}
    assert track_writes() == 1


def test_mixed_branch_batches_tracks_between_ordered_edits(track_writes):
    gains = tuple(Op("audio-fx", (f"f{i}", "gain=2", "track=microphone", "layer=match")) for i in range(8))
    layout = ops.parse_op("layout k1 camera")
    zooms = tuple(Op("zoom", (f"f{i}", "1.5")) for i in range(8))
    batch = (*gains, gains[0], layout, *zooms, ops.parse_op("remove alt:z2"))
    result, changes, recorded = ops.apply_batch(DOC, batch, "alt:")
    assert result.tracks.audio_fx == tuple(replace(op, id=f"alt:afx{i}") for i, op in enumerate(gains, 1))
    assert result.tracks.layouts == (replace(layout, id="alt:l1", framing_order=1),)
    assert result.tracks.zooms == tuple(replace(op, id=f"alt:z{i}") for i, op in enumerate(zooms, 1) if i != 2)
    assert changes == ["audio-fx"] * 8 + ["layout"] + ["zoom"] * 8 + ["remove"]
    assert recorded == batch
    assert track_writes() == 4


def test_track_runs_validate_against_cuts_at_that_step():
    gains = (ops.parse_op("audio-fx k1 gain=2"),) * 8
    with pytest.raises(Refused, match="Unknown cut"):
        ops.apply_batch(DOC, (*gains, ops.parse_op("drop k1"), *gains))


def test_framing_batch_shares_precedence_and_moves_reused_ids(track_writes):
    layout = Op("layout", ("k1", "camera"), by="A")
    screen = Op("layout", ("f10", "screen"))
    cam = Op("cam", ("k1", "full"))
    main = replace(layout, id="l1", framing_order=5)
    doc = replace(DOC, tracks=Tracks(layouts=(main,)))
    batch = (layout, screen, cam, replace(layout, by="B"), layout, cam)
    result, changes, recorded = ops.apply_batch(doc, batch, "alt:")
    assert result.tracks.layouts == (
        main,
        replace(screen, id="alt:l2", framing_order=7),
        replace(layout, id="alt:l1", by="B", framing_order=9),
    )
    assert result.tracks.cam_modes == (replace(cam, id="alt:cam1", framing_order=10),)
    assert result.counters == {"alt:l": 4, "alt:cam": 3}
    assert changes == ["layout", "layout", "cam", "layout", "cam"]
    assert recorded == batch
    assert track_writes() == 1
    with pytest.raises(Refused, match="Unknown cut"):
        ops.apply_batch(doc, (*batch, Op("cam", ("k99", "screen"))))


def test_framing_batch_preserves_legacy_ties_and_first_duplicate():
    layout = Op("layout", ("k1", "screen"))
    first = replace(layout, id="l1")
    second = replace(layout, id="l2")
    for existing in ((first,), (first, second)):
        doc = replace(DOC, tracks=Tracks(layouts=existing), counters={"l": 3})
        result, changes, _ = ops.apply_batch(doc, (layout,) * 3)
        expected = (replace(first, framing_order=1),)
        if len(existing) == 2:
            # Each match moves behind the other copy, so all three edits apply.
            expected = (replace(second, framing_order=2), replace(first, framing_order=3))
        assert result.tracks.layouts == expected
        assert changes == ["layout"] * (3 if len(existing) == 2 else 1)
