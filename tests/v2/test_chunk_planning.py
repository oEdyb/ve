from vedit.v2 import render
from vedit.v2.cache import Cache
from vedit.v2.core.schema import Canvas, CutItem, Op, ProjectDoc, SourceTrack
from vedit.v2.core.timeline import CompiledTimeline, Shot


class CountedPins(tuple):
    visits = 0

    def __iter__(self):
        for pin in super().__iter__():
            self.visits += 1
            yield pin


def test_warm_chunks_preserve_pin_order_without_rescanning(tmp_path, monkeypatch):
    path = tmp_path / "source.mp4"
    path.touch()
    src = SourceTrack("c0", "screen", str(path), width=640, height=360, duration_s=80)
    shots = tuple(Shot(f"k{i}", "c0", i * 30, i * 30 + 30, i, i + 1, 1, i, i + 1) for i in range(80))
    cuts = tuple(CutItem(s.id, "c0", f"f{s.start_frame}", f"f{s.end_frame}") for s in shots)
    doc = ProjectDoc(canvas=Canvas(640, 360), sources={"c0": src}, cuts=cuts)
    # Framing order differs from start order. Include duplicates, touching edges and pins spanning gaps.
    local = [(Op("zoom", (s.id, "1.5")), s.start_frame, s.end_frame) for s in reversed(shots)]
    wide = (Op("zoom", ("k0", "1.2")), 0, 2400)
    pins = CountedPins([*local, wide, (Op("mute", ("k0",)), 0, 2400), local[-1], (Op("zoom", ("k0", "2")), 15, 65)])
    t = CompiledTimeline(doc, shots, (), pins)
    selected = shots[:3] + shots[10:]
    expected = [render._chunk_key(t, s, True, "h264", "libx264") for s in selected]
    cache = Cache(tmp_path)
    cache.chunk("x").parent.mkdir(exist_ok=True)
    for key in expected:
        chunk = cache.chunk(key)
        chunk.write_bytes(b"cached")
        cache.register(key, "chunk", chunk)
    reused = []
    monkeypatch.setattr(cache, "touch", reused.extend)
    pins.visits = 0
    _, rendered, total = render._chunks(t, selected, cache, tmp_path, True, "h264", "libx264")
    assert (rendered, total) == (0, len(selected))
    assert reused == expected
    assert pins.visits <= 8 * len(pins)


def test_piece_overlaps_keep_framing_order_across_gaps_and_rewinds():
    early = (Op("zoom", ("k0", "1.2")), 0, 30)
    late = (Op("zoom", ("k1", "1.4")), 30, 60)
    crossing = (Op("zoom", ("k0", "1.6")), 15, 75)
    audio = (Op("mute", ("k0",)), 0, 90)
    pins = (late, crossing, audio, early, late)
    spans = [(0, 30), (30, 60), (75, 90), (15, 45)]
    assert list(render._picture_pins(pins, spans)) == [
        (crossing, early),
        (late, crossing, late),
        (),
        (late, crossing, early, late),
    ]
