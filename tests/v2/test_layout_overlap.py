import pytest
from msgspec.structs import replace

from vedit.v2.core import timeline
from vedit.v2.core.ops import parse_op
from vedit.v2.core.schema import CutItem, ProjectDoc, Refused, SourceTrack, Tracks


def layout_doc(screens, targets):
    sources = {}
    for screen in set(screens):
        sources[screen] = SourceTrack(screen, "screen", screen, duration_s=1, group=screen)
        cam = f"{screen}.camera"
        sources[cam] = SourceTrack(cam, "camera", cam, duration_s=1, group=screen, width=4 if screen == "c0" else 3, height=8)
    cuts = tuple(CutItem(f"k{i}", screen, "0s", "1s") for i, screen in enumerate(screens))
    layouts = tuple(parse_op(f"layout {target} inset-br zoom=2") for target in targets)
    return ProjectDoc(sources=sources, cuts=cuts, tracks=Tracks(layouts=layouts))


def test_zoom_checks_only_cameras_inside_layout():
    # At 2x, the middle camera has exactly two pixels left. Both neighbors have less.
    screens = ["c1", "c0", "c1"]
    t = timeline.compile_timeline(layout_doc(screens, ["k1"]), {})
    assert [(lo, hi) for _, lo, hi in t.pins] == [(30, 60)]
    for target in ("f29 to=f60", "f30 to=f61"):
        with pytest.raises(Refused, match="Webcam crop smaller than two pixels"):
            timeline.compile_timeline(layout_doc(screens, [target]), {})


def test_zoom_does_not_scan_every_shot_per_layout(monkeypatch):
    comparisons = 0

    class Start(int):
        def __lt__(self, other):
            nonlocal comparisons
            comparisons += 1
            return super().__lt__(other)

        def __ge__(self, other):
            nonlocal comparisons
            comparisons += 1
            return super().__ge__(other)

    shot = timeline.Shot

    def counted_shot(*args):
        s = shot(*args)
        return replace(s, start_frame=Start(s.start_frame))

    monkeypatch.setattr(timeline, "Shot", counted_shot)
    n = 512
    doc = layout_doc(["c0"] * n, [f"k{i}" for i in reversed(range(n))])
    # Subtract the same framing and findings work without crop validation.
    plain = tuple(parse_op(f"layout k{i} inset-br") for i in reversed(range(n)))
    timeline.compile_timeline(replace(doc, tracks=Tracks(layouts=plain)), {})
    baseline = comparisons
    comparisons = 0
    t = timeline.compile_timeline(doc, {})
    assert len(t.pins) == n
    assert comparisons - baseline < n * 20
