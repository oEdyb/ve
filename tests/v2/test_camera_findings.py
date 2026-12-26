import pytest
from msgspec.structs import replace

from vedit.v2 import views
from vedit.v2.core.schema import AcceptedFinding, Canvas, CutItem, Op, ProjectDoc, SourceTrack
from vedit.v2.core.timeline import compile_timeline


@pytest.mark.parametrize("extra", [0, 60])
def test_camera_checks_keep_plate_order_and_cues(monkeypatch, tmp_path, extra):
    doc = ProjectDoc(
        state="edited",
        canvas=Canvas(320, 180, 30),
        sources={
            "s": SourceTrack("s", "screen", "s.mp4", duration_s=2, group="g"),
            "c": SourceTrack("c", "camera", "c.mp4", width=320, height=180, offset_s=0.2, duration_s=1, group="g"),
        },
        cuts=(CutItem("k1", "s", "f0", "f30"), CutItem("k2", "s", "f30", "f60")),
        accepted=(AcceptedFinding("CAM_COVERED", "ignored"),),
    )
    timeline = replace(
        compile_timeline(doc, {}),
        pins=(
            (Op("layout", ("k1", "inset-br")), 0, 60),
            (Op("cam", ("k1", "inset-bl")), 12, 24),
            (Op("zoom", ("k1", "2")), 16, 20),
            (Op("place", ("k1", "back.png", "depth=screen")), 8, 12),
            (Op("place", ("k1", "a.mp4", "cue=2s"), "late"), 24, 40),
            (Op("place", ("k1", "a.mp4", "cue=500ms"), "early"), 6, 24),
            (Op("place", ("k1", "ignored.png"), "ignored"), 0, 60),
            (Op("place", ("k1", "empty.png"), "empty"), 10, 10),
            (Op("place", ("k1", "reversed.png"), "reversed"), 11, 10),
            (Op("place", ("k1", "before.png"), "before"), 0, 6),
            *((Op("place", ("k1", "before.png"), f"extra{i}"), 0, 6) for i in range(extra)),
            (Op("place", ("k2", "after.png"), "after"), 36, 60),
        ),
    )
    scans = 0
    original = views.segments

    def counted(*args):
        nonlocal scans
        scans += 1
        yield from original(*args)

    checks = []

    def covers(root, path, layout, w, h, cue):
        checks.append((path.name, layout, cue))
        return len(checks) in (2, 6)

    monkeypatch.setattr(views, "segments", counted)
    monkeypatch.setattr(views, "covers_inset", covers)
    assert [f.at for f in views.camera_findings(timeline, tmp_path)] == ["late", "early"]
    assert checks == [("a.mp4", "inset-br", 2.0)] * 2 + [("a.mp4", "inset-br", 0.5)] * 2 + [("a.mp4", "inset-bl", 0.5)] * 2
    if extra:
        assert scans == 1
