import json
import sys
from pathlib import Path

import pytest
from msgspec.structs import replace
from PIL import Image

from vedit import media
from vedit.v2.cli import main
from vedit.v2.core.schema import PRESETS, CutItem, SourceTrack
from vedit.v2.core.timeline import WordTiming, compile_timeline
from vedit.v2.core.unused import search_unused, source_range, target_gaps, unused_gaps
from vedit.v2.store import load


@pytest.fixture
def ve(project, monkeypatch, capsys):
    def call(*args, code=0):
        monkeypatch.setattr(sys, "argv", ["ve", *args])
        status = main()
        result = json.loads(capsys.readouterr().out)
        assert status == code, result
        if code:
            assert result["fix"] and result["code"] == "REFUSED"
            return result
        return result["data"]

    return call


def test_insert(ve, project):
    op = "keep c0@4s c0@5s after=k1 speed=2"
    assert ve("do", op, "text 2s Hello")["created"] == ["k3", "t2"]
    assert [c.id for c in load(project).cuts] == ["k1", "k3", "k2"]
    assert ve("do", op)["created"] == []
    assert ve("do", op.replace("k1", "k99"), code=2)["error"] == "Unknown cut k99"
    ve("do", op.replace("4s", "3s"), "--scope", "visuals", code=2)
    ve("do", op.replace("4s", "3s"), "--scope", "cuts")


def timeline(*spans):
    src = SourceTrack("c0", "screen", "test", fps_num=24, frames=240, duration_s=10)
    sources = {k: replace(src, id=k) for k in ("c0", "c1", "c2")}
    sources["mic"] = replace(src, id="mic", group="c0", role="microphone")
    cuts = tuple(CutItem(f"k{i}", k, f"{a}s", f"{b}s", speed=2) for i, (k, a, b) in enumerate(spans, 1))
    return compile_timeline(replace(PRESETS["short"], sources=sources, cuts=cuts), {})


def test_union():
    t = timeline(("c0", 6, 9), ("c0", 0, 2), ("c0", 1, 3), ("c0", 3, 4), ("c0", 1, 2))
    gaps, below = unused_gaps(t)
    assert below == 1
    assert [(g.source, g.start_frame, g.end_frame) for g in gaps] == [("c0", 96, 144), ("c1", 0, 240), ("c2", 0, 240)]
    assert not gaps[0].joins
    assert target_gaps(t, gaps, "k4") == gaps[:1]
    assert source_range(t, "c0@f24-c0@f72") == ("c0", 1, 3)


def test_joins():
    t = timeline(("c0", 0, 2), ("c0", 5, 6), ("c1", 3, 7))
    gaps, _ = unused_gaps(t)
    exact = target_gaps(t, gaps, "j1")
    row = search_unused(exact, {})[0]
    assert (row["join"], row["after"], row["before"]) == ("j1", "k1", "k2")
    assert row["restore"] == "keep c0@2.00s c0@5.00s after=k1"
    assert row["text"] is None and row["transcript"] is False
    assert [(g.source, g.start_s, g.end_s, g.relation) for g in target_gaps(t, gaps, "j2")] == [
        ("c0", 6, 10, "after_left"),
        ("c1", 0, 3, "before_right"),
    ]
    assert search_unused(target_gaps(t, gaps, "j2"), {})[1]["restore"] == "keep c1@0.00s c1@3.00s after=k2"
    ws = {"c0": [WordTiming(4.5, 4.9, "Hello"), WordTiming(6, 6.1, "there")]}
    assert not search_unused(gaps, ws, "hello there")


def trim(ve):
    ve("do", "edge k1 end c0@1s", "edge k2 end c0@9s", "edge k2 start c0@5s")


def test_words_cache(ve, project, monkeypatch):
    trim(ve)
    for data in (None, "bad", "{}"):
        if data:
            Path("words.json").write_text(data)
        ve("do", "words c0 words.json", code=2)
        assert not load(project).sources["c0"].words_path
    Path("words.json").write_text(
        json.dumps({"words": [dict(startSec=a, endSec=a + 0.25, text=text) for a, text in [(1, "Hi,"), (1.75, "WORLD!")]]})
    )
    ve("do", "words c0 words.json")

    def fail(*args, **kwargs):
        pytest.fail("unexpected media call")

    with monkeypatch.context() as m:
        m.setattr(media, "run", fail)
        assert ve("show", "unused")["gaps"][0]["peaks"] == []
    ve("show", "map")
    monkeypatch.setattr(media, "run", fail)
    row = ve("show", "unused", "j1", "--search", "hi world")["gaps"][0]
    assert row["peaks"] and row["match"] == "c0@1.00s"
    assert [p["text"] for p in row["phrases"]] == ["Hi,", "WORLD!"]
    assert ve("show", "unused", "--min", "5s")["below_min"] == 2
    for option in ("--min", "--search"):
        ve("show", "cuts", option, "2s", code=2)


def test_source(ve):
    trim(ve)
    for target, a, b in [("c0", 0, 10), ("c0@1s-3s", 1, 3), ("j1", 1, 5)]:
        result = ve("look", "source", target)
        assert (result["from"], result["to"]) == (a, b)
        with Image.open(result["path"]) as sheet:
            assert sheet.format == "JPEG"
            r, g, blue = sheet.getpixel((1, 60))
            assert (r < 30 and g > 225 and blue > 225) == (target == "c0")


def test_branch_insertion_and_run(ve, project):
    ve("do", "version extra")
    data = ve("do", "keep c0@3s c0@4s after=k1", "keep c0@5s c0@6s after=extra:k1", "--alt", "extra")
    assert data["created"] == ["extra:k1", "extra:k2"]
    assert ve("do", "promote extra")["created"] == ["k3", "k4"]
    assert [c.id for c in load(project).cuts] == ["k1", "k3", "k4", "k2"]
    Path("plate.html").write_text("<p>Test</p>")
    assert ve("run", "html", "file=plate.html", "target=0s", "--dry")["created"] == ["ov1"]


def test_limits_and_range(ve):
    trim(ve)
    result = ve("show", "unused", "--min", "0s", "--limit", "1")
    assert result["total"] == 2 and result["total_s"] == 5 and result["truncated"]
    assert len(result["gaps"]) == 1
    assert ve("show", "unused", "c0@f60-c0@f90")["gaps"][0]["pin"] == "c0@1.00s-c0@5.00s"
    ve("show", "unused", "--limit", "201", code=2)
    ve("look", "source", "c0@1s-c1@2s", code=2)


def test_head_restore(ve, project):
    ve("do", "drop k2", "edge k1 start c0@4s")
    op = ve("show", "unused")["gaps"][0]["restore"]
    assert op == "keep c0@0.00s c0@4.00s before=k1"
    ve("do", op + " after=k1", code=2)
    ve("do", op.replace("k1", "k99"), code=2)
    ve("do", op, "--scope", "audio", code=2)
    assert ve("do", op, "--scope", "cuts")["created"] == ["k3"]
    assert [c.id for c in load(project).cuts] == ["k3", "k1"]


def test_unused_groups_shots_once_across_sources():
    class Shots(tuple):
        passes = 0

        def __iter__(self):
            self.passes += 1
            return super().__iter__()

    t = timeline(("c1", 1, 3), ("c0", 5, 6), ("c0", 1, 3), ("c1", 1, 3))
    shots = Shots(t.shots)
    gaps, below = unused_gaps(replace(t, shots=shots))
    assert below == 2
    assert [(g.source, g.start_s, g.end_s, g.left_ids, g.right_ids) for g in gaps] == [
        ("c0", 3, 5, ("k3",), ("k2",)),
        ("c0", 6, 10, ("k2",), ()),
        ("c1", 3, 10, ("k1", "k4"), ()),
        ("c2", 0, 10, (), ()),
    ]
    assert shots.passes <= 2


def test_repeated_gap_joins_do_not_scan_every_right_id():
    class CutId(str):
        comparisons = 0
        __hash__ = str.__hash__

        def __eq__(self, other):
            CutId.comparisons += 1
            return super().__eq__(other)

    t = timeline(("c0", 0, 2), ("c0", 5, 6))
    shots = tuple(replace(t.shots[i % 2], id=CutId(f"k{i}")) for i in range(100))
    gaps, _ = unused_gaps(replace(t, shots=shots))
    assert [j.join for j in gaps[0].joins] == [f"j{i}" for i in range(1, 100, 2)]
    assert CutId.comparisons <= len(shots)
