"""Per-cut transcript and cursor queries read one slice of the source, not all of it."""

import random
from types import SimpleNamespace

from msgspec.structs import replace

from vedit.v2.core.flow import midpoint
from vedit.v2.core.schema import PRESETS, CutItem, SourceTrack
from vedit.v2.core.timeline import WordTiming, compile_timeline
from vedit.v2.core.unused import UnusedGap, search_unused
from vedit.v2.core.word_windows import word_windows


class Scans(list[object]):
    """A list that counts full passes over it."""

    passes = 0

    def __iter__(self):
        self.passes += 1
        return super().__iter__()


def start(w: WordTiming) -> float:
    return w.start_s


def test_windows_match_direct_filter():
    r = random.Random(3)
    for shuffled in (False, True):
        for _ in range(50):
            stamps = sorted(r.randrange(20) / 10 for _ in range(100))
            # Random lengths make words overlap, so their midpoints go backwards while starts stay sorted.
            rows = [WordTiming(x, x + r.random(), str(i), 1) for i, x in enumerate(stamps)]
            if shuffled:
                r.shuffle(rows)
            for clock in (midpoint, start):
                window = word_windows({"c": rows}, clock)
                for _ in range(40):
                    lo, hi = sorted(r.choices([clock(w) for w in rows], k=2))
                    assert list(window("c", lo, hi)) == [(i, w) for i, w in enumerate(rows) if lo <= clock(w) < hi]
                assert list(window("missing", 0, 9)) == []


def test_window_boundaries_and_original_positions():
    words = [WordTiming(a, b, "x", 1) for a, b in [(0, 0), (1, 5), (1, 1), (2, 2)]]
    starts = word_windows({"c0": words}, start)
    assert list(starts("c0", 1, 2)) == [(1, words[1]), (2, words[2])]
    centers = word_windows({"c0": words}, midpoint)
    assert list(centers("c0", 1, 4)) == list(enumerate(words[1:], 1))
    assert list(centers("c0", 1, 3)) == list(enumerate(words[2:], 2))


def test_unused_reads_each_transcript_once():
    words = Scans(WordTiming(i, i + 0.5, f"w{i}", 1) for i in range(100))
    gaps = [UnusedGap("c0", 10 * i, 10 * i + 5, 0, 0, (), (), ()) for i in range(10)]
    rows = search_unused(gaps, {"c0": words}, "w42")
    assert [row["match"] for row in rows] == ["c0@42.00s"]
    assert words.passes == 1


def test_show_words_reads_each_transcript_once(tmp_path):
    from vedit.v2.views import show

    src = SourceTrack("c0", "screen", str(tmp_path / "src"), fps_num=30, frames=9000, width=320, height=180, duration_s=300)
    cuts = tuple(CutItem(f"k{i + 1}", "c0", f"c0@{i * 6}s", f"c0@{i * 6 + 3}s") for i in range(40))
    doc = replace(PRESETS["youtube"], sources={"c0": src}, cuts=cuts, rev=1)
    words = Scans(WordTiming(i / 3, i / 3 + 0.25, f"w{i}", 1) for i in range(900))
    t = compile_timeline(doc, {"c0": list(words)})
    words.passes = 0
    args = SimpleNamespace(mode="words", span=None, limit=None, target=None, min=None, search=None)
    rows = show(t, args, {"c0": words}, tmp_path)
    assert words.passes == 1
    assert rows["total"] == 40 * 9


def test_cursor_zoom_reads_samples_once(tmp_path, monkeypatch):
    from vedit.v2.tools.builtin import cursor_zoom
    from vedit.v2.tools.registry import ToolCtx

    points = Scans((i / 10, 0.25, 0.75, i % 60 == 5) for i in range(3000))
    monkeypatch.setattr(cursor_zoom, "samples", lambda path: points)
    src = SourceTrack("c0", "screen", str(tmp_path / "src"), fps_num=30, frames=9000, width=320, height=180, duration_s=300, offset_s=0.5)
    cuts = tuple(CutItem(f"k{i + 1}", "c0", f"c0@{i * 6}s", f"c0@{i * 6 + 3}s") for i in range(40))
    doc = replace(PRESETS["youtube"], sources={"c0": src}, cuts=cuts, rev=1)
    (tmp_path / "events.json").write_text("[]")
    result = cursor_zoom.run(ToolCtx(tmp_path, True, doc, compile_timeline(doc, {})), dict(file="events.json", max_zooms="99"))
    assert points.passes == 0
    # The cursor clock runs 0.5 s behind the source, so each cut has one click and one zoom centred on it.
    assert [op.args[0] for op in result.data["ops"]] == [f"f{15 + 180 * i}" for i in range(39)]


def test_cursor_focus_reads_only_the_half_open_window(tmp_path, monkeypatch):
    from vedit.v2 import render

    points = Scans([(0, 0, 0, False), (1, 0.25, 0.75, False), (1, 0.5, 0.5, True), (2, 1, 1, False)])
    reads = []

    def read(path):
        reads.append(path)
        return points

    monkeypatch.setattr(render, "samples", read)
    screen = SourceTrack("c0", "screen", str(tmp_path / "screen"))
    cursor = render._CursorFocus()
    assert cursor.focus(screen, 1, 1) == (0.375, 0.625)
    assert cursor.focus(screen, 2, 1) == (1, 1)
    assert cursor.focus(screen, 3, 1) == (0.5, 0.5)
    assert points.passes == 0
    path = tmp_path / "screen.cursor.json"
    assert reads == [path]
    cursor.focus(replace(screen, path=str(tmp_path / "other")), 0, 1)
    cursor.focus(screen, 0, 1)
    assert reads == [path, tmp_path / "other.cursor.json", path]


def test_cursor_edit_invalidates_focus_and_chunk_even_with_restored_mtime(tmp_path):
    import os

    from vedit.v2 import render
    from vedit.v2.core.ops import parse_op
    from vedit.v2.core.schema import Tracks

    screen = SourceTrack("c0", "screen", str(tmp_path / "screen"), fps_num=30, frames=90, width=320, height=180, duration_s=3)
    (tmp_path / "screen").touch()
    tracks = Tracks(zooms=(parse_op("zoom k1 2 follow=cursor"),))
    doc = replace(PRESETS["youtube"], sources={"c0": screen}, cuts=(CutItem("k1", "c0", "c0@0s", "c0@3s"),), tracks=tracks)
    t = compile_timeline(doc, {})

    def chunk():
        return render._chunk_key(t, t.shots[0], True, "h264", "libx264")

    cursor = render._CursorFocus()
    path = tmp_path / "screen.cursor.json"
    assert cursor.focus(screen, 0, 1) == (0.5, 0.5)
    path.write_text('[{"timeMs":0,"cx":0.2,"cy":0.7}]')
    before = chunk()
    assert cursor.focus(screen, 0, 1) == (0.2, 0.7)
    stamp = path.stat().st_mtime_ns
    other = tmp_path / "replacement"
    other.write_text('[{"timeMs":0,"cx":0.9,"cy":0.7}]')
    os.utime(other, ns=(stamp, stamp))
    other.replace(path)
    assert chunk() != before
    assert cursor.focus(screen, 0, 1) == (0.9, 0.7)
    path.write_text("invalid")
    assert cursor.focus(screen, 0, 1) == (0.5, 0.5)
    path.unlink()
    assert cursor.focus(screen, 0, 1) == (0.5, 0.5)


def test_cursor_focus_retries_after_transient_read_failure(tmp_path, monkeypatch):
    from vedit.v2 import render

    screen = SourceTrack("c0", "screen", str(tmp_path / "screen"))
    (tmp_path / "screen.cursor.json").write_text('[{"timeMs":0,"cx":0.2,"cy":0.7}]')
    samples = render.samples
    attempts = 0

    def read(path):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise render.Refused("Transient read failure", "Retry")
        return samples(path)

    monkeypatch.setattr(render, "samples", read)
    cursor = render._CursorFocus()
    assert cursor.focus(screen, 0, 1) == (0.5, 0.5)
    assert cursor.focus(screen, 0, 1) == (0.2, 0.7)
    assert cursor.focus(screen, 0, 1) == (0.2, 0.7)
    assert attempts == 2


def test_unused_preserves_phrase_order_when_midpoints_go_backwards():
    words = Scans([WordTiming(0, 3, "Straße!"), WordTiming(1, 1.2, "one two"), WordTiming(2, 2, "three")])
    gaps = [UnusedGap("c0", i, i + 1, 0, 0, (), (), ()) for i in range(4)]
    rows = search_unused(gaps, {"c0": words}, "strasse one two")
    assert [row["match"] for row in rows] == ["c0@0.00s"]
    assert words.passes == 1


def test_windows_match_filter_for_nonfinite_bounds_and_broad_ranges():
    inf, nan = float("inf"), float("nan")
    for stamps in ([], [nan], [-inf, 0, 1, 1, 2, inf], [2, nan, 1, -inf, 1, inf, 0]):
        rows = [WordTiming(t, t, "x") for t in stamps]
        window = word_windows({"c": rows}, start)
        for lo in (-inf, 0, 1, 2, inf, nan):
            for hi in (-inf, 0, 1, 2, inf, nan):
                assert list(window("c", lo, hi)) == [(i, w) for i, w in enumerate(rows) if lo <= w.start_s < hi]
