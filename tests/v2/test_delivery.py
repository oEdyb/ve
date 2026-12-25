"""Reusing a completed mux must give the same bytes as a fresh export."""

from vedit import media
from vedit.v2 import render as renderer
from vedit.v2.core.schema import Canvas, CutItem, ProjectDoc, SourceTrack
from vedit.v2.core.timeline import compile_timeline


def test_repeat_delivery(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=160x90:r=30:d=2", "-c:v", "libx264", source])
    monkeypatch.setattr(renderer, "_encoders", lambda _: ["libx264"])
    calls = []
    run = media.run

    def counted(args, **kwargs):
        if "concat" in args:
            calls.append(args)
        return run(args, **kwargs)

    monkeypatch.setattr(media, "run", counted)

    def export(order):
        doc = ProjectDoc(
            canvas=Canvas(160, 90),
            sources={"c0": SourceTrack("c0", "screen", str(source), width=160, height=90, duration_s=2)},
            cuts=tuple(CutItem(f"k{i}", "c0", f"f{i * 15}", f"f{i * 15 + 10}") for i in order),
        )
        return renderer.render(compile_timeline(doc, {}), tmp_path / "out.mp4", backend="ffmpeg").read_bytes()

    good = export([1, 2])
    (tmp_path / "out.mp4").write_bytes(b"edited")
    assert export([1, 2]) == good
    assert len(calls) == 1
    [entry] = (tmp_path / ".ve/cache/delivery").glob("*.mp4")
    entry.write_bytes(bytes(len(good)))
    assert export([1, 2]) == good
    assert len(calls) == 2
    reordered = export([2, 1])
    assert reordered != good
    assert len(calls) == 3
    assert len(list(entry.parent.glob("*.mp4"))) == 1

    # A blocked cache destination must not prevent delivery.
    entry = next(entry.parent.glob("*.mp4"))
    entry.unlink()
    entry.mkdir()
    assert export([2, 1]) == reordered
    assert len(calls) == 4

    # Large exports bypass the extra read and copy even on repeat.
    monkeypatch.setattr(renderer, "DELIVERY_LIMIT", 1)
    assert export([1, 2]) == export([1, 2]) == good
    assert len(calls) == 6


def test_delivery_key_tracks_linked_bytes_and_timing(tmp_path):
    doc = ProjectDoc(canvas=Canvas(160, 90))
    timeline = compile_timeline(doc, {})
    listing, chunk, audio = (tmp_path / name for name in ("list.txt", "a.mp4", "audio.m4a"))
    listing.write_text("file a.mp4\nduration 0.500000\n")
    chunk.write_bytes(b"one")
    audio.write_bytes(b"two")

    def key():
        return renderer._delivery_key(timeline, listing, audio, b"build")

    original = key()
    assert original
    chunk.write_bytes(b"two")
    assert key() != original
    chunk.write_bytes(b"one")
    audio.write_bytes(b"one")
    assert key() != original
    audio.write_bytes(b"two")
    assert key() == original
    listing.write_text("file a.mp4\nduration 0.500001\n")
    assert key() != original
