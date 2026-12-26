"""Reusing a completed mux must give the same bytes as a fresh export."""

import sqlite3

import pytest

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
        return renderer._delivery_key(timeline, listing, audio, b"build", {})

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


@pytest.fixture
def delivery(tmp_path, monkeypatch):
    cache = renderer.Cache(tmp_path)
    timeline = compile_timeline(ProjectDoc(canvas=Canvas(160, 90)), {})
    out = tmp_path / "out.mp4"
    calls = []

    def mux(args, **kwargs):
        calls.append(args)
        args[-1].write_bytes(b"finished")

    monkeypatch.setattr(media, "run", mux)
    monkeypatch.setattr(renderer, "_delivery_key", lambda *args: "test")

    def export():
        renderer._mux(timeline, out, tmp_path / "list.txt", tmp_path / "audio.m4a", cache, b"build")

    try:
        yield cache, export, out, calls
    finally:
        cache.db.close()


def test_registration_failure_leaves_no_untracked_delivery(delivery, monkeypatch):
    cache, export, out, _ = delivery

    def fail(*args):
        raise sqlite3.OperationalError("disk full")

    monkeypatch.setattr(cache, "register", fail)
    export()
    assert out.read_bytes() == b"finished"
    assert not list((cache.root / "delivery").glob("*.mp4"))


def test_cache_key_failure_falls_back_except_on_stop(delivery, monkeypatch):
    _, export, out, calls = delivery

    def fail(*args):
        raise OSError("read failure")

    monkeypatch.setattr(renderer, "_delivery_key", fail)
    export()
    assert out.read_bytes() == b"finished"

    def stop(*args):
        raise media.ToolStopped("cancelled")

    monkeypatch.setattr(renderer, "_delivery_key", stop)
    with pytest.raises(media.ToolStopped):
        export()
    assert len(calls) == 1


def test_delivery_hit_refreshes_age_and_does_not_retry_destination_error(delivery):
    cache, export, out, calls = delivery
    export()
    with cache.db:
        cache.db.execute("UPDATE artifacts SET last_used_at=0")
    export()
    assert cache.db.execute("SELECT last_used_at FROM artifacts").fetchone()[0] > 0
    out.unlink()
    out.mkdir()
    with pytest.raises(IsADirectoryError):
        export()
    assert len(calls) == 1


def test_registration_failure_preserves_replacement(delivery, monkeypatch):
    cache, export, out, _ = delivery

    def replace_and_fail(key, kind, path):
        replacement = path.with_suffix(".new")
        replacement.write_bytes(b"other writer")
        replacement.replace(path)
        raise sqlite3.OperationalError("registration failed")

    monkeypatch.setattr(cache, "register", replace_and_fail)
    export()
    assert out.read_bytes() == b"finished"
    assert (cache.root / "delivery/test.mp4").read_bytes() == b"other writer"


def test_rewrite_during_mux_cannot_poison_later_exports(tmp_path, monkeypatch):
    timeline = compile_timeline(ProjectDoc(canvas=Canvas(160, 90)), {})
    listing, chunk, audio, out = (tmp_path / name for name in ("list.txt", "a.mp4", "audio.m4a", "out.mp4"))
    listing.write_text("file a.mp4\nduration 0.500000\n")
    chunk.write_bytes(b"one")
    audio.write_bytes(b"audio")
    shared = tmp_path / "shared.mp4"
    shared.hardlink_to(chunk)

    def mux(args, **kwargs):
        # A writer changes the shared inode after hashing, then restores it before FFmpeg exits.
        if not out.exists():
            shared.write_bytes(b"two")
        args[-1].write_bytes(chunk.read_bytes())
        shared.write_bytes(b"one")

    monkeypatch.setattr(media, "run", mux)
    cache = renderer.Cache(tmp_path)
    try:
        renderer._mux(timeline, out, listing, audio, cache, b"build")
        assert out.read_bytes() == b"two"
        renderer._mux(timeline, out, listing, audio, cache, b"build")
        assert out.read_bytes() == b"one"
    finally:
        cache.db.close()


@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("change", ["rewrite", "gc"])
def test_delivery_rejects_rewrites_but_allows_gc(tmp_path, monkeypatch, warm, change):
    timeline = compile_timeline(ProjectDoc(canvas=Canvas(160, 90)), {})
    listing, chunk, audio, out = (tmp_path / name for name in ("list.txt", "a.mp4", "audio.m4a", "out.mp4"))
    listing.write_text("file a.mp4\nduration 0.500000\n")
    chunk.write_bytes(b"one")
    audio.write_bytes(b"audio")
    shared = tmp_path / "shared.mp4"
    shared.hardlink_to(chunk)
    cache = renderer.Cache(tmp_path)

    def export():
        renderer._mux(timeline, out, listing, audio, cache, b"build")

    def mux(args, **kwargs):
        args[-1].write_bytes(chunk.read_bytes())

    monkeypatch.setattr(media, "run", mux)
    try:
        if warm:
            export()
        out.write_bytes(b"previous")
        digest = media.sha256

        def change_after_read(path):
            result = digest(path)
            if path == chunk and shared.exists():
                if change == "gc":
                    shared.unlink()
                else:
                    shared.write_bytes(b"two")
            return result

        monkeypatch.setattr(media, "sha256", change_after_read)
        if change == "gc":
            export()
            assert out.read_bytes() == b"one"
        else:
            with pytest.raises(renderer.Refused, match="changed"):
                export()
            assert out.read_bytes() == b"previous"
    finally:
        cache.db.close()
