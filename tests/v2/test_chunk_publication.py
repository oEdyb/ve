"""Chunk publication and reuse never follow a cache folder redirected outside the cache."""

import errno
import os
import sqlite3
import threading
from contextlib import closing
from pathlib import Path

import pytest

from vedit.v2 import render as renderer
from vedit.v2.cache import Cache
from vedit.v2.core.schema import Canvas, CutItem, ProjectDoc, SourceTrack
from vedit.v2.core.timeline import compile_timeline

SHOTS = 4


@pytest.fixture
def timeline(tmp_path, monkeypatch):
    path = tmp_path / "source.mp4"
    path.write_bytes(b"source")
    monkeypatch.setattr(renderer.media, "_cpus", lambda: 2)
    monkeypatch.setattr(renderer, "_chunk_key", lambda t, shot, *args, **kwargs: f"{shot.start_frame:02x}")

    real_span = renderer._span

    def span(t, out, start, *args, **kwargs):
        if out.suffix == ".wav":
            return real_span(t, out, start, *args, **kwargs)
        out.write_bytes(b"chunk %d" % start)

    monkeypatch.setattr(renderer, "_span", span)
    return compile_timeline(
        ProjectDoc(
            canvas=Canvas(160, 90),
            sources={"c0": SourceTrack("c0", "screen", str(path), width=160, height=90, duration_s=9)},
            cuts=tuple(CutItem(f"k{i}", "c0", f"f{i * 30}", f"f{i * 30 + 20}") for i in range(SHOTS)),
        ),
        {},
    )


def _render(tmp_path: Path, timeline, cache: Cache, encoder: str, name: str = "work") -> list[bytes]:
    folder = tmp_path / name
    folder.mkdir()
    listing, _, _ = renderer._chunks(timeline, timeline.shots, cache, folder, True, "h264", encoder)
    names = [line.split()[1] for line in listing.read_text().splitlines() if line.startswith("file ")]
    return [(folder / n).read_bytes() for n in names]


def _expected(timeline) -> list[bytes]:
    return [b"chunk %d" % s.start_frame for s in timeline.shots]


def _outside(tmp_path: Path, *parts: str) -> Path:
    """A folder outside the cache holding files named like chunks."""
    folder = tmp_path.joinpath("outside", *parts)
    folder.mkdir(parents=True)
    for shot in range(SHOTS):
        (folder / f"{shot * 30:02x}.mp4").write_bytes(b"keep me")
    return folder


@pytest.mark.parametrize("encoder", ["libx264", "h264_nvenc"])
def test_publication_never_follows_a_redirected_chunk_folder(tmp_path, timeline, encoder):
    cache = Cache(tmp_path)
    outside = _outside(tmp_path)
    (cache.root / "chunks").symlink_to(outside)
    try:
        assert _render(tmp_path, timeline, cache, encoder) == _expected(timeline)
    finally:
        cache.db.close()
    assert {p.read_bytes() for p in outside.iterdir()} == {b"keep me"}


@pytest.mark.parametrize("encoder", ["libx264", "h264_nvenc"])
def test_publication_never_follows_a_redirected_project_cache(tmp_path, timeline, encoder):
    cache = Cache(tmp_path)
    outside = _outside(tmp_path, "cache", "chunks")
    (tmp_path / ".ve").rename(tmp_path / "moved")
    (tmp_path / ".ve").symlink_to(outside.parent.parent)
    try:
        assert _render(tmp_path, timeline, cache, encoder) == _expected(timeline)
    finally:
        cache.db.close()
    assert {p.read_bytes() for p in outside.iterdir()} == {b"keep me"}


@pytest.mark.parametrize("encoder", ["libx264", "h264_nvenc"])
def test_reuse_never_links_a_file_from_a_folder_redirected_after_the_check(tmp_path, timeline, monkeypatch, encoder):
    cache = Cache(tmp_path)
    try:
        assert _render(tmp_path, timeline, cache, encoder, "first") == _expected(timeline)
        outside = _outside(tmp_path)
        real = Cache.reusable
        swapped: list[str] = []

        def reusable(self, key, path):
            found = real(self, key, path)
            if found and not swapped:
                chunks = path.parent
                chunks.rename(chunks.with_name("chunks.moved"))
                chunks.symlink_to(outside)
                swapped.append(key)
            return found

        monkeypatch.setattr(Cache, "reusable", reusable)
        assert _render(tmp_path, timeline, cache, encoder, "second") == _expected(timeline)
        assert swapped
    finally:
        cache.db.close()
    assert {p.read_bytes() for p in outside.iterdir()} == {b"keep me"}


@pytest.mark.parametrize("kind", ["project", "global"])
def test_gpu_workers_refuse_a_cache_root_replaced_before_they_open_it(tmp_path, timeline, monkeypatch, kind):
    cache = Cache(tmp_path) if kind == "project" else Cache(tmp_path, global_dir=tmp_path / "global")
    outside = _outside(tmp_path, "cache", "chunks")
    real = Cache.reopen
    swapped: list[str] = []
    lock = threading.Lock()

    def reopen(self):
        # Both GPU lanes open their connection at once.
        with lock:
            if not swapped:
                # The root this render opened is replaced before a worker opens its own connection.
                cache.root.rename(tmp_path / "moved")
                if kind == "project":
                    cache.root.symlink_to(outside.parent)
                else:
                    outside.parent.rename(cache.root)
                swapped.append("root")
        return real(self)

    monkeypatch.setattr(Cache, "reopen", reopen)
    try:
        with pytest.raises(renderer.Refused):
            _render(tmp_path, timeline, cache, "h264_nvenc")
    finally:
        cache.db.close()
    assert swapped
    replaced = outside.parent if kind == "project" else cache.root
    assert {p.read_bytes() for p in (replaced / "chunks").iterdir()} == {b"keep me"}
    # No worker opened or created an index in the replacement.
    assert not list(replaced.glob("index.sqlite*"))


@pytest.mark.parametrize("encoder", ["libx264", "h264_nvenc"])
@pytest.mark.parametrize("alias", ["project", "global"])
def test_project_aliases_still_publish_and_reuse(tmp_path, timeline, encoder, alias):
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "alias").symlink_to(real)
    counts = []
    for name in ("first", "second"):
        # A project opened through a link, or a global cache root kept on another disk behind a link.
        cache = Cache(tmp_path / "alias") if alias == "project" else Cache(tmp_path, global_dir=tmp_path / "alias")
        try:
            folder = tmp_path / name
            folder.mkdir()
            listing, rendered, total = renderer._chunks(timeline, timeline.shots, cache, folder, True, "h264", encoder)
            counts.append((rendered, total))
            names = [line.split()[1] for line in listing.read_text().splitlines() if line.startswith("file ")]
            assert [(folder / n).read_bytes() for n in names] == _expected(timeline)
        finally:
            cache.db.close()
    assert counts == [(SHOTS, SHOTS), (0, SHOTS)]


@pytest.mark.parametrize("race", ["replace", "delete", "move_folder", "missing_folder", "register_swap", "busy"])
def test_private_chunk_survives_cache_changes(tmp_path, timeline, monkeypatch, race):
    cache = Cache(tmp_path)
    path = cache.chunk("00")
    replace, register, span = os.replace, Cache.register, renderer._span
    encoded = []
    raced = []

    def encode(*args, **kwargs):
        encoded.append(args[2])
        span(*args, **kwargs)

    def publish(src, dst, **kwargs):
        replace(src, dst, **kwargs)
        if dst == path.name and not raced and race in ("replace", "delete", "move_folder", "missing_folder"):
            raced.append(True)
            if race in ("move_folder", "missing_folder"):
                path.parent.rename(tmp_path / "moved")
                if race == "move_folder":
                    path.parent.touch()
            else:
                path.unlink()
                if race == "replace":
                    path.write_bytes(b"foreign")

    def record(self, key, kind, target, *args, **kwargs):
        if target == path and race in ("register_swap", "busy"):
            raced.append(True)
            if race == "busy":
                raise sqlite3.OperationalError("busy")
            path.unlink()
            path.write_bytes(b"foreign")
        register(self, key, kind, target, *args, **kwargs)

    monkeypatch.setattr(renderer, "_span", encode)
    monkeypatch.setattr(os, "replace", publish)
    monkeypatch.setattr(Cache, "register", record)
    try:
        assert _render(tmp_path, timeline, cache, "libx264") == _expected(timeline)
        assert raced and len(encoded) == SHOTS
        assert cache.artifact("00", path) is None
    finally:
        cache.db.close()


def test_reopen_closes_new_connection_on_directory_close_error(tmp_path, monkeypatch):
    cache = Cache(tmp_path)
    opened = []
    connect, close = Cache._connect, os.close

    def track(self, fd):
        db = connect(self, fd)
        opened.append(db)
        return db

    def fail(fd):
        close(fd)
        if opened:
            raise OSError("directory close failed")

    try:
        with monkeypatch.context() as patch:
            patch.setattr(Cache, "_connect", track)
            patch.setattr(os, "close", fail)
            with pytest.raises(OSError):
                cache.reopen()
        with pytest.raises(sqlite3.ProgrammingError):
            opened[0].execute("SELECT 1")
    finally:
        cache.db.close()
        for db in opened:
            db.close()


@pytest.mark.parametrize("redirect", [".ve", ".ve/cache"])
@pytest.mark.parametrize("when", ["after_open", "during_encode"])
def test_chunked_keeps_work_outside_redirected_cache(tmp_path, timeline, monkeypatch, redirect, when):
    outside = tmp_path / "outside"
    (outside / "cache").mkdir(parents=True)
    original = Cache.__init__
    encode = renderer._span
    seen = []

    def swap():
        path = tmp_path / redirect
        path.rename(tmp_path / "moved")
        path.symlink_to(outside, target_is_directory=True)

    def opened(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if when == "after_open":
            swap()

    def span(t, out, *args, **kwargs):
        if not seen and when == "during_encode":
            swap()
        seen.append(out)
        assert not out.resolve().is_relative_to(outside)
        encode(t, out, *args, **kwargs)

    master = renderer._audio_master

    def mix(t, start, stop, filters, add, folder, *args):
        assert not folder.resolve().is_relative_to(outside)
        return master(t, start, stop, filters, add, folder, *args)

    def mux(t, out, listing, audio, *args):
        assert not listing.resolve().is_relative_to(outside)
        assert audio.stat().st_size and not audio.resolve().is_relative_to(outside)
        assert [
            (listing.parent / line.split()[1]).read_bytes() for line in listing.read_text().splitlines() if line.startswith("file ")
        ] == _expected(t)

    monkeypatch.setattr(Cache, "__init__", opened)
    monkeypatch.setattr(renderer, "_encoders", lambda codec: ["libx264"])
    monkeypatch.setattr(renderer, "_span", span)
    monkeypatch.setattr(renderer, "_audio_master", mix)
    monkeypatch.setattr(renderer, "_tools", lambda: b"tools")
    monkeypatch.setattr(renderer, "_mux", mux)
    assert renderer._chunked(timeline, tmp_path / "out.mp4", tmp_path, True, "h264")["rendered"] == SHOTS
    assert len(seen) == SHOTS + 1 and not seen[0].parent.exists()
    assert list(outside.rglob("*")) == [outside / "cache"]


def test_reopen_does_not_create_index_during_connect_swap(tmp_path, monkeypatch):
    cache = Cache(tmp_path / "a?#% project")
    connect = sqlite3.connect
    try:
        worker = cache.reopen()
        worker.db.close()

        def swap(*args, **kwargs):
            cache.root.rename(tmp_path / "old")
            cache.root.mkdir()
            return connect(*args, **kwargs)

        monkeypatch.setattr(sqlite3, "connect", swap)
        with pytest.raises(renderer.RedirectedCache):
            cache.reopen()
        assert not list(cache.root.iterdir())
    finally:
        cache.db.close()


def test_cross_device_publication_leaves_only_private_inputs(tmp_path, timeline, monkeypatch):
    cache = Cache(tmp_path)
    replace = os.replace
    attempts = []

    def cross_device(src, dst, **kwargs):
        if kwargs.get("dst_dir_fd") is not None:
            attempts.append(src)
            raise OSError(errno.EXDEV, "cross-device link")
        return replace(src, dst, **kwargs)

    monkeypatch.setattr(os, "replace", cross_device)
    try:
        assert _render(tmp_path, timeline, cache, "libx264") == _expected(timeline)
        assert len(attempts) == SHOTS and not any(path.exists() for path in attempts)
        assert cache.status()["count"] == 0
    finally:
        cache.db.close()


@pytest.mark.parametrize("when", ["before", "during"])
def test_gpu_workers_refuse_a_replaced_index_inside_original_folder(tmp_path, timeline, monkeypatch, when):
    cache = Cache(tmp_path)
    other = Cache(tmp_path / "other")
    other.db.close()
    foreign = other.root / "index.sqlite"
    index = cache.root / "index.sqlite"
    replacement = tmp_path / "replacement"
    replacement.hardlink_to(foreign)
    connect = sqlite3.connect
    lock = threading.Lock()

    def swap(*args, **kwargs):
        with lock:
            if replacement.exists():
                replacement.replace(index)
        return connect(*args, **kwargs)

    if when == "before":
        replacement.replace(index)
    else:
        monkeypatch.setattr(sqlite3, "connect", swap)
    try:
        with pytest.raises(renderer.RedirectedCache):
            _render(tmp_path, timeline, cache, "h264_nvenc")
        assert not replacement.exists()
        with closing(connect(foreign)) as db:
            assert db.execute("SELECT count(*) FROM artifacts").fetchone() == (0,)
    finally:
        cache.db.close()
