"""Reusing a completed mux must give the same bytes as a fresh export."""

import io
import os
import signal
import socket
import sqlite3

import pytest

from vedit import media
from vedit.v2 import render as renderer
from vedit.v2.core.schema import Canvas, CutItem, ProjectDoc, SourceTrack
from vedit.v2.core.timeline import compile_timeline


@pytest.fixture
def video_export(tmp_path, monkeypatch):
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

    def export(order, *, project_dir=None):
        doc = ProjectDoc(
            canvas=Canvas(160, 90),
            sources={"c0": SourceTrack("c0", "screen", str(source), width=160, height=90, duration_s=2)},
            cuts=tuple(CutItem(f"k{i}", "c0", f"f{i * 15}", f"f{i * 15 + 10}") for i in order),
        )
        return renderer.render(compile_timeline(doc, {}), tmp_path / "out.mp4", backend="ffmpeg", project_dir=project_dir).read_bytes()

    return export, calls


@pytest.mark.parametrize("replacement", ["symlink", "fifo", "directory"])
def test_repeat_export_rebuilds_redirected_soundtrack(video_export, tmp_path, monkeypatch, replacement):
    export, _ = video_export
    good = export([1, 2])
    [track] = (tmp_path / ".ve/cache/audio").glob("*.m4a")
    original = tmp_path / "original.m4a"
    reusable = renderer.Cache.reusable

    def redirect(cache, key, path):
        found = reusable(cache, key, path)
        if path == track and found:
            path.rename(original)
            if replacement == "fifo":
                os.mkfifo(path)
            elif replacement == "directory":
                path.mkdir()
            else:
                path.symlink_to(original)
        return found

    link = os.link

    def follow_by_default(src, dst, **kwargs):
        # Some systems follow the source symlink unless explicitly told otherwise.
        if src in (track, track.name) and kwargs.get("follow_symlinks", True):
            src = track.resolve()
        return link(src, dst, **kwargs)

    monkeypatch.setattr(os, "link", follow_by_default)
    monkeypatch.setattr(renderer.Cache, "reusable", redirect)
    previous = signal.signal(signal.SIGALRM, lambda *_: pytest.fail("Blocked reading the cached soundtrack"))
    try:
        signal.alarm(30)
        assert export([1, 2]) == good
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
    if replacement == "directory":
        assert track.is_dir()
    else:
        assert track.is_file() and not track.is_symlink()
        assert track.read_bytes() == original.read_bytes()


@pytest.fixture
def aac_mixes(monkeypatch):
    run = media.run
    mixes = []

    def counted(args, **kwargs):
        if "aac" in args:
            mixes.append(args)
        return run(args, **kwargs)

    monkeypatch.setattr(media, "run", counted)
    return mixes


def test_repeat_export_reuses_audio_through_project_symlink(video_export, tmp_path, aac_mixes):
    export, calls = video_export
    project = tmp_path / "project"
    project.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(project, target_is_directory=True)
    good = export([1, 2], project_dir=alias)
    assert export([1, 2], project_dir=alias) == good
    assert len(aac_mixes) == len(calls) == 1


def test_custom_cache_does_not_replace_project_audio(video_export, tmp_path, monkeypatch):
    export, _ = video_export
    good = export([1, 2])
    [track] = (tmp_path / ".ve/cache/audio").glob("*.m4a")
    track.write_bytes(b"other cache")
    cache = renderer.Cache
    monkeypatch.setattr(renderer, "Cache", lambda root: cache(root, global_dir=tmp_path / "custom"))
    assert export([1, 2]) == good
    assert track.read_bytes() == b"other cache"


@pytest.mark.parametrize("redirect", [".ve", ".ve/cache", ".ve/cache/audio"])
@pytest.mark.parametrize("intact", [True, False])
def test_repeat_export_leaves_redirected_audio_directory_alone(video_export, tmp_path, aac_mixes, redirect, intact):
    export, _ = video_export
    good = export([1, 2])
    aac_mixes.clear()  # Count only the export after the redirect.
    directory = tmp_path / redirect
    moved = directory.rename(tmp_path / "other")
    directory.symlink_to(moved, target_is_directory=True)
    audio = moved / (tmp_path / ".ve/cache/audio").relative_to(directory)
    [track] = audio.glob("*.m4a")
    if not intact:
        track.write_bytes(b"other project")
    before = track.read_bytes()
    assert export([1, 2]) == good
    assert track.read_bytes() == before
    assert len(aac_mixes) == 1


@pytest.mark.parametrize("redirect", [".ve", ".ve/cache"])
def test_repeat_export_does_not_create_audio_through_a_redirect(video_export, tmp_path, redirect):
    export, _ = video_export
    good = export([1, 2])
    audio = tmp_path / ".ve/cache/audio"
    audio.rename(tmp_path / "saved")
    directory = tmp_path / redirect
    moved = directory.rename(tmp_path / "other")
    directory.symlink_to(moved, target_is_directory=True)
    assert export([1, 2]) == good
    assert not audio.exists()


@pytest.mark.parametrize("failure", ["link", "register"])
def test_soundtrack_cache_failure_still_delivers_fresh_audio(video_export, tmp_path, monkeypatch, failure):
    export, _ = video_export
    good = export([1, 2])
    [track] = (tmp_path / ".ve/cache/audio").glob("*.m4a")
    link = os.link
    register = renderer.Cache.register
    span = renderer._span
    mixes = []

    def protected_link(src, dst, **kwargs):
        if src in (track, track.name) and failure == "link":
            raise PermissionError("protected hardlink")
        return link(src, dst, **kwargs)

    def unavailable(cache, key, kind, path, *args, **kwargs):
        if path == track and failure == "register":
            raise sqlite3.OperationalError("database busy")
        return register(cache, key, kind, path, *args, **kwargs)

    def mix(t, out, *args, **kwargs):
        if out.suffix == ".wav":
            assert not (out.parent / "cached.m4a").exists()
            mixes.append(out)
        return span(t, out, *args, **kwargs)

    monkeypatch.setattr(os, "link", protected_link)
    monkeypatch.setattr(renderer.Cache, "register", unavailable)
    monkeypatch.setattr(renderer, "_span", mix)
    assert export([1, 2]) == good
    assert len(mixes) == 1


def test_repeat_delivery(video_export, tmp_path, monkeypatch):
    export, calls = video_export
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
        return renderer._delivery_key(timeline, audio, b"build", *renderer._delivery_inputs(listing, audio))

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
    (tmp_path / "list.txt").write_text("file a.mp4\nduration 0.500000\n")
    (tmp_path / "a.mp4").write_bytes(b"one")
    (tmp_path / "audio.m4a").write_bytes(b"audio")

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

    def fail(*args, **kwargs):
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

    def replace_and_fail(key, kind, path, **kwargs):
        replacement = path.with_suffix(".new")
        replacement.write_bytes(b"other writer")
        replacement.replace(path)
        raise sqlite3.OperationalError("registration failed")

    monkeypatch.setattr(cache, "register", replace_and_fail)
    export()
    assert out.read_bytes() == b"finished"
    assert (cache.root / "delivery/test.mp4").read_bytes() == b"other writer"


@pytest.mark.parametrize("large", [False, True])
@pytest.mark.parametrize("restore", [False, True])
def test_rewrite_during_mux_cannot_poison_current_or_later_exports(tmp_path, monkeypatch, large, restore):
    if large:
        monkeypatch.setattr(renderer, "DELIVERY_LIMIT", 1)
    timeline = compile_timeline(ProjectDoc(canvas=Canvas(160, 90)), {})
    listing, chunk, audio, out = (tmp_path / name for name in ("list.txt", "a.mp4", "audio.m4a", "out.mp4"))
    listing.write_text("file a.mp4\nduration 0.500000\n")
    chunk.write_bytes(b"one")
    audio.write_bytes(b"audio")
    shared = tmp_path / "shared.mp4"
    shared.hardlink_to(chunk)

    original = chunk.stat()
    out.write_bytes(b"previous")
    changed = False

    def mux(args, **kwargs):
        nonlocal changed
        # The supplied listing tells FFmpeg which clip to read. Try to hide even the mtime change.
        clip = args[args.index("-i") + 1].parent / "a.mp4"
        if not changed:
            shared.write_bytes(b"two")
        args[-1].write_bytes(clip.read_bytes())
        if not changed:
            if restore:
                shared.write_bytes(b"one")
            os.utime(shared, ns=(original.st_atime_ns, original.st_mtime_ns))
            changed = True

    monkeypatch.setattr(media, "run", mux)
    cache = renderer.Cache(tmp_path)
    try:
        if restore:
            renderer._mux(timeline, out, listing, audio, cache, b"build")
            assert out.read_bytes() == b"one"
        else:
            with pytest.raises(renderer.Refused, match="changed"):
                renderer._mux(timeline, out, listing, audio, cache, b"build")
            assert out.read_bytes() == b"previous"
            shared.write_bytes(b"one")
        renderer._mux(timeline, out, listing, audio, cache, b"build")
        assert out.read_bytes() == b"one"
    finally:
        cache.db.close()


@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("change", ["rewrite", "gc", "link"])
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
        digest = renderer._delivery_digest

        def change_after_read(path):
            result = digest(path)
            if path == chunk and shared.exists() and not (tmp_path / "extra.mp4").exists():
                if change == "link":
                    (tmp_path / "extra.mp4").hardlink_to(shared)
                elif change == "gc":
                    evict_link(shared, chunk)
                else:
                    shared.write_bytes(b"two")
            return result

        monkeypatch.setattr(renderer, "_delivery_digest", change_after_read)
        if change in ("gc", "link"):
            export()
            assert out.read_bytes() == b"one"
        else:
            with pytest.raises(renderer.Refused, match="changed"):
                export()
            assert out.read_bytes() == b"previous"
    finally:
        cache.db.close()


def evict_link(link, remaining):
    link.unlink()
    # Coarse clocks may still report the original ctime. Force the same retry without changing bytes.
    stamp = remaining.stat()
    os.utime(remaining, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 2_000_000_000))


@pytest.mark.parametrize("links", [True, False])
def test_retry_fits_one_private_copy_per_repeated_shot(tmp_path, monkeypatch, links):
    timeline = compile_timeline(ProjectDoc(canvas=Canvas(160, 90)), {})
    listing, audio, out = (tmp_path / name for name in ("list.txt", "audio.m4a", "out.mp4"))
    audio.write_bytes(b"audio")
    first = tmp_path / "first.mp4"
    first.write_bytes(b"one")
    (tmp_path / "again.mp4").hardlink_to(first)
    (tmp_path / "other.mp4").write_bytes(b"two")
    listing.write_text("".join(f"file {name}.mp4\nduration 0.500000\n" for name in ("first", "other", "again")))
    shared = tmp_path / "shared.mp4"
    shared.hardlink_to(first)
    copy = renderer._copy_delivery_input
    copied = []

    def limited_copy(src, dst):
        if src.suffix == ".mp4":
            if links and len(copied) == 2:
                raise OSError(28, "No space left on device")
            copied.append(src)
        return copy(src, dst)

    def join(tmp, manifest, sound, timescale):
        if manifest == listing:
            evict_link(shared, first)
        else:
            assert not (manifest.parent / "first.mp4").samefile(first)
            first.write_bytes(b"bad")
        clips = [manifest.parent / line[5:] for line in manifest.read_text().splitlines() if line.startswith("file ")]
        tmp.write_bytes(b"".join(clip.read_bytes() for clip in clips))

    def unsupported(*args):
        raise OSError("Hardlinks unavailable")

    if not links:
        monkeypatch.setattr(os, "link", unsupported)
    monkeypatch.setattr(media, "sha256", lambda _: pytest.fail("Reopened a private retry copy"))
    monkeypatch.setattr(renderer, "_copy_delivery_input", limited_copy)
    monkeypatch.setattr(renderer, "_join", join)
    cache = renderer.Cache(tmp_path)
    try:
        renderer._mux(timeline, out, listing, audio, cache, b"build")
        assert out.read_bytes() == b"onetwoone"
        assert len(copied) == (2 if links else 3)
    finally:
        cache.db.close()


@pytest.mark.parametrize("repeat", [False, True])
@pytest.mark.parametrize("replacement", [b"one", b"bad", "fifo", "symlink", "dangling", "directory", "socket", "missing"])
def test_retry_rechecks_input_replaced_after_first_copy(tmp_path, monkeypatch, replacement, repeat):
    timeline = compile_timeline(ProjectDoc(canvas=Canvas(160, 90)), {})
    listing, audio, out = (tmp_path / name for name in ("list.txt", "audio.m4a", "out.mp4"))
    first, again = tmp_path / "first.mp4", tmp_path / "again.mp4"
    first.write_bytes(b"one")
    if repeat:
        again.hardlink_to(first)
    else:
        again.write_bytes(b"one")
    listing.write_text("file first.mp4\nduration 0.500000\nfile again.mp4\nduration 0.500000\n")
    audio.write_bytes(b"audio")
    shared = tmp_path / "shared.m4a"
    shared.hardlink_to(audio)
    out.write_bytes(b"previous")
    copy = renderer._copy_delivery_input

    def replace_repeat(src, dst):
        digest = copy(src, dst)
        if src == first:
            revised = tmp_path / "revised.mp4"
            if replacement == "fifo":
                os.mkfifo(revised)
            elif replacement == "symlink":
                revised.symlink_to(first)
            elif replacement == "dangling":
                revised.symlink_to(tmp_path / "missing")
            elif replacement == "missing":
                again.unlink()
                return digest
            elif replacement == "directory":
                again.unlink()
                again.mkdir()
                return digest
            elif replacement == "socket":
                with socket.socket(socket.AF_UNIX) as sock:
                    monkeypatch.chdir(tmp_path)
                    sock.bind(revised.name)
            else:
                revised.write_bytes(replacement)
            revised.replace(again)
        return digest

    def join(tmp, manifest, sound, timescale):
        if manifest == listing:
            evict_link(shared, audio)
        tmp.write_bytes((manifest.parent / first.name).read_bytes() + (manifest.parent / again.name).read_bytes())

    monkeypatch.setattr(renderer, "_copy_delivery_input", replace_repeat)
    monkeypatch.setattr(renderer, "_join", join)
    cache = renderer.Cache(tmp_path)

    def timeout(*_):
        pytest.fail("Retry blocked opening a replacement pipe")

    if replacement == "fifo":
        previous = signal.signal(signal.SIGALRM, timeout)
    try:
        if replacement == "fifo":
            signal.alarm(2)
        if replacement != b"one":
            with pytest.raises(renderer.Refused, match="changed"):
                renderer._mux(timeline, out, listing, audio, cache, b"build")
            assert out.read_bytes() == b"previous"
        else:
            renderer._mux(timeline, out, listing, audio, cache, b"build")
            assert out.read_bytes() == b"oneone"
        assert not again.exists() or again.is_symlink() or not again.samefile(first)
    finally:
        if replacement == "fifo":
            signal.alarm(0)
            signal.signal(signal.SIGALRM, previous)
        cache.db.close()


def test_delivery_wont_hash_a_redirected_clip(tmp_path):
    listing = tmp_path / "list.txt"
    listing.write_text("file clip.mp4\nduration 0.500000\n")
    audio = tmp_path / "audio.m4a"
    audio.write_bytes(b"audio")
    (tmp_path / "clip.mp4").symlink_to(audio)
    with pytest.raises(renderer.Refused, match="changed"):
        renderer._delivery_inputs(listing, audio)


def test_delivery_rejects_symlink_even_when_target_stamp_matches(tmp_path):
    target = tmp_path / "first.mp4"
    target.write_bytes(b"one")
    alias = tmp_path / "again.mp4"
    alias.symlink_to(target)
    # Simulate the original hardlink stamp matching the target on a coarse clock.
    identity = renderer.play_cache.file_stamp(target), media.sha256(target)
    with pytest.raises(renderer.Refused, match="changed"):
        renderer._delivery_stable({alias: identity})


def test_delivery_stamp_describes_the_file_actually_hashed(tmp_path, monkeypatch):
    listing = tmp_path / "list.txt"
    listing.write_text("file clip.mp4\nduration 0.500000\n")
    audio = tmp_path / "audio.m4a"
    audio.write_bytes(b"audio")
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"one")
    revised = tmp_path / "new.mp4"
    revised.write_bytes(b"two")
    digest = renderer._delivery_digest

    def replace_before_open(path):
        if path == clip:
            revised.replace(clip)
        return digest(path)

    monkeypatch.setattr(renderer, "_delivery_digest", replace_before_open)
    _, _, inputs = renderer._delivery_inputs(listing, audio)
    assert inputs[clip] == (renderer.play_cache.file_stamp(clip), media.sha256(clip))


@pytest.mark.parametrize("short", [True, False])
def test_retry_copy_aborts_on_failed_write(tmp_path, monkeypatch, short):
    src = tmp_path / "source.mp4"
    src.write_bytes(b"clip")

    class FailedWrite(io.BytesIO):
        def write(self, data):
            if short:
                return len(data) - 1
            raise OSError("disk full")

    monkeypatch.setattr(type(src), "open", lambda *args: FailedWrite())
    with pytest.raises(OSError):
        renderer._copy_delivery_input(src, tmp_path / "copy.mp4")


def test_cache_hit_rejects_redirected_delivery_directory(delivery):
    cache, export, out, calls = delivery
    export()
    folder = cache.root / "delivery"
    moved = out.parent / "moved"
    folder.rename(moved)
    folder.symlink_to(moved, target_is_directory=True)
    export()
    assert len(calls) == 2
    assert out.read_bytes() == b"finished"
    assert (moved / "test.mp4").read_bytes() == b"finished"


def test_redirected_cached_mp4_is_rebuilt(delivery):
    cache, export, out, calls = delivery
    export()
    entry = cache.root / "delivery/test.mp4"
    entry.unlink()
    entry.symlink_to(out)  # Identical size and digest still don't make this a private cache file.
    export()
    assert len(calls) == 2
    assert out.read_bytes() == b"finished"
    assert not entry.is_symlink()


def test_cache_write_never_overwrites_a_redirected_staging_file(delivery):
    _, export, out, _ = delivery
    other = out.parent / "other.mp4"
    other.write_bytes(b"keep")
    (out.parent / "delivery.mp4").symlink_to(other)
    export()
    assert other.read_bytes() == b"keep"
    assert out.read_bytes() == b"finished"


def test_cached_mp4_replaced_with_pipe_at_open_falls_back(delivery, monkeypatch):
    cache, export, out, calls = delivery
    export()
    entry = cache.root / "delivery/test.mp4"
    builtin_open = open
    os_open = os.open
    swapped = False

    def swap(path):
        nonlocal swapped
        if not swapped and path == entry:
            entry.unlink()
            os.mkfifo(entry)
            swapped = True

    def open_file(path, *args, **kwargs):
        swap(path)
        return builtin_open(path, *args, **kwargs)

    def open_fd(path, *args, **kwargs):
        swap(entry if path == entry.name and kwargs.get("dir_fd") is not None else path)
        return os_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", open_file)
    monkeypatch.setattr(os, "open", open_fd)
    previous = signal.signal(signal.SIGALRM, lambda *_: pytest.fail("Blocked opening a replaced cache file"))
    try:
        signal.alarm(2)
        export()
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
    assert swapped and len(calls) == 2
    assert out.read_bytes() == b"finished"


def test_cache_hit_checks_written_bytes_before_publication(delivery, monkeypatch):
    _, export, out, calls = delivery
    export()

    def corrupt(source, target, length):
        data = source.read()
        target.write(bytes(len(data)))

    monkeypatch.setattr(renderer.shutil, "copyfileobj", corrupt)
    export()
    assert len(calls) == 2
    assert out.read_bytes() == b"finished"


def test_cache_hit_never_publishes_a_swapped_copy(delivery, monkeypatch):
    _, export, out, _ = delivery
    export()
    out.write_bytes(b"previous")
    copy = renderer.shutil.copyfileobj

    def swap(source, target, length):
        copy(source, target, length)
        replacement = out.parent / "replacement.mp4"
        replacement.write_bytes(b"unverified")
        replacement.replace(target.name)

    monkeypatch.setattr(renderer.shutil, "copyfileobj", swap)
    with pytest.raises(renderer.Refused, match="changed"):
        export()
    assert out.read_bytes() == b"previous"


def test_output_name_collision_preserves_unowned_file(delivery, monkeypatch):
    _, export, out, _ = delivery
    export()
    monkeypatch.setattr(renderer, "uuid4", lambda: "collision")
    unrelated = out.parent / "collision.mp4"
    unrelated.write_bytes(b"keep")
    export()
    assert unrelated.read_bytes() == b"keep"
    assert out.read_bytes() == b"finished"


def test_failed_cache_publication_cleans_staging_and_can_retry(delivery, monkeypatch):
    _, export, out, calls = delivery

    def fail(*args):
        raise OSError("directory busy")

    with monkeypatch.context() as patch:
        patch.setattr(renderer, "_publish_delivery", fail)
        export()
    assert out.read_bytes() == b"finished"
    assert not list(out.parent.glob("delivery*.mp4"))
    export()
    export()
    assert len(calls) == 2


def test_cache_staging_collision_preserves_unowned_file(delivery, monkeypatch):
    _, export, out, _ = delivery
    monkeypatch.setattr(renderer, "uuid4", lambda: "collision")
    unrelated = out.parent / "delivery-collision.mp4"
    unrelated.write_bytes(b"keep")
    export()
    assert unrelated.read_bytes() == b"keep"
    assert out.read_bytes() == b"finished"


@pytest.mark.parametrize("redirect", [".ve", ".ve/cache"])
@pytest.mark.parametrize("intact", [True, False])
def test_repeat_export_does_not_follow_redirected_delivery_ancestors(video_export, tmp_path, redirect, intact):
    export, calls = video_export
    good = export([1, 2])
    directory = tmp_path / redirect
    moved = directory.rename(tmp_path / "other")
    directory.symlink_to(moved, target_is_directory=True)
    [entry] = (tmp_path / ".ve/cache/delivery").glob("*.mp4")
    if not intact:
        entry.write_bytes(b"other project")
    before = entry.read_bytes()
    assert export([1, 2]) == good
    assert entry.read_bytes() == before
    assert len(calls) == 2


def test_delivery_does_not_publish_into_a_replaced_cache_root(delivery):
    cache, export, out, _ = delivery
    cache.root.rename(out.parent / "original")
    folder = cache.root / "delivery"
    folder.mkdir(parents=True)
    unrelated = folder / "test.mp4"
    unrelated.write_bytes(b"other project")
    export()
    assert out.read_bytes() == b"finished"
    assert unrelated.read_bytes() == b"other project"


def test_cache_publication_rejects_redirected_directory(delivery):
    cache, export, out, _ = delivery
    other = out.parent / "other"
    other.mkdir()
    unrelated = other / "test.mp4"
    unrelated.write_bytes(b"keep")
    (cache.root / "delivery").symlink_to(other, target_is_directory=True)
    export()
    assert out.read_bytes() == b"finished"
    assert unrelated.read_bytes() == b"keep"
    assert cache.status()["count"] == 0


@pytest.mark.parametrize("fail", [False, True])
def test_renamed_cache_stage_is_no_longer_owned(delivery, monkeypatch, fail):
    cache, export, out, _ = delivery
    monkeypatch.setattr(renderer, "uuid4", lambda: "stage")
    stage = out.parent / "delivery-stage.mp4"
    register = cache.register

    def reuse_name(key, kind, path, **kwargs):
        assert not stage.exists()
        stage.write_bytes(b"other writer")
        if fail:
            raise sqlite3.OperationalError("disk full")
        register(key, kind, path, **kwargs)

    monkeypatch.setattr(cache, "register", reuse_name)
    export()
    assert out.read_bytes() == b"finished"
    assert stage.read_bytes() == b"other writer"
    assert (cache.root / "delivery/test.mp4").exists() == (not fail)


def test_cache_rollback_stays_in_open_directory(delivery, monkeypatch):
    cache, export, out, _ = delivery
    moved = cache.root / "moved"
    other = out.parent / "other"
    other.mkdir()

    def redirect_and_fail(key, kind, path, **kwargs):
        path.parent.rename(moved)
        (other / path.name).hardlink_to(moved / path.name)
        path.parent.symlink_to(other, target_is_directory=True)
        raise sqlite3.OperationalError("disk full")

    monkeypatch.setattr(cache, "register", redirect_and_fail)
    export()
    assert out.read_bytes() == b"finished"
    assert (other / "test.mp4").read_bytes() == b"finished"
    assert not (moved / "test.mp4").exists()


def test_cache_wrapper_failure_releases_staging_file(delivery, monkeypatch):
    cache, export, out, _ = delivery
    opened = []
    fdopen = os.fdopen

    def fail(fd, mode, **kwargs):
        if mode == "wb":
            opened.append(fd)
            raise OSError("wrapper failed")
        return fdopen(fd, mode, **kwargs)

    monkeypatch.setattr(os, "fdopen", fail)
    monkeypatch.setattr(renderer, "open", fail, raising=False)
    export()
    [fd] = opened
    with pytest.raises(OSError):
        os.fstat(fd)
    assert not list(out.parent.glob("delivery-*.mp4"))
    assert cache.status()["count"] == 0
    assert out.read_bytes() == b"finished"


def test_soundtrack_eviction_skips_symlink_loop(tmp_path):
    cache = renderer.Cache(tmp_path)
    try:
        loop = cache.soundtrack("old")
        loop.parent.mkdir()
        loop.write_bytes(b"old")
        cache.register("old", "audio:old", loop)
        loop.unlink()
        loop.symlink_to(loop.name)
        other = cache.soundtrack("other")
        other.write_bytes(b"other")
        cache.register("other", "audio:other", other)
        cache.keep_recent("audio:", 0)
        assert loop.is_symlink() and not other.exists()
        assert cache.status()["count"] == 1
    finally:
        cache.db.close()


def test_cache_gc_continues_past_a_soundtrack_loop(tmp_path):
    cache = renderer.Cache(tmp_path)
    try:
        tracks = [cache.soundtrack(key) for key in ("first", "loop", "last")]
        tracks[0].parent.mkdir()
        for track in tracks:
            track.write_bytes(b"abc")
            cache.register(track.stem, "audio:test", track)
        first, loop, last = tracks
        loop.unlink()
        loop.symlink_to(loop.name)

        assert cache.evict_lru(0) == ["first", "last"]
        assert not first.exists() and not last.exists()
        assert loop.is_symlink()
        assert cache.status() == {"count": 1, "size_bytes": 3}
        assert cache.verify() == ["loop"]
    finally:
        cache.db.close()


@pytest.mark.parametrize("redirect", [".ve", ".ve/cache"])
@pytest.mark.parametrize("explicit", [False, True])
def test_preexisting_redirect_cannot_evict_another_project(tmp_path, redirect, explicit):
    project, other = tmp_path / "project", tmp_path / "other"
    original = renderer.Cache(other)
    track = original.soundtrack("old")
    track.parent.mkdir()
    track.write_bytes(b"keep")
    original.register("old", "audio:old", track)
    original.db.close()
    link = project / redirect
    link.parent.mkdir(parents=True)
    link.symlink_to(other / redirect, target_is_directory=True)
    with pytest.raises(renderer.Refused, match="cache"):
        cache = renderer.Cache(project, global_dir=project / ".ve/cache" if explicit else None)
        try:
            cache.evict_lru(0)
        finally:
            cache.db.close()
    assert track.read_bytes() == b"keep"


def test_registration_rollback_after_root_swap_preserves_replacement(delivery, monkeypatch):
    cache, export, out, _ = delivery
    moved = out.parent / "moved"

    def swap(key, kind, path, **kwargs):
        cache.root.rename(moved)
        path.parent.mkdir(parents=True)
        path.hardlink_to(moved / "delivery" / path.name)
        raise sqlite3.OperationalError("moved")

    monkeypatch.setattr(cache, "register", swap)
    export()
    assert out.read_bytes() == (cache.root / "delivery/test.mp4").read_bytes() == b"finished"
    assert not (moved / "delivery/test.mp4").exists()


def test_soundtrack_does_not_replace_a_file_in_a_swapped_root(tmp_path, monkeypatch):
    cache = renderer.Cache(tmp_path)
    timeline = compile_timeline(ProjectDoc(canvas=Canvas(160, 90)), {})
    work = tmp_path / "work"
    work.mkdir()
    track = cache.soundtrack("test")
    monkeypatch.setattr(renderer, "_audio_key", lambda *args: "test")
    monkeypatch.setattr(renderer, "_span", lambda *args, **kwargs: None)

    def encode(args, **kwargs):
        args[-1].write_bytes(b"fresh")
        cache.root.rename(tmp_path / "moved")
        track.parent.mkdir(parents=True)
        track.write_bytes(b"keep")

    monkeypatch.setattr(media, "run", encode)
    try:
        assert renderer._soundtrack(timeline, 0, 1, False, tmp_path, cache, work, b"build").read_bytes() == b"fresh"
        assert track.read_bytes() == b"keep"
    finally:
        cache.db.close()


@pytest.mark.parametrize("foreign", [False, True])
def test_explicit_project_cache_cannot_redirect_audio(video_export, tmp_path, monkeypatch, foreign):
    export, _ = video_export
    good = export([1, 2])
    directory = tmp_path / ".ve/cache"
    moved = directory.rename(tmp_path / "other")
    directory.symlink_to(moved, target_is_directory=True)
    [track] = (moved / "audio").glob("*.m4a")
    track.write_bytes(b"keep")
    cache = renderer.Cache
    monkeypatch.setattr(renderer, "Cache", lambda root: cache(tmp_path / "elsewhere" if foreign else root, global_dir=root / ".ve/cache"))
    assert export([1, 2]) == good
    assert track.read_bytes() == b"keep"


def test_redirected_cache_index_never_initializes_another_database(tmp_path):
    folder = tmp_path / ".ve/cache"
    folder.mkdir(parents=True)
    other = tmp_path / "other.sqlite"
    other.touch()
    (folder / "index.sqlite").symlink_to(other)
    try:
        cache = renderer.Cache(tmp_path)
    except renderer.RedirectedCache:
        pass
    else:
        cache.db.close()
        assert other.read_bytes() == b""
        pytest.fail("Accepted a redirected cache database")
    assert other.read_bytes() == b""


@pytest.mark.parametrize("suffix", ["", "-wal", "-shm", "-journal"])
@pytest.mark.parametrize("kind", ["link", "fifo", "directory"])
def test_cache_refuses_nonregular_index_files_before_connect(tmp_path, monkeypatch, suffix, kind):
    folder = tmp_path / ".ve/cache"
    folder.mkdir(parents=True)
    entry = folder / f"index.sqlite{suffix}"
    if kind == "link":
        entry.symlink_to(tmp_path / "missing")
    elif kind == "fifo":
        os.mkfifo(entry)
    else:
        entry.mkdir()
    monkeypatch.setattr(sqlite3, "connect", lambda *args, **kwargs: pytest.fail("Opened an unsafe database"))
    with pytest.raises(renderer.RedirectedCache):
        renderer.Cache(tmp_path)


def test_swapped_root_during_connect_cannot_receive_schema(tmp_path, monkeypatch):
    folder = tmp_path / ".ve/cache"
    connect = sqlite3.connect

    def swap(path, **kwargs):
        folder.rename(tmp_path / "moved")
        folder.mkdir()
        return connect(path, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", swap)
    with pytest.raises(renderer.RedirectedCache):
        renderer.Cache(tmp_path)
    assert (folder / "index.sqlite").stat().st_size == 0


def test_retargeted_project_alias_cannot_hide_a_swap_at_sqlite_path(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(project, target_is_directory=True)
    connect = sqlite3.connect

    def swap(path, **kwargs):
        moved = project.rename(tmp_path / "moved")
        alias.unlink()
        alias.symlink_to(moved, target_is_directory=True)
        (project / ".ve/cache").mkdir(parents=True)
        return connect(path, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", swap)
    with pytest.raises(renderer.RedirectedCache):
        renderer.Cache(alias)
    assert (project / ".ve/cache/index.sqlite").stat().st_size == 0


@pytest.mark.parametrize("stage", ["delivery", "audio", "reused_audio"])
def test_export_does_not_register_another_writers_file(video_export, tmp_path, monkeypatch, stage):
    export, _ = video_export
    if stage == "reused_audio":
        export([1, 2])
    register = renderer.Cache.register
    replaced = []

    def swap(cache, key, kind, path, *args, **kwargs):
        if not replaced and kind.startswith(stage.removeprefix("reused_") + ":"):
            # Eviction can drop a previous registration while this render still has its private link.
            cache.evict_lru(0)
            other = path.with_suffix(".new")
            other.write_bytes(b"other writer")
            other.replace(path)
            replaced.append(path)
        register(cache, key, kind, path, *args, **kwargs)

    monkeypatch.setattr(renderer.Cache, "register", swap)
    assert export([1, 2])
    [path] = replaced
    cache = renderer.Cache(tmp_path)
    try:
        cache.evict_lru(0)
        assert path.read_bytes() == b"other writer"
    finally:
        cache.db.close()
