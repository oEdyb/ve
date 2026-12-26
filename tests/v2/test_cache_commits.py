import os
import sqlite3
from threading import Barrier, Lock

import pytest

from vedit.v2 import render as renderer
from vedit.v2.cache import Cache
from vedit.v2.core.schema import Canvas, CutItem, ProjectDoc, SourceTrack
from vedit.v2.core.timeline import compile_timeline

SHOTS = 6


@pytest.fixture
def timeline(tmp_path):
    path = tmp_path / "source.mp4"
    path.write_bytes(b"source")
    return compile_timeline(
        ProjectDoc(
            canvas=Canvas(160, 90),
            sources={"c0": SourceTrack("c0", "screen", str(path), width=160, height=90, duration_s=9)},
            cuts=tuple(CutItem(f"k{i}", "c0", f"f{i * 30}", f"f{i * 30 + 20}") for i in range(SHOTS)),
        ),
        {},
    )


@pytest.fixture
def chunks(tmp_path, timeline, monkeypatch):
    """Run the chunk pass with a stub encoder. Returns (rendered count, commits, the bytes this render would mux)."""
    spans = []

    def span(t, out, start, stop, *args, **kwargs):
        spans.append(start)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"chunk %d" % start)

    monkeypatch.setattr(renderer, "_span", span)

    def run(inputs=None, encoder="libx264"):
        cache = Cache(tmp_path)
        commits = []
        cache.db.set_trace_callback(lambda sql: commits.append(sql) if sql == "COMMIT" else None)
        folder = tmp_path / f"work{len(list(tmp_path.glob('work*')))}"
        folder.mkdir()
        try:
            listing, rendered, _ = renderer._chunks(timeline, timeline.shots, cache, folder, True, "h264", encoder, inputs)
        finally:
            cache.db.close()
        names = [line.split()[1] for line in listing.read_text().splitlines() if line.startswith("file ")]
        return rendered, len(commits), [(folder / name).read_bytes() for name in names]

    run.spans = spans
    return run


def expected(timeline):
    return [b"chunk %d" % s.start_frame for s in timeline.shots]


def used(tmp_path):
    cache = Cache(tmp_path)
    try:
        return dict(cache.db.execute("SELECT path,last_used_at FROM artifacts"))
    finally:
        cache.db.close()


def test_reused_chunks_share_one_commit(tmp_path, timeline, chunks):
    assert chunks() == (SHOTS, SHOTS, expected(timeline))
    before = used(tmp_path)
    assert chunks() == (0, 1, expected(timeline))
    after = used(tmp_path)
    assert before.keys() == after.keys()
    assert min(after.values()) > max(before.values())


def test_commits_never_exceed_one_per_shot(tmp_path, timeline, chunks):
    chunks()
    cache = Cache(tmp_path)
    for shot in timeline.shots[1::2]:
        cache.chunk(renderer._chunk_key(timeline, shot, True, "h264", "libx264")).unlink()
    cache.db.close()
    assert chunks() == (SHOTS // 2, SHOTS, expected(timeline))


def test_interrupted_render_keeps_finished_chunks_and_recent_reuse(tmp_path, timeline, chunks, monkeypatch):
    chunks()
    stale = used(tmp_path)
    cache = Cache(tmp_path)
    paths = [cache.chunk(renderer._chunk_key(timeline, s, True, "h264", "libx264")) for s in timeline.shots]
    for path in paths[2:]:
        path.unlink()
    cache.db.close()
    span = renderer._span

    def killed(t, out, start, *args, **kwargs):
        if start == timeline.shots[4].start_frame:
            # What another process can see at this moment is exactly what a SIGKILL here would leave.
            now = used(tmp_path)
            assert [now[str(p)] > stale[str(p)] for p in paths] == [True, True, True, True, False, False]
            raise KeyboardInterrupt
        span(t, out, start, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(renderer, "_span", killed)
        with pytest.raises(KeyboardInterrupt):
            chunks()
    rendered, _, data = chunks()
    assert (rendered, data) == (2, expected(timeline))


def test_gc_between_lookup_and_use(tmp_path, timeline, chunks, monkeypatch):
    chunks()
    chunks.spans.clear()
    reusable = Cache.reusable
    calls = []

    def raced(self, key, path):
        hit = reusable(self, key, path)
        calls.append(key)
        if len(calls) == 3:
            gc = Cache(tmp_path)
            assert len(gc.evict_lru(0)) == SHOTS
            gc.db.close()
        return hit

    monkeypatch.setattr(Cache, "reusable", raced)
    rendered, _, data = chunks()
    # Shots 1 and 2 were already linked. Shot 3 lost its file after the lookup, and 4 to 6 before it.
    assert data == expected(timeline)
    assert rendered == 4
    assert chunks.spans == [s.start_frame for s in timeline.shots[2:]]
    # Rows must never point at evicted files.
    cache = Cache(tmp_path)
    assert cache.verify() == [] and cache.status()["count"] == 4
    cache.db.close()


@pytest.mark.parametrize("moment", ["before link", "before register", "after register"])
def test_gc_around_publishing_a_new_chunk(tmp_path, timeline, chunks, monkeypatch, moment):
    path = Cache(tmp_path).chunk(renderer._chunk_key(timeline, timeline.shots[0], True, "h264", "libx264"))
    span, register = renderer._span, Cache.register
    raced = []

    def gc():
        # Another process rendered and registered the same chunk, then gc evicted it.
        if not raced:
            raced.append(True)
            other = Cache(tmp_path)
            register(other, path.stem, "chunk", path)
            assert other.evict_lru(0) == [path.stem]
            other.db.close()

    def spanned(*args, **kwargs):
        span(*args, **kwargs)
        if moment == "before link" and not raced:
            raced.append(True)
            args[1].unlink()

    def registered(self, *args, **kwargs):
        if moment == "before register":
            gc()
        register(self, *args, **kwargs)
        if moment == "after register":
            gc()

    monkeypatch.setattr(renderer, "_span", spanned)
    monkeypatch.setattr(Cache, "register", registered)
    rendered, _, data = chunks()
    assert raced and (rendered, data) == (SHOTS, expected(timeline))
    # Before registration the render already owns a link. Only losing the private file before linking requires a retry.
    assert len(chunks.spans) == SHOTS + (moment == "before link")
    assert (str(path) in used(tmp_path)) == (moment == "before link")


def test_chunk_that_keeps_vanishing_stops_the_render(chunks, timeline, monkeypatch):
    span = renderer._span

    def vanishing(t, out, *args, **kwargs):
        span(t, out, *args, **kwargs)
        out.unlink()

    monkeypatch.setattr(renderer, "_span", vanishing)
    with pytest.raises(FileNotFoundError):
        chunks()
    assert chunks.spans == [timeline.shots[0].start_frame] * 3


def test_gc_skips_eviction_order_when_cache_fits(tmp_path):
    cache = Cache(tmp_path)
    for key in "abc":
        path = cache.root / key
        path.write_bytes(b"1")
        cache.register(key, "chunk", path, pinned=key == "a")

    reads = []

    def record(action, table, column, database, source):
        if action == sqlite3.SQLITE_READ and table == "artifacts":
            reads.append(column)
        return sqlite3.SQLITE_OK

    cache.db.set_authorizer(record)
    try:
        assert cache.evict_lru(3) == []
        assert "last_used_at" not in reads
        assert cache.evict_lru(2) == ["b"]
        assert [p for p in "abc" if (cache.root / p).exists()] == ["a", "c"]
    finally:
        cache.db.close()


def test_touch_keeps_pins_and_sets_lru_order(tmp_path):
    cache = Cache(tmp_path)
    for key in "abc":
        (cache.root / key).write_bytes(b"1")
        cache.register(key, "chunk", cache.root / key, key == "c")
    cache.touch(["a", "c", "evicted"])
    cache.touch([])
    assert cache.status()["count"] == 3
    assert cache.evict_lru(2) == ["b"]
    assert cache.evict_lru(0) == ["a"]
    cache.db.close()


def test_touch_makes_the_last_key_the_newest(tmp_path):
    cache = Cache(tmp_path)
    for key in "abc":
        (cache.root / key).write_bytes(b"1")
        cache.register(key, "chunk", cache.root / key)
    cache.touch(["c", "b", "a"])
    assert [cache.evict_lru(size) for size in (2, 1, 0)] == [["c"], ["b"], ["a"]]
    cache.db.close()


def test_frame_grid_is_measured_once_per_file_state(tmp_path):
    path = tmp_path / "source.mp4"
    path.write_bytes(b"a")
    calls = []

    def measure():
        calls.append(path.read_bytes())
        return 15360

    for _ in range(2):
        cache = Cache(tmp_path)
        assert cache.frame_grid(path, "60", measure) == 15360
        cache.db.close()
    assert calls == [b"a"]
    cache = Cache(tmp_path)
    assert cache.frame_grid(path, "30", measure) == 15360
    path.write_bytes(b"bb")
    assert cache.frame_grid(path, "60", measure) == 15360
    assert calls == [b"a", b"a", b"bb"]

    def replaced():
        path.write_bytes(b"ccc")
        return 15360

    # A file that changes while it is measured is not remembered, and the answer is no.
    path.write_bytes(b"dd")
    assert cache.frame_grid(path, "60", replaced) == 0
    assert cache.frame_grid(path, "60", measure) == 15360
    assert calls[-1] == b"ccc"
    cache.db.close()


@pytest.mark.parametrize("vanish", ["before", "during"])
def test_missing_grid_input_keeps_the_shot_whole(tmp_path, vanish):
    path = tmp_path / "source.mp4"
    cache = Cache(tmp_path)
    if vanish == "during":
        path.touch()

    def measure():
        path.unlink()
        return 15360

    try:
        assert cache.frame_grid(path, "30", measure) == 0
    finally:
        cache.db.close()


def test_busy_piece_waits_for_its_own_duration_and_keeps_mux_order(timeline, chunks, monkeypatch):
    from contextlib import contextmanager

    waits = []

    @contextmanager
    def claim(self, key, wait):
        waits.append((key, wait))
        yield len(waits) != 1

    def pieces(t, shot, cache, *, pins):
        if shot.start_frame == 0:
            return [(0, 6), (6, shot.end_frame)]
        return [(shot.start_frame, shot.end_frame)]

    monkeypatch.setattr(renderer, "_pieces", pieces)
    monkeypatch.setattr(Cache, "claim", claim)
    rendered, _, data = chunks()
    assert rendered == SHOTS + 1
    assert chunks.spans[-1] == 0
    assert data == [b"chunk 0", b"chunk 6", *expected(timeline)[1:]]
    assert waits[0][0] != waits[1][0]
    assert waits[-1] == (waits[0][0], renderer.CLAIM_WAIT_S + 2 * 6 / 30)
    assert chunks()[0] == 0


def test_verify_handles_eviction_between_file_checks(tmp_path, monkeypatch):
    cache = Cache(tmp_path)
    chunk = cache.root / "clip.mp4"
    chunk.write_bytes(b"data")
    cache.register("clip", "chunk", chunk)
    stat = type(chunk).stat

    def disappear(path, **kwargs):
        result = stat(path, **kwargs)
        if path == chunk:
            chunk.unlink()
        return result

    monkeypatch.setattr(type(chunk), "stat", disappear)
    try:
        # Either side of the eviction is a consistent observation.
        assert cache.verify() in ([], ["clip"])
        assert cache.verify() == ["clip"]
    finally:
        cache.db.close()


@pytest.mark.parametrize("damage", ["retarget", "replace", "rewrite"])
def test_chunk_rejects_same_length_damage(tmp_path, timeline, chunks, damage):
    chunks()
    cache = Cache(tmp_path)
    try:
        path = cache.chunk(renderer._chunk_key(timeline, timeline.shots[0], True, "h264", "libx264"))
        other = tmp_path / "wrong.mp4"
        stamp = path.stat()
        other.write_bytes(b"x" * stamp.st_size)
        os.utime(other, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        if damage == "retarget":
            path.unlink()
            path.symlink_to(other)
        elif damage == "replace":
            other.replace(path)
        else:
            path.write_bytes(other.read_bytes())
            os.utime(path, (1, 1))
        rendered, _, data = chunks()
        assert rendered == 1 and data == expected(timeline)
        if damage == "retarget":
            assert other.read_bytes().startswith(b"x")
    finally:
        cache.db.close()


def test_legacy_unstamped_rows_rebuild_once_without_failing_verify(tmp_path):
    cache = Cache(tmp_path)
    try:
        chunk = cache.root / "legacy.mp4"
        chunk.write_bytes(b"abcd")
        with cache.db:
            cache.db.execute(
                "INSERT INTO artifacts VALUES(?,?,?,?,?,?)",
                ("legacy", "chunk", str(chunk.absolute()), 4, 1, 0),
            )
        assert cache.verify() == []
        assert not cache.reusable("legacy", chunk)
        chunk.write_bytes(b"short")
        assert cache.verify() == ["legacy"]
    finally:
        cache.db.close()


def test_cold_nvenc_overlaps_two_chunks_and_muxes_in_order(tmp_path, timeline, monkeypatch):
    monkeypatch.setattr(renderer.media, "_cpus", lambda: 2)
    # Different lock stripes so this tests scheduling independently of claim contention.
    monkeypatch.setattr(renderer, "_chunk_key", lambda t, shot, *args, **kwargs: f"{shot.start_frame:02x}")
    gate = Barrier(2, timeout=3)
    lock = Lock()
    active = peak = 0

    def span(t, out, start, *args, **kwargs):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(active, peak)
        if start in (0, 20):
            gate.wait()
        out.write_bytes(b"chunk %d" % start)
        with lock:
            active -= 1

    monkeypatch.setattr(renderer, "_span", span)
    cache = Cache(tmp_path)
    try:
        for misses in (SHOTS, 0):
            folder = tmp_path / str(misses)
            folder.mkdir()
            listing, count, _ = renderer._chunks(timeline, timeline.shots, cache, folder, True, "h264", "h264_nvenc")
            assert count == misses
            names = [line.split()[1] for line in listing.read_text().splitlines() if line.startswith("file ")]
            assert [(folder / name).read_bytes() for name in names] == expected(timeline)
            assert peak == 2
    finally:
        cache.db.close()


def test_parallel_chunks_refuse_changed_input_before_publication(tmp_path, timeline, monkeypatch):
    monkeypatch.setattr(renderer.media, "_cpus", lambda: 2)
    monkeypatch.setattr(renderer, "_chunk_key", lambda t, shot, *args, **kwargs: f"{shot.start_frame:02x}")
    gate = Barrier(2, timeout=3, action=lambda: (tmp_path / "source.mp4").write_bytes(b"replacement"))

    def span(t, out, *args, **kwargs):
        out.write_bytes(b"stale")
        gate.wait()

    monkeypatch.setattr(renderer, "_span", span)
    cache = Cache(tmp_path)
    try:
        with pytest.raises(renderer.Refused, match="input changed"):
            renderer._chunks(timeline, timeline.shots, cache, tmp_path, True, "h264", "h264_nvenc")
        assert not list((cache.root / "chunks").glob("*.mp4"))
        assert not (tmp_path / "list.txt").exists()
    finally:
        cache.db.close()


@pytest.mark.parametrize("supplied", [False, True])
@pytest.mark.parametrize("encoder", ["libx264", "h264_nvenc"])
def test_cold_chunks_discover_inputs_once(timeline, chunks, monkeypatch, supplied, encoder):
    inputs = renderer.input_stamps(timeline) if supplied else None
    scans = []
    discover = renderer.play_cache.asset_refs

    def counted(doc):
        scans.append(doc)
        return discover(doc)

    monkeypatch.setattr(renderer.play_cache, "asset_refs", counted)
    assert chunks(inputs, encoder)[0] == SHOTS
    assert len(scans) == 1


@pytest.mark.parametrize(
    ("encoder", "change"),
    [(encoder, change) for encoder in ("libx264", "h264_nvenc") for change in ("empty", "partial", "stale")] + [("libx264", "link")],
)
def test_chunk_checks_all_inputs_before_each_commit(tmp_path, timeline, chunks, monkeypatch, change, encoder):
    target = tmp_path / "target"
    target.touch()
    link = tmp_path / "other.mp4"
    link.symlink_to(target)
    timeline.doc.sources["other"] = SourceTrack("other", "screen", str(link))
    inputs = renderer.input_stamps(timeline)
    if change == "empty":
        inputs.clear()
    elif change == "partial":
        del inputs[str(link)]
    elif change == "stale":
        target.write_bytes(b"changed")
    else:
        span = renderer._span

        def swap(*args, **kwargs):
            span(*args, **kwargs)
            if len(chunks.spans) == 2:
                replacement = tmp_path / "replacement"
                replacement.symlink_to(target)
                replacement.replace(link)

        monkeypatch.setattr(renderer, "_span", swap)

    with pytest.raises(renderer.Refused, match="An input changed"):
        chunks(inputs, encoder)
    assert len(used(tmp_path)) == (1 if change == "link" else 0)


@pytest.mark.parametrize("cleanup", ["retention", "gc"])
def test_eviction_never_follows_a_folder_swapped_in_after_the_check(tmp_path, monkeypatch, cleanup):
    from pathlib import Path

    project, outside = tmp_path / "project", tmp_path / "outside"
    outside.mkdir()
    unrelated = outside / "old.m4a"
    unrelated.write_bytes(b"keep me")
    cache = Cache(project)
    entry = cache.soundtrack("old")
    entry.parent.mkdir()
    entry.write_bytes(b"old")
    cache.register("old", "audio:old", entry)
    real = Path.resolve

    def resolve(self, *args, **kwargs):
        resolved = real(self, *args, **kwargs)
        if self == entry and not entry.parent.is_symlink():
            # Another process swaps the folder between the containment check and the removal.
            entry.parent.rename(entry.parent.with_name("audio.moved"))
            entry.parent.symlink_to(outside)
            fired.append(cleanup)
        return resolved

    fired: list[str] = []
    monkeypatch.setattr(Path, "resolve", resolve)
    try:
        if cleanup == "retention":
            cache.keep_recent("audio:", 0)
        else:
            assert cache.evict_lru(0) == []
        assert fired == [cleanup]
        assert unrelated.read_bytes() == b"keep me"
        assert cache.status()["count"] == 1
    finally:
        cache.db.close()


@pytest.mark.parametrize("swapped", ["cache", ".ve"])
def test_eviction_refuses_a_cache_root_swapped_before_it_is_pinned(tmp_path, monkeypatch, swapped):
    cache = Cache(tmp_path)
    entry = cache.soundtrack("old")
    entry.parent.mkdir()
    entry.write_bytes(b"old")
    cache.register("old", "audio:old", entry)
    folder = cache.root if swapped == "cache" else tmp_path / ".ve"
    outside = tmp_path / "outside"
    unrelated = outside / entry.relative_to(folder)
    unrelated.parent.mkdir(parents=True)
    unrelated.write_bytes(b"keep me")
    real = os.open

    def swap(path, *args, **kwargs):
        if path == swapped and "dir_fd" in kwargs and not folder.is_symlink():
            folder.rename(tmp_path / "moved")
            folder.symlink_to(outside)
            fired.append(swapped)
        return real(path, *args, **kwargs)

    fired: list[str] = []
    monkeypatch.setattr(os, "open", swap)
    try:
        cache.evict_lru(0)
    except sqlite3.Error:
        pass  # The database moved with the swapped folder.
    finally:
        cache.db.close()
    assert fired == [swapped]
    assert unrelated.read_bytes() == b"keep me"


def test_eviction_forgets_an_entry_whose_folder_is_gone(tmp_path):
    cache = Cache(tmp_path)
    try:
        entry = cache.soundtrack("old")
        entry.parent.mkdir()
        entry.write_bytes(b"old")
        cache.register("old", "audio:old", entry)
        entry.parent.rename(tmp_path / "gone")
        # A stale row would keep counting against the budget and evict valid entries.
        assert cache.evict_lru(0) == ["old"]
        assert cache.status() == {"count": 0, "size_bytes": 0}
    finally:
        cache.db.close()


@pytest.mark.parametrize("registered", ["alias", "real"])
def test_gc_evicts_the_oldest_entry_across_project_aliases(tmp_path, registered):
    real = tmp_path / "real"
    real.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(real)
    first, later = (alias, real) if registered == "alias" else (real, alias)
    cache = Cache(first)
    paths = [cache.soundtrack(key) for key in ("old", "new")]
    paths[0].parent.mkdir()
    for path in paths:
        path.write_bytes(b"abc")
        cache.register(path.stem, "audio:test", path)
    cache.db.close()
    # The same project opened through its other spelling.
    cache = Cache(later)
    try:
        assert cache.evict_lru(3) == ["old"]
        assert not (real / ".ve/cache/audio/old.m4a").exists()
        assert (real / ".ve/cache/audio/new.m4a").read_bytes() == b"abc"
    finally:
        cache.db.close()


def test_eviction_ignores_a_folder_linked_back_to_the_cache_root(tmp_path):
    cache = Cache(tmp_path)
    try:
        entry = cache.soundtrack("old")
        entry.parent.mkdir()
        entry.write_bytes(b"old")
        cache.register("old", "audio:old", entry)
        entry.unlink()
        entry.parent.rmdir()
        entry.parent.symlink_to(".")  # A link in the cache root to the root itself.
        unrelated = cache.root / entry.name
        unrelated.write_bytes(b"keep me")
        cache.evict_lru(0)
        assert unrelated.read_bytes() == b"keep me"
        assert cache.verify() == ["old"]
    finally:
        cache.db.close()


def test_eviction_fails_closed_when_the_cache_root_cannot_be_read(tmp_path, monkeypatch):
    cache = Cache(tmp_path)
    try:
        entry = cache.soundtrack("old")
        entry.parent.mkdir()
        entry.write_bytes(b"old")
        cache.register("old", "audio:old", entry)
        entry.unlink()
        entry.parent.rmdir()
        entry.parent.symlink_to(".")  # A link in the cache root to the root itself.
        unrelated = cache.root / entry.name
        unrelated.write_bytes(b"keep me")
        real = os.open
        failed: list[str] = []

        def opener(path, *args, **kwargs):
            # Fail once where cleanup opens the root, after the resolve checks passed.
            if path == "cache" and "dir_fd" in kwargs and not failed:
                failed.append(str(path))
                raise OSError(5, "Transient I/O error", str(path))
            return real(path, *args, **kwargs)

        monkeypatch.setattr(os, "open", opener)
        assert cache.evict_lru(0) == []
        assert failed and unrelated.read_bytes() == b"keep me"
        assert cache.status()["count"] == 1
    finally:
        cache.db.close()


def _linked_back(cache):
    """Register an entry, then make a folder named like its parent link back to the original root."""
    entry = cache.soundtrack("old")
    entry.parent.mkdir()
    entry.write_bytes(b"old")
    cache.register("old", "audio:old", entry)
    unrelated = cache.root / entry.name
    unrelated.write_bytes(b"keep me")
    return entry, unrelated


def test_eviction_refuses_a_swapped_root_that_links_back_to_the_original(tmp_path, monkeypatch):
    from pathlib import Path

    cache = Cache(tmp_path)
    entry, _ = _linked_back(cache)
    original = tmp_path / "original"
    unrelated = original / entry.name
    real = Path.resolve
    fired: list[str] = []

    def resolve(self, *args, **kwargs):
        resolved = real(self, *args, **kwargs)
        if self == entry and not fired:
            # Another directory takes the root's place. Its audio folder links to the moved original root.
            cache.root.rename(original)
            (cache.root / "audio").parent.mkdir()
            (cache.root / "audio").symlink_to(original)
            fired.append("swap")
        return resolved

    monkeypatch.setattr(Path, "resolve", resolve)
    try:
        assert cache.evict_lru(0) == []
    except sqlite3.Error:
        pass  # A removal would then fail to commit, as the database moved with the root.
    finally:
        cache.db.close()
    assert fired and unrelated.read_bytes() == b"keep me"


@pytest.mark.parametrize("alias", ["other folder", "symlinked cache"])
def test_eviction_refuses_an_alias_whose_cache_is_not_this_root(tmp_path, alias):
    cache = Cache(tmp_path / "project")
    entry, unrelated = _linked_back(cache)
    spoof = tmp_path / "alias/.ve/cache"
    if alias == "other folder":
        # A real folder named like a cache, whose audio folder links back to this root.
        spoof.mkdir(parents=True)
        (spoof / "audio").symlink_to(cache.root)
    else:
        spoof.parent.mkdir(parents=True)
        spoof.symlink_to(cache.root / "audio")
        (cache.root / "audio" / "audio").symlink_to(cache.root)
    stored = spoof / "audio" / entry.name
    cache.db.execute("UPDATE artifacts SET path=? WHERE key='old'", (str(stored),))
    cache.db.commit()
    try:
        assert cache.evict_lru(0) == []
        assert unrelated.read_bytes() == b"keep me"
        assert cache.status()["count"] == 1
    finally:
        cache.db.close()


@pytest.mark.parametrize("registered", ["alias", "real"])
def test_gc_evicts_the_oldest_entry_across_global_root_aliases(tmp_path, registered):
    real = tmp_path / "disk"
    (real / "ve").mkdir(parents=True)
    alias = tmp_path / "linked"
    alias.symlink_to(real)
    first, later = (alias, real) if registered == "alias" else (real, alias)
    cache = Cache(tmp_path, global_dir=first / "ve")
    paths = [cache.chunk(key) for key in ("old", "new")]
    paths[0].parent.mkdir()
    for path in paths:
        path.write_bytes(b"abc")
        cache.register(path.stem, "audio:test", path)
    cache.db.close()
    cache = Cache(tmp_path, global_dir=later / "ve")
    try:
        assert cache.evict_lru(3) == ["old"]
        assert not (real / "ve/chunks/old.mp4").exists()
        assert (real / "ve/chunks/new.mp4").read_bytes() == b"abc"
    finally:
        cache.db.close()


def test_legacy_entries_under_a_symlinked_global_root_spelling_stay_listed_from_its_target(tmp_path):
    # Accepting the link itself as the root would also accept links inside the cache back to the root.
    real = tmp_path / "ve"
    real.mkdir()
    alias = tmp_path / "linked"
    alias.symlink_to(real)
    cache = Cache(tmp_path, global_dir=alias)
    entry = cache.chunk("old")
    entry.parent.mkdir()
    entry.write_bytes(b"abc")
    cache.register("old", "audio:test", entry)
    # Before root normalization, the database recorded the original alias.
    with cache.db:
        cache.db.execute("UPDATE artifacts SET path=? WHERE key='old'", (str(entry),))
    assert cache.reusable("old", entry)
    cache.db.close()
    cache = Cache(tmp_path, global_dir=real)
    try:
        assert cache.evict_lru(0) == []
        assert entry.exists() and cache.verify() == []
    finally:
        cache.db.close()


def test_eviction_closes_root_on_fstat_error(tmp_path, monkeypatch):
    cache = Cache(tmp_path)
    entry = cache.soundtrack("old")
    entry.parent.mkdir()
    entry.write_bytes(b"old")
    cache.register("old", "audio:old", entry)
    stat = os.fstat
    checked = []

    def fail(fd):
        checked.append(fd)
        raise OSError("Transient I/O error")

    try:
        with monkeypatch.context() as patch:
            patch.setattr(os, "fstat", fail)
            removed = cache.evict_lru(0)
        assert removed == []
        assert entry.exists() and cache.status()["count"] == 1
        [fd] = checked
        with pytest.raises(OSError):
            stat(fd)
    finally:
        cache.db.close()


def test_eviction_refuses_a_root_moved_below_its_original_location(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(project)
    cache = Cache(alias)
    entry, _ = _linked_back(cache)
    cache.db.close()
    cache = Cache(project)
    try:
        saved = cache.root.rename(tmp_path / "saved")
        cache.root.mkdir()
        moved = saved.rename(cache.root / "audio")
        unrelated = moved / entry.name
        assert cache.evict_lru(0) == []
        assert unrelated.read_bytes() == b"keep me"
        assert cache.status()["count"] == 1
    finally:
        cache.db.close()


def test_retargeted_alias_never_changes_eviction_depth(tmp_path):
    real = tmp_path / "real"
    root = real / "audio"
    root.mkdir(parents=True)
    alias = tmp_path / "alias"
    alias.symlink_to(real)
    cache = Cache(tmp_path, global_dir=alias / "audio")
    entry, _ = _linked_back(cache)
    cache.db.close()
    alias.unlink()
    alias.mkdir()
    (alias / "audio").symlink_to(real)
    cache = Cache(tmp_path, global_dir=root)
    try:
        assert cache.evict_lru(0) == ["old"]
        assert (root / entry.name).read_bytes() == b"keep me"
        assert not cache.soundtrack("old").exists()
    finally:
        cache.db.close()


def test_cache_entry_reused_and_removed_across_two_aliases(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    first, second = tmp_path / "first", tmp_path / "second"
    for alias in (first, second):
        alias.symlink_to(real)
    cache = Cache(first)
    entry, _ = _linked_back(cache)
    cache.db.close()
    cache = Cache(second)
    try:
        assert cache.reusable("old", cache.soundtrack("old"))
        assert cache.evict_lru(0) == ["old"]
        assert not entry.exists()
    finally:
        cache.db.close()


def test_register_replaces_legacy_alias_row_and_preserves_pin(tmp_path):
    real = tmp_path / "cache"
    real.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(real)
    cache = Cache(tmp_path, global_dir=alias)
    entry = cache.chunk("old")
    entry.parent.mkdir()
    entry.write_bytes(b"abc")
    try:
        with cache.db:
            cache.db.execute("INSERT INTO artifacts VALUES(?,?,?,?,?,?)", ("old", "test", str(entry), 3, 0, 1))
        cache.register("new", "test", entry)
        assert cache.status()["count"] == 1
        assert cache.evict_lru(0) == []
    finally:
        cache.db.close()
    cache = Cache(tmp_path, global_dir=real)
    try:
        assert cache.reusable("new", cache.chunk("old"))
        assert cache.evict_lru(0) == []
    finally:
        cache.db.close()


def test_legacy_alias_cannot_shift_eviction_to_a_root_file(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(real)
    cache = Cache(tmp_path, global_dir=alias)
    entry, _ = _linked_back(cache)
    with cache.db:
        cache.db.execute("UPDATE artifacts SET path=? WHERE key='old'", (str(entry),))
    cache.db.close()
    alias.unlink()
    alias.mkdir()
    (alias / "audio").symlink_to(real)
    cache = Cache(tmp_path, global_dir=alias / "audio")
    try:
        assert cache.evict_lru(0) == []
        assert (real / entry.name).read_bytes() == b"keep me"
        assert cache.status()["count"] == 1
    finally:
        cache.db.close()


@pytest.mark.parametrize("key", ["old", "å" * 64])
@pytest.mark.parametrize("error", [None, OSError, RuntimeError])
def test_legacy_alias_pin_survives_registration_under_another_key(tmp_path, monkeypatch, error, key):
    from pathlib import Path

    real = tmp_path / "real"
    real.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(real)
    cache = Cache(real)
    entry = cache.soundtrack(key)
    entry.parent.mkdir()
    entry.write_bytes(b"abc")
    legacy = alias / entry.relative_to(real)
    try:
        with cache.db:
            cache.db.execute("INSERT INTO artifacts VALUES(?,?,?,?,?,?)", ("old", "test", str(legacy), 3, 0, 1))
        resolve = Path.resolve
        failed = False

        def transient(path, *args, **kwargs):
            nonlocal failed
            if error and path == legacy and not failed:
                failed = True
                raise error("Cannot resolve legacy pin")
            return resolve(path, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(Path, "resolve", transient)
            cache.register("new", "test", entry)
        assert failed == bool(error)
        assert cache.evict_lru(0) == []
        assert entry.read_bytes() == b"abc"
    finally:
        cache.db.close()


def test_registration_skips_unrelated_pins_and_checks_the_whole_filename(tmp_path):
    cache = Cache(tmp_path)
    entry = cache.chunk("a" * 64)
    entry.parent.mkdir()
    entry.touch()
    try:
        # Even an unreadable alias with the same suffix must not pin a different name.
        with cache.db:
            cache.db.executemany(
                "INSERT INTO artifacts VALUES(?,?,?,?,?,?)",
                ((str(i), "cfr", str(cache.root / f"{i:064x}-30.mp4"), 1, 0, 1) for i in range(1000)),
            )
            cache.db.execute("INSERT INTO artifacts VALUES(?,?,?,?,?,?)", ("other", "chunk", str(cache.chunk("b" + entry.stem)), 1, 0, 1))
        # Interrupt a full scan of the pins. An indexed lookup takes far fewer than 1000 VM instructions.
        cache.db.set_progress_handler(lambda: 1, 1000)
        try:
            cache.register("new", "chunk", entry)
        finally:
            cache.db.set_progress_handler(None, 0)
        assert cache.evict_lru(0) == ["new"]
    finally:
        cache.db.close()
