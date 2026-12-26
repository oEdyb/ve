"""Saved keys outlive a reboot that renumbers st_dev (Btrfs subvolumes), yet still tell files apart."""

import os
from pathlib import Path

import pytest
from msgspec.structs import replace

from vedit import media
from vedit.v2 import font_rules
from vedit.v2 import render as renderer
from vedit.v2.cache import Cache
from vedit.v2.core.ops import parse_op
from vedit.v2.core.schema import AssetItem, Canvas, CutItem, ProjectDoc, SourceTrack, Tracks
from vedit.v2.core.timeline import compile_timeline

REAL_STAT = os.stat


class _Stat:
    """A stat result with another device number, optionally borrowed from another file."""

    def __init__(self, stat: os.stat_result, shift: int) -> None:
        self.stat, self.shift = stat, shift

    def __getattr__(self, name: str) -> object:
        value = getattr(self.stat, name)
        return value + self.shift if name == "st_dev" else value


@pytest.fixture
def stats(monkeypatch):
    """renumber() simulates a reboot. twin(b, a) makes b report a's inode and times on another device."""
    twins: dict[str, str] = {}
    shift = [0]

    def stat(path, *args, **kwargs):
        if not isinstance(path, int) and (other := twins.get(os.path.abspath(os.fsdecode(path)))):
            return _Stat(REAL_STAT(other, *args, **kwargs), shift[0] + 1)
        return _Stat(REAL_STAT(path, *args, **kwargs), shift[0])

    monkeypatch.setattr(os, "stat", stat)
    monkeypatch.setattr(Path, "stat", lambda self, *, follow_symlinks=True: stat(self, follow_symlinks=follow_symlinks))

    class Control:
        @staticmethod
        def renumber() -> None:
            shift[0] += 1000

        @staticmethod
        def twin(b: Path, a: Path) -> None:
            twins[os.path.abspath(b)] = str(a)

    return Control


def _doc(tmp_path: Path, name: str = "screen.mkv", sha: str = "") -> ProjectDoc:
    path = tmp_path / name
    if not path.exists():
        path.write_bytes(b"screen")
    src = SourceTrack("c0", "screen", str(path), width=320, height=180, duration_s=2, sha256=sha)
    return ProjectDoc(state="ingested", canvas=Canvas(320, 180), sources={"c0": src}, cuts=(CutItem("k1", "c0", "f0", "f30"),))


def _key(doc: ProjectDoc) -> str:
    t = compile_timeline(doc, {})
    return renderer._chunk_key(t, t.shots[0], False, "h264", "libx264")


def test_frame_grid_survives_renumbering(tmp_path, stats):
    path = tmp_path / "source.mp4"
    path.write_bytes(b"a")
    cache = Cache(tmp_path)
    try:
        assert cache.frame_grid(path, "60", lambda: 15360) == 15360
        stats.renumber()
        assert cache.frame_grid(path, "60", lambda: pytest.fail("measured again")) == 15360
    finally:
        cache.db.close()


def test_frame_grid_keeps_files_on_other_devices_apart(tmp_path, stats):
    a, b = tmp_path / "a.mp4", tmp_path / "b.mp4"
    a.write_bytes(b"a")
    b.write_bytes(b"b")
    stats.twin(b, a)
    cache = Cache(tmp_path)
    try:
        assert cache.frame_grid(a, "60", lambda: 15360) == 15360
        assert cache.frame_grid(b, "60", lambda: 0) == 0
    finally:
        cache.db.close()


def test_frame_grid_without_a_resolvable_path_keeps_the_shot_whole(tmp_path):
    loop = tmp_path / "loop.mp4"
    loop.symlink_to(loop)
    cache = Cache(tmp_path)
    try:
        assert cache.frame_grid(loop, "60", lambda: pytest.fail("measured")) == 0
    finally:
        cache.db.close()


def test_piece_unit_survives_renumbering(tmp_path, stats):
    path = tmp_path / "source.mp4"
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=128x72:r=5:d=35", "-c:v", "libx264", path])
    src = SourceTrack("c0", "screen", str(path), width=128, height=72, duration_s=35, fps_num=5, fps_den=1)
    doc = ProjectDoc(canvas=Canvas(128, 72, 5), sources={"c0": src}, cuts=(CutItem("k1", "c0", "c0@0s", "c0@35s"),))
    t = compile_timeline(doc, {})
    cache = Cache(tmp_path)
    try:
        unit = renderer._piece_unit(t, t.shots[0], cache)
        assert unit
        stats.renumber()
        renderer._ffprobe.cache_clear()  # A new boot runs a new process.
        with pytest.MonkeyPatch.context() as later:
            later.setattr(renderer, "_even_ticks", lambda path, rate: pytest.fail("measured again"))
            assert renderer._piece_unit(t, t.shots[0], cache) == unit
    finally:
        cache.db.close()


@pytest.mark.parametrize("inventory", [True, False])
@pytest.mark.parametrize("kind", ["text", "hook"])
def test_caption_keys_survive_renumbering(tmp_path, stats, monkeypatch, inventory, kind):
    face = tmp_path / "face.ttf"
    face.write_bytes(b"face")
    listing = media.run(["fc-match", "--all", "-f", "%{file}\n", "sans:bold"]).stdout if inventory else b""
    if inventory:
        if font_rules.caption_rules()[0] == "unknown" or not listing:
            pytest.skip("needs fontconfig")
    else:
        monkeypatch.setattr(font_rules, "_inventory", lambda: None)
        monkeypatch.setattr(font_rules, "font_path", lambda text: str(face))
    doc = replace(_doc(tmp_path), tracks=Tracks(texts=(parse_op(f"{kind} 0s hello dur=1s"),)))

    def restart() -> str:
        if inventory:
            font_rules._inventory.cache_clear()
        font_rules._faces.cache_clear()
        return _key(doc)

    try:
        before = restart()
        stats.renumber()
        assert restart() == before
    finally:
        if inventory:
            font_rules._inventory.cache_clear()
        font_rules._faces.cache_clear()


def test_chunk_key_survives_renumbering(tmp_path, stats):
    (tmp_path / "plate.png").write_bytes(b"plate")
    (tmp_path / "alpha.mkv").write_bytes(b"alpha")
    doc = replace(
        _doc(tmp_path),
        assets={
            "p": AssetItem(str(tmp_path / "plate.png"), "png", ""),
            "alpha-1-0-30": AssetItem(str(tmp_path / "alpha.mkv"), "alpha", ""),
        },
        tracks=Tracks(overlays=(parse_op("place k1 p depth=behind"),)),
    )
    before = _key(doc)
    stats.renumber()
    assert _key(doc) == before


def test_hashless_sources_on_other_devices_keep_their_own_pieces(tmp_path, stats):
    a, b = _doc(tmp_path, "a.mkv"), _doc(tmp_path, "b.mkv")
    stats.twin(tmp_path / "b.mkv", tmp_path / "a.mkv")
    assert _key(a) != _key(b)


@pytest.mark.parametrize("asset", ["plate", "matte"])
def test_hashless_assets_on_other_devices_keep_their_own_pieces(tmp_path, stats, asset):
    for name in ("a.png", "b.png"):
        (tmp_path / name).write_bytes(name.encode())
    stats.twin(tmp_path / "b.png", tmp_path / "a.png")
    other = str(tmp_path / "plate.png")
    (tmp_path / "plate.png").write_bytes(b"plate")

    def doc(name: str) -> ProjectDoc:
        path = str(tmp_path / name)
        plate, matte = (path, other) if asset == "plate" else (other, path)
        return replace(
            _doc(tmp_path),
            assets={"p": AssetItem(plate, "png", ""), "alpha-1-0-30": AssetItem(matte, "alpha", "")},
            tracks=Tracks(overlays=(parse_op("place k1 p depth=behind"),)),
        )

    assert _key(doc("a.png")) != _key(doc("b.png"))


def test_sources_sharing_a_digest_on_other_devices_keep_their_own_pieces(tmp_path, stats):
    # Normalized proxies inherit the original's digest. Their own files still differ.
    a, b = _doc(tmp_path, "a.mkv", sha="same"), _doc(tmp_path, "b.mkv", sha="same")
    stats.twin(tmp_path / "b.mkv", tmp_path / "a.mkv")
    assert _key(a) != _key(b)


def test_hashless_plates_ignore_digests_of_unused_aliases(tmp_path, stats):
    for name in ("a.png", "b.png", "plate.png"):
        (tmp_path / name).write_bytes(name.encode())
    stats.twin(tmp_path / "b.png", tmp_path / "a.png")

    def doc(name: str) -> ProjectDoc:
        path = str(tmp_path / name)
        return replace(
            _doc(tmp_path),
            assets={"p": AssetItem(path, "png", ""), "alias": AssetItem(path, "png", "stale")},
            tracks=Tracks(overlays=(parse_op("place k1 p"),)),
        )

    assert _key(doc("a.png")) != _key(doc("b.png"))


@pytest.mark.parametrize("inventory", [True, False])
def test_caption_key_follows_retargeted_font_link(tmp_path, stats, monkeypatch, inventory):
    from types import SimpleNamespace

    first, second, link = (tmp_path / name for name in ("a.ttf", "b.ttf", "face.ttf"))
    first.write_bytes(b"one")
    second.write_bytes(b"two")
    link.symlink_to(first)
    monkeypatch.setattr(font_rules, "caption_rules", lambda: ("rules", False))
    listing = os.fsencode(link) + b"\n" if inventory else b""
    monkeypatch.setattr(media, "run", lambda *a, **kw: SimpleNamespace(stdout=listing))
    monkeypatch.setattr(font_rules, "font_path", lambda text: str(link))
    doc = replace(_doc(tmp_path), tracks=Tracks(texts=(parse_op("text 0s example dur=1s"),)))

    def restart():
        font_rules._inventory.cache_clear()
        font_rules._faces.cache_clear()

    try:
        restart()
        before = _key(doc)
        link.unlink()
        link.symlink_to(second)
        stats.twin(link, first)
        stats.twin(second, first)
        restart()
        assert _key(doc) != before
    finally:
        restart()


@pytest.mark.parametrize("kind", ["grid", "source", "font"])
def test_non_utf8_symlink_target_is_safe_to_persist(tmp_path, monkeypatch, kind):
    target = tmp_path / os.fsdecode(b"media-\xff")
    target.write_bytes(b"content")
    link = tmp_path / "linked"
    link.symlink_to(target)
    if kind == "grid":
        cache = Cache(tmp_path)
        try:
            assert cache.frame_grid(link, "60", lambda: 15360) == 15360
            assert cache.frame_grid(link, "60", lambda: pytest.fail("measured again")) == 15360
        finally:
            cache.db.close()
    elif kind == "source":
        assert _key(_doc(tmp_path, "linked"))
    else:
        from vedit.v2.play_cache import render_key

        monkeypatch.setattr(font_rules, "_inventory", lambda: None)
        monkeypatch.setattr(font_rules, "font_path", lambda text: str(link))
        doc = replace(_doc(tmp_path), tracks=Tracks(texts=(parse_op("text 0s example dur=1s"),)))
        font_rules._faces.cache_clear()
        try:
            assert render_key(doc, root=tmp_path)
            assert _key(doc)
        finally:
            font_rules._faces.cache_clear()
