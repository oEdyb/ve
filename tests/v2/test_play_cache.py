import hashlib
import json
import os
import sys
import threading

import msgspec
import pytest
from msgspec.structs import replace
from test_play import request

from vedit.v2 import play, play_cache
from vedit.v2.cli import main
from vedit.v2.core.schema import AssetItem, Op, VersionPatch
from vedit.v2.store import load

JSON = {"Content-Type": "application/json"}


def fake_render(t, out, *, proxy, backend):
    assert proxy and out.parent.parent.name == "tmp"
    out.write_bytes(str(t.frames).encode())
    return out


def test_branch_keys(project, monkeypatch):
    monkeypatch.setattr(play, "render", fake_render)
    doc = load(project)
    versions = {"hook": VersionPatch((Op("drop", ("k2",)),)), "hook-alt": VersionPatch()}
    doc = replace(doc, versions=versions)
    (project / "ve.json").write_bytes(msgspec.json.encode(doc))
    main_path = play.ensure_preview(project)[0]
    assert play.ensure_preview(project, "hook-alt")[0] == main_path
    versions["hook-alt"] = VersionPatch((Op("drop", ("k1",)),))
    (project / "ve.json").write_bytes(msgspec.json.encode(replace(doc, rev=4)))
    assert play.stage_state(project)["video_ready"]
    assert play.ensure_preview(project)[0] == main_path
    paths = {main_path, *(play.ensure_preview(project, name)[0] for name in ("hook-alt", "hook"))}
    assert len(paths) == 3 and all(path.exists() for path in paths)


@pytest.mark.parametrize("order", [(2, 3), (3, 2)])
def test_comparison_order(project, monkeypatch, order):
    monkeypatch.setattr(play, "render", fake_render)
    # The fixture's r3 edits only alt. Give main a distinct cut for the two-file case.
    assert play_cache.render_key(load(project, 2)) == play_cache.render_key(load(project, 3))
    doc = load(project, 3)
    (project / ".ve/history/r3.json").write_bytes(msgspec.json.encode(replace(doc, cuts=doc.cuts[:1])))
    paths = [play.ensure_preview(project, rev=rev)[0] for rev in order]
    assert {path.read_bytes() for path in paths} == {b"300", b"309"}


def test_group_lru_and_gc(project, monkeypatch):
    head = play_cache.render_key(load(project), root=project)
    keys = [head, *(f"{i:012x}" for i in range(1, 9))]
    folder = project / ".ve/play"
    folder.mkdir()
    for i, key in enumerate(keys):
        for board in (False, True):
            path = play_cache.artifact(project, key, storyboard=board)
            path.write_bytes(b"x")
            os.utime(path, (i + 1, i + 1))
    play_cache.touch(play_cache.artifact(project, head, storyboard=True))
    assert play_cache.prune(project) == [f"play/preview-{keys[1]}.mp4", f"play/storyboard-{keys[1]}.jpg"]
    assert len(list(folder.iterdir())) == 16
    os.utime(play_cache.artifact(project, head, storyboard=True), (1, 1))
    play_cache.artifact(project, keys[1]).write_bytes(b"x")
    for budget, count in (("1", 8), ("0", 1)):
        monkeypatch.setattr(sys, "argv", ["ve", "cache", "gc", "--max-gb", budget])
        assert main() == 0
        assert len(list(folder.glob("*.mp4"))) == count
        assert play_cache.artifact(project, head).exists()
    assert len(list(folder.iterdir())) == 2


def test_failed_publication(tmp_path):
    target = play_cache.artifact(tmp_path, "123456abcdef")
    with pytest.raises(RuntimeError), play_cache.publish(tmp_path, target) as out:
        out.write_bytes(b"partial")
        assert not target.exists()
        raise RuntimeError
    assert not target.exists() and not out.parent.exists()


def test_history(server):
    status, _, body = request(server, "GET", "/api/state?rev=1")
    state = json.loads(body)
    assert status == 200 and state["rev"] == 1 and not state["is_current"]
    status, _, body = request(server, "POST", f"/api/render?rev=1&fp={state['fp']}", JSON)
    assert status == 200 and json.loads(body)["key"] == state["key"]
    assert request(server, "GET", f"/media/preview.mp4?key={state['key']}")[0] == 200
    assert request(server, "GET", "/media/preview.mp4?rev=1")[0] == 200
    for query, code, error in (("rev=999", 404, "NOT_FOUND"), ("rev=1&fp=000000000000", 409, "STALE_TARGET")):
        status, _, body = request(server, "POST", "/api/render?" + query, JSON)
        assert status == code and json.loads(body)["code"] == error
    for query in ("rev=0", "rev=-1", "rev=r1", "rev=", "fp=no"):
        assert request(server, "POST", "/api/render?" + query, JSON)[0] == 400
    assert request(server, "GET", "/media/preview.mp4?key=../ve.json")[0] == 400


def test_assets(server, project):
    doc = load(project, 1)
    asset = AssetItem("image.png", "png", hashlib.sha256(b"original").hexdigest())
    tracks = replace(doc.tracks, overlays=(Op("place", ("0s", "plate")),))
    (project / ".ve/history/r1.json").write_bytes(msgspec.json.encode(replace(doc, assets={"plate": asset}, tracks=tracks)))
    for code in ("MISSING_ASSET", "ASSET_CHANGED"):
        for method, route in (("GET", "state"), ("POST", "render")):
            status, _, body = request(server, method, f"/api/{route}?rev=1", JSON)
            assert status == 409 and json.loads(body)["code"] == code
        (project / "image.png").write_bytes(b"modified")


def test_diff(server):
    status, _, body = request(server, "GET", "/api/diff?a=main@r1&b=main")
    data = json.loads(body)
    assert status == 200 and not data["identical"]
    assert data["duration_delta_s"] == pytest.approx(0.3)
    assert data["counts"] == {"cuts": "+1", "texts": "+1"}
    assert {"start_s": 10, "end_s": 10.3, "kind": "cut", "side": "b"} in data["changed_spans"]
    assert json.loads(request(server, "GET", "/api/diff?a=main@r2&b=main")[2])["identical"]
    assert json.loads(request(server, "GET", "/api/diff?a=alt@r3&b=alt")[2])["identical"]


def test_write_guard(server):
    for method in ("POST", "PATCH", "DELETE"):
        for headers in ({"Origin": "https://evil.example"}, {"Host": "localhost:1"}):
            assert request(server, method, "/api/render", JSON | headers)[0] == 403
        assert request(server, method, "/api/render")[0] == 415


def test_stream_survives_eviction(server, project, monkeypatch):
    path = play_cache.artifact(project, "abcdef123456")
    path.parent.mkdir()
    path.write_bytes(b"0123456789")
    stream = play.Handler._file

    def evict_then_stream(handler, handle, size, kind):
        play_cache.prune(project, max_bytes=0)
        assert not path.exists()
        stream(handler, handle, size, kind)

    monkeypatch.setattr(play.Handler, "_file", evict_then_stream)
    status, _, body = request(server, "GET", "/media/preview.mp4?key=abcdef123456", {"Range": "bytes=3-5"})
    assert status == 206 and body == b"345"


def test_temp_cleanup(tmp_path):
    target = play_cache.artifact(tmp_path, "123456abcdef")
    with play_cache.publish(tmp_path, target) as out:
        empty = out.parent.parent / "empty"
        empty.mkdir()
        old = out.parent.parent / "old"
        old.mkdir()
        (old / "partial").touch()
        os.utime(old, (1, 1))
        assert play_cache.prune(tmp_path) == ["play/tmp/empty", "play/tmp/old"]
        out.write_bytes(b"ready")
    assert target.read_bytes() == b"ready"


def test_automatic_matte_and_source(server, project):
    doc = load(project, 1)
    asset = AssetItem("alpha.mov", "alpha", hashlib.sha256(b"original").hexdigest(), span="0-300")
    tracks = replace(doc.tracks, texts=(Op("text", ("0s", "hello", "depth=behind", "dur=1s")),))
    (project / ".ve/history/r1.json").write_bytes(msgspec.json.encode(replace(doc, assets={"mask": asset}, tracks=tracks)))
    (project / "alpha.mov").write_bytes(b"modified")
    for name in ("alpha.mov", "a.mp4"):
        if name == "a.mp4":
            (project / name).write_bytes(b"modified")
        status, _, body = request(server, "GET", "/api/state?rev=1")
        assert status == 409 and json.loads(body)["code"] == "ASSET_CHANGED"
        assert name in json.loads(body)["error"]


def test_external_stamps(project):
    doc = load(project)
    tracks = replace(doc.tracks, overlays=(Op("place", ("0s", "image.png")),))
    source = replace(doc.sources["c0"], words_path="words.json")
    doc = replace(doc, tracks=tracks, sources={"c0": source}, assets={"sound": AssetItem("fx.wav", "audio", "")})
    for name in ("image.png", "words.json", "fx.wav"):
        path = project / name
        path.write_bytes(b"first")
        before = play_cache.render_key(doc, root=project)
        path.write_bytes(b"second")
        assert play_cache.render_key(doc, root=project) != before


def test_cursor_stamps_only_for_following_version(tmp_path):
    from vedit.v2.core.schema import PRESETS, SourceTrack
    from vedit.v2.snapshot import load_snapshot

    screen = SourceTrack("c0", "screen", "screen.mp4", normalized_path="normalized.mp4")
    fixed = Op("zoom", ("0s", "2", "dur=1s"))
    follow = Op("zoom", ("1s", "2", "dur=1s", "follow=cursor"))
    doc = replace(PRESETS["youtube"], state="edited", sources={"c0": screen}, versions={"follow": VersionPatch((follow,))})
    doc = replace(doc, tracks=replace(doc.tracks, zooms=(fixed,)))
    (tmp_path / "ve.json").write_bytes(msgspec.json.encode(doc))

    def key(alt="follow"):
        return load_snapshot(tmp_path, alt, None).key

    path = tmp_path / "screen.mp4.cursor.json"
    missing, main = key(), key(None)
    path.write_text('[{"timeMs":1000,"cx":0.2,"cy":0.7}]')
    os.utime(path, ns=(0, 0))
    created = key()
    assert created != missing
    path.write_text('[{"timeMs":1000,"cx":0.4,"cy":0.7}]')
    os.utime(path, ns=(0, 0))
    edited = key()
    assert edited != created
    replacement = tmp_path / "replacement"
    replacement.write_text('[{"timeMs":1000,"cx":0.6,"cy":0.7}]')
    os.utime(replacement, ns=(0, 0))
    replacement.replace(path)
    assert key() != edited
    assert key(None) == main
    path.unlink()
    assert key() == missing


def test_cursor_read_error_publishes_neither_chunk_nor_preview(project, monkeypatch):
    from pathlib import Path

    from vedit.v2 import render
    from vedit.v2.core.schema import Refused

    doc = load(project, 1)
    zoom = Op("zoom", ("k1", "2", "follow=cursor"))
    doc = replace(doc, cuts=(replace(doc.cuts[0], end="c0@0.3s"),), tracks=replace(doc.tracks, zooms=(zoom,)))
    (project / "ve.json").write_bytes(msgspec.json.encode(doc))
    path = project / "a.mp4.cursor.json"
    path.write_text('[{"timeMs":0,"cx":0.2,"cy":0.7}]')
    monkeypatch.setenv("VE_RENDER_BIN", str(project / "missing"))
    key = play_cache.render_key(doc, root=project)
    target = play_cache.artifact(project, key)
    monkeypatch.setattr(render, "_encoders", lambda codec: ["libx264"])
    read = Path.read_bytes
    attempts = 0

    def fail_once(file):
        nonlocal attempts
        if file == path:
            attempts += 1
            if attempts == 1:
                raise OSError("Temporary read failure")
        return read(file)

    monkeypatch.setattr(Path, "read_bytes", fail_once)
    with pytest.raises(Refused, match="cursor"):
        play.ensure_preview(project)
    assert not target.exists()
    assert not list((project / ".ve/cache/chunks").glob("*.mp4"))
    assert play_cache.render_key(doc, root=project) == key
    assert play.ensure_preview(project)[0] == target
    assert target.is_file() and attempts == 2


def test_render_waiting_behind_another_skips_a_replaced_snapshot(server, project, monkeypatch):
    class Turnstile:  # Signal when a different thread has to wait for the work lock
        def __init__(self):
            self.lock, self.waiting = threading.RLock(), threading.Event()

        def __enter__(self):
            if not self.lock.acquire(blocking=False):
                self.waiting.set()
                self.lock.acquire()

        def __exit__(self, *exc):
            self.lock.release()

    started, finish, rendered = threading.Event(), threading.Event(), []

    def slow_render(t, out, *, proxy, backend):
        rendered.append(t.frames)
        started.set()
        assert finish.wait(30)
        return fake_render(t, out, proxy=proxy, backend=backend)

    def edit(n):
        doc = json.loads((project / "ve.json").read_text())
        doc["over"]["bump"] = n
        (project / "ve.json").write_text(json.dumps(doc))
        return json.loads(request(server, "GET", "/api/state")[2])["fp"]

    def post(fp, into):
        into.append(request(server, "POST", f"/api/render?fp={fp}", JSON))

    work = Turnstile()
    monkeypatch.setattr(play, "_WORK", work)
    monkeypatch.setattr(play, "render", slow_render)
    first, second = [], []
    threads = [threading.Thread(target=post, args=(edit(1), first))]
    threads[0].start()
    try:
        assert started.wait(30)
        threads.append(threading.Thread(target=post, args=(edit(2), second)))
        threads[1].start()
        assert work.waiting.wait(10)
        edit(3)  # the second snapshot is replaced before its turn comes
    finally:
        finish.set()
        for thread in threads:
            thread.join(30)
    assert first[0][0] == 200
    assert second[0][0] == 409 and json.loads(second[0][2])["code"] == "STALE_TARGET"
    assert len(rendered) == 1


def test_stage_rechecks_native_renderer_for_zoom(project, monkeypatch):
    monkeypatch.setattr(play, "render", fake_render)
    doc = load(project)
    monkeypatch.setenv("VE_RENDER_BIN", str(project / "missing"))
    plain = play_cache.render_key(doc, root=project)
    zoom = Op("zoom", ("1s", "2", "dur=2s"), "z1")
    changed = replace(doc, tracks=replace(doc.tracks, zooms=(zoom,)))
    (project / "ve.json").write_bytes(msgspec.json.encode(changed))
    fallback = play.ensure_preview(project)[0]
    monkeypatch.setenv("VE_RENDER_BIN", sys.executable)
    assert play_cache.render_key(doc, root=project) == plain
    assert not play.stage_state(project)["video_ready"]
    assert play.ensure_preview(project)[0] != fallback
    monkeypatch.setenv("VE_RENDER_BIN", str(project / "missing"))
    assert play.ensure_preview(project)[0] == fallback


def test_stage_retries_native_after_fallback(server, project, monkeypatch):
    from PIL import Image

    from vedit.v2 import render
    from vedit.v2.core.schema import BackendUnavailable

    doc = load(project, 1)
    zoom = Op("zoom", ("k1", "2"))
    doc = replace(doc, cuts=(replace(doc.cuts[0], end="c0@0.3s"),), tracks=replace(doc.tracks, zooms=(zoom,)))
    (project / "ve.json").write_bytes(msgspec.json.encode(doc))
    monkeypatch.setenv("VE_RENDER_BIN", sys.executable)
    healthy = False

    def worker(scene, out, **kw):
        if not healthy:
            raise BackendUnavailable("worker busy", "try again")
        if out.suffix == ".png":
            Image.new("RGB", (160, 90), "blue").save(out)
        else:
            out.write_bytes(b"native")

    monkeypatch.setattr(render.klippt, "render", worker)
    monkeypatch.setattr(render, "_encoders", lambda codec: ["libx264"])
    board = "/media/storyboard.jpg"
    status, _, body = request(server, "POST", "/api/render", JSON)
    assert status == 200
    fallback = json.loads(body)
    assert request(server, "GET", fallback["video_url"])[2][4:8] == b"ftyp"
    first = request(server, "GET", board)
    assert first[0] == 200
    healthy = True
    assert not play.stage_state(project)["video_ready"]
    assert play.ensure_preview(project)[0].read_bytes() == b"native"
    assert request(server, "GET", fallback["video_url"])[2][4:8] == b"ftyp"
    second = request(server, "GET", board)
    assert second[0] == 200 and first[2] != second[2]


def test_native_disappears_after_stage_snapshot(project, monkeypatch):
    from vedit.v2 import render

    doc = load(project, 1)
    zoom = Op("zoom", ("k1", "2"))
    doc = replace(doc, cuts=(replace(doc.cuts[0], end="c0@0.3s"),), tracks=replace(doc.tracks, zooms=(zoom,)))
    (project / "ve.json").write_bytes(msgspec.json.encode(doc))
    monkeypatch.setattr(render, "_encoders", lambda codec: ["libx264"])
    monkeypatch.setenv("VE_RENDER_BIN", sys.executable)
    snap = play.load_snapshot(project, None, None)
    monkeypatch.setenv("VE_RENDER_BIN", str(project / "missing"))
    path, key = play._ensure(project, snap)
    assert path.is_file() and key != snap.key
    assert not play_cache.artifact(project, snap.key).exists()


@pytest.mark.parametrize("name", ["badge.png", "file:badge.png", "./file:badge.png", "./concat:badge.png"])
def test_replaced_overlay_refreshes_preview_and_chunks(project, monkeypatch, name):
    from PIL import Image

    from vedit import media
    from vedit.v2.render import input_stamps

    def preview_pixel():
        path = play.ensure_preview(project)[0]
        return media.run(
            ["ffmpeg", "-v", "error", "-i", path, "-frames:v", "1", "-vf", "crop=4:4,scale=1:1", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
        ).stdout

    badge = project / name.removeprefix("file:")
    Image.new("RGB", (160, 90), "red").save(badge, compress_level=0)
    if ":" in name:
        # A leading ./ selects the literal file. A bare file: URL selects badge.png.
        decoy = project / ("badge.png" if name.startswith("./") else name)
        Image.new("RGB", (160, 90), "green").save(decoy)
        assert media.run(["ffmpeg", "-v", "error", "-i", name, "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]).stdout[:3] == b"\xff\x00\x00"
    monkeypatch.setattr(sys, "argv", ["ve", "do", "remove t1", "edge k1 end c0@0.6s", f"place k1 {name}"])
    assert main() == 0
    timeline = play._compile(project, play.load_snapshot(project, None, None))[0]
    stamps = input_stamps(timeline)
    before = badge.stat()
    assert preview_pixel()[0] > 200
    replacement = project / "replacement.png"
    Image.new("RGB", (160, 90), "blue").save(replacement, compress_level=0)
    os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
    replacement.replace(badge)
    assert badge.stat().st_size == before.st_size
    assert preview_pixel()[2] > 200
    assert input_stamps(timeline) != stamps


def test_current_stage_invalidates_changed_hashed_source(project):
    doc = load(project)
    assert doc.sources["c0"].sha256
    target = play.ensure_preview(project)[0]
    assert target.exists() and play.stage_state(project)["video_ready"]
    source = project / doc.sources["c0"].media
    replacement = project / "new.mp4"
    replacement.write_bytes(source.read_bytes()[::-1])
    os.utime(replacement, ns=(0, source.stat().st_mtime_ns))
    replacement.replace(source)
    assert not play.stage_state(project)["video_ready"]


def test_file_url_overlay_stamps_the_file_ffmpeg_opens(project):
    doc = load(project)
    tracks = replace(doc.tracks, overlays=(Op("place", ("0s", "file:image.png")),))
    doc = replace(doc, tracks=tracks)
    (project / "file:image.png").write_bytes(b"decoy")
    path = project / "image.png"
    path.write_bytes(b"original")
    before = play_cache.render_key(doc, root=project)
    path.write_bytes(b"changed")
    assert play_cache.render_key(doc, root=project) != before


def test_prune_does_not_remove_slow_live_writer(tmp_path):
    target = play_cache.artifact(tmp_path, "123456abcdef")
    with play_cache.publish(tmp_path, target) as out:
        out.write_bytes(b"partial")
        os.utime(out.parent, (1, 1))
        assert play_cache.prune(tmp_path) == []
        assert out.read_bytes() == b"partial"
        out.write_bytes(b"ready")
    assert target.read_bytes() == b"ready"


def test_prune_does_not_wait_on_a_replaced_marker(tmp_path):
    import signal

    folder = tmp_path / ".ve/play/tmp/abandoned"
    folder.mkdir(parents=True)
    os.mkfifo(folder / ".active")
    os.utime(folder, (1, 1))
    previous = signal.signal(signal.SIGALRM, lambda *_: pytest.fail("prune blocked on a pipe"))
    try:
        signal.alarm(2)
        assert "play/tmp/abandoned" in play_cache.prune(tmp_path)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def test_prune_removes_abandoned_dir_when_marker_is_a_directory(tmp_path):
    folder = tmp_path / ".ve/play/tmp/weird"
    (folder / ".active").mkdir(parents=True)
    os.utime(folder, (1, 1))
    assert "play/tmp/weird" in play_cache.prune(tmp_path)
    assert not folder.exists()
