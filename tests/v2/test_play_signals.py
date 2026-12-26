import errno
import http.client
import json
import os
import shutil
import signal
import socket
import subprocess
import threading
import time
from contextlib import contextmanager, suppress
from types import SimpleNamespace

import msgspec
import pytest

from vedit import media
from vedit.v2 import cache as cache_module
from vedit.v2 import play, signals
from vedit.v2.cli import main
from vedit.v2.play import create_server, stage_state
from vedit.v2.tools._cdp import chrome


@pytest.fixture
def decodes(monkeypatch):
    """Hold every decode until `go` is set, and record what ran."""

    seen = SimpleNamespace(go=threading.Event(), calls=[], active=[], peak=0, peak_audio=0)
    real, lock = signals._decode, threading.Lock()

    def decode(path, tile, duration):
        with lock:
            seen.calls.append(tile)
            seen.active.append(tile)
            seen.peak = max(seen.peak, len(seen.active))
            seen.peak_audio = max(seen.peak_audio, seen.active.count(None))
        try:
            assert seen.go.wait(60)
            return real(path, tile, duration)
        finally:
            with lock:
                seen.active.remove(tile)

    monkeypatch.setattr(signals, "_decode", decode)
    yield seen
    seen.go.set()


def get(server, path="/api/state"):
    conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=60)
    try:
        conn.request("GET", path)
        return conn.getresponse().read()
    finally:
        conn.close()


def until(check, timeout=60):
    deadline = time.monotonic() + timeout
    while not (value := check()):
        assert time.monotonic() < deadline
        time.sleep(0.02)
    return value


def settled(server):
    return until(lambda: "signals_pending" not in (state := json.loads(get(server))) and state)


@contextmanager
def events(server):
    conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=60)
    conn.request("GET", "/events")
    res = conn.getresponse()

    def read(name):
        while True:
            line = res.fp.readline().decode().strip()
            if line == f"event: {name}":
                return json.loads(res.fp.readline().decode().removeprefix("data: "))

    try:
        yield read
    finally:
        res.close()
        conn.close()


def test_state_answers_before_decoding_and_ends_identical(server, project, decodes):
    first = json.loads(get(server))
    assert first["signals_pending"] and first["signals"] == dict(bucket_s=0.5, audio=[], motion=[])
    assert not any(first["beats"].values())  # Unread footage must not count as silence.
    assert [s["id"] for s in first["shots"]] == ["k1", "k2"]
    decodes.go.set()
    settled(server)
    final = get(server)
    assert final == msgspec.json.encode(stage_state(project))
    assert len(json.loads(final)["signals"]["motion"]) == 21
    assert len(decodes.calls) == 2


def test_many_pages_share_one_decode_per_curve(server, decodes):
    pages = [threading.Thread(target=get, args=(server, f"/api/state?alt={alt}")) for alt in ("main", "alt") * 8]
    for page in pages:
        page.start()
    for page in pages:
        page.join()
    decodes.go.set()
    settled(server)
    assert sorted(decodes.calls, key=str) == [0, None]
    until(lambda: not server.curves.threads)
    assert not server.curves.queue and not server.curves.running and not server.curves.waiting


def test_concurrency_is_bounded(tmp_path, decodes):
    worker = signals.CurveWorker(tmp_path, threading.Event())
    worker.limit = 3
    (tmp_path / "a").touch()
    sources = [signals.SourceTrack(f"c{i}", "screen", "a", duration_s=1, sha256=str(i)) for i in range(4)]
    audio = {signals._signal_key(s.sha256, "audio"): (s, "audio", None) for s in sources}
    motion = {signals._signal_key(s.sha256, "motion", 0): (s, "motion", 0) for s in sources}
    worker._request(audio, motion)
    until(lambda: len(decodes.active) == 3)
    decodes.go.set()
    until(lambda: not worker.waiting)
    assert len(decodes.calls) == 8 and decodes.peak == 3 and decodes.peak_audio == 1
    until(lambda: not worker.threads)


def test_curves_are_decoded_right_after_boot(server, decodes, monkeypatch):
    # The monotonic clock starts near 0 at boot. A curve that never failed must not look like one that just did.
    clock = time.monotonic
    start = clock()
    monkeypatch.setattr(signals, "time", SimpleNamespace(monotonic=lambda: 10 + clock() - start, time=time.time))
    assert json.loads(get(server)).get("signals_pending")
    decodes.go.set()
    settled(server)
    assert len(decodes.calls) == 2


@pytest.mark.parametrize("how", ["timeout", "SIGTERM", "SIGKILL", "kill_all", "no ffmpeg", "ffmpeg not executable"])
def test_a_stopped_decoder_is_not_cached_as_unreadable(tmp_path, monkeypatch, how):
    """Only FFmpeg's own verdict on a file is cached. A decoder that was stopped says nothing about good footage."""
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=2", tmp_path / "a.wav"])
    src = signals.SourceTrack("c0", "screen", "a.wav", duration_s=2, sha256="a")
    cache = signals.Cache(tmp_path)
    popen = media.subprocess.Popen

    def start(argv, **kwargs):
        # Reading in real time keeps the decoder busy until it is stopped.
        at = argv.index("-i")
        proc = popen([*argv[:at], "-re", *argv[at:]], **kwargs)
        if how != "timeout":
            stop = media.kill_all if how == "kill_all" else lambda: os.killpg(proc.pid, getattr(signal, how))
            threading.Timer(0.7, stop).start()
        return proc

    with monkeypatch.context() as patch:
        if "ffmpeg" in how:
            # nice starts, finds no FFmpeg to run and exits by itself.
            tools = tmp_path / "bin"
            tools.mkdir()
            (tools / "nice").symlink_to(shutil.which("nice"))
            if how == "ffmpeg not executable":
                (tools / "ffmpeg").touch(0o644)
            patch.setenv("PATH", str(tools))
        else:
            patch.setattr(media.subprocess, "Popen", start)
        if how == "timeout":
            run = media.run
            patch.setattr(media, "run", lambda *args, **kwargs: run(*args, **{**kwargs, "timeout": 0.5}))
        assert signals._curve(cache, tmp_path, src, "audio", None) is None
    assert len(signals._curve(cache, tmp_path, src, "audio", None)) == 8


def test_a_file_that_cannot_be_decoded_is_read_once(tmp_path, monkeypatch):
    (tmp_path / "a.wav").write_bytes(bytes(range(256)) * 40)
    src = signals.SourceTrack("c0", "screen", "a.wav", duration_s=2, sha256="a")
    cache = signals.Cache(tmp_path)
    assert signals._curve(cache, tmp_path, src, "audio", None) is None
    monkeypatch.setattr(media, "run", lambda *_, **__: pytest.fail("decoded again"))
    assert signals._curve(cache, tmp_path, src, "audio", None) is None


def test_no_new_decode_starts_during_a_render(server, project, decodes, monkeypatch):
    decodes.go.set()
    seen = []

    def render(*_, **__):
        assert json.loads(get(server))["signals_pending"]
        time.sleep(0.5)
        seen.append(len(decodes.calls))
        raise RuntimeError("render failed")

    monkeypatch.setattr(play, "render", render)
    conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=60)
    conn.request("POST", "/api/render", headers={"Content-Type": "application/json"})
    assert conn.getresponse().status == 500
    conn.close()
    assert seen == [0]
    settled(server)  # Even a failed render hands the decoders back.
    assert len(decodes.calls) == 2


@pytest.mark.parametrize(("name", "error"), [("_decode", media.ToolFailed("bad")), ("atomic", OSError("disk full")), ("Cache", None)])
def test_failure_ends_pending_without_retrying(server, project, monkeypatch, name, error):
    attempts = []
    real = signals.Cache

    def fail(*args):
        attempts.append(args)
        if error is None and threading.current_thread().name != "ve-curves":
            return real(*args)
        raise error or RuntimeError("no database")

    monkeypatch.setattr(signals, name, fail)
    assert json.loads(get(server))["signals_pending"]
    state = settled(server)
    assert state["signals"] == dict(bucket_s=0.5, audio=[], motion=[])
    count = len(attempts)
    get(server)
    assert len(attempts) == count + (name == "Cache")  # The state itself still opens the cache.
    cached = [p.read_text() for p in (project / ".ve/cache").glob("signals-*.json")]
    assert cached == (["null", "null"] if name == "_decode" else [])


def test_a_passing_cache_failure_is_retried_later(server, monkeypatch):
    real = signals.atomic

    def fail(*_):
        raise OSError("disk full")

    monkeypatch.setattr(signals, "atomic", fail)
    get(server)
    assert settled(server)["signals"]["motion"] == []
    monkeypatch.setattr(signals, "atomic", real)
    assert "signals_pending" not in json.loads(get(server))
    monkeypatch.setattr(signals, "RETRY_S", 0.0)
    assert json.loads(get(server))["signals_pending"]
    assert len(settled(server)["signals"]["motion"]) == 21


def test_missing_source_is_not_pending(server, project):
    (project / "a.mp4").unlink()
    state = json.loads(get(server))
    assert "signals_pending" not in state and state["signals"]["audio"] == []


def test_events_announce_curves_and_survive_a_reconnect(server, decodes):
    with events(server) as read:
        opened = read("rev")["signals_generation"]
        assert json.loads(get(server))["signals_pending"] == opened
    # The connection is gone while the curves land. The next greeting must differ from what the page holds.
    decodes.go.set()
    settled(server)
    with events(server) as read:
        assert read("rev")["signals_generation"] > opened


def test_events_push_signals(server, decodes):
    with events(server) as read:
        opened = read("rev")["signals_generation"]
        get(server)
        decodes.go.set()
        assert read("signals")["generation"] > opened


def test_close_kills_decoders_and_caches_nothing(project, monkeypatch):
    monkeypatch.setattr(signals, "_decode", lambda *_: media.run(["sleep", "60"], nice=True))
    server = create_server(project)
    worker = server.curves
    state = stage_state(project, curves=worker)
    assert state["signals_pending"]
    until(lambda: worker.tools.pgids)
    # A render in the same process has nothing to do with the curves.
    render = threading.Thread(target=lambda: results.append(media.run(["sleep", "8"]).returncode))
    results = []
    render.start()
    until(lambda: len(media._LIVE_PGIDS) > len(worker.tools.pgids))
    started = time.monotonic()
    server.server_close()
    assert time.monotonic() - started < 10
    assert not worker.threads and not worker.tools.pgids
    render.join()
    assert results == [0]
    # A killed decode says nothing about the footage, so it must not be remembered as unreadable.
    assert not list((project / ".ve/cache").glob("signals-*.json"))
    stage_state(project, curves=worker)
    assert not worker.threads


def test_tool_starting_during_cancel_is_killed(monkeypatch):
    owner, spawned = media.Owner(), []

    class Popen(subprocess.Popen):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            spawned.append(self)
            owner.cancel()  # Lands after the process exists but before it is registered.

    monkeypatch.setattr(media.subprocess, "Popen", Popen)
    with owner.owns(), pytest.raises(media.ToolFailed, match="cancelled"):
        media.run(["sleep", "60"])
    assert spawned[0].returncode is not None and not owner.pgids and not media._LIVE_PGIDS


def test_page_fills_in_curves_without_touching_the_player(server, project, decodes, tmp_path):
    folder = tmp_path / "chrome"
    folder.mkdir()
    with chrome(folder, 1200, 800) as page:

        def js(expression):
            return page.call("Runtime.evaluate", timeout=60, expression=expression, awaitPromise=True, returnByValue=True)["result"].get(
                "value"
            )

        page.call("Network.setBlockedURLs", urls=[])
        page.call(
            "Page.addScriptToEvaluateOnNewDocument",
            source="window.EventSource = class extends EventSource { constructor(url) { super(url); window.stream = this; } };",
        )
        page.call("Page.navigate", timeout=60, url=server.url)
        until(lambda: js("typeof B === 'object' && !!B?.video && !B.message"))
        assert js(
            "lanes.classList.contains('pending') && $('l-wave').innerHTML === '' && getComputedStyle($('l-wait')).display === 'block'"
        )
        js("""window.fetched = []; const real = fetch; window.fetch = (url, init) => { fetched.push(url); return real(url, init); };
           window.was = B.video; window.events = 0; for (const e of ["loadstart", "seeking", "pause"]) was.addEventListener(e, () => window.events++);
           seek(3); selected = "n9"; true""")
        until(lambda: js("!was.seeking"))
        js("window.events = 0; window.at = [T, was.currentTime]; true")
        decodes.go.set()
        until(lambda: js("!B.S.signals_pending"))
        assert js("!lanes.classList.contains('pending') && $('l-wave').querySelectorAll('path').length === 2")
        assert js("B.video === was && window.events === 0 && selected === 'n9' && T === at[0] && was.currentTime === at[1]")
        fetched = js("fetched")
        assert 1 <= len(fetched) <= 2 and all(url.startswith("/api/state?") for url in fetched)

        # An answer for another edit is dropped, and a stale one never replaces finished curves.
        js("""window.kept = B.S.signals; B.S.signals_pending = 1;
           window.fetch = async (url, init) => { const d = await (await real(url, init)).json(); d.fp = "other"; return Response.json(d); };
           B.loadCurves()""")
        assert js("B.S.signals === kept && B.S.signals_pending === 1")
        # Without the stream: a late announcement or a reconnect would rightly cut a wait short.
        js("stream.close()")
        # A failed fetch retries by itself, slower each time, and never as two loops.
        js("""window.tries = []; window.open = 0; window.peak = 0;
           window.fetch = async (url, init) => {
             if (!url.startsWith("/api/state")) return real(url, init);
             tries.push(performance.now()); peak = Math.max(peak, ++open);
             await new Promise((r) => setTimeout(r, 50));
             open--;
             if (tries.length < 4) throw new Error("dropped");
             return real(url, init);
           };
           for (let i = 0; i < 4; i++) B.loadCurves();""")
        until(lambda: js("tries.length === 4 && !B.S.signals_pending"))
        tries = js("tries")
        assert js("peak") == 1 and len(tries) == 4
        gaps = [b - a for a, b in zip(tries, tries[1:], strict=False)]
        assert all(gap >= 1000 * 2**i for i, gap in enumerate(gaps))
        # A new state ends the retries for the old one.
        js("""B.S.signals_pending = 1; tries.length = 0; window.fetch = async () => { tries.push(1); throw new Error("dropped"); };
           B.loadCurves().then(() => { B.S = { ...B.S, signals_pending: undefined }; }); true""")
        time.sleep(1.5)
        assert js("tries.length") == 1
        js("B.S.signals_pending = 1; true")
        # Once the stream is back, its greeting is enough to finish.
        js("window.fetch = real; connect(); true")
        until(lambda: js("!B.S.signals_pending"))
        assert js("JSON.stringify(B.S.signals) === JSON.stringify(kept)")


def test_page_ends_on_the_edit_that_landed_while_decoding(server, project, decodes, tmp_path, monkeypatch):
    folder = tmp_path / "chrome"
    folder.mkdir()
    with chrome(folder, 1200, 800) as page:

        def js(expression):
            return page.call("Runtime.evaluate", timeout=60, expression=expression, returnByValue=True)["result"].get("value")

        page.call("Network.setBlockedURLs", urls=[])
        page.call("Page.navigate", timeout=60, url=server.url)
        until(lambda: js("typeof B === 'object' && !!B?.S?.signals_pending"))
        monkeypatch.setattr("sys.argv", ["ve", "do", "drop k2"])
        assert main() == 0
        until(lambda: js("B.fp !== B.S.fp || B.S.rev === 4"))
        decodes.go.set()
        until(lambda: js("B.S.rev === 4 && !!B.video && !B.S.signals_pending"))
        final = stage_state(project)
        assert js("B.S.signals") == final["signals"] and js("B.S.beats") == final["beats"]
        assert not js("lanes.classList.contains('pending')")
    assert sorted(decodes.calls, key=str) == [0, None]


def test_older_picture_gets_its_curves_when_the_newer_render_fails(server, project, decodes, tmp_path, monkeypatch):
    renders = []

    def render(_t, out, **_):
        renders.append(out)
        if len(renders) > 1:
            raise RuntimeError("render failed")
        shutil.copyfile(project / "a.mp4", out)

    monkeypatch.setattr(play, "render", render)
    folder = tmp_path / "chrome"
    folder.mkdir()
    with chrome(folder, 1200, 800) as page:

        def js(expression):
            return page.call("Runtime.evaluate", timeout=60, expression=expression, returnByValue=True)["result"].get("value")

        page.call("Network.setBlockedURLs", urls=[])
        page.call("Page.navigate", timeout=60, url=server.url)
        until(lambda: js("typeof B === 'object' && !!B?.video && B.S.rev === 3 && !!B.S.signals_pending"))
        monkeypatch.setattr("sys.argv", ["ve", "do", "drop k2"])
        assert main() == 0
        until(lambda: len(renders) == 2 and js("B.fp !== B.S.fp && !!B.message"), timeout=120)  # r4 failed; r3 stays up.
        decodes.go.set()
        until(lambda: js("!B.S.signals_pending"))
        assert js("B.S.rev") == 3 and js("$('l-wave').querySelectorAll('path').length") == 2
        assert js("B.S.signals") == stage_state(project, rev=3)["signals"]


def test_curves_follow_a_source_replaced_in_place(project, tmp_path):
    """The live edit does not re-check a stored digest, so the preview follows the file on disk. The curves must too."""
    before = stage_state(project)
    media.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=gray:s=160x90:r=30:d=10", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono"]
        + ["-t", "10", "-c:v", "libx264", "-c:a", "aac", "-shortest", str(project / "b.mp4")]
    )
    (project / "b.mp4").replace(project / "a.mp4")
    after = stage_state(project)
    fresh = tmp_path / "fresh"
    shutil.copytree(project, fresh, ignore=shutil.ignore_patterns("cache"))
    expected = stage_state(fresh)
    assert after["signals"] == expected["signals"] != before["signals"]


def test_identical_sources_at_two_paths_keep_their_own_curves(tmp_path, monkeypatch, capsys):
    """Two copies share a stored digest. Replace one: within a request and in the worker, each path reads its own file."""
    monkeypatch.chdir(tmp_path)
    media.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=160x90:r=30:d=4", "-f", "lavfi", "-i", "sine=frequency=440:duration=4"]
        + ["-c:v", "libx264", "-shortest", "a.mp4"]
    )
    shutil.copyfile("a.mp4", "b.mp4")
    monkeypatch.setattr("sys.argv", ["ve", "init", "a.mp4", "b.mp4", "--preset", "short"])
    assert main() == 0
    capsys.readouterr()
    sources = json.loads((tmp_path / "ve.json").read_text())["sources"]
    assert len({s["sha256"] for s in sources.values()}) == 1 and len(sources) == 2
    stage_state(tmp_path)
    media.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=gray:s=160x90:r=30:d=4", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono"]
        + ["-t", "4", "-c:v", "libx264", "-c:a", "aac", "-shortest", "c.mp4"]
    )
    (tmp_path / "c.mp4").replace(tmp_path / "b.mp4")
    # Expected: the same two files in a project that never saw them identical, so their digests differ.
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    for name in ("a.mp4", "b.mp4"):
        shutil.copyfile(tmp_path / name, fresh / name)
    monkeypatch.chdir(fresh)
    monkeypatch.setattr("sys.argv", ["ve", "init", "a.mp4", "b.mp4", "--preset", "short"])
    assert main() == 0
    capsys.readouterr()
    monkeypatch.chdir(tmp_path)
    expected = stage_state(fresh)["signals"]
    assert stage_state(tmp_path)["signals"] == expected
    for f in (tmp_path / ".ve/cache").glob("signals-*.json"):
        f.unlink()
    worker = signals.CurveWorker(tmp_path, threading.Event())
    stage_state(tmp_path, curves=worker)
    until(lambda: not worker.threads)
    assert stage_state(tmp_path, curves=worker)["signals"] == expected


@pytest.mark.parametrize("kind", ["fifo", "symlink"])
def test_a_cached_curve_that_is_not_a_plain_file_is_decoded_again(project, tmp_path, kind):
    """A pipe would hang the state request, and a link could point at any curve. Both count as missing."""
    expected = stage_state(project)["signals"]
    target = sorted((project / ".ve/cache").glob("signals-*.json"))[0]
    target.unlink()
    if kind == "fifo":
        os.mkfifo(target)
    else:
        (tmp_path / "other.json").write_text(json.dumps([0.0] * 400))
        target.symlink_to(tmp_path / "other.json")
    worker = signals.CurveWorker(project, threading.Event())
    answers = []
    reader = threading.Thread(target=lambda: answers.append(stage_state(project, curves=worker)), daemon=True)
    reader.start()
    reader.join(10)
    if reader.is_alive():
        if kind == "fifo":
            with suppress(OSError):  # Release a blocked reader without waiting for one.
                os.close(os.open(target, os.O_WRONLY | os.O_NONBLOCK))
        reader.join(5)
        pytest.fail("the state request hung on the pipe")
    assert answers[0]["signals_pending"]
    until(lambda: not worker.threads)
    assert stage_state(project, curves=worker)["signals"] == expected
    assert target.is_file() and not target.is_symlink()


@pytest.mark.parametrize("error", ["permission", "descriptors"])
def test_a_cached_curve_that_cannot_be_opened_is_not_decoded_over(project, monkeypatch, error):
    """Only a missing or non-plain entry is a miss. Other errors keep their old meaning: no curve, nothing replaced."""
    stage_state(project)
    target = sorted((project / ".ve/cache").glob("signals-*.json"))[0]
    before = target.read_bytes()
    decoded = []
    monkeypatch.setattr(signals, "_decode", lambda *a: decoded.append(a) or [0.0])
    try:
        if error == "permission":
            target.chmod(0)
            if os.access(target, os.R_OK):
                pytest.skip("running with permission to read anything")
        else:
            real = os.open

            def exhausted(path, *args, **kwargs):
                if str(path) == str(target):
                    raise OSError(errno.EMFILE, "Too many open files")
                return real(path, *args, **kwargs)

            monkeypatch.setattr(os, "open", exhausted)
        worker = signals.CurveWorker(project, threading.Event())
        state = stage_state(project, curves=worker)
        until(lambda: not worker.threads)
        monkeypatch.undo()
    finally:
        target.chmod(0o644)
    assert "signals_pending" not in state and decoded == [] and target.read_bytes() == before


@pytest.mark.parametrize("error", [errno.ENXIO, errno.EOPNOTSUPP])
def test_unsupported_open_is_a_cache_miss_only_for_a_socket(tmp_path, monkeypatch, error):
    # Simulate Linux and macOS socket errors on a real socket and on a regular file.
    monkeypatch.chdir(tmp_path)
    entry = tmp_path / "curve"
    with socket.socket(socket.AF_UNIX) as sock:
        sock.bind("curve")

        def unsupported(*args, **kwargs):
            raise OSError(error, "Operation not supported")

        with monkeypatch.context() as patch:
            patch.setattr(os, "open", unsupported)
            with pytest.raises(FileNotFoundError):
                signals._read_cached(entry)
            entry.unlink()
            entry.write_bytes(b"[]")
            with pytest.raises(OSError) as exc:
                signals._read_cached(entry)
            assert exc.value.errno == error


def test_cached_curves_survive_a_new_device_number(project, monkeypatch):
    """Btrfs gives a filesystem a new device number on reboot. The file is the same, so its curves are too."""
    stage_state(project)
    real = cache_module.file_stamp

    def rebooted(path):
        size, mtime_ns, dev, ino, ctime_ns = real(path)
        return size, mtime_ns, dev + 1, ino, ctime_ns

    monkeypatch.setattr(cache_module, "file_stamp", rebooted)
    monkeypatch.setattr(signals, "file_stamp", rebooted, raising=False)
    decoded = []
    monkeypatch.setattr(signals, "_decode", lambda *a: decoded.append(a) or [0.0])
    state = stage_state(project, curves=signals.CurveWorker(project, threading.Event()))
    assert "signals_pending" not in state and decoded == []


def test_a_redirected_cache_leaves_the_stage_open_without_curves(project, tmp_path, monkeypatch):
    """The cache refuses a linked .ve/cache. The stage must still open, without curves, decodes or writes there."""
    stage_state(project)
    elsewhere = tmp_path / "elsewhere"
    shutil.move(project / ".ve/cache", elsewhere)
    (project / ".ve/cache").symlink_to(elsewhere)
    before = sorted(p.name for p in elsewhere.iterdir())
    decoded = []
    monkeypatch.setattr(signals, "_decode", lambda *a: decoded.append(a) or [0.0])
    worker = signals.CurveWorker(project, threading.Event())
    for state in (stage_state(project), stage_state(project, curves=worker)):
        assert state["signals"] == dict(bucket_s=state["signals"]["bucket_s"], audio=[], motion=[])
        assert "signals_pending" not in state
        assert not worker.threads and decoded == []
    assert sorted(p.name for p in elsewhere.iterdir()) == before


@pytest.mark.parametrize("flags", [[], ["--quick"], ["--wait"]])
def test_show_map_refuses_a_redirected_cache_instead_of_mapping_silence(project, tmp_path, monkeypatch, capsys, flags):
    elsewhere = tmp_path / "elsewhere"
    shutil.move(project / ".ve/cache", elsewhere)
    (project / ".ve/cache").symlink_to(elsewhere)
    before = sorted(p.name for p in elsewhere.iterdir())
    decoded = []
    monkeypatch.setattr(signals, "_decode", lambda *a: decoded.append(a) or [0.0])
    monkeypatch.setattr("sys.argv", ["ve", "show", "map", *flags])
    code = main()
    out = json.loads(capsys.readouterr().out)
    assert code != 0 and not out["ok"] and "Redirected project cache" in out["error"] and "beats" not in json.dumps(out)
    assert decoded == [] and sorted(p.name for p in elsewhere.iterdir()) == before
