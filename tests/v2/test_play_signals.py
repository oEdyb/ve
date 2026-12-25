import http.client
import json
import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace

import msgspec
import pytest

from vedit import media
from vedit.v2 import signals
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
    until(lambda: media._LIVE_PGIDS)
    started = time.monotonic()
    server.server_close()
    assert time.monotonic() - started < 10
    assert not worker.threads and not media._LIVE_PGIDS
    # A killed decode says nothing about the footage, so it must not be remembered as unreadable.
    assert not list((project / ".ve/cache").glob("signals-*.json"))
    stage_state(project, curves=worker)
    assert not worker.threads


def test_page_fills_in_curves_without_touching_the_player(server, project, decodes, tmp_path):
    folder = tmp_path / "chrome"
    folder.mkdir()
    with chrome(folder, 1200, 800) as page:

        def js(expression):
            return page.call("Runtime.evaluate", timeout=60, expression=expression, awaitPromise=True, returnByValue=True)["result"].get(
                "value"
            )

        page.call("Network.setBlockedURLs", urls=[])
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
