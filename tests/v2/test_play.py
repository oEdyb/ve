import contextlib
import http.client
import json
import time
from collections.abc import Callable, Iterator
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from vedit.v2 import play
from vedit.v2.core.ops import WordTiming
from vedit.v2.core.schema import Finding
from vedit.v2.play import ensure_preview, stage_state


def test_stage_state(project):
    s = stage_state(project)
    assert s["signals"]["bucket_s"] == 0.5 and len(s["signals"]["audio"]) == len(s["signals"]["motion"]) == 21
    assert set(s["beats"]) == {"emphasis_flat", "visual_spikes", "silence_dips"}
    assert s["rev"] == 3 and s["preset"] == "short" and s["alt"] is None
    assert s["versions"] == ["main", "alt"]
    assert s["canvas"] == {"width": 1080, "height": 1920}
    assert s["frames"] == 309 and s["duration_s"] == pytest.approx(10.3)
    shots = s["shots"]
    assert [x["id"] for x in shots] == ["k1", "k2"]
    assert shots[1]["start_s"] == pytest.approx(10.0) and shots[1]["end_s"] == pytest.approx(10.3)
    texts = s["tracks"]["texts"]
    assert texts == [dict(id=texts[0]["id"], kind="text", lane="visual", label="Hello", start_s=0.0, end_s=1.0)]
    assert s["droughts"] == [dict(start_s=1.0, end_s=pytest.approx(10.3), duration_s=pytest.approx(9.3))]
    finding = next(f for f in s["findings"] if f["code"] == "SHORT_SHOT")
    assert finding["sev"] == "advisory" and finding["at"] == "k2" and finding["time_s"] == pytest.approx(10.0)
    assert s["video_ready"] is False and s["video_url"] is None
    fp = s["fp"]
    key = s["key"]
    assert len(fp) == len(key) == 12
    assert s["is_current"] and (s["fps_num"], s["fps_den"]) == (30, 1)
    assert s["storyboard_url"] == f"/media/storyboard.jpg?key={key}&rev=3&alt=main"

    alt = stage_state(project, "alt")
    assert [x["id"] for x in alt["shots"]] == ["k1"] and alt["findings"] == []
    key = alt["key"]
    assert alt["storyboard_url"] == f"/media/storyboard.jpg?key={key}&rev=3&alt=alt"


def test_finding_times_share_the_current_transcript(project, monkeypatch):
    reads = 0

    def words(doc):
        nonlocal reads
        reads += 1
        return {"c0": [WordTiming(reads, reads + 0.5)]}

    findings = tuple(Finding("TEST", "advisory", pin, "", "") for pin in ("c0.0", "c0.0>", "c0.1"))
    monkeypatch.setattr(play, "read_words", words)
    monkeypatch.setattr(play.comments, "count_findings", lambda count: findings)
    for expected in (1, 2):
        state = stage_state(project)
        assert [f["time_s"] for f in state["findings"] if f["code"] == "TEST"] == [expected, expected + 0.5, None]
        assert reads == expected


def test_preview_cached_by_content(project):
    path, rev, fp = ensure_preview(project)
    key = stage_state(project)["key"]
    assert rev == 3 and path == project / f".ve/play/preview-{key}.mp4" and path.stat().st_size > 1000
    assert ensure_preview(project) == (path, 3, fp)
    s = stage_state(project)
    assert s["video_ready"] is True and s["video_url"] == f"/media/preview.mp4?key={key}&rev=3&alt=main"
    assert stage_state(project, "alt")["video_ready"] is False
    # Keep the previous comparison and discard legacy names.
    stale = project / ".ve/play/preview-main-000000000000.mp4"
    stale.write_bytes(b"old")
    doc = json.loads((project / "ve.json").read_text())
    doc["over"]["bump"] = 1
    (project / "ve.json").write_text(json.dumps(doc))
    path2, _, fp2 = ensure_preview(project)
    assert fp2 != fp and path2.is_file() and path2 != path and path.exists() and not stale.exists()


def request(srv, method, path, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=120)
    try:
        conn.request(method, path, headers=headers or {})
        res = conn.getresponse()
        return res.status, dict(res.getheaders()), res.read()
    finally:
        conn.close()


def test_server(server, project: Path):
    status, headers, body = request(server, "GET", "/")
    assert status == 200 and headers["Content-Type"].startswith("text/html")
    assert b'data-stage="director"' in body and b"/events" in body and b"/api/render" in body

    status, _, body = request(server, "GET", "/api/state")
    state = json.loads(body)
    assert status == 200 and state["rev"] == 3 and [x["id"] for x in state["shots"]] == ["k1", "k2"]
    assert json.loads(request(server, "GET", "/api/state?alt=alt")[2])["alt"] == "alt"
    assert request(server, "GET", "/api/state?alt=nope")[0] == 409

    assert request(server, "GET", "/media/preview.mp4")[0] == 404
    status, _, body = request(server, "POST", "/api/render", {"Content-Type": "application/json"})
    rendered = json.loads(body)
    key = rendered["key"]
    assert rendered["fp"] == state["fp"]
    assert status == 200 and rendered["video_url"] == f"/media/preview.mp4?key={key}&rev=3&alt=main"

    size = (project / f".ve/play/preview-{key}.mp4").stat().st_size
    status, headers, body = request(server, "GET", f"/media/preview.mp4?key={key}&rev=3&alt=main", {"Range": "bytes=0-99"})
    assert status == 206 and headers["Content-Range"] == f"bytes 0-99/{size}" and len(body) == 100
    assert body[4:8] == b"ftyp"
    status, headers, body = request(server, "GET", "/media/preview.mp4", {"Range": "bytes=-10"})
    assert status == 206 and headers["Content-Range"] == f"bytes {size - 10}-{size - 1}/{size}" and len(body) == 10
    assert request(server, "GET", "/media/preview.mp4", {"Range": f"bytes={size}-"})[0] == 416
    status, headers, body = request(server, "GET", "/media/preview.mp4")
    assert status == 200 and len(body) == size and headers["Accept-Ranges"] == "bytes"

    status, headers, body = request(server, "GET", "/media/storyboard.jpg")
    assert status == 200 and headers["Content-Type"] == "image/jpeg"
    with Image.open(BytesIO(body)) as im:
        assert im.format == "JPEG" and im.width > 0


def test_events_push_rev(server, project: Path):
    conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
    conn.request("GET", "/events")
    res = conn.getresponse()
    assert res.status == 200 and res.getheader("Content-Type") == "text/event-stream"

    def event():
        lines = []
        while (line := res.fp.readline().decode().rstrip("\n")) != "":
            if not line.startswith(":"):
                lines.append(line)
        return lines

    first = event()
    assert first[0] == "event: rev" and json.loads(first[1].removeprefix("data: "))["rev"] == 3
    fp1 = json.loads(first[1].removeprefix("data: "))["fp"]
    doc = json.loads((project / "ve.json").read_text())
    doc["over"]["marker"] = "same-rev-after-undo"
    (project / "ve.json").write_text(json.dumps(doc))
    second = event()
    assert second[0] == "event: rev"
    payload2 = json.loads(second[1].removeprefix("data: "))
    assert payload2["rev"] == 3 and payload2["fp"] != fp1
    conn.close()


@contextlib.contextmanager
def _events(srv, timeout: float = 10.0) -> Iterator[Callable[[], dict]]:
    """Open the event stream. Each call of the yielded function returns the next rev event's data, and fails if the
    stream closes or `timeout` seconds pass first, however many other events and keepalives arrive meanwhile."""
    conn = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=timeout)
    try:
        conn.request("GET", "/events")
        res = conn.getresponse()

        def rev() -> dict:
            deadline = time.monotonic() + timeout
            lines: list[str] = []
            while True:
                raw = res.fp.readline()
                assert time.monotonic() < deadline, "no rev event before the deadline"
                assert raw, "event stream closed"
                if raw in (b"\n", b"\r\n"):
                    if lines[:1] == ["event: rev"]:
                        return json.loads(lines[1].removeprefix("data: "))
                    lines = []  # comments, decoded curves or a keepalive
                elif not raw.startswith(b":"):
                    lines.append(raw.decode().rstrip("\n"))

        yield rev
    finally:
        conn.close()


def _replace(path: Path) -> None:
    """A new file under the same name. The project file itself does not change."""
    (path.parent / "incoming").write_bytes(path.read_bytes() + b"\0")
    (path.parent / "incoming").replace(path)


def test_events_announce_a_replaced_source(server, project: Path):
    with _events(server) as rev:
        hello = rev()
        _replace(project / "a.mp4")
        replaced = rev()
        assert replaced["fp"] == hello["fp"] and replaced["sources"] != hello["sources"]


def test_live_state_carries_the_announced_source_stamp(server, project: Path):
    state = json.loads(request(server, "GET", "/api/state")[2])
    with _events(server) as rev:
        assert rev()["sources"] == state["sources"]
        _replace(project / "a.mp4")
        assert rev()["sources"] != state["sources"]
        assert json.loads(request(server, "GET", "/api/state")[2])["sources"] != state["sources"]
    assert "sources" not in json.loads(request(server, "GET", "/api/state?rev=1")[2])


def test_source_list_is_read_again_after_a_failed_read(project: Path):
    sources = play._Sources(project)
    fp = play._stamp(project)[0]
    (project / "ve.json").rename(project / "away.json")  # for example mid-save on a slow disk
    before = sources.stamp(fp)
    (project / "away.json").rename(project / "ve.json")
    after = sources.stamp(fp)
    _replace(project / "a.mp4")
    assert after != before and sources.stamp(fp) != after


def test_finding_times_do_not_rescan_shots_and_pins(project, monkeypatch):
    from msgspec.structs import replace

    class Counted(tuple):
        scans = 0

        def __iter__(self):
            self.scans += 1
            return super().__iter__()

    timeline, words = play._compile(project, play.load_snapshot(project, None, None))
    shots = Counted(timeline.shots)
    text = timeline.pins[0][0]
    pins = Counted(((text, 15, 20), (text, 30, 40), (replace(text, id="k2"), 45, 50)))
    timeline = replace(timeline, shots=shots, pins=pins)
    monkeypatch.setattr(play, "_compile", lambda *a, **kw: (timeline, words))
    monkeypatch.setattr(play, "analyze_timeline", lambda *a: dict(audio=[], motion=[], bucket_s=0.5))

    def times(n):
        shots.scans = pins.scans = 0
        findings = tuple(Finding("TEST", "advisory", pin, "", "") for pin in (text.id, "k2", "cut:k2", "f9", "") * n)
        monkeypatch.setattr(play.comments, "count_findings", lambda count: findings)
        state = play.stage_state(project)
        assert [f["time_s"] for f in state["findings"] if f["code"] == "TEST"] == [0.5, 10, 10, 0.3, None] * n
        return shots.scans, pins.scans

    assert times(1) == times(40)


def test_event_polls_reuse_only_identical_project_bytes(tmp_path, monkeypatch):
    import hashlib
    import os
    from types import SimpleNamespace

    path = tmp_path / "ve.json"
    first, edited = b'{"rev":3,"x":1}', b'{"rev":3,"x":2}'
    path.write_bytes(first)
    before = path.stat()
    reads = []
    loads = json.loads

    def decode(raw):
        reads.append(raw)
        return loads(raw)

    monkeypatch.setattr(play, "json", SimpleNamespace(loads=decode))
    cache = play._StampCache()

    def check(raw, rev):
        assert play._stamp(tmp_path, cache) == (hashlib.sha256(raw).hexdigest()[:12], rev)

    check(first, 3)
    check(first, 3)
    assert reads == [first]
    path.write_bytes(edited)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    check(edited, 3)
    path.unlink()
    assert play._stamp(tmp_path, cache) == ("", -1)
    os.mkfifo(path)
    assert play._stamp(tmp_path, cache) == ("", -1)
    path.unlink()
    path.write_bytes(b"{")
    check(b"{", -1)
    check(b"{", -1)
    path.write_bytes(first)
    check(first, 3)
    assert reads == [first, edited, b"{", first]


def test_idle_event_stream_decodes_project_once(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    (tmp_path / "ve.json").write_bytes(b'{"rev":3}')
    loads = Mock(wraps=json.loads)
    monkeypatch.setattr(play, "json", SimpleNamespace(loads=loads, dumps=json.dumps))
    with play.StageServer(tmp_path, 0, None) as stage:
        monkeypatch.setattr(stage.closing, "wait", Mock(side_effect=[False, False, True]))
        handler = Mock(stage=stage, wfile=BytesIO())
        play.Handler._events(handler)
        assert handler.wfile.getvalue().count(b"event: rev") == 1
        loads.assert_called_once_with(b'{"rev":3}')
