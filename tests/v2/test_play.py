import http.client
import json
import sys
import threading
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from vedit import media
from vedit.v2.cli import main
from vedit.v2.play import create_server, ensure_preview, stage_state


@pytest.fixture
def project(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    def ve(*args):
        monkeypatch.setattr(sys, "argv", ["ve", *map(str, args)])
        assert main() == 0
        return json.loads(capsys.readouterr().out)

    media.run(
        [
            "ffmpeg", "-v", "error",
            "-f", "lavfi", "-i", "testsrc2=s=160x90:r=30:d=10",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=10",
            "-c:v", "libx264", "-shortest", "a.mp4",
        ]
    )  # fmt: skip
    ve("init", "a.mp4", "--preset", "short")
    ve("do", "text 0s Hello dur=1s", "keep c0@1s c0@1.3s", "version alt")
    ve("do", "drop k2", "--alt", "alt")
    return tmp_path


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
    assert len(fp) == 12
    assert s["storyboard_url"] == f"/media/storyboard.jpg?fp={fp}&rev=3&alt=main"

    alt = stage_state(project, "alt")
    assert [x["id"] for x in alt["shots"]] == ["k1"] and alt["findings"] == []
    assert alt["storyboard_url"] == f"/media/storyboard.jpg?fp={fp}&rev=3&alt=alt"


def test_preview_cached_by_fingerprint(project):
    path, rev, fp = ensure_preview(project)
    assert rev == 3 and path == project / f".ve/play/preview-main-{fp}.mp4" and path.stat().st_size > 1000
    assert ensure_preview(project) == (path, 3, fp)
    s = stage_state(project)
    assert s["video_ready"] is True and s["video_url"] == f"/media/preview.mp4?fp={fp}&rev=3&alt=main"
    assert stage_state(project, "alt")["video_ready"] is False
    # Advancing ve.json prunes the previous preview mp4 for the same branch.
    stale = project / ".ve/play/preview-main-000000000000.mp4"
    stale.write_bytes(b"old")
    doc = json.loads((project / "ve.json").read_text())
    doc["over"]["bump"] = 1
    (project / "ve.json").write_text(json.dumps(doc))
    path2, _, fp2 = ensure_preview(project)
    assert fp2 != fp and path2.is_file() and not path.exists() and not stale.exists()


@pytest.fixture
def server(project):
    srv = create_server(project, 0)
    thread = threading.Thread(target=srv.serve_forever, kwargs=dict(poll_interval=0.05), daemon=True)
    thread.start()
    yield srv
    srv.shutdown()
    srv.server_close()
    thread.join(5)
    assert not thread.is_alive()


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
    status, _, body = request(server, "POST", "/api/render")
    rendered = json.loads(body)
    fp = rendered["fp"]
    assert status == 200 and rendered["video_url"] == f"/media/preview.mp4?fp={fp}&rev=3&alt=main"

    size = (project / f".ve/play/preview-main-{fp}.mp4").stat().st_size
    status, headers, body = request(server, "GET", f"/media/preview.mp4?fp={fp}&rev=3&alt=main", {"Range": "bytes=0-99"})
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
