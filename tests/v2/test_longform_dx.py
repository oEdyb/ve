import json
import signal
import socket
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from msgspec.structs import replace

from vedit import media
from vedit.v2.cli import main
from vedit.v2.core.schema import PRESETS, Canvas, CutItem, SourceTrack
from vedit.v2.core.timeline import compile_timeline
from vedit.v2.probe import grid, probe
from vedit.v2.signals import analyze_timeline, cached_loud_peaks


@pytest.fixture
def ve(project, monkeypatch, capsys):
    def call(*args, code=0):
        monkeypatch.setattr(sys, "argv", ["ve", *args])
        status = main()
        result = json.loads(capsys.readouterr().out)
        assert status == code, result
        return result.get("data", result)

    return call


def test_timeout_kills_descendant(tmp_path):
    # EOF proves the grandchild stopped even if init has not reaped its zombie yet.
    child = """
import os, signal, socket, sys, time
if not os.fork():
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    sock = socket.socket(socket.AF_UNIX)
    sock.connect(sys.argv[1])
time.sleep(10)
"""
    with socket.socket(socket.AF_UNIX) as server:
        path = str(tmp_path / "child.sock")
        server.bind(path)
        server.listen()
        server.settimeout(1)
        with pytest.raises(subprocess.TimeoutExpired):
            media.run([sys.executable, "-c", child, path], timeout=0.5)
        conn, _ = server.accept()
        with conn:
            conn.settimeout(1)
            assert conn.recv(1) == b""


def test_sparse_tiles_and_audio_cache(tmp_path, monkeypatch):
    path = tmp_path / "long.mp4"
    path.touch()
    src = SourceTrack("c0", "screen", str(path), sha256="test", duration_s=1620, width=160, height=90, audio=True)
    cuts = (CutItem("k1", "c0", "29s", "30s"), CutItem("k2", "c0", "900s", "901s"))
    t = compile_timeline(replace(PRESETS["short"], canvas=Canvas(160, 90, 30), sources={"c0": src}, cuts=cuts), {})
    seeks = []

    def decode(args, *, nice):
        assert nice
        if "-vn" in args:
            return SimpleNamespace(stdout=np.ones(8000, np.float32).tobytes())
        inputs = args[: args.index("-i")]
        assert inputs[inputs.index("-threads") + 1] == "2"
        seeks.append((float(inputs[inputs.index("-ss") + 1]), float(inputs[inputs.index("-t") + 1])))
        return SimpleNamespace(stdout=b"".join(bytes([i * 2]) * (64 * 36) for i in range(120 + int(len(seeks) > 1))))

    monkeypatch.setattr(media, "run", decode)
    assert analyze_timeline(t, tmp_path)["motion"] == [1, 1, 1, 1]
    assert seeks == [(0, 30), (899.75, 30.25)]
    monkeypatch.setattr(media, "run", lambda *a, **kw: pytest.fail("decoded again"))
    assert analyze_timeline(t, tmp_path)["motion"] == [1, 1, 1, 1]
    assert cached_loud_peaks(tmp_path, src, 0, 1)[0]["pin"] == "c0@0.00s"


def test_status(ve):
    compact = ve("show", "status")["sources"]["c0"]
    full = ve("show", "status", "--full")["sources"]["c0"]
    assert full["sha256"] and full["path"].endswith("a.mp4")
    assert compact == dict(
        role=full["role"], dur_s=10, res="160x90@30", words=False, **({"group": full["group"]} if full.get("group") else {})
    )
    ve("show", "cuts", "--full", code=2)
    ve("show", "cuts", "--search", "test", code=2)


def test_partial_proxy(ve, project):
    ve("do", "remove t1", "edge k1 end c0@0.6s", "keep c0@2s c0@2.4s")
    assert ve("render", "--final", "--span", "k1", code=2)["error"] == "--span requires --proxy"
    assert ve("show", "cuts", "--span", "k1-k2")["total"] == 2
    assert ve("show", "cuts", "--span", "k2")["total"] == 1
    receipt = project / ".ve/last_render.json"
    assert not receipt.exists()
    for target, bounds, reused in [("k1-k2", [0, 27], 0), ("k2", [18, 27], 1), ("k1-k2", [0, 27], 2), ("0.1s-0.7s", [3, 21], None)]:
        data = ve("render", "--proxy", "--span", target)
        assert data["span"] == bounds
        frames = bounds[1] - bounds[0]
        assert data["duration_s"] == frames / 30
        if reused is not None:
            assert data["chunks"]["reused"] == reused
            assert data["chunks"]["total"] == (1 if target == "k2" else 2)
        else:
            assert "chunks" not in data
        out = Path(data["path"])
        assert out == project / f"proxy-{target}.mp4"
        video, audio = probe(out).streams
        assert grid(out, video) == (frames, False)
        assert float(audio.duration) == pytest.approx(frames / 30, abs=0.03)
        assert not receipt.exists()


def test_kept_phrase(ve, project):
    words = [
        dict(startSec=a, endSec=a + 0.05, text=text)
        for a, text in [(0.1, "Hi,"), (0.2, "WORLD!"), (1.05, "hi"), (1.15, "world"), (5, "gone")]
    ]
    (project / "words.json").write_text(json.dumps(dict(words=words)))
    ve("do", "words c0 words.json", "edge k1 end c0@0.6s")
    data = ve("show", "words", "--search", "HI world?", "--limit", "1")
    assert data == dict(words=[dict(pin="c0.0", end_pin="c0.1", cut="k1", at_s=0.1, text="Hi, WORLD!")], total=2, truncated=True)
    assert ve("show", "words", "--search", "hi world", "--span", "k2")["words"][0]["pin"] == "c0.2"
    assert ve("show", "words", "--search", "gone")["total"] == 0


def test_worker_group_cleanup(monkeypatch):
    ready = threading.Event()
    original = subprocess.Popen.communicate

    def communicate(proc, *args, **kwargs):
        ready.set()
        return original(proc, *args, **kwargs)

    monkeypatch.setattr(subprocess.Popen, "communicate", communicate)
    failures = []

    def worker():
        try:
            media.run([sys.executable, "-c", "import time; time.sleep(60)"], timeout=10)
        except media.ToolFailed as exc:
            failures.append(str(exc))

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    assert ready.wait(3)
    media.kill_all()
    thread.join(2)
    assert not thread.is_alive() and failures and not media._LIVE_PGIDS


def test_shutdown_handlers(monkeypatch):
    from vedit.v2 import cli

    signals = [signal.SIGTERM, signal.SIGHUP]
    previous = [signal.getsignal(sig) for sig in signals]
    cleaned = []

    def check():
        assert all(signal.getsignal(sig) == cli._terminate for sig in signals)
        return 0

    monkeypatch.setattr(cli, "_main", check)
    monkeypatch.setattr(media, "kill_all", lambda: cleaned.append(True))
    assert main() == 0
    assert cleaned and [signal.getsignal(sig) for sig in signals] == previous
